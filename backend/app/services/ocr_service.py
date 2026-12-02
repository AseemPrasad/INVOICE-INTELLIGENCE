"""OCR and document-processing service for PDF and image invoices.

Provides:
- Strict multi-layer file validation (extension, size, MIME type, magic bytes,
  structural PDF/image inspection, and PDF page limits).
- Hybrid PDF text extraction via PyMuPDF (uses embedded text when usable and
  falls back to 300-DPI Tesseract OCR only for scanned/text-sparse pages).
- Image validation, safe mode conversion, and Tesseract OCR via Pillow and
  pytesseract.
- Page-aware OCR results preserving page numbers, raw text, normalized text,
  and document metadata for downstream extraction and RAG citations.
"""

from __future__ import annotations

import io
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf
import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.config import settings

# Supported extensions and strict MIME-type mappings.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".png", ".jpg", ".jpeg"})

ALLOWED_CONTENT_TYPES_BY_EXTENSION: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf", "application/x-pdf"}),
    ".png": frozenset({"image/png"}),
    ".jpg": frozenset({"image/jpeg", "image/jpg"}),
    ".jpeg": frozenset({"image/jpeg", "image/jpg"}),
}

EXPECTED_PIL_FORMATS_BY_EXTENSION: dict[str, frozenset[str]] = {
    ".png": frozenset({"PNG"}),
    ".jpg": frozenset({"JPEG"}),
    ".jpeg": frozenset({"JPEG"}),
}

# Thresholds for text usability and quality checks.
MIN_NATIVE_PDF_ALNUM_CHARS = 15
MIN_MEANINGFUL_ALNUM_CHARS = 5
PDF_OCR_RENDER_DPI = 300

# Common Windows installation paths checked if Tesseract is not on PATH.
_WINDOWS_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------


class OCRServiceError(Exception):
    """Base exception for OCR and document validation failures."""

    def __init__(self, message: str, *, code: str = "ocr_error") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class FileValidationError(OCRServiceError):
    """Raised when an uploaded or local invoice file fails validation."""

    def __init__(self, message: str, *, code: str = "invalid_file") -> None:
        super().__init__(message, code=code)


class TesseractNotFoundError(OCRServiceError):
    """Raised when the Tesseract OCR executable cannot be located."""

    def __init__(self, message: str | None = None) -> None:
        default_msg = (
            "Tesseract OCR executable was not found. Install Tesseract OCR and ensure "
            "'tesseract' is on your system PATH, or set TESSERACT_CMD in backend/.env."
        )
        super().__init__(message or default_msg, code="tesseract_not_found")


class TesseractLanguageError(OCRServiceError):
    """Raised when the configured Tesseract language traineddata is missing."""

    def __init__(self, language: str, detail: str = "") -> None:
        msg = (
            f"Tesseract language data for '{language}' is missing or unreadable. "
            f"Install the '{language}.traineddata' language pack in Tesseract's tessdata directory."
        )
        if detail:
            msg = f"{msg} Details: {detail}"
        super().__init__(msg, code="tesseract_language_missing")


class OCRExecutionError(OCRServiceError):
    """Raised when Tesseract or document rendering fails during OCR."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="ocr_execution_failed")


class EmptyOCROutputError(OCRServiceError):
    """Raised when OCR completes without extracting meaningful text."""

    def __init__(self, message: str | None = None) -> None:
        default_msg = (
            "No meaningful text could be extracted from the document. "
            "The file may be blank, too low-resolution, or unreadable."
        )
        super().__init__(message or default_msg, code="empty_ocr_output")


# ---------------------------------------------------------------------------
# Structured Result Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidatedFileInfo:
    """Metadata produced after validating a candidate invoice file."""

    file_name: str
    extension: str
    file_type: Literal["pdf", "image"]
    detected_format: str
    content_type: str | None
    file_size_bytes: int
    page_count: int


class OCRPageResult(BaseModel):
    """Extracted text and provenance for a single document page."""

    page_number: int = Field(..., ge=1)
    raw_text: str
    normalized_text: str
    extraction_method: Literal["pdf_text", "pdf_ocr", "image_ocr"]
    character_count: int = Field(..., ge=0)


class OCRMetadata(BaseModel):
    """Processing metadata for an OCR document run."""

    file_type: Literal["pdf", "image"]
    detected_format: str
    content_type: str | None = None
    file_size_bytes: int = Field(..., ge=0)
    page_count: int = Field(..., ge=1)
    ocr_language: str
    ocr_pages_count: int = Field(..., ge=0)
    native_text_pages_count: int = Field(..., ge=0)
    extraction_methods: list[str] = Field(default_factory=list)


class OCRResult(BaseModel):
    """Consistent page-aware OCR result returned to callers and workflow stages."""

    status: Literal["Completed", "Failed"]
    file_name: str
    full_text: str = ""
    pages: list[OCRPageResult] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    metadata: OCRMetadata | None = None
    error_code: str | None = None
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Text Normalization & Quality Helpers
# ---------------------------------------------------------------------------


def normalize_ocr_text(text: str) -> str:
    """Lightly normalize OCR/PDF text without discarding original content.

    Preserves line structure, punctuation, numbers, currency symbols, and
    identifiers while cleaning control characters and excessive whitespace.
    """
    if not text:
        return ""

    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\x0c", "\n")

    normalized_lines: list[str] = []
    for line in cleaned.split("\n"):
        collapsed = re.sub(r"[ \t]+", " ", line).strip()
        normalized_lines.append(collapsed)

    joined = "\n".join(normalized_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def count_alnum_chars(text: str) -> int:
    """Count alphanumeric characters to assess whether extracted text is usable."""
    return sum(1 for ch in text if ch.isalnum())


def is_meaningful_text(text: str, min_alnum_chars: int = MIN_MEANINGFUL_ALNUM_CHARS) -> bool:
    """Return True if text contains enough alphanumeric content to be usable."""
    normalized = normalize_ocr_text(text)
    if not normalized:
        return False
    return count_alnum_chars(normalized) >= min_alnum_chars


# ---------------------------------------------------------------------------
# File Validation Helpers
# ---------------------------------------------------------------------------


def _normalize_content_type(content_type: str | None) -> str | None:
    if not content_type:
        return None
    base = content_type.split(";", 1)[0].strip().lower()
    return base or None


def _has_pdf_magic(data: bytes) -> bool:
    # PDF spec permits %PDF- header within the first 1024 bytes.
    return b"%PDF-" in data[:1024]


def _has_png_magic(data: bytes) -> bool:
    return data.startswith(b"\x89PNG\r\n\x1a\n")


def _has_jpeg_magic(data: bytes) -> bool:
    return data.startswith(b"\xff\xd8\xff")


def _inspect_pdf_bytes(data: bytes, max_pdf_pages: int) -> int:
    """Verify PDF signature, structural integrity, encryption, and page count."""
    if not _has_pdf_magic(data):
        raise FileValidationError(
            "File content does not match a valid PDF header (%PDF-).",
            code="invalid_pdf_signature",
        )

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise FileValidationError(
            f"Corrupt or unreadable PDF document: {exc}",
            code="corrupt_pdf",
        ) from exc

    try:
        if not doc.is_pdf:
            raise FileValidationError(
                "Uploaded file is not a valid PDF document.",
                code="invalid_pdf",
            )
        if doc.needs_pass:
            raise FileValidationError(
                "Password-protected PDFs are not supported. Upload an unlocked PDF.",
                code="encrypted_pdf",
            )

        page_count = doc.page_count
        if page_count <= 0:
            raise FileValidationError(
                "PDF document contains no pages.",
                code="empty_pdf",
            )
        if page_count > max_pdf_pages:
            raise FileValidationError(
                f"PDF has {page_count} pages, exceeding the configured maximum of {max_pdf_pages} pages.",
                code="pdf_page_limit_exceeded",
            )

        # Load pages to surface malformed xref/page trees early.
        for idx in range(page_count):
            _ = doc.load_page(idx)
        return page_count
    except FileValidationError:
        raise
    except Exception as exc:
        raise FileValidationError(
            f"Corrupt or unreadable PDF document: {exc}",
            code="corrupt_pdf",
        ) from exc
    finally:
        doc.close()


def _inspect_image_bytes(data: bytes, extension: str) -> str:
    """Verify image magic bytes, Pillow integrity, and format match."""
    if extension == ".png" and not _has_png_magic(data):
        raise FileValidationError(
            "File extension is .png, but file bytes do not match a valid PNG signature.",
            code="invalid_image_signature",
        )
    if extension in {".jpg", ".jpeg"} and not _has_jpeg_magic(data):
        raise FileValidationError(
            f"File extension is {extension}, but file bytes do not match a valid JPEG signature.",
            code="invalid_image_signature",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            detected_format = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise FileValidationError(
            f"Corrupt or unreadable image file: {exc}",
            code="corrupt_image",
        ) from exc

    expected_formats = EXPECTED_PIL_FORMATS_BY_EXTENSION[extension]
    if detected_format not in expected_formats:
        raise FileValidationError(
            f"Image format '{detected_format or 'unknown'}' does not match file extension '{extension}'.",
            code="mismatched_image_format",
        )

    # Re-open and decode pixel buffer to catch truncated payloads missed by verify().
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            if img.width <= 0 or img.height <= 0:
                raise FileValidationError(
                    "Image has invalid dimensions.",
                    code="corrupt_image",
                )
    except FileValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise FileValidationError(
            f"Corrupt or truncated image file: {exc}",
            code="corrupt_image",
        ) from exc

    return detected_format


def validate_invoice_bytes(
    data: bytes,
    file_name: str,
    content_type: str | None = None,
    *,
    max_file_size_mb: int | None = None,
    max_pdf_pages: int | None = None,
) -> ValidatedFileInfo:
    """Validate raw invoice bytes using extension, MIME type, size, and deep inspection."""
    clean_name = Path(file_name).name.strip() if file_name else ""
    if not clean_name:
        raise FileValidationError("A valid file name is required.", code="missing_filename")

    extension = Path(clean_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed_list = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise FileValidationError(
            f"Unsupported file extension '{extension or '(none)'}'. Supported types: {allowed_list}.",
            code="unsupported_file_type",
        )

    normalized_ct = _normalize_content_type(content_type)
    if normalized_ct is not None:
        allowed_cts = ALLOWED_CONTENT_TYPES_BY_EXTENSION[extension]
        if normalized_ct not in allowed_cts:
            raise FileValidationError(
                f"Content type '{normalized_ct}' is not valid for '{extension}' files.",
                code="invalid_content_type",
            )

    if not data:
        raise FileValidationError("Uploaded file is empty (0 bytes).", code="empty_file")

    effective_max_mb = max_file_size_mb if max_file_size_mb is not None else settings.max_file_size_mb
    max_bytes = effective_max_mb * 1024 * 1024
    file_size = len(data)
    if file_size > max_bytes:
        size_mb = file_size / (1024 * 1024)
        raise FileValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the configured limit of {effective_max_mb} MB.",
            code="file_too_large",
        )

    if extension == ".pdf":
        effective_max_pages = max_pdf_pages if max_pdf_pages is not None else settings.max_pdf_pages
        page_count = _inspect_pdf_bytes(data, effective_max_pages)
        return ValidatedFileInfo(
            file_name=clean_name,
            extension=extension,
            file_type="pdf",
            detected_format="PDF",
            content_type=normalized_ct,
            file_size_bytes=file_size,
            page_count=page_count,
        )

    detected_format = _inspect_image_bytes(data, extension)
    return ValidatedFileInfo(
        file_name=clean_name,
        extension=extension,
        file_type="image",
        detected_format=detected_format,
        content_type=normalized_ct,
        file_size_bytes=file_size,
        page_count=1,
    )


def validate_invoice_file(
    file_path: str | Path,
    *,
    original_file_name: str | None = None,
    content_type: str | None = None,
    max_file_size_mb: int | None = None,
    max_pdf_pages: int | None = None,
) -> ValidatedFileInfo:
    """Validate an invoice file stored on disk."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileValidationError(
            f"Invoice file not found at '{path}'.",
            code="file_not_found",
        )

    effective_max_mb = max_file_size_mb if max_file_size_mb is not None else settings.max_file_size_mb
    max_bytes = effective_max_mb * 1024 * 1024
    disk_size = path.stat().st_size
    if disk_size == 0:
        raise FileValidationError("File is empty (0 bytes).", code="empty_file")
    if disk_size > max_bytes:
        size_mb = disk_size / (1024 * 1024)
        raise FileValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the configured limit of {effective_max_mb} MB.",
            code="file_too_large",
        )

    try:
        data = path.read_bytes()
    except OSError as exc:
        raise FileValidationError(
            f"Unable to read file '{path.name}': {exc}",
            code="unreadable_file",
        ) from exc

    return validate_invoice_bytes(
        data=data,
        file_name=original_file_name or path.name,
        content_type=content_type,
        max_file_size_mb=effective_max_mb,
        max_pdf_pages=max_pdf_pages,
    )


# ---------------------------------------------------------------------------
# Tesseract & Image Conversion Helpers
# ---------------------------------------------------------------------------


def _configure_tesseract_command() -> None:
    """Apply configured TESSERACT_CMD or auto-detect standard Windows install path."""
    configured = (settings.tesseract_cmd or "").strip()
    if configured:
        pytesseract.pytesseract.tesseract_cmd = configured
        return

    current_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    if current_cmd and (shutil.which(current_cmd) or Path(current_cmd).is_file()):
        return

    if os.name == "nt":
        for candidate in _WINDOWS_TESSERACT_CANDIDATES:
            if candidate.is_file():
                pytesseract.pytesseract.tesseract_cmd = str(candidate)
                return


def _prepare_image_for_ocr(image: Image.Image) -> Image.Image:
    """Normalize orientation and color mode safely for Tesseract OCR."""
    transposed = ImageOps.exif_transpose(image)

    # Composite transparent images onto a white canvas to avoid black backgrounds.
    if transposed.mode in {"RGBA", "LA"} or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
        white_bg.paste(rgba, mask=rgba.getchannel("A"))
        return white_bg

    if transposed.mode != "RGB":
        return transposed.convert("RGB")

    return transposed


def _run_tesseract_ocr(image: Image.Image, language: str) -> str:
    """Execute pytesseract on a prepared PIL image with granular error mapping."""
    _configure_tesseract_command()
    prepared = _prepare_image_for_ocr(image)

    try:
        return pytesseract.image_to_string(prepared, lang=language)
    except pytesseract.TesseractNotFoundError as exc:
        raise TesseractNotFoundError() from exc
    except pytesseract.TesseractError as exc:
        err_text = str(exc)
        lowered = err_text.lower()
        if (
            "failed loading language" in lowered
            or "error opening data file" in lowered
            or "traineddata" in lowered
        ):
            raise TesseractLanguageError(language=language, detail=err_text) from exc
        raise OCRExecutionError(f"Tesseract OCR failed: {err_text}") from exc
    except FileNotFoundError as exc:
        raise TesseractNotFoundError() from exc
    except Exception as exc:
        raise OCRExecutionError(f"Unexpected OCR execution error: {exc}") from exc


# ---------------------------------------------------------------------------
# PDF and Image Extraction Pipelines
# ---------------------------------------------------------------------------


def _extract_pdf_pages(data: bytes, language: str) -> list[OCRPageResult]:
    """Extract text page-by-page from a validated PDF using PyMuPDF + OCR fallback."""
    pages: list[OCRPageResult] = []
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise FileValidationError(
            f"Corrupt or unreadable PDF document: {exc}",
            code="corrupt_pdf",
        ) from exc

    try:
        for page_number, page in enumerate(doc, start=1):
            embedded_raw = page.get_text("text") or ""
            embedded_norm = normalize_ocr_text(embedded_raw)

            # Use embedded digital text directly when usable; do not unnecessarily OCR.
            if count_alnum_chars(embedded_norm) >= MIN_NATIVE_PDF_ALNUM_CHARS:
                pages.append(
                    OCRPageResult(
                        page_number=page_number,
                        raw_text=embedded_raw,
                        normalized_text=embedded_norm,
                        extraction_method="pdf_text",
                        character_count=len(embedded_norm),
                    )
                )
                continue

            # Scanned or text-sparse page: render to RGB image and run Tesseract OCR.
            try:
                pix = page.get_pixmap(dpi=PDF_OCR_RENDER_DPI, alpha=False)
                rendered = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            except Exception as exc:
                raise OCRExecutionError(
                    f"Failed to render PDF page {page_number} for OCR: {exc}"
                ) from exc

            ocr_raw = _run_tesseract_ocr(rendered, language=language)
            ocr_norm = normalize_ocr_text(ocr_raw)

            # Prefer OCR when it improves extracted content; otherwise retain embedded text.
            if count_alnum_chars(ocr_norm) >= count_alnum_chars(embedded_norm):
                pages.append(
                    OCRPageResult(
                        page_number=page_number,
                        raw_text=ocr_raw,
                        normalized_text=ocr_norm,
                        extraction_method="pdf_ocr",
                        character_count=len(ocr_norm),
                    )
                )
            else:
                pages.append(
                    OCRPageResult(
                        page_number=page_number,
                        raw_text=embedded_raw,
                        normalized_text=embedded_norm,
                        extraction_method="pdf_text",
                        character_count=len(embedded_norm),
                    )
                )
    finally:
        doc.close()

    return pages


def _extract_image_page(data: bytes, language: str) -> list[OCRPageResult]:
    """Extract text from a validated PNG/JPEG image using Pillow and Tesseract."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            raw_text = _run_tesseract_ocr(img, language=language)
    except OCRServiceError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise FileValidationError(
            f"Corrupt or unreadable image file: {exc}",
            code="corrupt_image",
        ) from exc

    normalized = normalize_ocr_text(raw_text)
    return [
        OCRPageResult(
            page_number=1,
            raw_text=raw_text,
            normalized_text=normalized,
            extraction_method="image_ocr",
            character_count=len(normalized),
        )
    ]


# ---------------------------------------------------------------------------
# Public Document Processing Entry Points
# ---------------------------------------------------------------------------


def process_document_bytes(
    data: bytes,
    file_name: str,
    *,
    content_type: str | None = None,
    ocr_language: str | None = None,
    max_file_size_mb: int | None = None,
    max_pdf_pages: int | None = None,
    raise_on_error: bool = False,
) -> OCRResult:
    """Validate and extract page-aware text from raw invoice file bytes.

    By default, catches OCRServiceError exceptions and returns an OCRResult with
    status="Failed" and a specific error_code/error_message so pipeline callers
    never crash on bad files or OCR failures. Set raise_on_error=True to propagate
    typed OCRServiceError exceptions directly.
    """
    language = (ocr_language or settings.ocr_language or "eng").strip()
    display_name = Path(file_name).name if file_name else "unknown"

    try:
        validated = validate_invoice_bytes(
            data=data,
            file_name=file_name,
            content_type=content_type,
            max_file_size_mb=max_file_size_mb,
            max_pdf_pages=max_pdf_pages,
        )

        if validated.file_type == "pdf":
            pages = _extract_pdf_pages(data, language=language)
        else:
            pages = _extract_image_page(data, language=language)

        page_texts = [p.normalized_text for p in pages if p.normalized_text]
        full_text = "\n\n".join(page_texts).strip()
        page_numbers = [p.page_number for p in pages]
        native_count = sum(1 for p in pages if p.extraction_method == "pdf_text")
        ocr_count = sum(1 for p in pages if p.extraction_method in {"pdf_ocr", "image_ocr"})
        methods = sorted({p.extraction_method for p in pages})

        metadata = OCRMetadata(
            file_type=validated.file_type,
            detected_format=validated.detected_format,
            content_type=validated.content_type,
            file_size_bytes=validated.file_size_bytes,
            page_count=validated.page_count,
            ocr_language=language,
            ocr_pages_count=ocr_count,
            native_text_pages_count=native_count,
            extraction_methods=methods,
        )

        if not is_meaningful_text(full_text):
            raise EmptyOCROutputError()

        return OCRResult(
            status="Completed",
            file_name=validated.file_name,
            full_text=full_text,
            pages=pages,
            page_numbers=page_numbers,
            metadata=metadata,
        )
    except OCRServiceError as exc:
        if raise_on_error:
            raise
        return OCRResult(
            status="Failed",
            file_name=display_name,
            full_text="",
            pages=[],
            page_numbers=[],
            metadata=None,
            error_code=exc.code,
            error_message=exc.message,
        )


def process_document(
    file_path: str | Path,
    *,
    original_file_name: str | None = None,
    content_type: str | None = None,
    ocr_language: str | None = None,
    max_file_size_mb: int | None = None,
    max_pdf_pages: int | None = None,
    raise_on_error: bool = False,
) -> OCRResult:
    """Validate and extract page-aware text from an invoice file on disk."""
    path = Path(file_path)
    display_name = original_file_name or path.name

    try:
        if not path.exists() or not path.is_file():
            raise FileValidationError(
                f"Invoice file not found at '{path}'.",
                code="file_not_found",
            )
        effective_max_mb = (
            max_file_size_mb if max_file_size_mb is not None else settings.max_file_size_mb
        )
        max_bytes = effective_max_mb * 1024 * 1024
        disk_size = path.stat().st_size
        if disk_size == 0:
            raise FileValidationError("File is empty (0 bytes).", code="empty_file")
        if disk_size > max_bytes:
            size_mb = disk_size / (1024 * 1024)
            raise FileValidationError(
                f"File size ({size_mb:.2f} MB) exceeds the configured limit of {effective_max_mb} MB.",
                code="file_too_large",
            )
        data = path.read_bytes()
    except OCRServiceError as exc:
        if raise_on_error:
            raise
        return OCRResult(
            status="Failed",
            file_name=display_name,
            error_code=exc.code,
            error_message=exc.message,
        )
    except OSError as exc:
        err = FileValidationError(
            f"Unable to read file '{display_name}': {exc}",
            code="unreadable_file",
        )
        if raise_on_error:
            raise err from exc
        return OCRResult(
            status="Failed",
            file_name=display_name,
            error_code=err.code,
            error_message=err.message,
        )

    return process_document_bytes(
        data=data,
        file_name=display_name,
        content_type=content_type,
        ocr_language=ocr_language,
        max_file_size_mb=max_file_size_mb,
        max_pdf_pages=max_pdf_pages,
        raise_on_error=raise_on_error,
    )

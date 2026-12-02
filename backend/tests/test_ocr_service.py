"""Unit and integration tests for Phase 2 OCR and document-processing service."""

from __future__ import annotations

import io
from unittest.mock import patch

import pymupdf
import pytesseract
import pytest
from PIL import Image, ImageDraw

from app.services.ocr_service import (
    FileValidationError,
    normalize_ocr_text,
    process_document,
    process_document_bytes,
    validate_invoice_bytes,
)


# ---------------------------------------------------------------------------
# Test Fixture Helpers
# ---------------------------------------------------------------------------


def _make_image_bytes(
    fmt: str = "PNG",
    mode: str = "RGB",
    size: tuple[int, int] = (400, 160),
    text: str = "ACME CORP\nInvoice #INV-1001\nTotal: INR 52,500.00",
) -> bytes:
    bg = (255, 255, 255, 255) if mode == "RGBA" else (255, 255, 255)
    img = Image.new(mode, size, color=bg)
    draw = ImageDraw.Draw(img)
    fill = (0, 0, 0, 255) if mode == "RGBA" else (0, 0, 0)
    draw.text((20, 20), text, fill=fill)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_digital_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page(width=595, height=842)
        if text:
            page.insert_text((72, 72), text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_hybrid_pdf_bytes(digital_page_text: str) -> bytes:
    """Create a 2-page PDF: page 1 digital text, page 2 embedded raster image (scanned)."""
    doc = pymupdf.open()

    # Page 1: native digital text
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 72), digital_page_text, fontsize=12)

    # Page 2: scanned image with no embedded text
    p2 = doc.new_page(width=595, height=842)
    img_bytes = _make_image_bytes(fmt="PNG", text="Scanned Page 2 Total INR 75,000")
    p2.insert_image(pymupdf.Rect(50, 50, 450, 210), stream=img_bytes)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# 1. Image OCR Tests
# ---------------------------------------------------------------------------


def test_image_png_ocr_with_mocked_tesseract_preserves_metadata_and_mode_conversion():
    rgba_png = _make_image_bytes(fmt="PNG", mode="RGBA")
    captured_modes: list[str] = []

    def fake_ocr(image: Image.Image, lang: str = "eng") -> str:
        captured_modes.append(image.mode)
        assert lang == "eng"
        return "  ACME SOLUTIONS PVT LTD  \r\nInvoice No:   INV-2026-001\n\n\nTotal: ₹ 54,200.00  "

    with patch("app.services.ocr_service.pytesseract.image_to_string", side_effect=fake_ocr):
        result = process_document_bytes(
            rgba_png,
            "invoice_scan.png",
            content_type="image/png",
        )

    assert result.status == "Completed"
    assert result.file_name == "invoice_scan.png"
    assert result.page_numbers == [1]
    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1
    assert result.pages[0].extraction_method == "image_ocr"
    assert "ACME SOLUTIONS PVT LTD" in result.full_text
    assert "INV-2026-001" in result.full_text
    assert "₹ 54,200.00" in result.full_text
    assert captured_modes == ["RGB"]  # RGBA safely composited to RGB
    assert result.metadata is not None
    assert result.metadata.file_type == "image"
    assert result.metadata.detected_format == "PNG"
    assert result.metadata.page_count == 1
    assert result.metadata.ocr_pages_count == 1
    assert result.metadata.native_text_pages_count == 0


def test_image_jpeg_from_disk_via_process_document(tmp_path):
    jpg_bytes = _make_image_bytes(fmt="JPEG", mode="RGB")
    file_path = tmp_path / "receipt.jpg"
    file_path.write_bytes(jpg_bytes)

    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        return_value="Vendor: CloudHost India\nInvoice #CH-88\nTotal INR 12,500",
    ):
        result = process_document(file_path, content_type="image/jpeg")

    assert result.status == "Completed"
    assert result.file_name == "receipt.jpg"
    assert result.metadata is not None
    assert result.metadata.detected_format == "JPEG"
    assert "CloudHost India" in result.full_text


# ---------------------------------------------------------------------------
# 2. PDF Text Extraction & Hybrid OCR Fallback Tests
# ---------------------------------------------------------------------------


def test_digital_pdf_extracts_embedded_text_without_calling_tesseract():
    pdf_bytes = _make_digital_pdf_bytes(
        [
            "Vendor: Horizon Logistics Ltd\nInvoice Number: HL-2026-09\nDate: 2026-11-15",
            "Line Item: Freight Charges\nTotal Amount: INR 65,000.00",
        ]
    )

    with patch("app.services.ocr_service.pytesseract.image_to_string") as mock_ocr:
        result = process_document_bytes(
            pdf_bytes,
            "horizon_invoice.pdf",
            content_type="application/pdf",
        )

    mock_ocr.assert_not_called()
    assert result.status == "Completed"
    assert result.page_numbers == [1, 2]
    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert result.pages[0].extraction_method == "pdf_text"
    assert "Horizon Logistics Ltd" in result.pages[0].normalized_text
    assert result.pages[1].page_number == 2
    assert result.pages[1].extraction_method == "pdf_text"
    assert "INR 65,000.00" in result.pages[1].normalized_text
    assert result.metadata is not None
    assert result.metadata.file_type == "pdf"
    assert result.metadata.page_count == 2
    assert result.metadata.native_text_pages_count == 2
    assert result.metadata.ocr_pages_count == 0


def test_hybrid_pdf_uses_embedded_text_on_digital_page_and_ocr_on_scanned_page():
    hybrid_pdf = _make_hybrid_pdf_bytes(
        "Vendor: Vertex Systems\nInvoice #VS-404\nDate: 2026-10-01"
    )

    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        return_value="Scanned Summary\nGrand Total: INR 75,000.00",
    ) as mock_ocr:
        result = process_document_bytes(
            hybrid_pdf,
            "hybrid_invoice.pdf",
            content_type="application/pdf",
        )

    assert mock_ocr.call_count == 1  # Only scanned page 2 triggered OCR
    assert result.status == "Completed"
    assert result.page_numbers == [1, 2]
    assert result.pages[0].extraction_method == "pdf_text"
    assert result.pages[1].extraction_method == "pdf_ocr"
    assert "Vertex Systems" in result.pages[0].normalized_text
    assert "INR 75,000.00" in result.pages[1].normalized_text
    assert result.metadata is not None
    assert result.metadata.native_text_pages_count == 1
    assert result.metadata.ocr_pages_count == 1


# ---------------------------------------------------------------------------
# 3. Empty, Corrupt, and Unreadable Document Handling
# ---------------------------------------------------------------------------


def test_empty_file_rejected():
    result = process_document_bytes(b"", "empty.pdf", content_type="application/pdf")
    assert result.status == "Failed"
    assert result.error_code == "empty_file"
    assert "empty" in (result.error_message or "").lower()


def test_corrupt_pdf_rejected():
    corrupt_pdf = b"%PDF-1.7\nThis is corrupted garbage bytes without xref"
    result = process_document_bytes(corrupt_pdf, "broken.pdf", content_type="application/pdf")
    assert result.status == "Failed"
    assert result.error_code == "corrupt_pdf"


def test_corrupt_image_rejected():
    corrupt_png = b"\x89PNG\r\n\x1a\nnot_valid_png_chunks"
    result = process_document_bytes(corrupt_png, "broken.png", content_type="image/png")
    assert result.status == "Failed"
    assert result.error_code == "corrupt_image"


def test_empty_or_noise_ocr_output_marks_ocr_as_failed():
    img_bytes = _make_image_bytes(fmt="PNG", text="")

    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        return_value="   \n\n ... --- |||   ",
    ):
        result = process_document_bytes(img_bytes, "blank_scan.png", content_type="image/png")

    assert result.status == "Failed"
    assert result.error_code == "empty_ocr_output"
    assert result.full_text == ""
    assert result.pages == []
    assert "no meaningful text" in (result.error_message or "").lower()


# ---------------------------------------------------------------------------
# 4. Unsupported File, MIME Type, Spoofed Bytes & Size Limit Handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_name", ["notes.txt", "invoice.docx", "malware.exe", "photo.gif"])
def test_unsupported_extensions_rejected(bad_name):
    with pytest.raises(FileValidationError) as exc_info:
        validate_invoice_bytes(b"some bytes", bad_name)
    assert exc_info.value.code == "unsupported_file_type"


def test_suspicious_or_mismatched_content_type_rejected():
    pdf_bytes = _make_digital_pdf_bytes(["Invoice #101 Total INR 5,000"])
    with pytest.raises(FileValidationError) as exc_info:
        validate_invoice_bytes(pdf_bytes, "invoice.pdf", content_type="text/plain")
    assert exc_info.value.code == "invalid_content_type"


def test_spoofed_extension_and_header_caught_by_magic_inspection():
    # Plain text pretending to be a PDF
    with pytest.raises(FileValidationError) as pdf_exc:
        validate_invoice_bytes(
            b"Not actually a PDF file",
            "fake.pdf",
            content_type="application/pdf",
        )
    assert pdf_exc.value.code == "invalid_pdf_signature"

    # Valid PNG bytes renamed to .jpg with image/jpeg header
    png_bytes = _make_image_bytes(fmt="PNG")
    with pytest.raises(FileValidationError) as img_exc:
        validate_invoice_bytes(
            png_bytes,
            "spoofed.jpg",
            content_type="image/jpeg",
        )
    assert img_exc.value.code == "invalid_image_signature"


def test_file_size_limit_enforced():
    oversized_bytes = b"%PDF-1.7\n" + (b"0" * (2 * 1024 * 1024))
    with pytest.raises(FileValidationError) as exc_info:
        validate_invoice_bytes(
            oversized_bytes,
            "huge.pdf",
            content_type="application/pdf",
            max_file_size_mb=1,
        )
    assert exc_info.value.code == "file_too_large"


# ---------------------------------------------------------------------------
# 5. PDF Page-Limit Validation
# ---------------------------------------------------------------------------


def test_pdf_within_page_limit_succeeds():
    pdf_bytes = _make_digital_pdf_bytes(
        [f"Page {i} Invoice #INV-2026-{i} Amount INR 10,000" for i in range(1, 4)]
    )
    info = validate_invoice_bytes(pdf_bytes, "three_pages.pdf", max_pdf_pages=3)
    assert info.page_count == 3


def test_pdf_exceeding_page_limit_rejected():
    pdf_bytes = _make_digital_pdf_bytes(
        [f"Page {i} Invoice Line Item" for i in range(1, 12)]
    )
    with pytest.raises(FileValidationError) as exc_info:
        validate_invoice_bytes(pdf_bytes, "eleven_pages.pdf", max_pdf_pages=10)
    assert exc_info.value.code == "pdf_page_limit_exceeded"
    assert "11 pages" in exc_info.value.message
    assert "10 pages" in exc_info.value.message


# ---------------------------------------------------------------------------
# 6. Tesseract Runtime Error Handling
# ---------------------------------------------------------------------------


def test_missing_tesseract_executable_handled_gracefully():
    img_bytes = _make_image_bytes(fmt="PNG")
    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        side_effect=pytesseract.TesseractNotFoundError(),
    ):
        result = process_document_bytes(img_bytes, "scan.png", content_type="image/png")

    assert result.status == "Failed"
    assert result.error_code == "tesseract_not_found"
    assert "tesseract" in (result.error_message or "").lower()


def test_missing_tesseract_language_pack_handled_gracefully():
    img_bytes = _make_image_bytes(fmt="PNG")
    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        side_effect=pytesseract.TesseractError(
            1, "Error opening data file /usr/share/tessdata/hin.traineddata. Failed loading language 'hin'"
        ),
    ):
        result = process_document_bytes(
            img_bytes,
            "scan.png",
            content_type="image/png",
            ocr_language="hin",
        )

    assert result.status == "Failed"
    assert result.error_code == "tesseract_language_missing"
    assert "hin" in (result.error_message or "")


def test_generic_tesseract_failure_handled_gracefully():
    img_bytes = _make_image_bytes(fmt="PNG")
    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        side_effect=pytesseract.TesseractError(1, "Unexpected internal tesseract crash"),
    ):
        result = process_document_bytes(img_bytes, "scan.png", content_type="image/png")

    assert result.status == "Failed"
    assert result.error_code == "ocr_execution_failed"


def test_normalize_ocr_text_preserves_invoice_details():
    raw = "Vendor:\t\tAcme   Pvt Ltd\r\nInvoice #INV-99\x0c\n\n\nTotal:  ₹ 50,000.50\x00"
    cleaned = normalize_ocr_text(raw)
    assert cleaned == "Vendor: Acme Pvt Ltd\nInvoice #INV-99\n\nTotal: ₹ 50,000.50"

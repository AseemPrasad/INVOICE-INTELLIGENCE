"""Invoice-processing workflow orchestration, deterministic approval rules, and email drafts.

Coordinates the three visible processing stages sequentially:
1. OCR (PyMuPDF / Tesseract via ocr_service)
2. Extraction and database storage (Groq + Pydantic via extraction_service,
   followed by deterministic Python approval evaluation and email draft generation)
3. Vector indexing handoff (ChromaDB via embedding_service when available)

Each stage commits its own status transitions so partial results are always
preserved if a later stage fails, and processing statuses remain strictly
separate from approval statuses.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import SessionLocal
from app.database.models import ApprovalStatus, Invoice, OverallStatus, StageStatus
from app.database.repository import (
    create_invoice,
    get_invoice_by_id,
    update_approval_info,
    update_extracted_fields,
    update_ocr_result,
    update_stage_statuses,
)
from app.schemas.invoice import ExtractionResult
from app.services import embedding_service
from app.services.extraction_service import extract_invoice_data
from app.services.ocr_service import (
    OCRResult,
    process_document,
    validate_invoice_bytes,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovalDecision:
    """Deterministic business approval decision computed in Python."""

    approval_status: ApprovalStatus
    review_required: bool
    reason: str


@dataclass(frozen=True)
class IndexingResult:
    """Standardized confirmation returned by a vector indexing implementation."""

    persisted: bool
    chunks_indexed: int = 0
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Step 4: Deterministic Approval Evaluation (Python + Decimal only)
# ---------------------------------------------------------------------------


def evaluate_approval_decision(
    total_amount: Decimal | None,
    currency: str | None,
    *,
    threshold: Decimal | None = None,
) -> ApprovalDecision:
    """Evaluate invoice approval status deterministically using Decimal math.

    Rules:
    - Missing total_amount -> needs_review
    - Missing currency -> needs_review
    - Non-INR currency -> needs_review (currency conversion is out of scope)
    - INR total_amount > threshold (default INR 50,000) -> needs_approval
    - INR total_amount <= threshold -> no_approval_required
    """
    effective_threshold = threshold if threshold is not None else settings.approval_threshold
    if not isinstance(effective_threshold, Decimal):
        effective_threshold = Decimal(str(effective_threshold))

    if total_amount is None:
        return ApprovalDecision(
            approval_status=ApprovalStatus.NEEDS_REVIEW,
            review_required=True,
            reason="Total amount is missing; manual review required before approval.",
        )

    if isinstance(total_amount, bool) or not isinstance(total_amount, Decimal):
        raise ValueError("total_amount must be a Decimal or None for approval evaluation.")

    normalized_currency = currency.strip().upper() if isinstance(currency, str) else ""
    if not normalized_currency:
        return ApprovalDecision(
            approval_status=ApprovalStatus.NEEDS_REVIEW,
            review_required=True,
            reason="Currency is missing; manual review required before approval.",
        )

    if normalized_currency != "INR":
        return ApprovalDecision(
            approval_status=ApprovalStatus.NEEDS_REVIEW,
            review_required=True,
            reason=(
                f"Currency is {normalized_currency} (non-INR); currency conversion is "
                "outside project scope, so manual review is required."
            ),
        )

    if total_amount > effective_threshold:
        return ApprovalDecision(
            approval_status=ApprovalStatus.NEEDS_APPROVAL,
            review_required=False,
            reason=(
                f"Invoice total INR {total_amount:,.2f} exceeds the approval threshold "
                f"of INR {effective_threshold:,.2f}."
            ),
        )

    return ApprovalDecision(
        approval_status=ApprovalStatus.NO_APPROVAL_REQUIRED,
        review_required=False,
        reason=(
            f"Invoice total INR {total_amount:,.2f} is at or below the approval threshold "
            f"of INR {effective_threshold:,.2f}."
        ),
    )


# ---------------------------------------------------------------------------
# Step 5: Finance Email Draft Generation (Never Sent Automatically)
# ---------------------------------------------------------------------------


def generate_finance_email_draft(
    *,
    file_name: str,
    vendor_name: str | None,
    invoice_number: str | None,
    invoice_date: date | None,
    total_amount: Decimal | None,
    currency: str | None,
    approval_status: ApprovalStatus | str,
    threshold: Decimal | None = None,
    missing_fields: list[str] | None = None,
) -> str | None:
    """Generate a finance approval email draft using only actual extracted values.

    Returns None unless approval_status is needs_approval. Never fabricates missing
    values; unavailable fields are explicitly marked for finance verification.
    """
    status_value = (
        approval_status.value
        if isinstance(approval_status, ApprovalStatus)
        else str(approval_status).strip().lower()
    )
    if status_value != ApprovalStatus.NEEDS_APPROVAL.value:
        return None

    effective_threshold = threshold if threshold is not None else settings.approval_threshold
    if not isinstance(effective_threshold, Decimal):
        effective_threshold = Decimal(str(effective_threshold))

    missing_placeholder = "Not available in extracted invoice"
    vendor_display = vendor_name.strip() if vendor_name and vendor_name.strip() else missing_placeholder
    inv_num_display = (
        invoice_number.strip() if invoice_number and invoice_number.strip() else missing_placeholder
    )
    date_display = invoice_date.isoformat() if invoice_date is not None else missing_placeholder
    currency_display = currency.strip().upper() if currency and currency.strip() else missing_placeholder
    amount_display = (
        f"{currency_display} {total_amount:,.2f}"
        if total_amount is not None and currency_display != missing_placeholder
        else (f"{total_amount:,.2f}" if total_amount is not None else missing_placeholder)
    )

    subject_ref = (
        f"Invoice {inv_num_display}"
        if inv_num_display != missing_placeholder
        else f"File {file_name}"
    )
    subject_vendor = f" - {vendor_display}" if vendor_display != missing_placeholder else ""

    lines = [
        f"Subject: Finance Approval Required: {subject_ref}{subject_vendor} ({amount_display})",
        "",
        "Hello Finance Team,",
        "",
        (
            f"The following uploaded invoice exceeds the configured approval threshold of "
            f"INR {effective_threshold:,.2f} and requires your review and approval before payment:"
        ),
        "",
        f"- Source File: {file_name}",
        f"- Vendor Name: {vendor_display}",
        f"- Invoice Number: {inv_num_display}",
        f"- Invoice Date: {date_display}",
        f"- Total Amount: {amount_display}",
        f"- Currency: {currency_display}",
    ]

    unavailable = list(missing_fields or [])
    if unavailable:
        lines.extend(
            [
                "",
                (
                    "Note: The following fields could not be extracted from the document and "
                    f"should be verified against the original file: {', '.join(unavailable)}."
                ),
            ]
        )

    lines.extend(
        [
            "",
            "Please review the attached invoice record and confirm approval for processing.",
            "",
            "Regards,",
            "Invoice Intelligence Assistant (Draft — Not Sent)",
        ]
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 7: Overall Processing Status Calculation (Separate from Approval Status)
# ---------------------------------------------------------------------------


def calculate_overall_status(
    *,
    ocr_status: StageStatus | str,
    extraction_status: StageStatus | str,
    indexing_status: StageStatus | str,
    missing_fields: list[str] | None = None,
) -> OverallStatus:
    """Compute overall workflow status strictly from processing stages and data completeness.

    Approval status (e.g., needs_approval) is tracked separately and never conflated
    with overall_status.
    """
    stages = {
        str(ocr_status).lower(),
        str(extraction_status).lower(),
        str(indexing_status).lower(),
    }

    if StageStatus.FAILED.value in stages:
        return OverallStatus.FAILED

    if stages == {StageStatus.COMPLETED.value}:
        if missing_fields:
            return OverallStatus.NEEDS_REVIEW
        return OverallStatus.COMPLETED

    return OverallStatus.PROCESSING


# ---------------------------------------------------------------------------
# Step 1: Upload Initialization (Synchronous Record Creation Only)
# ---------------------------------------------------------------------------


def initialize_uploaded_invoice(
    db: Session,
    *,
    file_bytes: bytes,
    original_file_name: str,
    content_type: str | None = None,
    uploads_dir: Path | None = None,
    allow_duplicate_hash: bool = False,
) -> Invoice:
    """Validate, persist uploaded bytes under a unique filename, and create a pending DB record.

    Does NOT run OCR, extraction, or indexing synchronously; callers should schedule
    run_invoice_workflow(invoice.id) via FastAPI BackgroundTasks.
    """
    validated = validate_invoice_bytes(
        data=file_bytes,
        file_name=original_file_name,
        content_type=content_type,
    )

    target_dir = Path(uploads_dir) if uploads_dir is not None else settings.uploads_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    unique_filename = f"{uuid4().hex}{validated.extension}"
    stored_path = target_dir / unique_filename
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    stored_path.write_bytes(file_bytes)
    try:
        invoice = create_invoice(
            db,
            file_name=validated.file_name,
            stored_file_path=stored_path,
            file_hash=file_hash,
            verify_file_exists=True,
            allow_duplicate_hash=allow_duplicate_hash,
        )
    except Exception:
        # Avoid leaving orphan files behind if DB creation fails (e.g., duplicate upload).
        stored_path.unlink(missing_ok=True)
        raise

    return invoice


# ---------------------------------------------------------------------------
# Steps 2, 3, 6, 8: Three-Stage Background Workflow Execution
# ---------------------------------------------------------------------------


def _resolve_default_indexer() -> Callable[..., Any] | None:
    """Return embedding_service.index_invoice once implemented in the RAG phase."""
    candidate = getattr(embedding_service, "index_invoice", None)
    return candidate if callable(candidate) else None


def _normalize_indexing_outcome(raw_outcome: Any) -> IndexingResult:
    """Interpret the return value of an indexing runner conservatively.

    Indexing is only considered complete when persistence is explicitly confirmed.
    """
    if isinstance(raw_outcome, IndexingResult):
        if raw_outcome.persisted and raw_outcome.chunks_indexed <= 0:
            return IndexingResult(
                persisted=False,
                chunks_indexed=0,
                error_message="Vector indexing reported persistence with zero indexed chunks.",
            )
        return raw_outcome
    if isinstance(raw_outcome, dict):
        persisted = bool(raw_outcome.get("persisted") or raw_outcome.get("status") == "completed")
        chunks = int(raw_outcome.get("chunks_indexed", 0) or 0)
        err = raw_outcome.get("error_message")
        if persisted and chunks > 0:
            return IndexingResult(persisted=True, chunks_indexed=chunks)
        return IndexingResult(
            persisted=False,
            chunks_indexed=chunks,
            error_message=err or "Vector indexing did not confirm persisted chunks in ChromaDB.",
        )
    if hasattr(raw_outcome, "persisted"):
        persisted = bool(getattr(raw_outcome, "persisted", False))
        chunks = int(getattr(raw_outcome, "chunks_indexed", 0) or 0)
        err = getattr(raw_outcome, "error_message", None)
        if persisted and chunks > 0:
            return IndexingResult(persisted=True, chunks_indexed=chunks)
        return IndexingResult(
            persisted=False,
            chunks_indexed=chunks,
            error_message=err or "Vector indexing did not confirm persisted chunks in ChromaDB.",
        )
    return IndexingResult(
        persisted=False,
        chunks_indexed=0,
        error_message="Vector indexing returned an unconfirmed result.",
    )


def run_invoice_workflow(
    invoice_id: int,
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    ocr_runner: Callable[..., OCRResult] = process_document,
    extraction_runner: Callable[..., ExtractionResult] = extract_invoice_data,
    indexing_runner: Callable[..., Any] | None = None,
    approval_threshold: Decimal | None = None,
) -> Invoice | None:
    """Execute the complete three-stage invoice workflow for a stored invoice record.

    Safe to run inside FastAPI BackgroundTasks: opens and closes its own DB session,
    persists every stage transition immediately, preserves partial results on downstream
    failures, and never lets unhandled exceptions crash the application.
    """
    db = session_factory()
    try:
        invoice = get_invoice_by_id(db, invoice_id)
        if invoice is None:
            logger.error("Workflow aborted: invoice id=%s not found.", invoice_id)
            return None

        # ------------------------------------------------------------------
        # Stage 1: OCR
        # ------------------------------------------------------------------
        invoice = update_stage_statuses(
            db,
            invoice_id,
            ocr_status=StageStatus.PROCESSING,
            overall_status=OverallStatus.PROCESSING,
            clear_error=True,
        )

        try:
            ocr_result = ocr_runner(
                invoice.stored_file_path,
                original_file_name=invoice.file_name,
            )
        except Exception as exc:
            logger.exception("OCR stage raised an exception for invoice id=%s", invoice_id)
            return update_ocr_result(
                db,
                invoice_id,
                ocr_status=StageStatus.FAILED,
                overall_status=OverallStatus.FAILED,
                error_message=f"OCR failed unexpectedly: {exc}",
            )

        if ocr_result.status != "Completed" or not ocr_result.full_text.strip():
            error_msg = ocr_result.error_message or "OCR failed to extract usable text."
            return update_ocr_result(
                db,
                invoice_id,
                ocr_status=StageStatus.FAILED,
                overall_status=OverallStatus.FAILED,
                error_message=error_msg,
            )

        pages_payload = [page.model_dump() for page in ocr_result.pages]
        invoice = update_ocr_result(
            db,
            invoice_id,
            ocr_status=StageStatus.COMPLETED,
            raw_ocr_text=ocr_result.full_text,
            ocr_pages_json=json.dumps(pages_payload),
            overall_status=OverallStatus.PROCESSING,
        )

        # ------------------------------------------------------------------
        # Stage 2: Structured Extraction, DB Storage, Approval & Email Draft
        # ------------------------------------------------------------------
        invoice = update_stage_statuses(
            db,
            invoice_id,
            extraction_status=StageStatus.PROCESSING,
            overall_status=OverallStatus.PROCESSING,
        )

        try:
            extraction_result = extraction_runner(invoice.raw_ocr_text or "")
        except Exception as exc:
            logger.exception("Extraction stage raised an exception for invoice id=%s", invoice_id)
            return update_extracted_fields(
                db,
                invoice_id,
                extraction_status=StageStatus.FAILED,
                review_required=True,
                overall_status=OverallStatus.FAILED,
                error_message=f"Extraction failed unexpectedly: {exc}",
            )

        if extraction_result.status != "Completed" or extraction_result.extracted_data is None:
            error_msg = (
                extraction_result.error_message
                or "Structured invoice extraction failed."
            )
            return update_extracted_fields(
                db,
                invoice_id,
                extraction_status=StageStatus.FAILED,
                missing_fields=extraction_result.missing_fields,
                review_required=True,
                overall_status=OverallStatus.FAILED,
                error_message=error_msg,
            )

        extracted = extraction_result.extracted_data

        # Deterministic Python approval evaluation (never delegated to LLM)
        approval_decision = evaluate_approval_decision(
            extracted.total_amount,
            extracted.currency,
            threshold=approval_threshold,
        )
        combined_review_required = (
            extraction_result.review_required or approval_decision.review_required
        )

        # Finance email draft (stored only when approval is required; never sent)
        email_draft = generate_finance_email_draft(
            file_name=invoice.file_name,
            vendor_name=extracted.vendor_name,
            invoice_number=extracted.invoice_number,
            invoice_date=extracted.invoice_date,
            total_amount=extracted.total_amount,
            currency=extracted.currency,
            approval_status=approval_decision.approval_status,
            threshold=approval_threshold,
            missing_fields=extraction_result.missing_fields,
        )

        invoice = update_extracted_fields(
            db,
            invoice_id,
            extraction_status=StageStatus.COMPLETED,
            vendor_name=extracted.vendor_name,
            invoice_number=extracted.invoice_number,
            invoice_date=extracted.invoice_date,
            total_amount=extracted.total_amount,
            currency=extracted.currency,
            missing_fields=extraction_result.missing_fields,
            review_required=combined_review_required,
            overall_status=OverallStatus.PROCESSING,
        )
        invoice = update_approval_info(
            db,
            invoice_id,
            approval_status=approval_decision.approval_status,
            review_required=combined_review_required,
            email_draft=email_draft,
        )

        # ------------------------------------------------------------------
        # Stage 3: Vector Indexing Handoff
        # ------------------------------------------------------------------
        effective_indexer = indexing_runner if indexing_runner is not None else _resolve_default_indexer()
        if effective_indexer is None:
            # Indexing service is not yet available; keep indexing_status='pending'
            # and never falsely mark indexing complete.
            return invoice

        invoice = update_stage_statuses(
            db,
            invoice_id,
            indexing_status=StageStatus.PROCESSING,
            overall_status=OverallStatus.PROCESSING,
        )

        try:
            raw_index_outcome = effective_indexer(
                invoice_id=invoice.id,
                file_name=invoice.file_name,
                raw_ocr_text=invoice.raw_ocr_text or "",
                pages=pages_payload,
            )
            index_result = _normalize_indexing_outcome(raw_index_outcome)
        except Exception as exc:
            logger.exception("Indexing stage raised an exception for invoice id=%s", invoice_id)
            return update_stage_statuses(
                db,
                invoice_id,
                indexing_status=StageStatus.FAILED,
                overall_status=OverallStatus.FAILED,
                error_message=f"Vector indexing failed: {exc}",
            )

        if not index_result.persisted:
            return update_stage_statuses(
                db,
                invoice_id,
                indexing_status=StageStatus.FAILED,
                overall_status=OverallStatus.FAILED,
                error_message=(
                    index_result.error_message
                    or "Vector indexing failed to confirm persistence in ChromaDB."
                ),
            )

        final_overall = calculate_overall_status(
            ocr_status=StageStatus.COMPLETED,
            extraction_status=StageStatus.COMPLETED,
            indexing_status=StageStatus.COMPLETED,
            missing_fields=invoice.missing_fields,
        )
        return update_stage_statuses(
            db,
            invoice_id,
            indexing_status=StageStatus.COMPLETED,
            overall_status=final_overall,
            clear_error=True,
        )
    except Exception:
        logger.exception("Unhandled workflow error for invoice id=%s", invoice_id)
        try:
            db.rollback()
            existing = get_invoice_by_id(db, invoice_id)
            if existing is not None:
                return update_stage_statuses(
                    db,
                    invoice_id,
                    overall_status=OverallStatus.FAILED,
                    error_message="Unexpected internal workflow error.",
                )
        except Exception:
            logger.exception("Failed to record fallback failure state for invoice id=%s", invoice_id)
        return None
    finally:
        db.close()

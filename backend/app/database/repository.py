"""Reusable SQLite persistence operations for Invoice records.

Centralizes all database reads, writes, validation, duplicate guards, and
rollback-safe error handling so service modules never duplicate SQLAlchemy logic.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.models import (
    ApprovalStatus,
    Invoice,
    OverallStatus,
    StageStatus,
)


# ---------------------------------------------------------------------------
# Typed Database Exceptions
# ---------------------------------------------------------------------------


class DatabaseError(Exception):
    """Base exception for database persistence failures."""


class InvoiceNotFoundError(DatabaseError):
    """Raised when an invoice ID does not exist in the database."""


class DuplicateInvoiceError(DatabaseError):
    """Raised when attempting to persist a duplicate uploaded invoice record."""


class InvalidInvoiceStateError(DatabaseError):
    """Raised when invalid status values, paths, or parameters are supplied."""


class DatabasePersistenceError(DatabaseError):
    """Raised when an unexpected SQLAlchemy/SQLite failure occurs."""


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _coerce_stage_status(value: StageStatus | str, field_name: str) -> str:
    if isinstance(value, StageStatus):
        return value.value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return StageStatus(normalized).value
        except ValueError as exc:
            valid = ", ".join(s.value for s in StageStatus)
            raise InvalidInvoiceStateError(
                f"Invalid {field_name} '{value}'. Expected one of: {valid}."
            ) from exc
    raise InvalidInvoiceStateError(f"{field_name} must be a StageStatus or string.")


def _coerce_overall_status(value: OverallStatus | str) -> str:
    if isinstance(value, OverallStatus):
        return value.value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return OverallStatus(normalized).value
        except ValueError as exc:
            valid = ", ".join(s.value for s in OverallStatus)
            raise InvalidInvoiceStateError(
                f"Invalid overall_status '{value}'. Expected one of: {valid}."
            ) from exc
    raise InvalidInvoiceStateError("overall_status must be an OverallStatus or string.")


def _coerce_approval_status(value: ApprovalStatus | str) -> str:
    if isinstance(value, ApprovalStatus):
        return value.value
    if isinstance(value, str):
        normalized = value.strip().lower()
        try:
            return ApprovalStatus(normalized).value
        except ValueError as exc:
            valid = ", ".join(s.value for s in ApprovalStatus)
            raise InvalidInvoiceStateError(
                f"Invalid approval_status '{value}'. Expected one of: {valid}."
            ) from exc
    raise InvalidInvoiceStateError("approval_status must be an ApprovalStatus or string.")


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of an uploaded file for duplicate detection."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _commit_and_refresh(db: Session, invoice: Invoice) -> Invoice:
    try:
        invoice.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(invoice)
        return invoice
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateInvoiceError(
            f"Database integrity constraint violated while saving invoice: {exc.orig}"
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabasePersistenceError(
            f"Failed to persist invoice record to SQLite: {exc}"
        ) from exc


def _get_invoice_or_raise(db: Session, invoice_id: int) -> Invoice:
    if not isinstance(invoice_id, int) or isinstance(invoice_id, bool) or invoice_id <= 0:
        raise InvalidInvoiceStateError(
            f"Invalid invoice_id '{invoice_id}'. Must be a positive integer."
        )
    invoice = db.get(Invoice, invoice_id)
    if invoice is None:
        raise InvoiceNotFoundError(f"Invoice with id={invoice_id} was not found.")
    return invoice


# ---------------------------------------------------------------------------
# Public Persistence Functions
# ---------------------------------------------------------------------------


def create_invoice(
    db: Session,
    *,
    file_name: str,
    stored_file_path: str | Path,
    file_hash: str | None = None,
    verify_file_exists: bool = True,
    allow_duplicate_hash: bool = False,
) -> Invoice:
    """Create a new invoice record after verifying file path and duplicate rules."""
    clean_name = (file_name or "").strip()
    if not clean_name:
        raise InvalidInvoiceStateError("file_name must not be blank.")

    raw_path_str = str(stored_file_path).strip()
    if not raw_path_str:
        raise InvalidInvoiceStateError("stored_file_path must not be blank.")

    path = Path(raw_path_str)
    if verify_file_exists and (not path.exists() or not path.is_file()):
        raise InvalidInvoiceStateError(
            f"Stored invoice file does not exist at '{path}'."
        )

    normalized_path = str(path.resolve()) if verify_file_exists else raw_path_str

    effective_hash = (file_hash or "").strip() or None
    if effective_hash is None and verify_file_exists:
        effective_hash = compute_file_sha256(path)

    try:
        existing_by_path = db.scalar(
            select(Invoice).where(Invoice.stored_file_path == normalized_path)
        )
        if existing_by_path is not None:
            raise DuplicateInvoiceError(
                f"An invoice record already exists for stored file path '{normalized_path}' "
                f"(invoice id={existing_by_path.id})."
            )

        if effective_hash is not None and not allow_duplicate_hash:
            existing_by_hash = db.scalar(
                select(Invoice).where(
                    Invoice.file_hash == effective_hash,
                    Invoice.overall_status != OverallStatus.FAILED.value,
                )
            )
            if existing_by_hash is not None:
                raise DuplicateInvoiceError(
                    f"Duplicate invoice upload detected: file '{clean_name}' matches "
                    f"existing invoice id={existing_by_hash.id} ('{existing_by_hash.file_name}')."
                )
    except DuplicateInvoiceError:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabasePersistenceError(
            f"Database query failed while checking duplicate invoices: {exc}"
        ) from exc

    invoice = Invoice(
        file_name=clean_name,
        stored_file_path=normalized_path,
        file_hash=effective_hash,
        missing_fields=[],
        review_required=False,
        approval_status=ApprovalStatus.PENDING.value,
        ocr_status=StageStatus.PENDING.value,
        extraction_status=StageStatus.PENDING.value,
        indexing_status=StageStatus.PENDING.value,
        overall_status=OverallStatus.PROCESSING.value,
    )
    db.add(invoice)
    return _commit_and_refresh(db, invoice)


def update_ocr_result(
    db: Session,
    invoice_id: int,
    *,
    ocr_status: StageStatus | str,
    raw_ocr_text: str | None = None,
    ocr_pages_json: str | None = None,
    error_message: str | None = None,
    overall_status: OverallStatus | str | None = None,
) -> Invoice:
    """Persist OCR stage status, raw OCR text, and optional page-level JSON."""
    invoice = _get_invoice_or_raise(db, invoice_id)
    validated_ocr_status = _coerce_stage_status(ocr_status, "ocr_status")

    invoice.ocr_status = validated_ocr_status
    if raw_ocr_text is not None:
        invoice.raw_ocr_text = raw_ocr_text
    if ocr_pages_json is not None:
        invoice.ocr_pages_json = ocr_pages_json

    if overall_status is not None:
        invoice.overall_status = _coerce_overall_status(overall_status)
    elif validated_ocr_status == StageStatus.FAILED.value:
        invoice.overall_status = OverallStatus.FAILED.value

    if error_message is not None:
        invoice.error_message = error_message
    elif validated_ocr_status == StageStatus.COMPLETED.value:
        invoice.error_message = None

    return _commit_and_refresh(db, invoice)


def update_extracted_fields(
    db: Session,
    invoice_id: int,
    *,
    extraction_status: StageStatus | str,
    vendor_name: str | None = None,
    invoice_number: str | None = None,
    invoice_date: date | None = None,
    total_amount: Decimal | None = None,
    currency: str | None = None,
    missing_fields: list[str] | None = None,
    review_required: bool | None = None,
    error_message: str | None = None,
    overall_status: OverallStatus | str | None = None,
) -> Invoice:
    """Persist structured extraction results while preserving previously saved OCR text."""
    invoice = _get_invoice_or_raise(db, invoice_id)
    validated_status = _coerce_stage_status(extraction_status, "extraction_status")

    if total_amount is not None:
        if isinstance(total_amount, bool) or not isinstance(total_amount, Decimal):
            raise InvalidInvoiceStateError(
                "total_amount must be a Decimal or None to avoid floating-point errors."
            )
        if not total_amount.is_finite() or total_amount < Decimal("0"):
            raise InvalidInvoiceStateError("total_amount must be a finite non-negative Decimal.")

    invoice.extraction_status = validated_status

    if validated_status == StageStatus.COMPLETED.value:
        invoice.vendor_name = vendor_name
        invoice.invoice_number = invoice_number
        invoice.invoice_date = invoice_date
        invoice.total_amount = total_amount
        invoice.currency = currency.strip().upper() if isinstance(currency, str) else currency
        if missing_fields is not None:
            invoice.missing_fields = list(missing_fields)
        if review_required is not None:
            invoice.review_required = review_required
        elif missing_fields is not None:
            invoice.review_required = len(missing_fields) > 0
        if error_message is None:
            invoice.error_message = None
    else:
        if missing_fields is not None:
            invoice.missing_fields = list(missing_fields)
        if review_required is not None:
            invoice.review_required = review_required
        elif validated_status == StageStatus.FAILED.value:
            invoice.review_required = True

    if overall_status is not None:
        invoice.overall_status = _coerce_overall_status(overall_status)
    elif validated_status == StageStatus.FAILED.value:
        invoice.overall_status = OverallStatus.FAILED.value

    if error_message is not None:
        invoice.error_message = error_message

    return _commit_and_refresh(db, invoice)


def update_stage_statuses(
    db: Session,
    invoice_id: int,
    *,
    ocr_status: StageStatus | str | None = None,
    extraction_status: StageStatus | str | None = None,
    indexing_status: StageStatus | str | None = None,
    overall_status: OverallStatus | str | None = None,
    error_message: str | None = None,
    clear_error: bool = False,
) -> Invoice:
    """Update one or more workflow stage statuses without altering saved invoice data."""
    invoice = _get_invoice_or_raise(db, invoice_id)

    if ocr_status is not None:
        invoice.ocr_status = _coerce_stage_status(ocr_status, "ocr_status")
    if extraction_status is not None:
        invoice.extraction_status = _coerce_stage_status(
            extraction_status, "extraction_status"
        )
    if indexing_status is not None:
        invoice.indexing_status = _coerce_stage_status(indexing_status, "indexing_status")
    if overall_status is not None:
        invoice.overall_status = _coerce_overall_status(overall_status)

    if clear_error:
        invoice.error_message = None
    elif error_message is not None:
        invoice.error_message = error_message

    return _commit_and_refresh(db, invoice)


def update_approval_info(
    db: Session,
    invoice_id: int,
    *,
    approval_status: ApprovalStatus | str,
    review_required: bool | None = None,
    email_draft: str | None = None,
) -> Invoice:
    """Persist approval decision separately from processing stage statuses."""
    invoice = _get_invoice_or_raise(db, invoice_id)
    invoice.approval_status = _coerce_approval_status(approval_status)

    if review_required is not None:
        invoice.review_required = review_required
    if email_draft is not None:
        invoice.email_draft = email_draft

    return _commit_and_refresh(db, invoice)


def update_email_draft(
    db: Session,
    invoice_id: int,
    email_draft: str | None,
) -> Invoice:
    """Persist or clear the finance approval email draft for an invoice."""
    invoice = _get_invoice_or_raise(db, invoice_id)
    invoice.email_draft = email_draft
    return _commit_and_refresh(db, invoice)


def get_invoice_by_id(db: Session, invoice_id: int) -> Invoice | None:
    """Retrieve a single invoice by ID, or return None if invalid or missing."""
    if not isinstance(invoice_id, int) or isinstance(invoice_id, bool) or invoice_id <= 0:
        return None
    try:
        return db.get(Invoice, invoice_id)
    except SQLAlchemyError as exc:
        raise DatabasePersistenceError(
            f"Failed to retrieve invoice id={invoice_id}: {exc}"
        ) from exc


def list_invoices(
    db: Session,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[Invoice]:
    """Return invoices ordered newest first."""
    if offset < 0:
        raise InvalidInvoiceStateError("offset must be non-negative.")
    if limit is not None and limit <= 0:
        raise InvalidInvoiceStateError("limit must be a positive integer when provided.")

    try:
        stmt = select(Invoice).order_by(Invoice.created_at.desc(), Invoice.id.desc())
        if offset:
            stmt = stmt.offset(offset)
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(db.scalars(stmt).all())
    except SQLAlchemyError as exc:
        raise DatabasePersistenceError(f"Failed to list invoices: {exc}") from exc

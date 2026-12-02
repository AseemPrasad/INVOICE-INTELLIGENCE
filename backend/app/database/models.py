"""SQLAlchemy ORM models and custom column types for Invoice Intelligence Assistant."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


class StageStatus(StrEnum):
    """Status for each individual processing stage (OCR, extraction, indexing)."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class OverallStatus(StrEnum):
    """Aggregate processing lifecycle status for an invoice."""

    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"


class ApprovalStatus(StrEnum):
    """Business approval decision status, kept strictly separate from processing status."""

    PENDING = "pending"
    NEEDS_APPROVAL = "needs_approval"
    NO_APPROVAL_REQUIRED = "no_approval_required"
    NEEDS_REVIEW = "needs_review"


class ExactDecimal(TypeDecorator):
    """Persist Decimal monetary values as canonical strings to avoid SQLite float errors."""

    impl = String(32)
    cache_ok = True

    def process_bind_param(self, value: Decimal | int | str | None, dialect) -> str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Boolean is not a valid ExactDecimal monetary value.")
        if isinstance(value, Decimal):
            dec = value
        elif isinstance(value, (int, str)):
            dec = Decimal(str(value))
        else:
            raise ValueError(
                f"Unsupported monetary value type for ExactDecimal: {type(value).__name__}"
            )
        if not dec.is_finite():
            raise ValueError("Monetary values must be finite Decimals.")
        return format(dec, "f")

    def process_result_value(self, value: str | None, dialect) -> Decimal | None:
        if value is None:
            return None
        return Decimal(value)


class StringListJSON(TypeDecorator):
    """Serialize a Python list[str] as a JSON array string in SQLite."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: list[str] | tuple[str, ...] | None, dialect) -> str:
        if value is None:
            return "[]"
        if not isinstance(value, (list, tuple)):
            raise ValueError("missing_fields must be a list of strings.")
        cleaned = [str(item) for item in value]
        return json.dumps(cleaned)

    def process_result_value(self, value: str | None, dialect) -> list[str]:
        if not value:
            return []
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        return []


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


_STAGE_VALUES_SQL = ", ".join(f"'{s.value}'" for s in StageStatus)
_OVERALL_VALUES_SQL = ", ".join(f"'{s.value}'" for s in OverallStatus)
_APPROVAL_VALUES_SQL = ", ".join(f"'{s.value}'" for s in ApprovalStatus)


class Invoice(Base):
    """Relational representation of an uploaded invoice and its processing lifecycle."""

    __tablename__ = "invoices"
    __table_args__ = (
        CheckConstraint(f"ocr_status IN ({_STAGE_VALUES_SQL})", name="ck_invoices_ocr_status"),
        CheckConstraint(
            f"extraction_status IN ({_STAGE_VALUES_SQL})",
            name="ck_invoices_extraction_status",
        ),
        CheckConstraint(
            f"indexing_status IN ({_STAGE_VALUES_SQL})",
            name="ck_invoices_indexing_status",
        ),
        CheckConstraint(
            f"overall_status IN ({_OVERALL_VALUES_SQL})",
            name="ck_invoices_overall_status",
        ),
        CheckConstraint(
            f"approval_status IN ({_APPROVAL_VALUES_SQL})",
            name="ck_invoices_approval_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Uploaded file identity & deduplication support
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_file_path: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    file_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    # OCR output (full text + page-level JSON for retries & citations)
    raw_ocr_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    ocr_pages_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Extracted & validated invoice fields (all nullable; never guessed)
    vendor_name: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    invoice_number: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    invoice_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    total_amount: Mapped[Decimal | None] = mapped_column(ExactDecimal(), nullable=True)
    currency: Mapped[str | None] = mapped_column(String(3), nullable=True)

    # Completeness & approval automation (separate from processing stage statuses)
    missing_fields: Mapped[list[str]] = mapped_column(
        StringListJSON(), nullable=False, default=list
    )
    review_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approval_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=ApprovalStatus.PENDING.value
    )
    email_draft: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Three-stage processing pipeline statuses + overall status
    ocr_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=StageStatus.PENDING.value
    )
    extraction_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=StageStatus.PENDING.value
    )
    indexing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=StageStatus.PENDING.value
    )
    overall_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=OverallStatus.PROCESSING.value
    )

    # Diagnostic metadata for reliable retries & error reporting
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    def __repr__(self) -> str:
        return (
            f"<Invoice id={self.id} file_name={self.file_name!r} "
            f"overall_status={self.overall_status!r} approval_status={self.approval_status!r}>"
        )

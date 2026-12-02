"""Pydantic schemas for structured invoice extraction and validation."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

REQUIRED_INVOICE_FIELDS: tuple[str, ...] = (
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "total_amount",
    "currency",
)

# Active ISO-4217 three-letter currency codes.
VALID_ISO_CURRENCIES: frozenset[str] = frozenset(
    {
        "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN",
        "BAM", "BBD", "BDT", "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BRL",
        "BSD", "BTN", "BWP", "BYN", "BZD", "CAD", "CDF", "CHF", "CLP", "CNY",
        "COP", "CRC", "CUP", "CVE", "CZK", "DJF", "DKK", "DOP", "DZD", "EGP",
        "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL", "GHS", "GIP", "GMD",
        "GNF", "GTQ", "GYD", "HKD", "HNL", "HTG", "HUF", "IDR", "ILS", "INR",
        "IQD", "IRR", "ISK", "JMD", "JOD", "JPY", "KES", "KGS", "KHR", "KMF",
        "KPW", "KRW", "KWD", "KYD", "KZT", "LAK", "LBP", "LKR", "LRD", "LSL",
        "LYD", "MAD", "MDL", "MGA", "MKD", "MMK", "MNT", "MOP", "MRU", "MUR",
        "MVR", "MWK", "MXN", "MYR", "MZN", "NAD", "NGN", "NIO", "NOK", "NPR",
        "NZD", "OMR", "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR",
        "RON", "RSD", "RUB", "RWF", "SAR", "SBD", "SCR", "SDG", "SEK", "SGD",
        "SHP", "SLE", "SOS", "SRD", "SSP", "STN", "SYP", "SZL", "THB", "TJS",
        "TMT", "TND", "TOP", "TRY", "TTD", "TWD", "TZS", "UAH", "UGX", "USD",
        "UYU", "UZS", "VES", "VND", "VUV", "WST", "XAF", "XCD", "XOF", "XPF",
        "YER", "ZAR", "ZMW", "ZWL",
    }
)

_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CURRENCY_CODE_PATTERN = re.compile(r"^[A-Z]{3}$")
_PLAIN_DECIMAL_PATTERN = re.compile(r"^-?\d+(\.\d+)?$")
_GROUPED_DECIMAL_PATTERN = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")


class ExtractedInvoiceData(BaseModel):
    """Validated structured fields extracted from an invoice.

    All fields are nullable: missing, unreadable, or ambiguous values must be
    represented as None rather than guessed.
    """

    model_config = ConfigDict(extra="ignore")

    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: date | None = None
    total_amount: Decimal | None = None
    currency: str | None = None

    @field_validator("vendor_name", "invoice_number", mode="before")
    @classmethod
    def validate_nonblank_string(cls, value: Any, info) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{info.field_name} must be a string or null.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                f"{info.field_name} must not be blank; use null when unavailable."
            )
        return cleaned

    @field_validator("invoice_date", mode="before")
    @classmethod
    def validate_invoice_date(cls, value: Any) -> date | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("invoice_date must be an ISO date string (YYYY-MM-DD) or null.")
        if isinstance(value, datetime):
            raise ValueError("invoice_date must be a calendar date (YYYY-MM-DD), not a datetime.")
        if isinstance(value, date):
            return value
        if not isinstance(value, str):
            raise ValueError("invoice_date must be an ISO date string (YYYY-MM-DD) or null.")

        cleaned = value.strip()
        if not _ISO_DATE_PATTERN.fullmatch(cleaned):
            raise ValueError(
                f"invoice_date '{cleaned}' must follow strict YYYY-MM-DD format."
            )
        try:
            return date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"invoice_date '{cleaned}' is not a valid calendar date."
            ) from exc

    @field_validator("total_amount", mode="before")
    @classmethod
    def validate_total_amount(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("total_amount must be a non-negative monetary number or null.")

        parsed: Decimal
        if isinstance(value, Decimal):
            parsed = value
        elif isinstance(value, int):
            parsed = Decimal(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("total_amount must be a finite numeric value.")
            parsed = Decimal(str(value))
        elif isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError(
                    "total_amount must not be blank; use null when unavailable."
                )
            if _PLAIN_DECIMAL_PATTERN.fullmatch(cleaned):
                numeric_text = cleaned
            elif _GROUPED_DECIMAL_PATTERN.fullmatch(cleaned):
                numeric_text = cleaned.replace(",", "")
            else:
                raise ValueError(
                    f"total_amount '{cleaned}' is not a valid numeric monetary value."
                )
            try:
                parsed = Decimal(numeric_text)
            except InvalidOperation as exc:
                raise ValueError(
                    f"total_amount '{cleaned}' could not be parsed as a Decimal."
                ) from exc
        else:
            raise ValueError("total_amount must be a numeric value, numeric string, or null.")

        if not parsed.is_finite():
            raise ValueError("total_amount must be a finite monetary value.")
        if parsed < Decimal("0"):
            raise ValueError("total_amount must be non-negative.")

        return parsed

    @field_validator("currency", mode="before")
    @classmethod
    def validate_currency(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("currency must be a 3-letter ISO-4217 currency code or null.")
        cleaned = value.strip().upper()
        if not _CURRENCY_CODE_PATTERN.fullmatch(cleaned):
            raise ValueError(
                f"currency '{value}' must be a valid 3-letter ISO currency code (e.g., INR, USD)."
            )
        if cleaned not in VALID_ISO_CURRENCIES:
            raise ValueError(
                f"currency '{cleaned}' is not a recognized ISO-4217 currency code."
            )
        return cleaned

    def get_missing_fields(self) -> list[str]:
        """Return the ordered list of required invoice fields whose values are null."""
        return [
            field_name
            for field_name in REQUIRED_INVOICE_FIELDS
            if getattr(self, field_name) is None
        ]


class ExtractionResult(BaseModel):
    """Outcome of LLM structured invoice extraction, validation, and missing-field review."""

    status: Literal["Completed", "Failed"]
    extracted_data: ExtractedInvoiceData | None = None
    missing_fields: list[str] = Field(default_factory=list)
    review_required: bool = True
    validation_errors: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    model_used: str | None = None


MAX_QUESTION_LENGTH = 1000


class SourceCitation(BaseModel):
    """Source citation built strictly from retrieved chunk metadata or database records."""

    invoice_id: int
    file_name: str
    page_number: int | None = None
    chunk_index: int | None = None


class UploadInvoiceResponse(BaseModel):
    """HTTP 202 response returned immediately after accepting an invoice upload."""

    invoice_id: int
    file_name: str
    overall_status: str
    ocr_status: str
    extraction_status: str
    indexing_status: str
    approval_status: str
    message: str = "Invoice accepted and queued for background processing."


class InvoiceResponse(BaseModel):
    """Serialized invoice record returned by GET /api/invoices."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    file_name: str
    vendor_name: str | None = None
    invoice_number: str | None = None
    invoice_date: date | None = None
    total_amount: Decimal | None = None
    currency: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    review_required: bool
    approval_status: str
    ocr_status: str
    extraction_status: str
    indexing_status: str
    overall_status: str
    email_draft: str | None = None
    error_message: str | None = None
    created_at: datetime


class AskRequest(BaseModel):
    """Natural-language question payload for POST /api/ask."""

    question: str = Field(
        ...,
        description="Natural-language question about uploaded invoices.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        if len(cleaned) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"Question must not exceed {MAX_QUESTION_LENGTH} characters."
            )
        return cleaned


class AskResponse(BaseModel):
    """Consistent grounded answer response structure."""

    answer: str
    found: bool
    sources: list[SourceCitation] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None

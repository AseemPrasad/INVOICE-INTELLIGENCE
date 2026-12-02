"""Structured invoice extraction service powered by the Groq Python SDK.

Converts raw/normalized OCR text into strictly validated Pydantic invoice JSON,
tracks missing fields for review, and handles all Groq API and parsing failures
gracefully without guessing missing invoice information.
"""

from __future__ import annotations

import json
import re
from typing import Any

import groq
from groq import Groq
from pydantic import ValidationError

from app.config import settings
from app.schemas.invoice import (
    REQUIRED_INVOICE_FIELDS,
    ExtractedInvoiceData,
    ExtractionResult,
)

DEFAULT_GROQ_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_TOKENS = 2048

EXTRACTION_SYSTEM_PROMPT = """You are a strict invoice information extraction assistant.
Extract ONLY invoice fields explicitly supported by the provided OCR text.

Return a single valid JSON object with EXACTLY these five keys:
- "vendor_name": string or null
- "invoice_number": string or null
- "invoice_date": ISO-8601 date string "YYYY-MM-DD" or null
- "total_amount": non-negative numeric string (e.g. "54200.00") or number, or null
- "currency": 3-letter uppercase ISO-4217 currency code (e.g. "INR", "USD", "EUR", "GBP") or null

Strict rules:
1. Never infer, guess, or fabricate any missing, unreadable, or ambiguous value. Return null instead.
2. Never substitute a due date, payment date, or print date for invoice_date. If the date format is ambiguous and cannot be determined with certainty, return null.
3. For total_amount, extract ONLY the final invoice grand total / net amount payable — never a subtotal, tax amount, discount, or individual line item.
4. If multiple possible totals exist and the final invoice total cannot be confidently identified, return null for total_amount.
5. For currency, return a 3-letter ISO code only when explicitly stated or unambiguously indicated by the document (e.g., INR / ₹ / Rs. -> "INR", € -> "EUR", £ -> "GBP"). If a bare "$" appears without clear country/currency context, return null.
6. Do not include currency symbols or thousands separators in total_amount.
7. Return ONLY the raw JSON object with no markdown fences, commentary, or extra text."""

_JSON_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _format_validation_errors(exc: ValidationError) -> list[str]:
    """Convert Pydantic ValidationError entries into concise, user-readable strings."""
    formatted: list[str] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ())]
        field_label = ".".join(loc_parts) if loc_parts else "payload"
        msg = err.get("msg", "Invalid value")
        # Strip Pydantic's "Value error, " prefix for readability.
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        formatted.append(f"{field_label}: {msg}")
    return formatted


def _parse_json_response(raw_content: str) -> dict[str, Any]:
    """Parse LLM response text into a JSON object, stripping optional code fences."""
    if not raw_content or not raw_content.strip():
        raise ValueError("LLM returned an empty response.")

    candidate = raw_content.strip()
    fence_match = _JSON_FENCE_PATTERN.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned malformed JSON: {exc.msg} (line {exc.lineno}, col {exc.colno}).") from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Expected a JSON object from LLM, but received {type(parsed).__name__}."
        )

    if not any(field in parsed for field in REQUIRED_INVOICE_FIELDS):
        raise ValueError(
            "LLM JSON object does not contain any expected invoice fields."
        )

    return parsed


def validate_extracted_payload(
    raw_content: str,
    *,
    model_used: str | None = None,
) -> ExtractionResult:
    """Parse raw JSON text from an LLM and validate it against ExtractedInvoiceData."""
    try:
        parsed = _parse_json_response(raw_content)
    except ValueError as exc:
        error_text = str(exc)
        code = "malformed_json" if "malformed json" in error_text.lower() else "malformed_llm_response"
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=[error_text],
            error_code=code,
            error_message=error_text,
            model_used=model_used,
        )

    try:
        validated = ExtractedInvoiceData.model_validate(parsed)
    except ValidationError as exc:
        errors = _format_validation_errors(exc)
        summary = "; ".join(errors)
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=errors,
            error_code="validation_failed",
            error_message=f"Extracted invoice data failed validation: {summary}",
            model_used=model_used,
        )

    missing_fields = validated.get_missing_fields()
    return ExtractionResult(
        status="Completed",
        extracted_data=validated,
        missing_fields=missing_fields,
        review_required=len(missing_fields) > 0,
        validation_errors=[],
        error_code=None,
        error_message=None,
        model_used=model_used,
    )


def _create_groq_client(api_key: str, timeout_seconds: float) -> Groq:
    """Instantiate a Groq SDK client with explicit API key and timeout."""
    return Groq(api_key=api_key, timeout=timeout_seconds)


def _map_groq_exception(exc: Exception, model_name: str) -> tuple[str, str]:
    """Map Groq SDK exceptions to specific, understandable error codes and messages."""
    if isinstance(exc, groq.AuthenticationError):
        return (
            "invalid_api_key",
            "Groq API authentication failed. Verify that GROQ_API_KEY in backend/.env is valid.",
        )
    if isinstance(exc, groq.RateLimitError):
        return (
            "rate_limit_exceeded",
            "Groq API rate limit exceeded. Wait briefly and retry extraction.",
        )
    if isinstance(exc, groq.APITimeoutError):
        return (
            "api_timeout",
            "Groq API request timed out before returning a response.",
        )
    if isinstance(exc, groq.APIConnectionError):
        return (
            "network_error",
            "Could not connect to the Groq API. Check network connectivity and retry.",
        )
    if isinstance(exc, groq.NotFoundError):
        return (
            "unsupported_model",
            f"Configured Groq model '{model_name}' was not found or is no longer available. "
            "Verify available models and update GROQ_MODEL in backend/.env.",
        )
    if isinstance(exc, groq.BadRequestError):
        detail = str(exc)
        lowered = detail.lower()
        if any(token in lowered for token in ("model", "decommissioned", "not found", "does not exist")):
            return (
                "unsupported_model",
                f"Configured Groq model '{model_name}' is unsupported or unavailable: {detail}",
            )
        return (
            "groq_bad_request",
            f"Groq API rejected the extraction request: {detail}",
        )
    if isinstance(exc, groq.APIStatusError):
        return (
            "groq_api_error",
            f"Groq API returned an unexpected status error ({exc.status_code}): {exc}",
        )
    if isinstance(exc, groq.APIError):
        return (
            "groq_api_error",
            f"Groq API error during invoice extraction: {exc}",
        )
    return (
        "unexpected_extraction_error",
        f"Unexpected error during invoice extraction: {exc}",
    )


def extract_invoice_data(
    ocr_text: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float = DEFAULT_GROQ_TIMEOUT_SECONDS,
    client: Groq | None = None,
) -> ExtractionResult:
    """Extract and validate structured invoice fields from OCR text via Groq."""
    cleaned_ocr = (ocr_text or "").strip()
    if not cleaned_ocr:
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=["OCR text is empty; extraction skipped."],
            error_code="empty_ocr_text",
            error_message="Cannot extract invoice data from empty OCR text.",
            model_used=None,
        )

    effective_model = (model if model is not None else settings.groq_model).strip()
    if not effective_model:
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=[],
            error_code="missing_model",
            error_message=(
                "GROQ_MODEL is not configured. Set an active Groq model ID in backend/.env."
            ),
            model_used=None,
        )

    if client is None:
        effective_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        if not effective_key:
            return ExtractionResult(
                status="Failed",
                extracted_data=None,
                missing_fields=list(REQUIRED_INVOICE_FIELDS),
                review_required=True,
                validation_errors=[],
                error_code="missing_api_key",
                error_message=(
                    "GROQ_API_KEY is not configured. Add your Groq API key to backend/.env."
                ),
                model_used=effective_model,
            )
        groq_client = _create_groq_client(effective_key, timeout_seconds)
    else:
        groq_client = client

    user_prompt = (
        "Extract the structured invoice fields from the OCR text below.\n\n"
        "--- BEGIN INVOICE OCR TEXT ---\n"
        f"{cleaned_ocr}\n"
        "--- END INVOICE OCR TEXT ---"
    )

    try:
        response = groq_client.chat.completions.create(
            model=effective_model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=DEFAULT_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        code, message = _map_groq_exception(exc, effective_model)
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=[],
            error_code=code,
            error_message=message,
            model_used=effective_model,
        )

    choices = getattr(response, "choices", None) or []
    if not choices or getattr(choices[0], "message", None) is None:
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=["LLM response contained no message choices."],
            error_code="malformed_llm_response",
            error_message="Groq returned an empty or malformed completion response.",
            model_used=effective_model,
        )

    raw_content = choices[0].message.content
    if not isinstance(raw_content, str):
        return ExtractionResult(
            status="Failed",
            extracted_data=None,
            missing_fields=list(REQUIRED_INVOICE_FIELDS),
            review_required=True,
            validation_errors=["LLM response content was missing or non-text."],
            error_code="malformed_llm_response",
            error_message="Groq returned a response without text content.",
            model_used=effective_model,
        )

    return validate_extracted_payload(raw_content, model_used=effective_model)

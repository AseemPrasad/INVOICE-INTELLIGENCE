"""Unit tests for Phase 3 structured invoice extraction and Pydantic validation.

All Groq API calls are mocked so no live API credits or network access are required.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from app.schemas.invoice import REQUIRED_INVOICE_FIELDS, ExtractedInvoiceData
from app.services.extraction_service import extract_invoice_data


# ---------------------------------------------------------------------------
# Helpers for Mocked Groq Responses & SDK Exceptions
# ---------------------------------------------------------------------------


def _make_mock_client(content: str | None = None, *, side_effect: Exception | None = None, empty_choices: bool = False):
    client = MagicMock()
    if side_effect is not None:
        client.chat.completions.create.side_effect = side_effect
    elif empty_choices:
        client.chat.completions.create.return_value = SimpleNamespace(choices=[])
    else:
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message)
        client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


def _make_httpx_response(status_code: int, body: dict | None = None) -> httpx.Response:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=request, json=body or {"error": {"message": "error"}})


SAMPLE_OCR_TEXT = (
    "ACME CLOUD SERVICES PVT LTD\n"
    "Invoice No: INV-2026-042\n"
    "Invoice Date: 2026-11-18\n"
    "Subtotal: 50,000.00\n"
    "GST (18%): 9,000.00\n"
    "Grand Total: INR 59,000.00"
)


# ---------------------------------------------------------------------------
# 1. Valid Extraction Responses
# ---------------------------------------------------------------------------


def test_fully_valid_invoice_extraction_response():
    payload = {
        "vendor_name": "Acme Cloud Services Pvt Ltd",
        "invoice_number": "INV-2026-042",
        "invoice_date": "2026-11-18",
        "total_amount": "59000.00",
        "currency": "inr",
    }
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(
        SAMPLE_OCR_TEXT,
        model="openai/gpt-oss-20b",
        client=mock_client,
    )

    assert result.status == "Completed"
    assert result.review_required is False
    assert result.missing_fields == []
    assert result.validation_errors == []
    assert result.error_code is None
    assert result.model_used == "openai/gpt-oss-20b"
    assert result.extracted_data is not None
    assert result.extracted_data.vendor_name == "Acme Cloud Services Pvt Ltd"
    assert result.extracted_data.invoice_number == "INV-2026-042"
    assert result.extracted_data.invoice_date == date(2026, 11, 18)
    assert isinstance(result.extracted_data.total_amount, Decimal)
    assert result.extracted_data.total_amount == Decimal("59000.00")
    assert result.extracted_data.currency == "INR"
    assert not hasattr(result, "confidence")

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "openai/gpt-oss-20b"
    assert call_kwargs["temperature"] == 0
    assert call_kwargs["response_format"] == {"type": "json_object"}


def test_valid_extraction_accepts_grouped_decimal_and_markdown_fences():
    fenced_standard = (
        "```json\n"
        '{"vendor_name": "Nova Hardware", "invoice_number": "NH-99", '
        '"invoice_date": "2026-09-05", "total_amount": "125,000.50", "currency": "USD"}\n'
        "```"
    )
    mock_client = _make_mock_client(fenced_standard)

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Completed"
    assert result.extracted_data is not None
    assert result.extracted_data.total_amount == Decimal("125000.50")
    assert result.extracted_data.currency == "USD"


# ---------------------------------------------------------------------------
# 2. Missing Invoice Fields & Review Flagging
# ---------------------------------------------------------------------------


def test_missing_invoice_fields_sets_review_required_and_lists_missing():
    payload = {
        "vendor_name": "Horizon Logistics",
        "invoice_number": None,
        "invoice_date": "2026-10-12",
        "total_amount": None,
        "currency": "INR",
    }
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Completed"
    assert result.extracted_data is not None
    assert result.extracted_data.vendor_name == "Horizon Logistics"
    assert result.extracted_data.invoice_number is None
    assert result.extracted_data.total_amount is None
    assert result.missing_fields == ["invoice_number", "total_amount"]
    assert result.review_required is True
    assert result.validation_errors == []


def test_all_null_fields_marks_all_missing_and_review_required():
    payload = {field: None for field in REQUIRED_INVOICE_FIELDS}
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Completed"
    assert result.missing_fields == list(REQUIRED_INVOICE_FIELDS)
    assert result.review_required is True


# ---------------------------------------------------------------------------
# 3. Invalid Date Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_date",
    ["2026-02-30", "18/11/2026", "Nov 18, 2026", "not-a-date", 20261118, True],
)
def test_invalid_invoice_date_fails_validation(bad_date):
    payload = {
        "vendor_name": "Acme",
        "invoice_number": "INV-1",
        "invoice_date": bad_date,
        "total_amount": "1000.00",
        "currency": "INR",
    }
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Failed"
    assert result.error_code == "validation_failed"
    assert result.extracted_data is None
    assert result.review_required is True
    assert any("invoice_date" in err for err in result.validation_errors)


# ---------------------------------------------------------------------------
# 4. Invalid Currency Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_currency",
    ["₹", "$", "RUPEES", "IN", "INRR", "XYZ", "123", "", 840],
)
def test_invalid_currency_fails_validation(bad_currency):
    payload = {
        "vendor_name": "Acme",
        "invoice_number": "INV-1",
        "invoice_date": "2026-11-18",
        "total_amount": "1000.00",
        "currency": bad_currency,
    }
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Failed"
    assert result.error_code == "validation_failed"
    assert result.extracted_data is None
    assert any("currency" in err for err in result.validation_errors)


# ---------------------------------------------------------------------------
# 5. Invalid Amount & Nonblank String Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_amount",
    [-100, "-50.25", "INR 50000", "fifty thousand", "", True, {"value": 100}],
)
def test_invalid_total_amount_fails_validation(bad_amount):
    payload = {
        "vendor_name": "Acme",
        "invoice_number": "INV-1",
        "invoice_date": "2026-11-18",
        "total_amount": bad_amount,
        "currency": "INR",
    }
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Failed"
    assert result.error_code == "validation_failed"
    assert result.extracted_data is None
    assert any("total_amount" in err for err in result.validation_errors)


def test_blank_vendor_or_invoice_number_fails_validation():
    payload = {
        "vendor_name": "   ",
        "invoice_number": "",
        "invoice_date": "2026-11-18",
        "total_amount": "500.00",
        "currency": "INR",
    }
    mock_client = _make_mock_client(json.dumps(payload))

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Failed"
    assert result.error_code == "validation_failed"
    assert any("vendor_name" in err for err in result.validation_errors)
    assert any("invoice_number" in err for err in result.validation_errors)


def test_non_finite_float_rejected_by_schema():
    with pytest.raises(Exception):
        ExtractedInvoiceData(total_amount=float("nan"))


# ---------------------------------------------------------------------------
# 6. Malformed JSON & Malformed LLM Response Handling
# ---------------------------------------------------------------------------


def test_malformed_json_response_fails_gracefully():
    mock_client = _make_mock_client('{"vendor_name": "Acme", "total_amount": ')

    result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Failed"
    assert result.error_code == "malformed_json"
    assert result.extracted_data is None
    assert result.review_required is True
    assert "malformed json" in (result.error_message or "").lower()


def test_non_object_or_unrelated_json_rejected():
    list_client = _make_mock_client('["vendor", "amount"]')
    list_result = extract_invoice_data(SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=list_client)
    assert list_result.status == "Failed"
    assert list_result.error_code == "malformed_llm_response"

    unrelated_client = _make_mock_client('{"foo": "bar"}')
    unrelated_result = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=unrelated_client
    )
    assert unrelated_result.status == "Failed"
    assert unrelated_result.error_code == "malformed_llm_response"

    empty_choices_client = _make_mock_client(empty_choices=True)
    empty_result = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=empty_choices_client
    )
    assert empty_result.status == "Failed"
    assert empty_result.error_code == "malformed_llm_response"


def test_empty_ocr_text_skips_groq_call():
    mock_client = _make_mock_client("{}")
    result = extract_invoice_data("   \n ", model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Failed"
    assert result.error_code == "empty_ocr_text"
    mock_client.chat.completions.create.assert_not_called()


# ---------------------------------------------------------------------------
# 7. Groq API & Configuration Failure Handling
# ---------------------------------------------------------------------------


def test_missing_api_key_and_missing_model_handled():
    no_key = extract_invoice_data(SAMPLE_OCR_TEXT, api_key="", model="openai/gpt-oss-20b")
    assert no_key.status == "Failed"
    assert no_key.error_code == "missing_api_key"

    no_model = extract_invoice_data(SAMPLE_OCR_TEXT, api_key="test-key", model="")
    assert no_model.status == "Failed"
    assert no_model.error_code == "missing_model"


def test_groq_authentication_error():
    exc = groq.AuthenticationError(
        "Invalid API Key",
        response=_make_httpx_response(401),
        body={"error": {"message": "Invalid API Key"}},
    )
    result = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=_make_mock_client(side_effect=exc)
    )
    assert result.status == "Failed"
    assert result.error_code == "invalid_api_key"


def test_groq_unsupported_model_error():
    exc = groq.NotFoundError(
        "Model not found",
        response=_make_httpx_response(404),
        body={"error": {"message": "Model not found"}},
    )
    result = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="deprecated-model", client=_make_mock_client(side_effect=exc)
    )
    assert result.status == "Failed"
    assert result.error_code == "unsupported_model"
    assert "deprecated-model" in (result.error_message or "")


def test_groq_rate_limit_timeout_and_network_errors():
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    rate_exc = groq.RateLimitError(
        "Rate limit exceeded",
        response=_make_httpx_response(429),
        body={"error": {"message": "Rate limit exceeded"}},
    )
    rate_res = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=_make_mock_client(side_effect=rate_exc)
    )
    assert rate_res.status == "Failed"
    assert rate_res.error_code == "rate_limit_exceeded"

    timeout_exc = groq.APITimeoutError(request=req)
    timeout_res = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=_make_mock_client(side_effect=timeout_exc)
    )
    assert timeout_res.status == "Failed"
    assert timeout_res.error_code == "api_timeout"

    conn_exc = groq.APIConnectionError(request=req)
    conn_res = extract_invoice_data(
        SAMPLE_OCR_TEXT, model="openai/gpt-oss-20b", client=_make_mock_client(side_effect=conn_exc)
    )
    assert conn_res.status == "Failed"
    assert conn_res.error_code == "network_error"

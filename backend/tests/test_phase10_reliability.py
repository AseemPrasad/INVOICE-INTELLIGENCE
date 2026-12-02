"""Phase 10 systematic reliability, integration, and failure-isolation test suite.

Covers all mandatory assignment scenarios, complete end-to-end integration from
upload through SQLite/ChromaDB persistence and RAG Q&A, and multi-invoice failure
isolation using isolated temp SQLite/uploads/ChromaDB directories.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import groq
import httpx
import pymupdf
import pytesseract
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database import (
    ApprovalStatus,
    create_db_engine,
    create_session_factory,
    get_db,
    get_invoice_by_id,
    init_db,
)
from app.main import app
from app.schemas.invoice import ExtractedInvoiceData, ExtractionResult
from app.services.embedding_service import (
    get_chroma_collection,
    index_invoice,
    reset_chroma_cache,
)
from app.services.extraction_service import extract_invoice_data
from app.services.ocr_service import process_document
from app.services.rag_service import NOT_FOUND_MESSAGE, answer_question
from app.services.workflow_service import (
    IndexingResult,
    evaluate_approval_decision,
    initialize_uploaded_invoice,
    run_invoice_workflow,
)


# ---------------------------------------------------------------------------
# Deterministic Helpers & Fixtures
# ---------------------------------------------------------------------------


class DeterministicSemanticEmbedder:
    VOCAB = (
        "acme",
        "cloud",
        "horizon",
        "freight",
        "net30",
        "payment",
        "terms",
        "mumbai",
        "warranty",
        "invoice",
        "total",
        "gst",
        "billing",
    )

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [1.0 if token in lowered else 0.0 for token in self.VOCAB]
            vec.append(1.0 if sum(vec) == 0.0 else 0.0)
            if normalize_embeddings:
                norm = sum(v * v for v in vec) ** 0.5
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)
        if text:
            page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf_bytes() -> bytes:
    """Create a 1-page PDF with no embedded text (forces Tesseract OCR path)."""
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    data = doc.tobytes()
    doc.close()
    return data


def _make_mock_groq(content: str | None = None, *, side_effect: Exception | None = None):
    client = MagicMock()
    if side_effect is not None:
        client.chat.completions.create.side_effect = side_effect
    else:
        choice = SimpleNamespace(message=SimpleNamespace(content=content))
        client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


@pytest.fixture()
def isolated_system(tmp_path, monkeypatch):
    """Isolated SQLite + uploads + ChromaDB environment wired into FastAPI TestClient."""
    reset_chroma_cache()
    db_file = tmp_path / "phase10.db"
    uploads_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma_db"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    test_engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(test_engine)
    SessionFactory = create_session_factory(test_engine)

    def override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(settings, "uploads_dir", uploads_dir)
    monkeypatch.setattr(settings, "chroma_db_dir", chroma_dir)
    app.dependency_overrides[get_db] = override_get_db

    embedder = DeterministicSemanticEmbedder()
    collection_name = "phase10_collection"

    hooks = {
        "ocr_runner": process_document,
        "extraction_runner": None,
        "indexing_runner": None,
        "rag_groq": _make_mock_groq(
            json.dumps(
                {
                    "found": True,
                    "answer": "Acme Cloud Services specifies Net30 payment terms for Mumbai billing.",
                    "cited_sources": [1],
                }
            )
        ),
    }

    def run_bg(invoice_id: int):
        idx_runner = hooks["indexing_runner"] or (
            lambda **kw: index_invoice(
                **kw,
                model=embedder,
                persist_directory=chroma_dir,
                collection_name=collection_name,
            )
        )
        return run_invoice_workflow(
            invoice_id,
            session_factory=SessionFactory,
            ocr_runner=hooks["ocr_runner"],
            extraction_runner=hooks["extraction_runner"],
            indexing_runner=idx_runner,
        )

    def run_ask(db, question: str):
        return answer_question(
            db,
            question,
            persist_directory=chroma_dir,
            collection_name=collection_name,
            embedding_model=embedder,
            groq_client=hooks["rag_groq"],
            model="openai/gpt-oss-20b",
        )

    monkeypatch.setattr("app.api.routes._schedule_invoice_workflow", run_bg)
    monkeypatch.setattr("app.api.routes.answer_question", run_ask)

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "hooks": hooks,
                "SessionFactory": SessionFactory,
                "uploads_dir": uploads_dir,
                "chroma_dir": chroma_dir,
                "collection_name": collection_name,
                "embedder": embedder,
            }
    finally:
        app.dependency_overrides.clear()
        reset_chroma_cache()
        test_engine.dispose()


# ---------------------------------------------------------------------------
# Mandatory Test 1: Extraction Validation
# ---------------------------------------------------------------------------


def test_mandatory_1_extraction_validation():
    ocr_text = (
        "ACME CLOUD SERVICES PVT LTD\n"
        "Invoice No: INV-2026-600\n"
        "Date: 2026-11-28\n"
        "Grand Total: INR 60,000.00"
    )
    mock_client = _make_mock_groq(
        json.dumps(
            {
                "vendor_name": "Acme Cloud Services Pvt Ltd",
                "invoice_number": "INV-2026-600",
                "invoice_date": "2026-11-28",
                "total_amount": "60000.00",
                "currency": "INR",
            }
        )
    )

    result = extract_invoice_data(ocr_text, model="openai/gpt-oss-20b", client=mock_client)

    assert result.status == "Completed"
    assert result.missing_fields == []
    assert result.review_required is False
    assert result.validation_errors == []
    assert result.extracted_data is not None
    assert result.extracted_data.vendor_name == "Acme Cloud Services Pvt Ltd"
    assert result.extracted_data.invoice_number == "INV-2026-600"
    assert result.extracted_data.invoice_date == date(2026, 11, 28)
    assert result.extracted_data.total_amount == Decimal("60000.00")
    assert result.extracted_data.currency == "INR"


# ---------------------------------------------------------------------------
# Mandatory Test 2: Threshold Rule (60k, 50k, 40k, Missing, Non-INR)
# ---------------------------------------------------------------------------


def test_mandatory_2_threshold_rules_60k_50k_40k_missing_and_non_inr():
    above = evaluate_approval_decision(Decimal("60000.00"), "INR")
    assert above.approval_status == ApprovalStatus.NEEDS_APPROVAL
    assert above.review_required is False

    equal = evaluate_approval_decision(Decimal("50000.00"), "INR")
    assert equal.approval_status == ApprovalStatus.NO_APPROVAL_REQUIRED
    assert equal.review_required is False

    below = evaluate_approval_decision(Decimal("40000.00"), "INR")
    assert below.approval_status == ApprovalStatus.NO_APPROVAL_REQUIRED
    assert below.review_required is False

    missing_total = evaluate_approval_decision(None, "INR")
    assert missing_total.approval_status == ApprovalStatus.NEEDS_REVIEW
    assert missing_total.review_required is True

    missing_currency = evaluate_approval_decision(Decimal("60000.00"), None)
    assert missing_currency.approval_status == ApprovalStatus.NEEDS_REVIEW
    assert missing_currency.review_required is True

    non_inr_usd = evaluate_approval_decision(Decimal("80000.00"), "USD")
    assert non_inr_usd.approval_status == ApprovalStatus.NEEDS_REVIEW
    assert non_inr_usd.review_required is True

    non_inr_eur = evaluate_approval_decision(Decimal("2500.00"), "EUR")
    assert non_inr_eur.approval_status == ApprovalStatus.NEEDS_REVIEW
    assert non_inr_eur.review_required is True


# ---------------------------------------------------------------------------
# Mandatory Test 3: API Validation
# ---------------------------------------------------------------------------


def test_mandatory_3_api_validation_errors(isolated_system, monkeypatch):
    client = isolated_system["client"]

    # Empty upload -> 400
    r_empty = client.post(
        "/api/invoices/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert r_empty.status_code == 400
    assert "empty" in r_empty.json()["detail"].lower()

    # Unsupported file -> 415
    r_unsupported = client.post(
        "/api/invoices/upload",
        files={"file": ("spreadsheet.xlsx", b"PK\x03\x04fake", "application/octet-stream")},
    )
    assert r_unsupported.status_code == 415
    assert "unsupported" in r_unsupported.json()["detail"].lower()

    # Oversized file -> 413
    monkeypatch.setattr(settings, "max_file_size_mb", 1)
    r_oversized = client.post(
        "/api/invoices/upload",
        files={"file": ("big.pdf", b"%PDF-1.7\n" + b"a" * (1024 * 1024 + 512), "application/pdf")},
    )
    assert r_oversized.status_code == 413
    assert "1 mb" in r_oversized.json()["detail"].lower()

    # Missing file multipart body -> 422
    r_missing_file = client.post("/api/invoices/upload")
    assert r_missing_file.status_code == 422

    # Empty question -> 422
    r_empty_q = client.post("/api/ask", json={"question": "   "})
    assert r_empty_q.status_code == 422

    # Invalid request body (malformed JSON + wrong type) -> 422
    r_bad_json = client.post(
        "/api/ask",
        content="{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_json.status_code == 422

    r_wrong_type = client.post("/api/ask", json={"question": 12345})
    assert r_wrong_type.status_code == 422


# ---------------------------------------------------------------------------
# Mandatory Test 4: OCR / LLM Failure Handling
# ---------------------------------------------------------------------------


def test_mandatory_4_ocr_and_llm_failure_handling(isolated_system):
    SessionFactory = isolated_system["SessionFactory"]
    uploads_dir = isolated_system["uploads_dir"]

    # 4a. Tesseract executable unavailable on scanned PDF
    scanned_bytes = _make_scanned_pdf_bytes()
    with SessionFactory() as db:
        inv_tess = initialize_uploaded_invoice(
            db,
            file_bytes=scanned_bytes,
            original_file_name="scanned_missing_tess.pdf",
            content_type="application/pdf",
            uploads_dir=uploads_dir,
        )

    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        side_effect=pytesseract.TesseractNotFoundError(),
    ):
        res_tess = run_invoice_workflow(
            inv_tess.id,
            session_factory=SessionFactory,
            ocr_runner=process_document,
            extraction_runner=MagicMock(),
            indexing_runner=MagicMock(),
        )
    assert res_tess is not None
    assert res_tess.ocr_status == "failed"
    assert res_tess.extraction_status == "pending"
    assert res_tess.indexing_status == "pending"
    assert res_tess.overall_status == "failed"
    assert "tesseract" in (res_tess.error_message or "").lower()

    # 4b. Unreadable / blank scanned document -> empty OCR failure
    scanned_blank_bytes = _make_scanned_pdf_bytes() + b"\n%blank-variant"
    with SessionFactory() as db:
        inv_blank = initialize_uploaded_invoice(
            db,
            file_bytes=scanned_blank_bytes,
            original_file_name="blank_scan.pdf",
            content_type="application/pdf",
            uploads_dir=uploads_dir,
            allow_duplicate_hash=True,
        )

    with patch(
        "app.services.ocr_service.pytesseract.image_to_string",
        return_value="   \n ...   ",
    ):
        res_blank = run_invoice_workflow(
            inv_blank.id,
            session_factory=SessionFactory,
            ocr_runner=process_document,
            extraction_runner=MagicMock(),
            indexing_runner=MagicMock(),
        )
    assert res_blank is not None
    assert res_blank.ocr_status == "failed"
    assert res_blank.overall_status == "failed"
    assert "no meaningful text" in (res_blank.error_message or "").lower()

    # 4c. Groq API network failure -> OCR preserved, extraction failed
    digital_bytes = _make_pdf_bytes(["Vendor: Zenith Tech\nInvoice #ZT-1\nTotal INR 20,000.00"])
    with SessionFactory() as db:
        inv_groq = initialize_uploaded_invoice(
            db,
            file_bytes=digital_bytes,
            original_file_name="groq_outage.pdf",
            content_type="application/pdf",
            uploads_dir=uploads_dir,
        )

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    conn_err = groq.APIConnectionError(request=req)
    res_groq = run_invoice_workflow(
        inv_groq.id,
        session_factory=SessionFactory,
        ocr_runner=process_document,
        extraction_runner=lambda txt: extract_invoice_data(
            txt,
            model="openai/gpt-oss-20b",
            client=_make_mock_groq(side_effect=conn_err),
        ),
        indexing_runner=MagicMock(),
    )
    assert res_groq is not None
    assert res_groq.ocr_status == "completed"
    assert "Zenith Tech" in (res_groq.raw_ocr_text or "")
    assert res_groq.extraction_status == "failed"
    assert res_groq.indexing_status == "pending"
    assert res_groq.overall_status == "failed"
    assert "connect" in (res_groq.error_message or "").lower()

    # 4d. Invalid model response (malformed JSON) -> OCR preserved, extraction failed
    digital_bytes_2 = _make_pdf_bytes(["Vendor: Orbit Labs\nInvoice #OL-9\nTotal INR 35,000.00"])
    with SessionFactory() as db:
        inv_bad_llm = initialize_uploaded_invoice(
            db,
            file_bytes=digital_bytes_2,
            original_file_name="bad_llm_json.pdf",
            content_type="application/pdf",
            uploads_dir=uploads_dir,
        )

    res_bad_llm = run_invoice_workflow(
        inv_bad_llm.id,
        session_factory=SessionFactory,
        ocr_runner=process_document,
        extraction_runner=lambda txt: extract_invoice_data(
            txt,
            model="openai/gpt-oss-20b",
            client=_make_mock_groq('{"vendor_name": "Orbit", broken'),
        ),
        indexing_runner=MagicMock(),
    )
    assert res_bad_llm is not None
    assert res_bad_llm.ocr_status == "completed"
    assert "Orbit Labs" in (res_bad_llm.raw_ocr_text or "")
    assert res_bad_llm.extraction_status == "failed"
    assert res_bad_llm.overall_status == "failed"
    assert res_bad_llm.vendor_name is None
    assert "malformed json" in (res_bad_llm.error_message or "").lower()


# ---------------------------------------------------------------------------
# Complete Integration Test: Upload -> OCR -> Extract -> Store -> Approval -> Draft -> Index -> Ask
# ---------------------------------------------------------------------------


def test_end_to_end_integration_upload_to_rag_and_sql_analytics(isolated_system):
    client = isolated_system["client"]
    hooks = isolated_system["hooks"]
    SessionFactory = isolated_system["SessionFactory"]
    chroma_dir = isolated_system["chroma_dir"]
    collection_name = isolated_system["collection_name"]
    embedder = isolated_system["embedder"]

    # Invoice 1: INR 60,000 (Needs Approval + Email Draft)
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Completed",
        extracted_data=ExtractedInvoiceData(
            vendor_name="Acme Cloud Services",
            invoice_number="INV-2026-600",
            invoice_date=date(2026, 11, 25),
            total_amount=Decimal("60000.00"),
            currency="INR",
        ),
        missing_fields=[],
        review_required=False,
        model_used="openai/gpt-oss-20b",
    )
    pdf_1 = _make_pdf_bytes(
        [
            "Acme Cloud Services\nInvoice #INV-2026-600\nPayment Terms: Net30\nMumbai Billing\nGrand Total: INR 60,000.00"
        ]
    )
    up_1 = client.post(
        "/api/invoices/upload",
        files={"file": ("acme_60k.pdf", pdf_1, "application/pdf")},
    )
    assert up_1.status_code == 202
    inv1_id = up_1.json()["invoice_id"]

    # Invoice 2: INR 40,000 (No Approval Required, No Email Draft)
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Completed",
        extracted_data=ExtractedInvoiceData(
            vendor_name="Horizon Freight",
            invoice_number="HF-2026-400",
            invoice_date=date(2026, 11, 26),
            total_amount=Decimal("40000.00"),
            currency="INR",
        ),
        missing_fields=[],
        review_required=False,
        model_used="openai/gpt-oss-20b",
    )
    pdf_2 = _make_pdf_bytes(
        ["Horizon Freight\nInvoice #HF-2026-400\nGrand Total: INR 40,000.00"]
    )
    up_2 = client.post(
        "/api/invoices/upload",
        files={"file": ("horizon_40k.pdf", pdf_2, "application/pdf")},
    )
    assert up_2.status_code == 202
    inv2_id = up_2.json()["invoice_id"]

    # Verify SQLite records directly
    with SessionFactory() as db:
        r1 = get_invoice_by_id(db, inv1_id)
        r2 = get_invoice_by_id(db, inv2_id)
        assert r1 is not None and r2 is not None
        assert r1.ocr_status == "completed"
        assert r1.extraction_status == "completed"
        assert r1.indexing_status == "completed"
        assert r1.overall_status == "completed"
        assert r1.approval_status == "needs_approval"
        assert r1.email_draft is not None and "60,000.00" in r1.email_draft
        assert r2.overall_status == "completed"
        assert r2.approval_status == "no_approval_required"
        assert r2.email_draft is None

    # Verify ChromaDB entries & duplicate-free retry
    col = get_chroma_collection(persist_directory=chroma_dir, collection_name=collection_name)
    assert col.count() == 2
    retry_outcome = index_invoice(
        invoice_id=inv1_id,
        file_name="acme_60k.pdf",
        raw_ocr_text="Acme Cloud Services\nInvoice #INV-2026-600\nPayment Terms: Net30\nMumbai Billing\nGrand Total: INR 60,000.00",
        model=embedder,
        persist_directory=chroma_dir,
        collection_name=collection_name,
    )
    assert retry_outcome.persisted is True
    assert col.count() == 2  # Zero duplicates on retry

    # Verify grounded RAG Q&A with verified citations
    rag_resp = client.post(
        "/api/ask",
        json={"question": "What are the payment terms for Acme Cloud Services?"},
    )
    assert rag_resp.status_code == 200
    rag_body = rag_resp.json()
    assert rag_body["found"] is True
    assert "Net30" in rag_body["answer"]
    assert any(
        s["invoice_id"] == inv1_id and s["file_name"] == "acme_60k.pdf" and s["page_number"] == 1
        for s in rag_body["sources"]
    )

    # Verify unsupported question returns exact fallback
    unsup_resp = client.post(
        "/api/ask",
        json={"question": "What is the CEO's home phone number?"},
    )
    assert unsup_resp.status_code == 200
    assert unsup_resp.json()["found"] is False
    assert unsup_resp.json()["answer"] == NOT_FOUND_MESSAGE
    assert unsup_resp.json()["sources"] == []

    # Verify SQL count & SQL/Python Decimal totals
    count_resp = client.post("/api/ask", json={"question": "How many invoices are uploaded?"})
    assert count_resp.status_code == 200
    assert "2 uploaded invoices" in count_resp.json()["answer"]

    sum_resp = client.post("/api/ask", json={"question": "What is the total invoice amount?"})
    assert sum_resp.status_code == 200
    assert "INR 100,000.00" in sum_resp.json()["answer"]
    assert {s["invoice_id"] for s in sum_resp.json()["sources"]} == {inv1_id, inv2_id}


# ---------------------------------------------------------------------------
# Failure Isolation Across Multiple Invoices
# ---------------------------------------------------------------------------


def test_failure_isolation_failed_invoice_does_not_affect_healthy_invoices_or_erase_data(
    isolated_system,
):
    client = isolated_system["client"]
    hooks = isolated_system["hooks"]

    # 1. Invoice A: Indexing fails -> OCR, extracted fields, approval & draft MUST be preserved
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Completed",
        extracted_data=ExtractedInvoiceData(
            vendor_name="Broken Index Corp",
            invoice_number="BI-100",
            invoice_date=date(2026, 11, 20),
            total_amount=Decimal("70000.00"),
            currency="INR",
        ),
        missing_fields=[],
        review_required=False,
        model_used="openai/gpt-oss-20b",
    )
    hooks["indexing_runner"] = lambda **_kw: IndexingResult(
        persisted=False, chunks_indexed=0, error_message="Simulated Chroma write failure"
    )
    pdf_a = _make_pdf_bytes(["Broken Index Corp\nWarranty 5 years\nTotal INR 70,000"])
    up_a = client.post("/api/invoices/upload", files={"file": ("index_fail.pdf", pdf_a, "application/pdf")})
    assert up_a.status_code == 202
    inv_a_id = up_a.json()["invoice_id"]

    # 2. Invoice B: Missing invoice_date -> never invented, overall_status='needs_review'
    hooks["indexing_runner"] = None  # restore working indexer
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Completed",
        extracted_data=ExtractedInvoiceData(
            vendor_name="Partial Data Ltd",
            invoice_number="PD-200",
            invoice_date=None,
            total_amount=Decimal("30000.00"),
            currency="INR",
        ),
        missing_fields=["invoice_date"],
        review_required=True,
        model_used="openai/gpt-oss-20b",
    )
    pdf_b = _make_pdf_bytes(["Partial Data Ltd\nInvoice #PD-200\nTotal INR 30,000"])
    up_b = client.post("/api/invoices/upload", files={"file": ("partial.pdf", pdf_b, "application/pdf")})
    assert up_b.status_code == 202
    inv_b_id = up_b.json()["invoice_id"]

    # 3. Invoice C: Healthy invoice after earlier failure -> completes fully & searchable
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Completed",
        extracted_data=ExtractedInvoiceData(
            vendor_name="Acme Cloud Services",
            invoice_number="INV-HEALTHY-1",
            invoice_date=date(2026, 11, 28),
            total_amount=Decimal("60000.00"),
            currency="INR",
        ),
        missing_fields=[],
        review_required=False,
        model_used="openai/gpt-oss-20b",
    )
    pdf_c = _make_pdf_bytes(["Acme Cloud Services\nPayment Terms: Net30\nMumbai Billing\nTotal INR 60,000"])
    up_c = client.post("/api/invoices/upload", files={"file": ("healthy.pdf", pdf_c, "application/pdf")})
    assert up_c.status_code == 202
    inv_c_id = up_c.json()["invoice_id"]

    # Inspect GET /api/invoices for all 3 records
    by_id = {row["id"]: row for row in client.get("/api/invoices").json()}

    rec_a = by_id[inv_a_id]
    assert rec_a["ocr_status"] == "completed"
    assert rec_a["extraction_status"] == "completed"
    assert rec_a["indexing_status"] == "failed"
    assert rec_a["overall_status"] == "failed"  # Never falsely completed
    assert rec_a["vendor_name"] == "Broken Index Corp"  # Preserved despite indexing failure
    assert Decimal(str(rec_a["total_amount"])) == Decimal("70000.00")
    assert rec_a["approval_status"] == "needs_approval"
    assert rec_a["email_draft"] is not None

    rec_b = by_id[inv_b_id]
    assert rec_b["invoice_date"] is None  # Never invented
    assert rec_b["missing_fields"] == ["invoice_date"]
    assert rec_b["review_required"] is True
    assert rec_b["overall_status"] == "needs_review"

    rec_c = by_id[inv_c_id]
    assert rec_c["ocr_status"] == "completed"
    assert rec_c["extraction_status"] == "completed"
    assert rec_c["indexing_status"] == "completed"
    assert rec_c["overall_status"] == "completed"
    assert rec_c["approval_status"] == "needs_approval"

    # Healthy invoice C is still searchable despite Invoice A's failure
    ask_c = client.post("/api/ask", json={"question": "What are the Acme payment terms?"})
    assert ask_c.status_code == 200
    assert ask_c.json()["found"] is True
    assert all(s["invoice_id"] != inv_a_id for s in ask_c.json()["sources"])


# ---------------------------------------------------------------------------
# Phase 12 Code-Review Defect Regression Tests
# ---------------------------------------------------------------------------


def test_review_fix_reupload_allowed_after_previous_failed_upload(isolated_system):
    client = isolated_system["client"]
    hooks = isolated_system["hooks"]

    # First upload fails at extraction
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Failed",
        extracted_data=None,
        missing_fields=["vendor_name", "invoice_number", "invoice_date", "total_amount", "currency"],
        review_required=True,
        error_code="rate_limit_exceeded",
        error_message="Temporary rate limit",
    )
    pdf_bytes = _make_pdf_bytes(["Acme Cloud Services\nInvoice #RETRY-1\nTotal INR 60,000"])
    first = client.post("/api/invoices/upload", files={"file": ("retry.pdf", pdf_bytes, "application/pdf")})
    assert first.status_code == 202

    # Second upload of the exact same file after transient failure MUST succeed (not 409)
    hooks["extraction_runner"] = lambda _txt: ExtractionResult(
        status="Completed",
        extracted_data=ExtractedInvoiceData(
            vendor_name="Acme Cloud Services",
            invoice_number="RETRY-1",
            invoice_date=date(2026, 11, 29),
            total_amount=Decimal("60000.00"),
            currency="INR",
        ),
        missing_fields=[],
        review_required=False,
        model_used="openai/gpt-oss-20b",
    )
    second = client.post("/api/invoices/upload", files={"file": ("retry.pdf", pdf_bytes, "application/pdf")})
    assert second.status_code == 202
    assert second.json()["invoice_id"] != first.json()["invoice_id"]

    # Third upload of the now-completed file MUST be rejected as duplicate (409)
    third = client.post("/api/invoices/upload", files={"file": ("retry.pdf", pdf_bytes, "application/pdf")})
    assert third.status_code == 409


def test_review_fix_citation_fallback_only_cites_top_chunk_and_caps_n_results(isolated_system):
    from app.services.rag_service import (
        RetrievedChunk,
        _build_verified_citations,
        _classify_deterministic_intent,
        retrieve_relevant_chunks,
    )

    # 1. Single-vendor average question must NOT be intercepted as global DB average
    assert _classify_deterministic_intent("What is the average invoice amount?") == "average_amount"
    assert _classify_deterministic_intent("What is the average item cost for Acme?") is None

    # 2. Citation fallback when LLM omits cited_sources cites only the highest-ranked chunk
    chunks = [
        RetrievedChunk("c1", "Acme payment terms Net30", 1, "acme.pdf", 1, 0, 0.1, 0.9),
        RetrievedChunk("c2", "Horizon payment terms Net15", 2, "horizon.pdf", 1, 0, 0.5, 0.5),
    ]
    cites = _build_verified_citations(chunks, cited_indices=[])
    assert len(cites) == 1
    assert cites[0].invoice_id == 1
    assert cites[0].file_name == "acme.pdf"

    # 3. Retrieval caps n_results to eligible indexed subset when Chroma has more stale chunks
    chroma_dir = isolated_system["chroma_dir"]
    col_name = "stale_cap_test"
    embedder = isolated_system["embedder"]
    for stale_id in range(100, 105):
        index_invoice(
            invoice_id=stale_id,
            file_name=f"stale_{stale_id}.pdf",
            raw_ocr_text="Acme Cloud Hosting Invoice Net30",
            model=embedder,
            persist_directory=chroma_dir,
            collection_name=col_name,
        )
    index_invoice(
        invoice_id=200,
        file_name="indexed_only.pdf",
        raw_ocr_text="Acme Cloud Hosting Invoice Net30",
        model=embedder,
        persist_directory=chroma_dir,
        collection_name=col_name,
    )

    found = retrieve_relevant_chunks(
        "Acme Net30",
        indexed_invoice_ids=[200],
        top_k=4,
        persist_directory=chroma_dir,
        collection_name=col_name,
        embedding_model=embedder,
    )
    assert len(found) == 1
    assert found[0].invoice_id == 200
    assert found[0].file_name == "indexed_only.pdf"

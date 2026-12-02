"""Integration tests for Phase 8 FastAPI endpoints, background tasks, and CORS."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database import (
    create_db_engine,
    create_session_factory,
    get_db,
    init_db,
)
from app.main import app
from app.schemas.invoice import ExtractedInvoiceData, ExtractionResult
from app.services.embedding_service import index_invoice, reset_chroma_cache
from app.services.rag_service import NOT_FOUND_MESSAGE, answer_question
from app.services.workflow_service import run_invoice_workflow


# ---------------------------------------------------------------------------
# Helpers & Isolated API Fixture
# ---------------------------------------------------------------------------


class FastKeywordEmbedder:
    VOCAB = ("acme", "cloud", "payment", "net30", "mumbai", "gst", "invoice", "horizon")

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vec = [1.0 if tok in lowered else 0.0 for tok in self.VOCAB]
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


def _make_mock_groq(content: str):
    client = MagicMock()
    choice = SimpleNamespace(message=SimpleNamespace(content=content))
    client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


@pytest.fixture()
def api_env(tmp_path, monkeypatch):
    """Provide an isolated FastAPI TestClient backed by temp SQLite, uploads, and ChromaDB."""
    reset_chroma_cache()
    db_file = tmp_path / "api_test.db"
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

    embedder = FastKeywordEmbedder()

    # Wire routes' background task & ask service to isolated DB/Chroma + mocked embedder/Groq
    state = {
        "extraction_result": ExtractionResult(
            status="Completed",
            extracted_data=ExtractedInvoiceData(
                vendor_name="Acme Cloud Services",
                invoice_number="INV-2026-501",
                invoice_date=date(2026, 11, 22),
                total_amount=Decimal("64000.00"),
                currency="INR",
            ),
            missing_fields=[],
            review_required=False,
            validation_errors=[],
            model_used="openai/gpt-oss-20b",
        ),
        "rag_groq_client": _make_mock_groq(
            json.dumps(
                {
                    "found": True,
                    "answer": "Acme Cloud Services has Net30 payment terms.",
                    "cited_sources": [1],
                }
            )
        ),
    }

    def test_background_workflow(invoice_id: int):
        return run_invoice_workflow(
            invoice_id,
            session_factory=SessionFactory,
            extraction_runner=lambda _ocr_text: state["extraction_result"],
            indexing_runner=lambda **kw: index_invoice(
                **kw,
                model=embedder,
                persist_directory=chroma_dir,
                collection_name="api_test_collection",
            ),
        )

    def test_answer_question(db, question: str):
        return answer_question(
            db,
            question,
            persist_directory=chroma_dir,
            collection_name="api_test_collection",
            embedding_model=embedder,
            groq_client=state["rag_groq_client"],
            model="openai/gpt-oss-20b",
        )

    monkeypatch.setattr("app.api.routes._schedule_invoice_workflow", test_background_workflow)
    monkeypatch.setattr("app.api.routes.answer_question", test_answer_question)

    try:
        with TestClient(app) as client:
            yield client, state, SessionFactory
    finally:
        app.dependency_overrides.clear()
        reset_chroma_cache()
        test_engine.dispose()


# ---------------------------------------------------------------------------
# 1 & 4. Valid Upload (202), Background Processing & Listing (GET /api/invoices)
# ---------------------------------------------------------------------------


def test_valid_upload_returns_202_runs_background_workflow_and_lists_invoice(api_env):
    client, _, _ = api_env
    pdf_bytes = _make_pdf_bytes(
        [
            "Acme Cloud Services\nInvoice #INV-2026-501\nPayment Terms: Net30\nTotal: INR 64,000.00"
        ]
    )

    upload_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("acme_bill.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 202
    upload_data = upload_resp.json()
    assert upload_data["invoice_id"] >= 1
    assert upload_data["file_name"] == "acme_bill.pdf"
    assert upload_data["overall_status"] == "processing"
    assert upload_data["ocr_status"] == "pending"

    # Duplicate upload rejected cleanly with 409
    dup_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("acme_bill_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 409

    # TestClient executes FastAPI BackgroundTasks before returning; verify persisted state
    list_resp = client.get("/api/invoices")
    assert list_resp.status_code == 200
    invoices = list_resp.json()
    assert len(invoices) == 1

    record = invoices[0]
    assert record["id"] == upload_data["invoice_id"]
    assert record["file_name"] == "acme_bill.pdf"
    assert record["vendor_name"] == "Acme Cloud Services"
    assert record["invoice_number"] == "INV-2026-501"
    assert record["invoice_date"] == "2026-11-22"
    assert Decimal(str(record["total_amount"])) == Decimal("64000.00")
    assert record["currency"] == "INR"
    assert record["missing_fields"] == []
    assert record["review_required"] is False
    assert record["ocr_status"] == "completed"
    assert record["extraction_status"] == "completed"
    assert record["indexing_status"] == "completed"
    assert record["overall_status"] == "completed"
    assert record["approval_status"] == "needs_approval"
    assert record["email_draft"] is not None
    assert "64,000.00" in record["email_draft"]
    assert record["created_at"] is not None


# ---------------------------------------------------------------------------
# 2 & 3. Invalid & Oversized Uploads (400, 413, 415)
# ---------------------------------------------------------------------------


def test_invalid_uploads_return_meaningful_http_errors(api_env):
    client, _, _ = api_env

    # Unsupported extension -> 415
    txt_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert txt_resp.status_code == 415

    # Mismatched content-type -> 415
    valid_pdf = _make_pdf_bytes(["Invoice #1 Total INR 1000"])
    bad_ct_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("invoice.pdf", valid_pdf, "text/plain")},
    )
    assert bad_ct_resp.status_code == 415

    # Empty file -> 400
    empty_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_resp.status_code == 400

    # Corrupt PDF -> 400
    corrupt_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("corrupt.pdf", b"%PDF-1.7 corrupted bytes", "application/pdf")},
    )
    assert corrupt_resp.status_code == 400

    # Too many pages (11 > default 10) -> 400
    eleven_page_pdf = _make_pdf_bytes([f"Page {i} content" for i in range(1, 12)])
    page_limit_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("too_long.pdf", eleven_page_pdf, "application/pdf")},
    )
    assert page_limit_resp.status_code == 400
    assert "pages" in page_limit_resp.json()["detail"].lower()


def test_oversized_upload_returns_413(api_env, monkeypatch):
    client, _, _ = api_env
    monkeypatch.setattr(settings, "max_file_size_mb", 1)

    oversized_bytes = b"%PDF-1.7\n" + (b"x" * (1 * 1024 * 1024 + 1024))
    resp = client.post(
        "/api/invoices/upload",
        files={"file": ("huge.pdf", oversized_bytes, "application/pdf")},
    )
    assert resp.status_code == 413
    assert "1 mb" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# 5, 6, 7. POST /api/ask (Empty 422, Valid RAG & Deterministic, Unsupported)
# ---------------------------------------------------------------------------


def test_empty_and_overlong_questions_return_422(api_env):
    client, _, _ = api_env

    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "   \n  "}).status_code == 422
    assert client.post("/api/ask", json={}).status_code == 422
    assert client.post("/api/ask", json={"question": "a" * 1001}).status_code == 422


def test_valid_rag_deterministic_and_unsupported_questions(api_env):
    client, _, _ = api_env
    pdf_bytes = _make_pdf_bytes(
        [
            "Acme Cloud Services\nInvoice #INV-2026-501\nPayment Terms: Net30\nTotal: INR 64,000.00"
        ]
    )
    upload_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("acme_terms.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 202
    invoice_id = upload_resp.json()["invoice_id"]

    # Grounded RAG question with citations
    ask_resp = client.post("/api/ask", json={"question": "What are the payment terms for Acme?"})
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["found"] is True
    assert "Net30" in ask_data["answer"]
    assert len(ask_data["sources"]) == 1
    assert ask_data["sources"][0]["invoice_id"] == invoice_id
    assert ask_data["sources"][0]["file_name"] == "acme_terms.pdf"
    assert ask_data["sources"][0]["page_number"] == 1

    # Deterministic DB count question
    count_resp = client.post("/api/ask", json={"question": "How many invoices are uploaded?"})
    assert count_resp.status_code == 200
    assert count_resp.json()["found"] is True
    assert "1 uploaded invoice" in count_resp.json()["answer"]

    # Unsupported question -> exact not-found fallback
    unsupported_resp = client.post(
        "/api/ask", json={"question": "What is the office Wi-Fi password?"}
    )
    assert unsupported_resp.status_code == 200
    unsupported_data = unsupported_resp.json()
    assert unsupported_data["found"] is False
    assert unsupported_data["answer"] == NOT_FOUND_MESSAGE
    assert unsupported_data["sources"] == []


# ---------------------------------------------------------------------------
# 8. Workflow Failure Persistence & Contract / CORS Checks
# ---------------------------------------------------------------------------


def test_workflow_failure_persists_partial_stages_without_crashing_api(api_env):
    client, state, _ = api_env
    state["extraction_result"] = ExtractionResult(
        status="Failed",
        extracted_data=None,
        missing_fields=["vendor_name", "invoice_number", "invoice_date", "total_amount", "currency"],
        review_required=True,
        error_code="rate_limit_exceeded",
        error_message="Groq API rate limit exceeded.",
    )

    pdf_bytes = _make_pdf_bytes(["Horizon Freight Invoice Total INR 30,000"])
    upload_resp = client.post(
        "/api/invoices/upload",
        files={"file": ("horizon_fail.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 202

    list_resp = client.get("/api/invoices")
    assert list_resp.status_code == 200
    records = list_resp.json()
    assert len(records) == 1
    rec = records[0]
    assert rec["ocr_status"] == "completed"
    assert rec["extraction_status"] == "failed"
    assert rec["indexing_status"] == "pending"
    assert rec["overall_status"] == "failed"
    assert rec["review_required"] is True
    assert "rate limit" in (rec["error_message"] or "").lower()


def test_openapi_exposes_exact_three_api_endpoints_and_cors_is_scoped(api_env):
    client, _, _ = api_env

    schema = client.get("/openapi.json").json()
    api_paths = sorted(path for path in schema["paths"] if path.startswith("/api"))
    assert api_paths == [
        "/api/ask",
        "/api/invoices",
        "/api/invoices/upload",
    ]

    # Allowed Vite dev origin gets CORS header
    allowed = client.options(
        "/api/invoices",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # Unlisted origin does NOT get access-control-allow-origin
    disallowed = client.options(
        "/api/invoices",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in disallowed.headers

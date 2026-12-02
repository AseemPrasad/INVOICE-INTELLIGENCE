"""Unit and integration tests for Phase 7 grounded RAG Q&A, citations, and DB analytics."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from app.database import (
    ApprovalStatus,
    OverallStatus,
    StageStatus,
    create_db_engine,
    create_invoice,
    create_session_factory,
    init_db,
    update_approval_info,
    update_extracted_fields,
    update_ocr_result,
    update_stage_statuses,
)
from app.services.embedding_service import (
    EmbeddingModelInitError,
    index_invoice,
    reset_chroma_cache,
)
from app.services.rag_service import (
    NOT_FOUND_MESSAGE,
    answer_question,
)


# ---------------------------------------------------------------------------
# Deterministic Bag-of-Keywords Embedder & Fixtures
# ---------------------------------------------------------------------------


class SemanticKeywordEmbedder:
    """Fast deterministic embedder where shared vocabulary yields high cosine similarity."""

    VOCAB = (
        "acme",
        "cloud",
        "hosting",
        "gst",
        "tax",
        "horizon",
        "freight",
        "logistics",
        "payment",
        "terms",
        "net30",
        "warranty",
        "due",
        "address",
        "mumbai",
        "invoice",
    )

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [1.0 if token in lowered else 0.0 for token in self.VOCAB]
            # Orthogonal fallback axis for completely unrelated text
            if sum(vec) == 0.0:
                vec.append(1.0)
            else:
                vec.append(0.0)
            if normalize_embeddings:
                norm = sum(v * v for v in vec) ** 0.5
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _make_mock_groq(content: str | None = None, *, side_effect: Exception | None = None):
    client = MagicMock()
    if side_effect is not None:
        client.chat.completions.create.side_effect = side_effect
    else:
        choice = SimpleNamespace(message=SimpleNamespace(content=content))
        client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


def _make_httpx_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req, json={"error": {"message": "err"}})


@pytest.fixture()
def rag_env(tmp_path):
    """Isolated SQLite DB + isolated persistent ChromaDB directory per test."""
    reset_chroma_cache()
    db_file = tmp_path / "test_rag.db"
    chroma_dir = tmp_path / "chroma_rag"
    test_engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(test_engine)
    SessionFactory = create_session_factory(test_engine)
    try:
        yield SessionFactory, chroma_dir, tmp_path
    finally:
        reset_chroma_cache()
        test_engine.dispose()


def _seed_invoice(
    db,
    tmp_path,
    chroma_dir,
    embedder,
    *,
    file_name: str,
    vendor_name: str | None,
    invoice_number: str | None,
    total_amount: Decimal | None,
    currency: str | None,
    pages: list[dict],
    indexed: bool = True,
    approval_status: ApprovalStatus = ApprovalStatus.NO_APPROVAL_REQUIRED,
):
    pdf_path = tmp_path / file_name
    pdf_path.write_bytes(f"%PDF-1.7 {file_name}".encode("utf-8"))
    inv = create_invoice(db, file_name=file_name, stored_file_path=pdf_path)

    full_text = "\n\n".join(p["normalized_text"] for p in pages)
    update_ocr_result(
        db,
        inv.id,
        ocr_status=StageStatus.COMPLETED,
        raw_ocr_text=full_text,
        ocr_pages_json=json.dumps(pages),
    )
    update_extracted_fields(
        db,
        inv.id,
        extraction_status=StageStatus.COMPLETED,
        vendor_name=vendor_name,
        invoice_number=invoice_number,
        invoice_date=date(2026, 11, 18),
        total_amount=total_amount,
        currency=currency,
        missing_fields=[] if total_amount is not None and currency is not None else ["total_amount"],
        review_required=(total_amount is None or currency is None),
    )
    update_approval_info(db, inv.id, approval_status=approval_status)

    if indexed:
        outcome = index_invoice(
            invoice_id=inv.id,
            file_name=file_name,
            pages=pages,
            model=embedder,
            persist_directory=chroma_dir,
            collection_name="test_rag_collection",
        )
        assert outcome.persisted is True
        update_stage_statuses(
            db,
            inv.id,
            indexing_status=StageStatus.COMPLETED,
            overall_status=OverallStatus.COMPLETED,
        )
    else:
        update_stage_statuses(
            db,
            inv.id,
            indexing_status=StageStatus.FAILED,
            overall_status=OverallStatus.FAILED,
            error_message="ChromaDB failed",
        )

    return inv


# ---------------------------------------------------------------------------
# 1, 5, 6. Relevant Question, Grounded Groq Synthesis & Citation Integrity
# ---------------------------------------------------------------------------


def test_relevant_question_returns_grounded_answer_with_verified_citations(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()

    with SessionFactory() as db:
        inv1 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="acme_cloud.pdf",
            vendor_name="Acme Cloud Services",
            invoice_number="INV-101",
            total_amount=Decimal("59000.00"),
            currency="INR",
            pages=[
                {
                    "page_number": 1,
                    "normalized_text": "Acme Cloud Hosting Invoice INV-101\nGST Tax 18%",
                },
                {
                    "page_number": 2,
                    "normalized_text": "Acme Payment Terms: Net30 due within 30 days in Mumbai.",
                },
            ],
            approval_status=ApprovalStatus.NEEDS_APPROVAL,
        )

        mock_groq = _make_mock_groq(
            json.dumps(
                {
                    "found": True,
                    "answer": "Acme Cloud Services specifies Net30 payment terms (due within 30 days).",
                    "cited_sources": [1],
                }
            )
        )

        resp = answer_question(
            db,
            "What are the payment terms for Acme?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
        )

        assert resp.found is True
        assert "Net30" in resp.answer
        assert len(resp.sources) == 1
        assert resp.sources[0].invoice_id == inv1.id
        assert resp.sources[0].file_name == "acme_cloud.pdf"
        assert resp.sources[0].page_number == 2

        # Verify Groq prompt contained only question + retrieved evidence
        mock_groq.chat.completions.create.assert_called_once()
        kwargs = mock_groq.chat.completions.create.call_args.kwargs
        assert kwargs["temperature"] == 0
        assert kwargs["response_format"] == {"type": "json_object"}
        assert "acme_cloud.pdf" in kwargs["messages"][1]["content"]


def test_citation_integrity_ignores_invalid_llm_source_indices(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()

    with SessionFactory() as db:
        inv = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="horizon_freight.pdf",
            vendor_name="Horizon Logistics",
            invoice_number="HL-9",
            total_amount=Decimal("25000.00"),
            currency="INR",
            pages=[{"page_number": 3, "normalized_text": "Horizon Freight Logistics Mumbai shipment."}],
        )

        # LLM returns an out-of-range bogus index [99]; service must still cite real retrieved metadata
        mock_groq = _make_mock_groq(
            json.dumps(
                {
                    "found": True,
                    "answer": "Horizon Logistics handled the Mumbai freight shipment.",
                    "cited_sources": [99],
                }
            )
        )

        resp = answer_question(
            db,
            "Who handled the Horizon freight shipment?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
        )

        assert resp.found is True
        assert len(resp.sources) == 1
        assert resp.sources[0].invoice_id == inv.id
        assert resp.sources[0].file_name == "horizon_freight.pdf"
        assert resp.sources[0].page_number == 3


# ---------------------------------------------------------------------------
# 2. Unsupported Question (Low Relevance Short-Circuit & LLM Not-Found)
# ---------------------------------------------------------------------------


def test_unsupported_question_below_threshold_short_circuits_without_calling_groq(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()

    with SessionFactory() as db:
        _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="acme.pdf",
            vendor_name="Acme",
            invoice_number="INV-1",
            total_amount=Decimal("10000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Acme Cloud Hosting Invoice Mumbai"}],
        )

        mock_groq = _make_mock_groq("{}")

        resp = answer_question(
            db,
            "What is the CEO's favorite pizza topping?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
        )

        assert resp.found is False
        assert resp.answer == NOT_FOUND_MESSAGE
        assert resp.sources == []
        mock_groq.chat.completions.create.assert_not_called()


def test_llm_reports_insufficient_evidence_returns_standard_not_found(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()

    with SessionFactory() as db:
        _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="acme.pdf",
            vendor_name="Acme",
            invoice_number="INV-1",
            total_amount=Decimal("10000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Acme Cloud Hosting Warranty info omitted"}],
        )

        mock_groq = _make_mock_groq(
            json.dumps(
                {
                    "found": False,
                    "answer": NOT_FOUND_MESSAGE,
                    "cited_sources": [],
                }
            )
        )

        resp = answer_question(
            db,
            "How many years is the Acme warranty?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
        )

        assert resp.found is False
        assert resp.answer == NOT_FOUND_MESSAGE
        assert resp.sources == []


# ---------------------------------------------------------------------------
# 3. No Indexed Documents & Exclusion of Failed Documents
# ---------------------------------------------------------------------------


def test_no_indexed_documents_returns_not_found_without_calling_groq(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()
    mock_groq = _make_mock_groq("{}")

    with SessionFactory() as db:
        # Empty DB
        resp_empty = answer_question(
            db,
            "What are the payment terms?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
        )
        assert resp_empty.found is False
        assert resp_empty.answer == NOT_FOUND_MESSAGE
        assert resp_empty.sources == []

        # Seed a failed/unindexed invoice only
        _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="failed_doc.pdf",
            vendor_name="Broken Vendor",
            invoice_number="B-1",
            total_amount=Decimal("5000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Acme Payment Terms Net30"}],
            indexed=False,
        )

        resp_failed = answer_question(
            db,
            "What are the payment terms?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=mock_groq,
            model="openai/gpt-oss-20b",
        )
        assert resp_failed.found is False
        assert resp_failed.answer == NOT_FOUND_MESSAGE
        mock_groq.chat.completions.create.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Retrieval, Embedding, Empty Question & Groq Failure Handling
# ---------------------------------------------------------------------------


def test_empty_question_and_retrieval_and_groq_failures_handled_gracefully(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()

    with SessionFactory() as db:
        # Empty question
        empty_resp = answer_question(db, "   ")
        assert empty_resp.found is False
        assert empty_resp.error_code == "empty_question"

        _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="acme.pdf",
            vendor_name="Acme",
            invoice_number="INV-1",
            total_amount=Decimal("10000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Acme Cloud Hosting Invoice"}],
        )

        # ChromaDB unavailable
        broken_collection = MagicMock()
        broken_collection.count.side_effect = RuntimeError("ChromaDB locked")
        chroma_resp = answer_question(
            db,
            "What is on the Acme invoice?",
            collection=broken_collection,
            embedding_model=embedder,
            model="openai/gpt-oss-20b",
        )
        assert chroma_resp.found is False
        assert chroma_resp.error_code == "vector_store_unavailable"

        # Embedding model failure
        broken_embedder = MagicMock()
        broken_embedder.encode.side_effect = EmbeddingModelInitError("Model load failed")
        emb_resp = answer_question(
            db,
            "What is on the Acme invoice?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=broken_embedder,
            model="openai/gpt-oss-20b",
        )
        assert emb_resp.found is False
        assert emb_resp.error_code == "embedding_error"

        # Groq API rate limit failure
        rate_exc = groq.RateLimitError(
            "Too many requests",
            response=_make_httpx_response(429),
            body={"error": {"message": "Too many requests"}},
        )
        groq_err_resp = answer_question(
            db,
            "What is on the Acme cloud invoice?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=_make_mock_groq(side_effect=rate_exc),
            model="openai/gpt-oss-20b",
        )
        assert groq_err_resp.found is False
        assert groq_err_resp.error_code == "rate_limit_exceeded"

        # Malformed LLM JSON answer
        bad_json_resp = answer_question(
            db,
            "What is on the Acme cloud invoice?",
            collection_name="test_rag_collection",
            persist_directory=chroma_dir,
            embedding_model=embedder,
            groq_client=_make_mock_groq("not valid json at all"),
            model="openai/gpt-oss-20b",
        )
        assert bad_json_resp.found is False
        assert bad_json_resp.error_code == "malformed_llm_response"


# ---------------------------------------------------------------------------
# 7, 8, 9. Deterministic Database Count, Exact Decimal Math & Mixed Currencies
# ---------------------------------------------------------------------------


def test_deterministic_database_count_and_approval_queries_skip_groq(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()
    mock_groq = _make_mock_groq("{}")

    with SessionFactory() as db:
        zero_resp = answer_question(db, "How many invoices are uploaded?", groq_client=mock_groq)
        assert zero_resp.found is True
        assert "0 uploaded invoices" in zero_resp.answer
        assert zero_resp.sources == []

        inv1 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="inv1.pdf",
            vendor_name="Vendor A",
            invoice_number="A-1",
            total_amount=Decimal("60000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Vendor A Total INR 60000"}],
            approval_status=ApprovalStatus.NEEDS_APPROVAL,
        )
        inv2 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="inv2.pdf",
            vendor_name="Vendor B",
            invoice_number="B-2",
            total_amount=Decimal("20000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Vendor B Total INR 20000"}],
            approval_status=ApprovalStatus.NO_APPROVAL_REQUIRED,
        )

        count_resp = answer_question(db, "How many invoices are uploaded?", groq_client=mock_groq)
        assert count_resp.found is True
        assert "2 uploaded invoices" in count_resp.answer
        assert {s.invoice_id for s in count_resp.sources} == {inv1.id, inv2.id}

        approval_count = answer_question(
            db, "How many invoices require approval?", groq_client=mock_groq
        )
        assert approval_count.found is True
        assert "1 uploaded invoice requires approval" in approval_count.answer
        assert [s.invoice_id for s in approval_count.sources] == [inv1.id]

        mock_groq.chat.completions.create.assert_not_called()


def test_exact_decimal_total_and_average_calculations_for_single_currency(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()
    mock_groq = _make_mock_groq("{}")

    with SessionFactory() as db:
        inv1 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="a.pdf",
            vendor_name="Alpha",
            invoice_number="A-1",
            total_amount=Decimal("50000.01"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Alpha INR 50000.01"}],
            approval_status=ApprovalStatus.NEEDS_APPROVAL,
        )
        inv2 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="b.pdf",
            vendor_name="Beta",
            invoice_number="B-1",
            total_amount=Decimal("24999.99"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "Beta INR 24999.99"}],
        )

        sum_resp = answer_question(db, "What is the total invoice amount?", groq_client=mock_groq)
        assert sum_resp.found is True
        assert "INR 75,000.00" in sum_resp.answer
        assert {s.invoice_id for s in sum_resp.sources} == {inv1.id, inv2.id}

        avg_resp = answer_question(db, "What is the average invoice amount?", groq_client=mock_groq)
        assert avg_resp.found is True
        assert "INR 37,500.00" in avg_resp.answer
        assert {s.invoice_id for s in avg_resp.sources} == {inv1.id, inv2.id}

        mock_groq.chat.completions.create.assert_not_called()


def test_mixed_currency_totals_and_averages_reported_separately_never_combined(rag_env):
    SessionFactory, chroma_dir, tmp_path = rag_env
    embedder = SemanticKeywordEmbedder()
    mock_groq = _make_mock_groq("{}")

    with SessionFactory() as db:
        inv_inr_1 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="inr1.pdf",
            vendor_name="Indian Vendor 1",
            invoice_number="IN-1",
            total_amount=Decimal("60000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "INR 60000"}],
        )
        inv_inr_2 = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="inr2.pdf",
            vendor_name="Indian Vendor 2",
            invoice_number="IN-2",
            total_amount=Decimal("40000.00"),
            currency="INR",
            pages=[{"page_number": 1, "normalized_text": "INR 40000"}],
        )
        inv_usd = _seed_invoice(
            db,
            tmp_path,
            chroma_dir,
            embedder,
            file_name="usd1.pdf",
            vendor_name="US SaaS",
            invoice_number="US-1",
            total_amount=Decimal("1500.00"),
            currency="USD",
            pages=[{"page_number": 1, "normalized_text": "USD 1500"}],
            approval_status=ApprovalStatus.NEEDS_REVIEW,
        )

        sum_resp = answer_question(db, "What is the total invoice amount?", groq_client=mock_groq)
        assert sum_resp.found is True
        assert "multiple currencies" in sum_resp.answer.lower()
        assert "INR: 100,000.00" in sum_resp.answer
        assert "USD: 1,500.00" in sum_resp.answer
        # Must NEVER erroneously sum 100000 + 1500 = 101500
        assert "101,500" not in sum_resp.answer
        assert {s.invoice_id for s in sum_resp.sources} == {inv_inr_1.id, inv_inr_2.id, inv_usd.id}

        avg_resp = answer_question(db, "What is the average invoice amount?", groq_client=mock_groq)
        assert avg_resp.found is True
        assert "multiple currencies" in avg_resp.answer.lower()
        assert "INR: 50,000.00" in avg_resp.answer
        assert "USD: 1,500.00" in avg_resp.answer

        mock_groq.chat.completions.create.assert_not_called()

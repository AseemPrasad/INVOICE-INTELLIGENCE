"""Unit and persistent-ChromaDB integration tests for Phase 6 embedding and indexing service."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from app.database import (
    StageStatus,
    create_db_engine,
    create_invoice,
    create_session_factory,
    get_invoice_by_id,
    init_db,
    update_extracted_fields,
    update_ocr_result,
)
from app.services.embedding_service import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
    EmbeddingModelInitError,
    EmbeddingServiceError,
    build_chunk_id,
    chunk_invoice_pages,
    chunk_text,
    embed_query,
    embed_texts,
    estimate_token_count,
    get_chroma_collection,
    get_embedding_model,
    index_invoice,
    index_invoice_from_db,
    reset_chroma_cache,
    reset_embedding_model_cache,
)


class DeterministicFakeEmbedder:
    """Fast local deterministic embedder for unit tests (avoids network/model download)."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.call_count = 0

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        self.call_count += 1
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [float(digest[i % len(digest)]) / 255.0 + 0.01 for i in range(self.dim)]
            if normalize_embeddings:
                norm = sum(v * v for v in raw) ** 0.5
                raw = [v / norm for v in raw]
            vectors.append(raw)
        return vectors


@pytest.fixture(autouse=True)
def _clean_caches():
    reset_embedding_model_cache()
    reset_chroma_cache()
    yield
    reset_embedding_model_cache()
    reset_chroma_cache()


# ---------------------------------------------------------------------------
# 1 & 2. Text Chunking & Overlap
# ---------------------------------------------------------------------------


def test_short_text_remains_single_chunk():
    text = "ACME CORP\nInvoice #INV-2026-01\nDate: 2026-11-18\nTotal: INR 55,000.00"
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_text_splits_into_overlapping_chunks():
    # Build ~1200 approximate tokens across 60 distinct invoice line items.
    lines = [
        f"Item {i:02d}: Cloud Compute Cluster Node {i} Qty 10 Rate INR 500.00 Amount INR 5000.00"
        for i in range(1, 61)
    ]
    long_text = "\n".join(lines)
    assert estimate_token_count(long_text) > DEFAULT_CHUNK_SIZE_TOKENS

    chunks = chunk_text(
        long_text,
        chunk_size_tokens=DEFAULT_CHUNK_SIZE_TOKENS,
        overlap_tokens=DEFAULT_CHUNK_OVERLAP_TOKENS,
    )
    assert len(chunks) >= 2

    # Verify overlap: last line of chunk[0] appears at the beginning of chunk[1]
    first_lines = chunks[0].split("\n")
    second_lines = chunks[1].split("\n")
    overlap_lines = [line for line in first_lines if line in second_lines]
    assert len(overlap_lines) >= 2
    assert second_lines[0] == overlap_lines[0]

    # Verify approximate token ceiling is respected
    for chunk in chunks:
        assert estimate_token_count(chunk) <= DEFAULT_CHUNK_SIZE_TOKENS + 25


def test_oversized_single_line_splits_with_word_overlap():
    one_long_line = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_text(one_long_line, chunk_size_tokens=60, overlap_tokens=10)
    assert len(chunks) >= 4
    first_words = chunks[0].split()
    second_words = chunks[1].split()
    assert any(w in second_words[:15] for w in first_words[-12:])


def test_chunk_text_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size_tokens=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size_tokens=100, overlap_tokens=100)


# ---------------------------------------------------------------------------
# 3 & 4. Metadata Preservation & Deterministic Chunk IDs
# ---------------------------------------------------------------------------


def test_page_aware_chunking_preserves_metadata_and_deterministic_ids():
    pages = [
        {"page_number": 1, "normalized_text": "Page 1 Header: Acme Cloud Services Invoice INV-101"},
        {"page_number": 2, "normalized_text": "Page 2 Summary: Grand Total INR 75,000.00"},
    ]
    chunks_first = chunk_invoice_pages(
        invoice_id=42,
        file_name="acme_multi.pdf",
        pages=pages,
    )
    chunks_second = chunk_invoice_pages(
        invoice_id=42,
        file_name="acme_multi.pdf",
        pages=pages,
    )

    assert len(chunks_first) == 2
    assert [c.chunk_id for c in chunks_first] == ["invoice_42_chunk_0", "invoice_42_chunk_1"]
    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]
    assert build_chunk_id(42, 0) == "invoice_42_chunk_0"

    assert chunks_first[0].to_metadata() == {
        "invoice_id": 42,
        "file_name": "acme_multi.pdf",
        "page_number": 1,
        "chunk_index": 0,
    }
    assert chunks_first[1].to_metadata() == {
        "invoice_id": 42,
        "file_name": "acme_multi.pdf",
        "page_number": 2,
        "chunk_index": 1,
    }


# ---------------------------------------------------------------------------
# 5, 6, 7. Persistent ChromaDB Indexing, Retry Deduplication & Restart Persistence
# ---------------------------------------------------------------------------


def test_successful_indexing_duplicate_prevention_and_persistence_across_restart(tmp_path):
    chroma_dir = tmp_path / "chroma_db"
    embedder = DeterministicFakeEmbedder()
    pages = [
        {"page_number": 1, "normalized_text": "Vendor: Horizon Logistics\nInvoice #HL-2026-09"},
        {"page_number": 2, "normalized_text": "Freight Charges\nGrand Total: INR 65,000.00"},
    ]

    # First indexing run
    outcome1 = index_invoice(
        invoice_id=7,
        file_name="horizon.pdf",
        pages=pages,
        model=embedder,
        persist_directory=chroma_dir,
        collection_name="test_invoices",
    )
    assert outcome1.persisted is True
    assert outcome1.chunks_indexed == 2
    assert outcome1.chunk_ids == ["invoice_7_chunk_0", "invoice_7_chunk_1"]

    # Retry indexing the exact same invoice -> must NOT create duplicates
    outcome2 = index_invoice(
        invoice_id=7,
        file_name="horizon.pdf",
        pages=pages,
        model=embedder,
        persist_directory=chroma_dir,
        collection_name="test_invoices",
    )
    assert outcome2.persisted is True
    assert outcome2.chunks_indexed == 2

    collection = get_chroma_collection(persist_directory=chroma_dir, collection_name="test_invoices")
    assert collection.count() == 2

    # Retry with fewer chunks (1 page instead of 2) -> stale chunk_1 must be pruned
    outcome3 = index_invoice(
        invoice_id=7,
        file_name="horizon.pdf",
        pages=[pages[0]],
        model=embedder,
        persist_directory=chroma_dir,
        collection_name="test_invoices",
    )
    assert outcome3.persisted is True
    assert outcome3.chunks_indexed == 1
    assert collection.count() == 1

    # Simulate application restart by clearing client cache and reopening from disk
    reset_chroma_cache()
    reopened = get_chroma_collection(persist_directory=chroma_dir, collection_name="test_invoices")
    assert reopened.count() == 1
    stored = reopened.get(ids=["invoice_7_chunk_0"], include=["documents", "metadatas"])
    assert stored["ids"] == ["invoice_7_chunk_0"]
    assert "Horizon Logistics" in stored["documents"][0]
    assert stored["metadatas"][0] == {
        "invoice_id": 7,
        "file_name": "horizon.pdf",
        "page_number": 1,
        "chunk_index": 0,
    }


# ---------------------------------------------------------------------------
# 8. Indexing Failure Handling & SQLite Preservation
# ---------------------------------------------------------------------------


def test_indexing_failure_handling_preserves_relational_record(tmp_path):
    db_file = tmp_path / "test_idx.db"
    test_engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(test_engine)
    SessionFactory = create_session_factory(test_engine)

    sample_pdf = tmp_path / "inv.pdf"
    sample_pdf.write_bytes(b"%PDF-1.7 sample bytes")

    try:
        with SessionFactory() as db:
            inv = create_invoice(db, file_name="inv.pdf", stored_file_path=sample_pdf)
            update_ocr_result(
                db,
                inv.id,
                ocr_status=StageStatus.COMPLETED,
                raw_ocr_text="Vendor: Nova\nTotal INR 42,000.00",
                ocr_pages_json=json.dumps([{"page_number": 1, "normalized_text": "Vendor: Nova\nTotal INR 42,000.00"}]),
            )
            update_extracted_fields(
                db,
                inv.id,
                extraction_status=StageStatus.COMPLETED,
                vendor_name="Nova",
                invoice_number="NV-1",
                invoice_date=date(2026, 11, 20),
                total_amount=Decimal("42000.00"),
                currency="INR",
                missing_fields=[],
                review_required=False,
            )

            failing_collection = MagicMock()
            failing_collection.upsert.side_effect = RuntimeError("Disk full during Chroma upsert")

            outcome = index_invoice_from_db(
                db,
                inv.id,
                collection=failing_collection,
                model=DeterministicFakeEmbedder(),
            )
            assert outcome.persisted is False
            assert "disk full" in (outcome.error_message or "").lower()

            reloaded = get_invoice_by_id(db, inv.id)
            assert reloaded is not None
            assert reloaded.indexing_status == "failed"
            assert reloaded.overall_status == "failed"
            # Earlier OCR & extracted data preserved intact
            assert reloaded.ocr_status == "completed"
            assert reloaded.extraction_status == "completed"
            assert reloaded.raw_ocr_text == "Vendor: Nova\nTotal INR 42,000.00"
            assert reloaded.vendor_name == "Nova"
            assert reloaded.total_amount == Decimal("42000.00")

            # Safe retry once ChromaDB recovers
            chroma_dir = tmp_path / "chroma_recovered"
            retry_outcome = index_invoice_from_db(
                db,
                inv.id,
                model=DeterministicFakeEmbedder(),
                persist_directory=chroma_dir,
            )
            assert retry_outcome.persisted is True
            recovered = get_invoice_by_id(db, inv.id)
            assert recovered is not None
            assert recovered.indexing_status == "completed"
            assert recovered.overall_status == "completed"
    finally:
        test_engine.dispose()


def test_unconfirmed_chroma_persistence_fails_indexing():
    fake_collection = MagicMock()
    fake_collection.get.return_value = {"ids": []}  # Pretends upsert didn't persist

    outcome = index_invoice(
        invoice_id=9,
        file_name="unconfirmed.pdf",
        raw_ocr_text="Vendor: Ghost Corp\nTotal INR 10,000",
        collection=fake_collection,
        model=DeterministicFakeEmbedder(),
    )

    assert outcome.persisted is False
    assert "confirmation failed" in (outcome.error_message or "").lower()


def test_empty_ocr_text_fails_indexing_without_touching_chroma():
    fake_collection = MagicMock()
    outcome = index_invoice(
        invoice_id=10,
        file_name="empty.pdf",
        raw_ocr_text="   \n  ",
        collection=fake_collection,
        model=DeterministicFakeEmbedder(),
    )
    assert outcome.persisted is False
    fake_collection.upsert.assert_not_called()


# ---------------------------------------------------------------------------
# Singleton Model Loading & Query Embedding Reuse (Steps 1 & 6)
# ---------------------------------------------------------------------------


def test_singleton_embedding_model_loaded_once_and_reused_for_queries():
    fake_instance = DeterministicFakeEmbedder(dim=8)

    with patch("sentence_transformers.SentenceTransformer", return_value=fake_instance) as mock_ctor:
        m1 = get_embedding_model("all-MiniLM-L6-v2")
        m2 = get_embedding_model("all-MiniLM-L6-v2")
        doc_vecs = embed_texts(["Invoice from Acme for INR 50,000"])
        query_vec = embed_query("What is the Acme invoice total?")

    assert m1 is m2
    assert mock_ctor.call_count == 1
    assert len(doc_vecs) == 1 and len(doc_vecs[0]) == 8
    assert len(query_vec) == 8


def test_embedding_model_init_failure_raises_clear_error():
    with patch(
        "sentence_transformers.SentenceTransformer",
        side_effect=OSError("Model cache unavailable"),
    ):
        with pytest.raises(EmbeddingModelInitError) as exc_info:
            get_embedding_model("all-MiniLM-L6-v2")
    assert "all-MiniLM-L6-v2" in str(exc_info.value)


def test_embed_query_rejects_blank_question():
    with pytest.raises(EmbeddingServiceError):
        embed_query("   ", model=DeterministicFakeEmbedder())

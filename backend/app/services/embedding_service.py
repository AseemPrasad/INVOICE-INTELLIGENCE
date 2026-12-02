"""Document chunking, local Sentence Transformers embeddings, and persistent ChromaDB indexing.

Design guarantees:
- Loads SentenceTransformer (`all-MiniLM-L6-v2` by default) once in a thread-safe
  singleton and reuses it across indexing and query embedding calls.
- Persists vector data locally in `backend/chroma_db` via ChromaDB PersistentClient.
- Preserves page boundaries during chunking (~500 tokens per chunk, ~80 tokens overlap)
  and attaches `invoice_id`, `file_name`, `page_number`, and `chunk_index` metadata.
- Uses deterministic chunk IDs (`invoice_{invoice_id}_chunk_{chunk_index}`) with
  idempotent upsert + stale-chunk pruning so retries never create duplicates.
- Explicitly verifies persistence in ChromaDB before reporting success.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import OverallStatus, StageStatus
from app.database.repository import get_invoice_by_id, update_stage_statuses

logger = logging.getLogger(__name__)

# Approximate token-based chunking defaults (Prompt 6 Step 3).
DEFAULT_CHUNK_SIZE_TOKENS = 500
DEFAULT_CHUNK_OVERLAP_TOKENS = 80

# Word + punctuation regex approximating WordPiece/BERT subword tokens without
# requiring network access to download a tokenizer during unit tests.
_TOKEN_UNIT_PATTERN = re.compile(r"\w+|[^\w\s]")


# ---------------------------------------------------------------------------
# Typed Exceptions & Models
# ---------------------------------------------------------------------------


class EmbeddingServiceError(Exception):
    """Base exception for embedding, chunking, and vector store operations."""


class EmbeddingModelInitError(EmbeddingServiceError):
    """Raised when SentenceTransformer fails to load or initialize."""


class VectorStoreError(EmbeddingServiceError):
    """Raised when ChromaDB initialization, persistence, or querying fails."""


@dataclass(frozen=True)
class TextChunk:
    """Single page-aware text chunk ready for embedding and ChromaDB storage."""

    chunk_id: str
    text: str
    invoice_id: int
    file_name: str
    page_number: int
    chunk_index: int

    def to_metadata(self) -> dict[str, int | str]:
        return {
            "invoice_id": int(self.invoice_id),
            "file_name": str(self.file_name),
            "page_number": int(self.page_number),
            "chunk_index": int(self.chunk_index),
        }


@dataclass(frozen=True)
class IndexingOutcome:
    """Confirmed result of indexing an invoice into ChromaDB."""

    persisted: bool
    chunks_indexed: int = 0
    chunk_ids: list[str] = field(default_factory=list)
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Singleton Embedding Model Management (Step 1 & Step 6)
# ---------------------------------------------------------------------------

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Any | None = None
_CACHED_MODEL_NAME: str | None = None


def get_embedding_model(model_name: str | None = None) -> Any:
    """Load the SentenceTransformer embedding model once and reuse the cached instance."""
    global _CACHED_MODEL, _CACHED_MODEL_NAME

    target_name = (model_name or settings.embedding_model_name or "all-MiniLM-L6-v2").strip()
    if not target_name:
        raise EmbeddingModelInitError("Embedding model name must not be empty.")

    if _CACHED_MODEL is not None and _CACHED_MODEL_NAME == target_name:
        return _CACHED_MODEL

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_NAME == target_name:
            return _CACHED_MODEL

        try:
            from sentence_transformers import SentenceTransformer

            try:
                loaded = SentenceTransformer(target_name, local_files_only=True)
            except Exception:
                loaded = SentenceTransformer(target_name)
        except Exception as exc:
            raise EmbeddingModelInitError(
                f"Failed to initialize local SentenceTransformer model '{target_name}'. "
                f"Ensure the model is accessible locally or downloadable on first run. Details: {exc}"
            ) from exc

        _CACHED_MODEL = loaded
        _CACHED_MODEL_NAME = target_name
        return _CACHED_MODEL


def reset_embedding_model_cache() -> None:
    """Clear the cached embedding model instance (primarily for test isolation)."""
    global _CACHED_MODEL, _CACHED_MODEL_NAME
    with _MODEL_LOCK:
        _CACHED_MODEL = None
        _CACHED_MODEL_NAME = None


def _to_float_vectors(raw_embeddings: Any) -> list[list[float]]:
    """Convert numpy arrays / tensors / nested iterables to plain Python float lists."""
    if hasattr(raw_embeddings, "tolist"):
        converted = raw_embeddings.tolist()
    else:
        converted = list(raw_embeddings)

    if not converted:
        return []

    # Handle single 1D vector accidentally returned for a 1-item input.
    if isinstance(converted[0], (int, float)):
        return [[float(x) for x in converted]]

    return [[float(x) for x in vec] for vec in converted]


def embed_texts(
    texts: list[str],
    *,
    model: Any | None = None,
    model_name: str | None = None,
) -> list[list[float]]:
    """Generate normalized local embeddings for a batch of text strings."""
    if not texts:
        return []

    embedder = model if model is not None else get_embedding_model(model_name=model_name)
    try:
        raw = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    except TypeError:
        # Support simplified mock embedders that only accept `encode(texts)`.
        raw = embedder.encode(texts)
    except Exception as exc:
        raise EmbeddingServiceError(f"Failed to generate text embeddings: {exc}") from exc

    vectors = _to_float_vectors(raw)
    if len(vectors) != len(texts):
        raise EmbeddingServiceError(
            f"Embedding count mismatch: expected {len(texts)} vectors, received {len(vectors)}."
        )
    return vectors


def embed_query(
    query: str,
    *,
    model: Any | None = None,
    model_name: str | None = None,
) -> list[float]:
    """Generate a local embedding vector for a natural-language user question."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise EmbeddingServiceError("Query text must not be empty.")
    return embed_texts([cleaned], model=model, model_name=model_name)[0]


# ---------------------------------------------------------------------------
# Persistent Local ChromaDB Management (Step 2)
# ---------------------------------------------------------------------------

_CHROMA_LOCK = threading.Lock()
_CHROMA_CLIENTS: dict[str, Any] = {}


def get_chroma_client(persist_directory: Path | str | None = None) -> Any:
    """Return a cached PersistentClient pointing to the local ChromaDB directory."""
    target_dir = Path(persist_directory) if persist_directory is not None else settings.chroma_db_dir
    resolved = str(target_dir.resolve())

    if resolved in _CHROMA_CLIENTS:
        return _CHROMA_CLIENTS[resolved]

    with _CHROMA_LOCK:
        if resolved in _CHROMA_CLIENTS:
            return _CHROMA_CLIENTS[resolved]

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=resolved)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize persistent ChromaDB at '{resolved}': {exc}"
            ) from exc

        _CHROMA_CLIENTS[resolved] = client
        return client


def get_chroma_collection(
    *,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
) -> Any:
    """Create or reuse the persistent ChromaDB collection for invoice chunks."""
    name = (collection_name or settings.chroma_collection_name or "invoice_chunks").strip()
    if not name:
        raise VectorStoreError("ChromaDB collection name must not be empty.")

    client = get_chroma_client(persist_directory=persist_directory)
    try:
        return client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to access ChromaDB collection '{name}': {exc}"
        ) from exc


def reset_chroma_cache() -> None:
    """Clear cached ChromaDB client instances (primarily for restart/persistence tests)."""
    with _CHROMA_LOCK:
        _CHROMA_CLIENTS.clear()


# ---------------------------------------------------------------------------
# Page-Aware Chunking & Deterministic IDs (Steps 3 & 4)
# ---------------------------------------------------------------------------


def build_chunk_id(invoice_id: int, chunk_index: int) -> str:
    """Return a deterministic chunk ID based strictly on invoice ID and chunk index."""
    return f"invoice_{invoice_id}_chunk_{chunk_index}"


def estimate_token_count(text: str) -> int:
    """Estimate token count using word and punctuation units (approximates WordPiece)."""
    if not text:
        return 0
    return len(_TOKEN_UNIT_PATTERN.findall(text))


def _split_oversized_line(line: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split a single line that exceeds max_tokens along whitespace word boundaries."""
    words = line.split()
    if not words:
        return []

    word_costs = [max(1, estimate_token_count(w)) for w in words]
    pieces: list[str] = []
    start = 0

    while start < len(words):
        end = start
        token_sum = 0
        while end < len(words) and (token_sum + word_costs[end] <= max_tokens or end == start):
            token_sum += word_costs[end]
            end += 1

        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Step back by approximately overlap_tokens words for context continuity.
        if overlap_tokens > 0:
            overlap_sum = 0
            next_start = end
            while next_start > start + 1 and overlap_sum < overlap_tokens:
                next_start -= 1
                overlap_sum += word_costs[next_start]
            start = next_start
        else:
            start = end

    return pieces


def chunk_text(
    text: str,
    *,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """Split a single page's text into overlapping chunks while preserving line structure.

    Strategy:
    - Uses approximate WordPiece token counting (words + punctuation units).
    - Keeps text intact as a single chunk whenever it fits within `chunk_size_tokens`.
    - Otherwise packs complete lines up to `chunk_size_tokens`, carrying trailing lines
      (or trailing words when needed) totaling approximately `overlap_tokens` into the
      next chunk so context is not abruptly cut across boundaries.
    """
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be a positive integer.")
    if overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("overlap_tokens must be >= 0 and strictly less than chunk_size_tokens.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    if estimate_token_count(cleaned) <= chunk_size_tokens:
        return [cleaned]

    # Expand into logical units (lines, splitting only individual lines that exceed limit).
    units: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if estimate_token_count(line) > chunk_size_tokens:
            units.extend(_split_oversized_line(line, chunk_size_tokens, overlap_tokens))
        else:
            units.append(line)

    if not units:
        return []

    unit_costs = [max(1, estimate_token_count(u)) for u in units]
    chunks: list[str] = []
    start = 0

    while start < len(units):
        end = start
        token_sum = 0
        while end < len(units) and (token_sum + unit_costs[end] <= chunk_size_tokens or end == start):
            token_sum += unit_costs[end]
            end += 1

        chunk_body = "\n".join(units[start:end]).strip()
        if chunk_body:
            chunks.append(chunk_body)

        if end >= len(units):
            break

        if overlap_tokens > 0:
            overlap_sum = 0
            next_start = end
            while next_start > start + 1 and overlap_sum < overlap_tokens:
                next_start -= 1
                overlap_sum += unit_costs[next_start]
            start = next_start
        else:
            start = end

    return chunks


def _normalize_page_entries(
    raw_ocr_text: str,
    pages: list[dict[str, Any]] | None,
) -> list[tuple[int, str]]:
    """Extract ordered (page_number, text) pairs from page-level OCR data or fallback text."""
    extracted: list[tuple[int, str]] = []

    if pages:
        for idx, page in enumerate(pages, start=1):
            if not isinstance(page, dict):
                continue
            page_num = int(page.get("page_number") or idx)
            page_text = str(
                page.get("normalized_text")
                or page.get("text")
                or page.get("raw_text")
                or ""
            ).strip()
            if page_text:
                extracted.append((page_num, page_text))

    if not extracted and (raw_ocr_text or "").strip():
        extracted.append((1, raw_ocr_text.strip()))

    return extracted


def chunk_invoice_pages(
    *,
    invoice_id: int,
    file_name: str,
    raw_ocr_text: str = "",
    pages: list[dict[str, Any]] | None = None,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[TextChunk]:
    """Generate page-bounded chunks with deterministic IDs and complete citation metadata."""
    page_entries = _normalize_page_entries(raw_ocr_text=raw_ocr_text, pages=pages)
    results: list[TextChunk] = []
    chunk_index = 0

    for page_number, page_text in page_entries:
        page_chunks = chunk_text(
            page_text,
            chunk_size_tokens=chunk_size_tokens,
            overlap_tokens=overlap_tokens,
        )
        for text_segment in page_chunks:
            results.append(
                TextChunk(
                    chunk_id=build_chunk_id(invoice_id, chunk_index),
                    text=text_segment,
                    invoice_id=invoice_id,
                    file_name=file_name,
                    page_number=page_number,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

    return results


# ---------------------------------------------------------------------------
# Invoice Indexing Process (Step 5)
# ---------------------------------------------------------------------------


def index_invoice(
    *,
    invoice_id: int,
    file_name: str,
    raw_ocr_text: str = "",
    pages: list[dict[str, Any]] | None = None,
    collection: Any | None = None,
    model: Any | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> IndexingOutcome:
    """Chunk, embed, upsert, and verify persistence of an invoice's OCR text in ChromaDB.

    Retries are idempotent: deterministic chunk IDs prevent duplicates, and any stale
    trailing chunks from an earlier run with more chunks are cleanly pruned.
    """
    try:
        chunks = chunk_invoice_pages(
            invoice_id=invoice_id,
            file_name=file_name,
            raw_ocr_text=raw_ocr_text,
            pages=pages,
            chunk_size_tokens=chunk_size_tokens,
            overlap_tokens=overlap_tokens,
        )
        if not chunks:
            return IndexingOutcome(
                persisted=False,
                chunks_indexed=0,
                error_message="No usable OCR text available for vector indexing.",
            )

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]

        embeddings = embed_texts(texts, model=model)
        target_collection = (
            collection
            if collection is not None
            else get_chroma_collection(
                persist_directory=persist_directory,
                collection_name=collection_name,
            )
        )

        # Upsert chunks using deterministic IDs so retries overwrite rather than duplicate.
        target_collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        # Prune any stale chunk IDs for this invoice if a retry produced fewer chunks.
        try:
            existing_for_invoice = target_collection.get(where={"invoice_id": int(invoice_id)})
            existing_ids = set(existing_for_invoice.get("ids") or [])
            stale_ids = sorted(existing_ids - set(ids))
            if stale_ids:
                target_collection.delete(ids=stale_ids)
        except Exception as cleanup_exc:
            logger.warning(
                "Could not check/prune stale chunks for invoice id=%s: %s",
                invoice_id,
                cleanup_exc,
            )

        # Confirm persistence explicitly before reporting completion.
        confirmed = target_collection.get(ids=ids)
        confirmed_ids = set(confirmed.get("ids") or [])
        if confirmed_ids != set(ids):
            missing_count = len(set(ids) - confirmed_ids)
            return IndexingOutcome(
                persisted=False,
                chunks_indexed=len(confirmed_ids),
                chunk_ids=sorted(confirmed_ids),
                error_message=(
                    f"ChromaDB persistence confirmation failed: {missing_count} of {len(ids)} "
                    "chunks could not be verified after upsert."
                ),
            )

        return IndexingOutcome(
            persisted=True,
            chunks_indexed=len(ids),
            chunk_ids=ids,
            error_message=None,
        )
    except Exception as exc:
        logger.exception("Vector indexing failed for invoice id=%s", invoice_id)
        return IndexingOutcome(
            persisted=False,
            chunks_indexed=0,
            chunk_ids=[],
            error_message=f"Vector indexing failed: {exc}",
        )


def index_invoice_from_db(
    db: Session,
    invoice_id: int,
    *,
    collection: Any | None = None,
    model: Any | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
) -> IndexingOutcome:
    """Index (or safely retry indexing) an already stored invoice from SQLite.

    Preserves OCR and extracted database fields if indexing fails.
    """
    invoice = get_invoice_by_id(db, invoice_id)
    if invoice is None:
        return IndexingOutcome(
            persisted=False,
            chunks_indexed=0,
            error_message=f"Invoice id={invoice_id} was not found.",
        )

    if invoice.ocr_status != StageStatus.COMPLETED.value or not (invoice.raw_ocr_text or "").strip():
        return IndexingOutcome(
            persisted=False,
            chunks_indexed=0,
            error_message="Invoice OCR is not completed; cannot perform vector indexing.",
        )

    update_stage_statuses(
        db,
        invoice_id,
        indexing_status=StageStatus.PROCESSING,
        overall_status=OverallStatus.PROCESSING,
    )

    pages: list[dict[str, Any]] | None = None
    if invoice.ocr_pages_json:
        try:
            parsed = json.loads(invoice.ocr_pages_json)
            if isinstance(parsed, list):
                pages = parsed
        except json.JSONDecodeError:
            pages = None

    outcome = index_invoice(
        invoice_id=invoice.id,
        file_name=invoice.file_name,
        raw_ocr_text=invoice.raw_ocr_text or "",
        pages=pages,
        collection=collection,
        model=model,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    if outcome.persisted:
        if invoice.extraction_status == StageStatus.FAILED.value:
            final_overall = OverallStatus.FAILED
        elif invoice.extraction_status != StageStatus.COMPLETED.value:
            final_overall = OverallStatus.PROCESSING
        elif invoice.missing_fields:
            final_overall = OverallStatus.NEEDS_REVIEW
        else:
            final_overall = OverallStatus.COMPLETED
        update_stage_statuses(
            db,
            invoice_id,
            indexing_status=StageStatus.COMPLETED,
            overall_status=final_overall,
            clear_error=(final_overall != OverallStatus.FAILED),
        )
    else:
        update_stage_statuses(
            db,
            invoice_id,
            indexing_status=StageStatus.FAILED,
            overall_status=OverallStatus.FAILED,
            error_message=outcome.error_message or "Vector indexing failed.",
        )

    return outcome

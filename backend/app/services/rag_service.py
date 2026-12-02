"""Grounded RAG question-answering and deterministic SQL/Python analytics service.

Guarantees:
- Routes exact count, sum, average, and approval-list questions to deterministic
  SQLite + Python Decimal calculations (never delegating arithmetic to the LLM).
- Never adds mixed currencies together; reports totals/averages per currency instead.
- Retrieves top-k chunks strictly from successfully indexed invoices in ChromaDB.
- Evaluates chunk relevance before calling Groq; short-circuits when evidence is absent.
- Instructs Groq to answer strictly from supplied evidence without outside knowledge.
- Constructs citations exclusively from actual retrieved chunk metadata or DB records
  (never allowing the LLM to fabricate filenames or page numbers).
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import groq
from groq import Groq
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import ApprovalStatus, Invoice, OverallStatus, StageStatus
from app.schemas.invoice import AskResponse, SourceCitation
from app.services.embedding_service import (
    EmbeddingServiceError,
    VectorStoreError,
    embed_query,
    get_chroma_collection,
)

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "I couldn't find this information in the uploaded invoices."
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.25
DEFAULT_GROQ_TIMEOUT_SECONDS = 30.0
DEFAULT_RAG_MAX_TOKENS = 2048

RAG_SYSTEM_PROMPT = """You are a grounded invoice question-answering assistant.
Answer the user's question using ONLY the numbered invoice excerpts provided below.

Return a single valid JSON object with EXACTLY these three keys:
- "found": boolean (true ONLY if the supplied invoice excerpts explicitly contain enough evidence to answer the question; false otherwise)
- "answer": string (concise, accurate answer grounded strictly in the supplied excerpts; if "found" is false, set this to "I couldn't find this information in the uploaded invoices.")
- "cited_sources": array of 1-based integer source numbers (e.g. [1, 2]) corresponding to the numbered [Source N] excerpts that directly support your answer (empty array [] if "found" is false)

Strict rules:
1. Never use outside knowledge, assumptions, or guesswork.
2. Never fill in missing details that do not explicitly appear in the supplied excerpts.
3. If the supplied excerpts do not contain the answer, set "found" to false and "answer" to "I couldn't find this information in the uploaded invoices.".
4. Keep answers concise, clear, and directly responsive to the user's question.
5. Return ONLY the raw JSON object with no markdown fences or extra commentary."""

_JSON_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

# Deterministic query intent patterns
_COUNT_PATTERN = re.compile(
    r"\b(how\s+many|count\s+of|number\s+of|total\s+number\s+of)\b.*\binvoices?\b",
    re.IGNORECASE,
)
_APPROVAL_LIST_PATTERN = re.compile(
    r"\b(which|list|show|what)\b.*\binvoices?\b.*\b(need|needs|require|requires|requiring|pending)\s+approval\b",
    re.IGNORECASE,
)
_AVERAGE_PATTERN = re.compile(
    r"\b(average|avg|mean)\b.*\b(invoice|invoices|amount|amounts|total|totals|spend|value)\b",
    re.IGNORECASE,
)
_SUM_PATTERN = re.compile(
    r"(\b(total\s+(invoice\s+)?(amount|spend|value|cost|sum)|"
    r"sum\s+of\s+(all\s+)?(the\s+)?(invoice|invoices|amounts|totals)|"
    r"combined\s+(invoice\s+)?(amount|total|spend|value)|"
    r"overall\s+(invoice\s+)?(total|spend|amount))\b|"
    r"\btotal\b.*\bacross\s+(all\s+)?(uploaded\s+)?invoices\b)",
    re.IGNORECASE,
)
_SPECIFIC_INVOICE_REF_PATTERN = re.compile(
    r"\b(inv[-_#\s]?\d+|invoice\s*(#|no\.?|number)\s*[a-z0-9-]+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned from persistent ChromaDB with verified citation metadata."""

    chunk_id: str
    text: str
    invoice_id: int
    file_name: str
    page_number: int | None
    chunk_index: int | None
    distance: float
    similarity: float


# ---------------------------------------------------------------------------
# Step 5: Deterministic SQL / Python Analytics
# ---------------------------------------------------------------------------


def _format_decimal(value: Decimal) -> str:
    quantized = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{quantized:,.2f}"


def _build_db_citations(invoices: list[Invoice]) -> list[SourceCitation]:
    return [
        SourceCitation(
            invoice_id=inv.id,
            file_name=inv.file_name,
            page_number=None,
            chunk_index=None,
        )
        for inv in invoices
    ]


def _classify_deterministic_intent(question: str) -> str | None:
    """Detect whether a question requires exact deterministic SQL/Python computation."""
    cleaned = question.strip()
    lowered = cleaned.lower()

    # Do not intercept questions asking about a specific invoice ID/number.
    if _SPECIFIC_INVOICE_REF_PATTERN.search(cleaned):
        return None

    if _COUNT_PATTERN.search(cleaned):
        if "approval" in lowered:
            return "count_needs_approval"
        if "review" in lowered:
            return "count_needs_review"
        return "count_all"

    if _APPROVAL_LIST_PATTERN.search(cleaned):
        return "list_needs_approval"

    if _AVERAGE_PATTERN.search(cleaned):
        if any(kw in lowered for kw in ("all invoice", "uploaded invoice", "across", "combined", "overall")):
            return "average_amount"
        if re.search(r"\b(for|from)\s+(?!all\b|the\s+uploaded\b|uploaded\b)[a-z0-9]", lowered):
            return None
        return "average_amount"

    if _SUM_PATTERN.search(cleaned):
        if any(kw in lowered for kw in ("all invoice", "uploaded invoice", "across", "combined", "overall", "sum of")):
            return "sum_amount"
        # Avoid intercepting single-vendor questions like "what is the total amount for acme?"
        if re.search(r"\b(for|from)\s+(?!all\b|the\s+uploaded\b|uploaded\b)[a-z0-9]", lowered):
            return None
        return "sum_amount"

    return None


def _answer_deterministic_query(db: Session, intent: str) -> AskResponse:
    """Execute exact SQL/Python Decimal calculations and cite supporting DB invoice records."""
    all_invoices = list(db.scalars(select(Invoice).order_by(Invoice.id.asc())).all())

    if intent == "count_all":
        count = len(all_invoices)
        noun = "invoice" if count == 1 else "invoices"
        completed_count = sum(1 for i in all_invoices if i.overall_status == OverallStatus.COMPLETED.value)
        review_count = sum(1 for i in all_invoices if i.overall_status == OverallStatus.NEEDS_REVIEW.value)
        failed_count = sum(1 for i in all_invoices if i.overall_status == OverallStatus.FAILED.value)
        processing_count = sum(1 for i in all_invoices if i.overall_status == OverallStatus.PROCESSING.value)

        if count == 0:
            return AskResponse(
                answer="There are currently 0 uploaded invoices.",
                found=True,
                sources=[],
            )

        verb = "is" if count == 1 else "are"
        parts = [f"There {verb} {count} uploaded {noun} in total"]
        breakdown = []
        if completed_count:
            breakdown.append(f"{completed_count} completed")
        if review_count:
            breakdown.append(f"{review_count} needs review")
        if processing_count:
            breakdown.append(f"{processing_count} processing")
        if failed_count:
            breakdown.append(f"{failed_count} failed")
        if breakdown:
            parts.append(f" ({', '.join(breakdown)})")
        parts.append(".")

        return AskResponse(
            answer="".join(parts),
            found=True,
            sources=_build_db_citations(all_invoices),
        )

    if intent == "count_needs_approval":
        flagged = [
            inv for inv in all_invoices if inv.approval_status == ApprovalStatus.NEEDS_APPROVAL.value
        ]
        count = len(flagged)
        noun = "invoice requires" if count == 1 else "invoices require"
        if count == 0:
            return AskResponse(
                answer="Currently, 0 uploaded invoices require approval.",
                found=True,
                sources=[],
            )
        verb = "is" if count == 1 else "are"
        return AskResponse(
            answer=f"There {verb} {count} uploaded {noun} approval.",
            found=True,
            sources=_build_db_citations(flagged),
        )

    if intent == "count_needs_review":
        flagged = [
            inv
            for inv in all_invoices
            if inv.review_required
            or inv.approval_status == ApprovalStatus.NEEDS_REVIEW.value
            or inv.overall_status == OverallStatus.NEEDS_REVIEW.value
        ]
        count = len(flagged)
        noun = "invoice is" if count == 1 else "invoices are"
        if count == 0:
            return AskResponse(
                answer="Currently, 0 uploaded invoices are flagged for review.",
                found=True,
                sources=[],
            )
        verb = "is" if count == 1 else "are"
        return AskResponse(
            answer=f"There {verb} {count} uploaded {noun} flagged for review.",
            found=True,
            sources=_build_db_citations(flagged),
        )

    if intent == "list_needs_approval":
        flagged = [
            inv for inv in all_invoices if inv.approval_status == ApprovalStatus.NEEDS_APPROVAL.value
        ]
        if not flagged:
            return AskResponse(
                answer="No uploaded invoices currently require approval.",
                found=True,
                sources=[],
            )
        lines = ["Invoices requiring approval:"]
        for inv in flagged:
            vendor = inv.vendor_name or "Unknown vendor"
            inv_no = inv.invoice_number or "N/A"
            amount_str = (
                f"{inv.currency} {_format_decimal(inv.total_amount)}"
                if inv.total_amount is not None and inv.currency
                else "Amount unavailable"
            )
            lines.append(f"- {inv.file_name} (Vendor: {vendor}, Invoice #: {inv_no}, Total: {amount_str})")
        return AskResponse(
            answer="\n".join(lines),
            found=True,
            sources=_build_db_citations(flagged),
        )

    # Financial aggregations: sum_amount or average_amount
    eligible = [
        inv
        for inv in all_invoices
        if inv.extraction_status == StageStatus.COMPLETED.value
        and inv.total_amount is not None
        and inv.currency is not None
        and inv.currency.strip()
    ]
    excluded_count = len(all_invoices) - len(eligible)

    if not eligible:
        return AskResponse(
            answer=NOT_FOUND_MESSAGE,
            found=False,
            sources=[],
        )

    by_currency: dict[str, list[Invoice]] = defaultdict(list)
    for inv in eligible:
        by_currency[inv.currency.strip().upper()].append(inv)  # type: ignore[union-attr]

    sorted_currencies = sorted(by_currency.keys())
    excluded_note = (
        f" ({excluded_count} additional invoice(s) were excluded due to missing amount/currency or incomplete extraction.)"
        if excluded_count > 0
        else ""
    )

    if intent == "sum_amount":
        if len(sorted_currencies) == 1:
            curr = sorted_currencies[0]
            group = by_currency[curr]
            total = sum((inv.total_amount for inv in group if inv.total_amount is not None), Decimal("0"))
            noun = "invoice" if len(group) == 1 else "invoices"
            return AskResponse(
                answer=(
                    f"The total invoice amount across {len(group)} {noun} is "
                    f"{curr} {_format_decimal(total)}.{excluded_note}"
                ),
                found=True,
                sources=_build_db_citations(group),
            )

        # Mixed currencies: NEVER add values across currencies!
        lines = [
            "The uploaded invoices contain multiple currencies, so amounts cannot be added into a single combined total without currency conversion. Totals by currency:"
        ]
        for curr in sorted_currencies:
            group = by_currency[curr]
            total = sum((inv.total_amount for inv in group if inv.total_amount is not None), Decimal("0"))
            noun = "invoice" if len(group) == 1 else "invoices"
            lines.append(f"- {curr}: {_format_decimal(total)} (across {len(group)} {noun})")
        if excluded_note:
            lines.append(excluded_note.strip())
        return AskResponse(
            answer="\n".join(lines),
            found=True,
            sources=_build_db_citations(eligible),
        )

    # intent == "average_amount"
    if len(sorted_currencies) == 1:
        curr = sorted_currencies[0]
        group = by_currency[curr]
        total = sum((inv.total_amount for inv in group if inv.total_amount is not None), Decimal("0"))
        avg = total / Decimal(len(group))
        noun = "invoice" if len(group) == 1 else "invoices"
        return AskResponse(
            answer=(
                f"The average invoice amount across {len(group)} {noun} is "
                f"{curr} {_format_decimal(avg)}.{excluded_note}"
            ),
            found=True,
            sources=_build_db_citations(group),
        )

    lines = [
        "The uploaded invoices contain multiple currencies, so a single combined average cannot be calculated without currency conversion. Averages by currency:"
    ]
    for curr in sorted_currencies:
        group = by_currency[curr]
        total = sum((inv.total_amount for inv in group if inv.total_amount is not None), Decimal("0"))
        avg = total / Decimal(len(group))
        noun = "invoice" if len(group) == 1 else "invoices"
        lines.append(f"- {curr}: {_format_decimal(avg)} (across {len(group)} {noun})")
    if excluded_note:
        lines.append(excluded_note.strip())
    return AskResponse(
        answer="\n".join(lines),
        found=True,
        sources=_build_db_citations(eligible),
    )


# ---------------------------------------------------------------------------
# Step 1 & Step 2: Retrieval & Relevance Filtering
# ---------------------------------------------------------------------------


def _get_indexed_invoice_ids(db: Session) -> list[int]:
    """Return IDs of invoices whose OCR and vector indexing stages completed."""
    stmt = select(Invoice.id).where(
        Invoice.ocr_status == StageStatus.COMPLETED.value,
        Invoice.indexing_status == StageStatus.COMPLETED.value,
    )
    return list(db.scalars(stmt).all())


def retrieve_relevant_chunks(
    question: str,
    *,
    indexed_invoice_ids: list[int],
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    collection: Any | None = None,
    embedding_model: Any | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    """Embed question, query ChromaDB over indexed invoices only, and filter by relevance."""
    if not indexed_invoice_ids:
        return []

    query_vector = embed_query(question, model=embedding_model)
    target_collection = (
        collection
        if collection is not None
        else get_chroma_collection(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    )

    try:
        total_stored = int(target_collection.count())
    except Exception as exc:
        raise VectorStoreError(f"Failed to query ChromaDB collection count: {exc}") from exc

    if total_stored <= 0:
        return []

    where_filter: dict[str, Any] = (
        {"invoice_id": int(indexed_invoice_ids[0])}
        if len(indexed_invoice_ids) == 1
        else {"invoice_id": {"$in": [int(i) for i in indexed_invoice_ids]}}
    )

    # Cap n_results to chunks actually matching where_filter to avoid ChromaDB HNSW errors.
    eligible_count = total_stored
    if hasattr(target_collection, "get"):
        try:
            matched = target_collection.get(where=where_filter, include=[])
            if isinstance(matched, dict) and isinstance(matched.get("ids"), list):
                eligible_count = len(matched["ids"])
        except Exception:
            eligible_count = total_stored

    if eligible_count <= 0:
        return []

    n_results = max(1, min(int(top_k), eligible_count))

    try:
        raw = target_collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise VectorStoreError(f"ChromaDB retrieval query failed: {exc}") from exc

    ids_list = (raw.get("ids") or [[]])[0]
    docs_list = (raw.get("documents") or [[]])[0]
    metas_list = (raw.get("metadatas") or [[]])[0]
    dists_list = (raw.get("distances") or [[]])[0]

    allowed_ids = set(indexed_invoice_ids)
    relevant: list[RetrievedChunk] = []

    for idx, doc_text in enumerate(docs_list):
        text = (doc_text or "").strip()
        if not text:
            continue
        meta = metas_list[idx] if idx < len(metas_list) and isinstance(metas_list[idx], dict) else {}
        raw_inv_id = meta.get("invoice_id")
        if raw_inv_id is None:
            continue
        try:
            inv_id = int(raw_inv_id)
        except (TypeError, ValueError):
            continue
        if inv_id not in allowed_ids:
            continue

        file_name = str(meta.get("file_name") or "").strip()
        if not file_name:
            continue

        raw_page = meta.get("page_number")
        page_num = int(raw_page) if raw_page is not None else None
        raw_chunk_idx = meta.get("chunk_index")
        chunk_idx = int(raw_chunk_idx) if raw_chunk_idx is not None else None
        distance = float(dists_list[idx]) if idx < len(dists_list) and dists_list[idx] is not None else 1.0
        similarity = 1.0 - distance

        if similarity < min_similarity:
            continue

        chunk_id = str(ids_list[idx]) if idx < len(ids_list) else f"chunk_{idx}"
        relevant.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                invoice_id=inv_id,
                file_name=file_name,
                page_number=page_num,
                chunk_index=chunk_idx,
                distance=distance,
                similarity=similarity,
            )
        )

    relevant.sort(key=lambda item: item.similarity, reverse=True)
    return relevant[:top_k]


# ---------------------------------------------------------------------------
# Step 3 & Step 4: Grounded Groq Synthesis & Citation Construction
# ---------------------------------------------------------------------------


def _build_evidence_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    excerpts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_label = f"Page {chunk.page_number}" if chunk.page_number is not None else "Page N/A"
        excerpts.append(
            f"[Source {idx} | File: {chunk.file_name} | {page_label} | Invoice ID: {chunk.invoice_id}]\n"
            f"{chunk.text}"
        )
    evidence_block = "\n\n---\n\n".join(excerpts)
    return (
        f"User question: {question}\n\n"
        f"Supplied invoice evidence:\n\n{evidence_block}"
    )


def _parse_rag_json(raw_content: str) -> dict[str, Any]:
    if not raw_content or not raw_content.strip():
        raise ValueError("LLM returned an empty answer.")

    candidate = raw_content.strip()
    fence = _JSON_FENCE_PATTERN.match(candidate)
    if fence:
        candidate = fence.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned malformed JSON answer: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("LLM answer payload must be a JSON object.")

    if "found" not in parsed or "answer" not in parsed:
        raise ValueError("LLM answer JSON is missing required 'found' or 'answer' keys.")

    if not isinstance(parsed["found"], bool):
        raise ValueError("LLM answer field 'found' must be a boolean.")

    if not isinstance(parsed["answer"], str) or not parsed["answer"].strip():
        raise ValueError("LLM answer field 'answer' must be a non-empty string.")

    return parsed


def _build_verified_citations(
    chunks: list[RetrievedChunk],
    cited_indices: Any,
) -> list[SourceCitation]:
    """Map model-referenced source indices strictly back to real retrieved chunk metadata."""
    selected: list[RetrievedChunk] = []

    if isinstance(cited_indices, list):
        for raw_idx in cited_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                continue
            if 1 <= raw_idx <= len(chunks):
                selected.append(chunks[raw_idx - 1])

    # Fallback conservatively to the single highest-similarity chunk if LLM omitted indices.
    if not selected and chunks:
        selected = [chunks[0]]

    citations: list[SourceCitation] = []
    seen: set[tuple[int, str, int | None]] = set()
    for chunk in selected:
        dedupe_key = (chunk.invoice_id, chunk.file_name, chunk.page_number)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        citations.append(
            SourceCitation(
                invoice_id=chunk.invoice_id,
                file_name=chunk.file_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
            )
        )
    return citations


def _map_groq_error(exc: Exception, model_name: str) -> tuple[str, str]:
    if isinstance(exc, groq.AuthenticationError):
        return (
            "invalid_api_key",
            "Groq API authentication failed. Verify GROQ_API_KEY in backend/.env.",
        )
    if isinstance(exc, groq.RateLimitError):
        return (
            "rate_limit_exceeded",
            "Groq API rate limit exceeded. Please wait briefly and try again.",
        )
    if isinstance(exc, groq.APITimeoutError):
        return (
            "api_timeout",
            "Groq API timed out while generating the answer.",
        )
    if isinstance(exc, groq.APIConnectionError):
        return (
            "network_error",
            "Could not reach the Groq API. Check network connectivity and retry.",
        )
    if isinstance(exc, groq.NotFoundError):
        return (
            "unsupported_model",
            f"Configured Groq model '{model_name}' was not found. Update GROQ_MODEL in backend/.env.",
        )
    return ("groq_api_error", f"Groq API error while answering question: {exc}")


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def answer_question(
    db: Session,
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    collection: Any | None = None,
    embedding_model: Any | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
    groq_client: Groq | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float = DEFAULT_GROQ_TIMEOUT_SECONDS,
) -> AskResponse:
    """Answer a natural-language question using deterministic DB math or grounded RAG."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return AskResponse(
            answer="Please provide a non-empty question about your uploaded invoices.",
            found=False,
            sources=[],
            error_code="empty_question",
            error_message="Question must not be empty.",
        )

    # Step 5: Deterministic SQL / Python path for counts, sums, averages, approval lists
    deterministic_intent = _classify_deterministic_intent(cleaned_question)
    if deterministic_intent is not None:
        try:
            return _answer_deterministic_query(db, deterministic_intent)
        except Exception as exc:
            logger.exception("Deterministic database query failed for intent=%s", deterministic_intent)
            return AskResponse(
                answer="Unable to compute the requested invoice summary due to a database error.",
                found=False,
                sources=[],
                error_code="database_query_error",
                error_message=str(exc),
            )

    # Step 1: Retrieve from indexed invoices only
    try:
        indexed_ids = _get_indexed_invoice_ids(db)
    except Exception as exc:
        logger.exception("Failed to inspect indexed invoices in SQLite.")
        return AskResponse(
            answer="Unable to access invoice records right now.",
            found=False,
            sources=[],
            error_code="database_query_error",
            error_message=str(exc),
        )

    if not indexed_ids:
        return AskResponse(
            answer=NOT_FOUND_MESSAGE,
            found=False,
            sources=[],
        )

    try:
        relevant_chunks = retrieve_relevant_chunks(
            cleaned_question,
            indexed_invoice_ids=indexed_ids,
            top_k=top_k,
            min_similarity=min_similarity,
            collection=collection,
            embedding_model=embedding_model,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    except VectorStoreError as exc:
        logger.exception("ChromaDB unavailable during retrieval.")
        return AskResponse(
            answer="Unable to search uploaded invoices because the vector database is unavailable.",
            found=False,
            sources=[],
            error_code="vector_store_unavailable",
            error_message=str(exc),
        )
    except EmbeddingServiceError as exc:
        logger.exception("Embedding model failure during retrieval.")
        return AskResponse(
            answer="Unable to process your question because the local embedding model failed to initialize.",
            found=False,
            sources=[],
            error_code="embedding_error",
            error_message=str(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected retrieval error.")
        return AskResponse(
            answer="Unable to search uploaded invoices due to an unexpected retrieval error.",
            found=False,
            sources=[],
            error_code="retrieval_error",
            error_message=str(exc),
        )

    # Step 2: Do not call Groq when no relevant evidence exists
    if not relevant_chunks:
        return AskResponse(
            answer=NOT_FOUND_MESSAGE,
            found=False,
            sources=[],
        )

    # Step 3: Grounded Groq synthesis
    effective_model = (model if model is not None else settings.groq_model).strip()
    if not effective_model:
        return AskResponse(
            answer="Unable to generate an answer because GROQ_MODEL is not configured.",
            found=False,
            sources=[],
            error_code="missing_model",
            error_message="GROQ_MODEL is not set in backend/.env.",
        )

    if groq_client is None:
        effective_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        if not effective_key:
            return AskResponse(
                answer="Unable to generate an answer because GROQ_API_KEY is not configured.",
                found=False,
                sources=[],
                error_code="missing_api_key",
                error_message="GROQ_API_KEY is not set in backend/.env.",
            )
        client = Groq(api_key=effective_key, timeout=timeout_seconds)
    else:
        client = groq_client

    user_prompt = _build_evidence_prompt(cleaned_question, relevant_chunks)

    try:
        completion = client.chat.completions.create(
            model=effective_model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=DEFAULT_RAG_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        code, msg = _map_groq_error(exc, effective_model)
        return AskResponse(
            answer=msg,
            found=False,
            sources=[],
            error_code=code,
            error_message=msg,
        )

    choices = getattr(completion, "choices", None) or []
    raw_content = getattr(choices[0].message, "content", None) if choices and getattr(choices[0], "message", None) else None
    if not isinstance(raw_content, str):
        return AskResponse(
            answer="Unable to parse the assistant response for this question.",
            found=False,
            sources=[],
            error_code="malformed_llm_response",
            error_message="Groq returned an empty or non-text completion.",
        )

    try:
        parsed = _parse_rag_json(raw_content)
    except ValueError as exc:
        return AskResponse(
            answer="Unable to parse the assistant response for this question.",
            found=False,
            sources=[],
            error_code="malformed_llm_response",
            error_message=str(exc),
        )

    if not parsed["found"]:
        return AskResponse(
            answer=NOT_FOUND_MESSAGE,
            found=False,
            sources=[],
        )

    # Step 4: Construct citations strictly from verified retrieved chunk metadata
    citations = _build_verified_citations(relevant_chunks, parsed.get("cited_sources"))
    return AskResponse(
        answer=parsed["answer"].strip(),
        found=True,
        sources=citations,
    )

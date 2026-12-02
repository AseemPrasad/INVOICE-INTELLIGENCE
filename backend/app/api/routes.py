"""Public FastAPI endpoints for Invoice Intelligence Assistant.

Exposes strictly the three main business endpoints:
1. POST /api/invoices/upload
2. GET /api/invoices
3. POST /api/ask

Background processing note:
Invoice OCR, LLM extraction, approval evaluation, and ChromaDB indexing run
asynchronously via FastAPI `BackgroundTasks`. This lightweight in-process
approach keeps the assignment minimal and single-process, and is not intended
to replace a durable distributed job queue in multi-worker production setups.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import get_db
from app.database.repository import (
    DatabaseError,
    DuplicateInvoiceError,
    InvalidInvoiceStateError,
    list_invoices,
)
from app.schemas.invoice import (
    AskRequest,
    AskResponse,
    InvoiceResponse,
    UploadInvoiceResponse,
)
from app.services.ocr_service import FileValidationError
from app.services.rag_service import answer_question
from app.services.workflow_service import (
    initialize_uploaded_invoice,
    run_invoice_workflow,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Invoices"])

_UNSUPPORTED_MEDIA_CODES = frozenset({"unsupported_file_type", "invalid_content_type"})
_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming read chunks


def _schedule_invoice_workflow(invoice_id: int) -> None:
    """Thin wrapper registered with FastAPI BackgroundTasks for invoice processing."""
    run_invoice_workflow(invoice_id)


async def _read_upload_with_size_limit(upload: UploadFile, max_mb: int) -> bytes:
    """Read upload bytes while enforcing the configured maximum size limit."""
    max_bytes = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.",
            )
        chunks.append(chunk)

    return b"".join(chunks)


@router.post(
    "/invoices/upload",
    response_model=UploadInvoiceResponse,
    status_code=202,
    summary="Upload an invoice image or PDF for background processing",
)
async def upload_invoice(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> UploadInvoiceResponse:
    """Validate and store an uploaded invoice, then start asynchronous processing."""
    try:
        file_bytes = await _read_upload_with_size_limit(file, settings.max_file_size_mb)
    finally:
        await file.close()

    try:
        invoice = initialize_uploaded_invoice(
            db,
            file_bytes=file_bytes,
            original_file_name=file.filename or "",
            content_type=file.content_type,
        )
    except FileValidationError as exc:
        if exc.code == "file_too_large":
            raise HTTPException(status_code=413, detail=exc.message) from exc
        if exc.code in _UNSUPPORTED_MEDIA_CODES:
            raise HTTPException(status_code=415, detail=exc.message) from exc
        raise HTTPException(status_code=400, detail=exc.message) from exc
    except DuplicateInvoiceError as exc:
        raise HTTPException(
            status_code=409,
            detail="This invoice file has already been uploaded.",
        ) from exc
    except InvalidInvoiceStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatabaseError as exc:
        logger.exception("Database error while initializing uploaded invoice.")
        raise HTTPException(
            status_code=500,
            detail="Unable to store the uploaded invoice right now.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during invoice upload.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the upload.",
        ) from exc

    background_tasks.add_task(_schedule_invoice_workflow, invoice.id)

    return UploadInvoiceResponse(
        invoice_id=invoice.id,
        file_name=invoice.file_name,
        overall_status=invoice.overall_status,
        ocr_status=invoice.ocr_status,
        extraction_status=invoice.extraction_status,
        indexing_status=invoice.indexing_status,
        approval_status=invoice.approval_status,
    )


@router.get(
    "/invoices",
    response_model=list[InvoiceResponse],
    summary="List uploaded invoices with extracted fields, pipeline status, and approval details",
)
def get_invoices(db: Session = Depends(get_db)) -> list[InvoiceResponse]:
    """Return all stored invoice records ordered newest first."""
    try:
        records = list_invoices(db)
    except DatabaseError as exc:
        logger.exception("Database error while listing invoices.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve invoices right now.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error while listing invoices.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while listing invoices.",
        ) from exc

    return [InvoiceResponse.model_validate(record) for record in records]


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a natural-language question grounded in uploaded invoices",
)
def ask_invoices(
    payload: AskRequest,
    db: Session = Depends(get_db),
) -> AskResponse:
    """Answer a question using deterministic database queries or grounded RAG with citations."""
    try:
        return answer_question(db, payload.question)
    except Exception as exc:
        logger.exception("Unexpected error during /api/ask handling.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while answering your question.",
        ) from exc

"""Unit and workflow integration tests for Phase 5 invoice-processing workflow.

Uses an isolated SQLite database per test and mocks OCR/Groq/ChromaDB runners
so all workflow transitions, approval rules, email drafts, and failure-preservation
guarantees are verified deterministically.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest

from app.database import (
    ApprovalStatus,
    DuplicateInvoiceError,
    OverallStatus,
    StageStatus,
    create_db_engine,
    create_session_factory,
    get_invoice_by_id,
    init_db,
)
from app.schemas.invoice import ExtractedInvoiceData, ExtractionResult
from app.services.ocr_service import OCRMetadata, OCRPageResult, OCRResult
from app.services.workflow_service import (
    IndexingResult,
    evaluate_approval_decision,
    generate_finance_email_draft,
    initialize_uploaded_invoice,
    run_invoice_workflow,
)


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_env(tmp_path):
    """Create isolated SQLite DB and uploads folder per test."""
    db_path = tmp_path / "test_workflow.db"
    uploads_dir = tmp_path / "uploads"
    test_engine = create_db_engine(f"sqlite:///{db_path}")
    init_db(test_engine)
    SessionFactory = create_session_factory(test_engine)
    try:
        yield SessionFactory, uploads_dir
    finally:
        test_engine.dispose()


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _make_ocr_success(file_name: str, text: str) -> OCRResult:
    return OCRResult(
        status="Completed",
        file_name=file_name,
        full_text=text,
        pages=[
            OCRPageResult(
                page_number=1,
                raw_text=text,
                normalized_text=text,
                extraction_method="pdf_text",
                character_count=len(text),
            )
        ],
        page_numbers=[1],
        metadata=OCRMetadata(
            file_type="pdf",
            detected_format="PDF",
            content_type="application/pdf",
            file_size_bytes=256,
            page_count=1,
            ocr_language="eng",
            ocr_pages_count=0,
            native_text_pages_count=1,
            extraction_methods=["pdf_text"],
        ),
    )


def _make_extraction_success(
    *,
    vendor_name: str | None = "Acme Cloud Services",
    invoice_number: str | None = "INV-2026-101",
    invoice_date: date | None = date(2026, 11, 20),
    total_amount: Decimal | None = Decimal("62500.00"),
    currency: str | None = "INR",
) -> ExtractionResult:
    data = ExtractedInvoiceData(
        vendor_name=vendor_name,
        invoice_number=invoice_number,
        invoice_date=invoice_date,
        total_amount=total_amount,
        currency=currency,
    )
    missing = data.get_missing_fields()
    return ExtractionResult(
        status="Completed",
        extracted_data=data,
        missing_fields=missing,
        review_required=len(missing) > 0,
        validation_errors=[],
        model_used="openai/gpt-oss-20b",
    )


def _init_sample_invoice(SessionFactory, uploads_dir: Path, file_name: str, body: str):
    pdf_bytes = _make_pdf_bytes(body)
    with SessionFactory() as db:
        return initialize_uploaded_invoice(
            db,
            file_bytes=pdf_bytes,
            original_file_name=file_name,
            content_type="application/pdf",
            uploads_dir=uploads_dir,
        )


# ---------------------------------------------------------------------------
# 1. Upload Initialization & Successful End-to-End Workflow
# ---------------------------------------------------------------------------


def test_successful_workflow_initializes_unique_file_and_completes_all_stages(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(
        SessionFactory,
        uploads_dir,
        "acme_invoice.pdf",
        "Acme Cloud Services\nInvoice #INV-2026-101\nTotal INR 62,500.00",
    )

    # Step 1 verification: unique server filename, original filename preserved, pending stages
    stored_path = Path(created.stored_file_path)
    assert stored_path.exists()
    assert stored_path.name != "acme_invoice.pdf"
    assert stored_path.suffix == ".pdf"
    assert created.file_name == "acme_invoice.pdf"
    assert created.ocr_status == StageStatus.PENDING.value
    assert created.extraction_status == StageStatus.PENDING.value
    assert created.indexing_status == StageStatus.PENDING.value
    assert created.overall_status == OverallStatus.PROCESSING.value
    assert created.approval_status == ApprovalStatus.PENDING.value

    ocr_mock = MagicMock(
        return_value=_make_ocr_success(
            "acme_invoice.pdf",
            "Acme Cloud Services\nInvoice #INV-2026-101\nTotal INR 62,500.00",
        )
    )
    extraction_mock = MagicMock(return_value=_make_extraction_success(total_amount=Decimal("62500.00")))
    indexing_mock = MagicMock(return_value=IndexingResult(persisted=True, chunks_indexed=2))

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=ocr_mock,
        extraction_runner=extraction_mock,
        indexing_runner=indexing_mock,
    )

    assert final is not None
    assert final.ocr_status == "completed"
    assert final.extraction_status == "completed"
    assert final.indexing_status == "completed"
    assert final.overall_status == "completed"
    # Approval status stays separate from overall_status
    assert final.approval_status == "needs_approval"
    assert final.review_required is False
    assert final.vendor_name == "Acme Cloud Services"
    assert final.total_amount == Decimal("62500.00")
    assert final.email_draft is not None
    assert "62,500.00" in final.email_draft

    ocr_mock.assert_called_once()
    extraction_mock.assert_called_once()
    indexing_mock.assert_called_once()


def test_workflow_does_not_falsely_mark_indexing_complete_when_indexer_unavailable(
    isolated_env, monkeypatch
):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(
        SessionFactory, uploads_dir, "pending_index.pdf", "Vendor X Total INR 15000"
    )

    monkeypatch.setattr(
        "app.services.workflow_service._resolve_default_indexer",
        lambda: None,
    )

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=_make_ocr_success("pending_index.pdf", "Vendor X Total INR 15000")),
        extraction_runner=MagicMock(return_value=_make_extraction_success(total_amount=Decimal("15000.00"))),
        indexing_runner=None,
    )

    assert final is not None
    assert final.ocr_status == "completed"
    assert final.extraction_status == "completed"
    assert final.indexing_status == "pending"  # Never falsely marked completed
    assert final.overall_status == "processing"
    assert final.approval_status == "no_approval_required"


def test_duplicate_upload_cleans_up_orphan_file(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    pdf_bytes = _make_pdf_bytes("Duplicate Invoice Content")

    with SessionFactory() as db:
        initialize_uploaded_invoice(
            db,
            file_bytes=pdf_bytes,
            original_file_name="dup1.pdf",
            content_type="application/pdf",
            uploads_dir=uploads_dir,
        )
        assert len(list(uploads_dir.glob("*.pdf"))) == 1

        with pytest.raises(DuplicateInvoiceError):
            initialize_uploaded_invoice(
                db,
                file_bytes=pdf_bytes,
                original_file_name="dup2.pdf",
                content_type="application/pdf",
                uploads_dir=uploads_dir,
            )

        # Orphan file from rejected second upload must be cleaned up
        assert len(list(uploads_dir.glob("*.pdf"))) == 1


# ---------------------------------------------------------------------------
# 2. OCR Failure
# ---------------------------------------------------------------------------


def test_ocr_failure_stops_dependent_stages(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(SessionFactory, uploads_dir, "bad_ocr.pdf", "Blank scan")

    ocr_fail = OCRResult(
        status="Failed",
        file_name="bad_ocr.pdf",
        error_code="empty_ocr_output",
        error_message="No meaningful text could be extracted.",
    )
    extraction_mock = MagicMock()
    indexing_mock = MagicMock()

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=ocr_fail),
        extraction_runner=extraction_mock,
        indexing_runner=indexing_mock,
    )

    assert final is not None
    assert final.ocr_status == "failed"
    assert final.extraction_status == "pending"
    assert final.indexing_status == "pending"
    assert final.overall_status == "failed"
    assert final.approval_status == "pending"
    assert "no meaningful text" in (final.error_message or "").lower()
    extraction_mock.assert_not_called()
    indexing_mock.assert_not_called()


def test_ocr_unexpected_exception_does_not_crash_workflow(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(SessionFactory, uploads_dir, "crash_ocr.pdf", "Sample")

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(side_effect=RuntimeError("Tesseract process crashed")),
        extraction_runner=MagicMock(),
        indexing_runner=MagicMock(),
    )

    assert final is not None
    assert final.ocr_status == "failed"
    assert final.overall_status == "failed"
    assert "crashed" in (final.error_message or "").lower()


# ---------------------------------------------------------------------------
# 3. Extraction Failure (Preserves OCR Result)
# ---------------------------------------------------------------------------


def test_extraction_failure_preserves_ocr_text_and_skips_indexing(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(SessionFactory, uploads_dir, "bad_llm.pdf", "Vendor: Zenith")

    extraction_fail = ExtractionResult(
        status="Failed",
        extracted_data=None,
        missing_fields=["vendor_name", "invoice_number", "invoice_date", "total_amount", "currency"],
        review_required=True,
        error_code="rate_limit_exceeded",
        error_message="Groq API rate limit exceeded.",
    )
    indexing_mock = MagicMock()

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=_make_ocr_success("bad_llm.pdf", "Vendor: Zenith\nTotal INR 10,000")),
        extraction_runner=MagicMock(return_value=extraction_fail),
        indexing_runner=indexing_mock,
    )

    assert final is not None
    assert final.ocr_status == "completed"
    assert final.raw_ocr_text == "Vendor: Zenith\nTotal INR 10,000"
    assert final.extraction_status == "failed"
    assert final.indexing_status == "pending"
    assert final.overall_status == "failed"
    assert final.review_required is True
    assert "rate limit" in (final.error_message or "").lower()
    indexing_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 4, 5, 6, 7, 8. Deterministic Approval Threshold & Edge-Case Rules
# ---------------------------------------------------------------------------


def test_threshold_above_50000_inr_requires_approval():
    decision = evaluate_approval_decision(Decimal("50000.01"), "INR")
    assert decision.approval_status == ApprovalStatus.NEEDS_APPROVAL
    assert decision.review_required is False


def test_threshold_equal_to_50000_inr_no_approval_required():
    decision = evaluate_approval_decision(Decimal("50000.00"), "INR")
    assert decision.approval_status == ApprovalStatus.NO_APPROVAL_REQUIRED
    assert decision.review_required is False


def test_threshold_below_50000_inr_no_approval_required():
    decision = evaluate_approval_decision(Decimal("12499.99"), "INR")
    assert decision.approval_status == ApprovalStatus.NO_APPROVAL_REQUIRED
    assert decision.review_required is False


def test_missing_amount_or_currency_marks_needs_review():
    missing_amt = evaluate_approval_decision(None, "INR")
    assert missing_amt.approval_status == ApprovalStatus.NEEDS_REVIEW
    assert missing_amt.review_required is True

    missing_cur = evaluate_approval_decision(Decimal("75000.00"), None)
    assert missing_cur.approval_status == ApprovalStatus.NEEDS_REVIEW
    assert missing_cur.review_required is True


def test_non_inr_invoice_marks_needs_review_and_generates_no_email_draft(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(SessionFactory, uploads_dir, "usd_invoice.pdf", "Total USD 1,500.00")

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=_make_ocr_success("usd_invoice.pdf", "Total USD 1,500.00")),
        extraction_runner=MagicMock(
            return_value=_make_extraction_success(
                vendor_name="Global SaaS Inc",
                total_amount=Decimal("1500.00"),
                currency="USD",
            )
        ),
        indexing_runner=MagicMock(return_value=IndexingResult(persisted=True, chunks_indexed=1)),
    )

    assert final is not None
    assert final.overall_status == "completed"  # Processing succeeded completely
    assert final.approval_status == "needs_review"  # Non-INR requires manual review
    assert final.review_required is True
    assert final.email_draft is None


def test_missing_amount_in_workflow_flags_overall_and_approval_needs_review(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(SessionFactory, uploads_dir, "no_total.pdf", "Vendor: Alpha")

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=_make_ocr_success("no_total.pdf", "Vendor: Alpha")),
        extraction_runner=MagicMock(
            return_value=_make_extraction_success(
                vendor_name="Alpha",
                invoice_number="A-1",
                invoice_date=date(2026, 11, 10),
                total_amount=None,
                currency="INR",
            )
        ),
        indexing_runner=MagicMock(return_value=IndexingResult(persisted=True, chunks_indexed=1)),
    )

    assert final is not None
    assert final.overall_status == "needs_review"
    assert final.approval_status == "needs_review"
    assert final.missing_fields == ["total_amount"]
    assert final.review_required is True
    assert final.email_draft is None


# ---------------------------------------------------------------------------
# 9. Finance Email Draft Generation
# ---------------------------------------------------------------------------


def test_email_draft_contains_actual_extracted_values_without_inventing_missing():
    # Complete high-value INR invoice
    draft = generate_finance_email_draft(
        file_name="cloud_bill.pdf",
        vendor_name="Acme Cloud Services",
        invoice_number="INV-2026-777",
        invoice_date=date(2026, 11, 25),
        total_amount=Decimal("84500.50"),
        currency="INR",
        approval_status=ApprovalStatus.NEEDS_APPROVAL,
    )
    assert draft is not None
    assert "Acme Cloud Services" in draft
    assert "INV-2026-777" in draft
    assert "2026-11-25" in draft
    assert "INR 84,500.50" in draft
    assert "50,000.00" in draft
    assert "approval" in draft.lower()

    # Incomplete high-value INR invoice (missing vendor & date) -> transparent placeholder, no guessing
    partial_draft = generate_finance_email_draft(
        file_name="partial_high.pdf",
        vendor_name=None,
        invoice_number="INV-900",
        invoice_date=None,
        total_amount=Decimal("90000.00"),
        currency="INR",
        approval_status=ApprovalStatus.NEEDS_APPROVAL,
        missing_fields=["vendor_name", "invoice_date"],
    )
    assert partial_draft is not None
    assert "Not available in extracted invoice" in partial_draft
    assert "vendor_name, invoice_date" in partial_draft
    assert "INR 90,000.00" in partial_draft

    # Below threshold -> no email draft
    no_draft = generate_finance_email_draft(
        file_name="small.pdf",
        vendor_name="Small Vendor",
        invoice_number="S-1",
        invoice_date=date(2026, 11, 25),
        total_amount=Decimal("50000.00"),
        currency="INR",
        approval_status=ApprovalStatus.NO_APPROVAL_REQUIRED,
    )
    assert no_draft is None


# ---------------------------------------------------------------------------
# 10. Indexing Failure Preservation
# ---------------------------------------------------------------------------


def test_indexing_failure_preserves_ocr_extracted_fields_approval_and_email_draft(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(
        SessionFactory, uploads_dir, "index_fail.pdf", "Vendor: Titan\nTotal INR 120000"
    )

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=_make_ocr_success("index_fail.pdf", "Vendor: Titan\nTotal INR 120000")),
        extraction_runner=MagicMock(
            return_value=_make_extraction_success(
                vendor_name="Titan Corp",
                invoice_number="TT-500",
                invoice_date=date(2026, 11, 28),
                total_amount=Decimal("120000.00"),
                currency="INR",
            )
        ),
        indexing_runner=MagicMock(side_effect=RuntimeError("ChromaDB write failed")),
    )

    assert final is not None
    assert final.ocr_status == "completed"
    assert final.extraction_status == "completed"
    assert final.indexing_status == "failed"
    assert final.overall_status == "failed"
    assert "chromadb write failed" in (final.error_message or "").lower()

    # Reload from SQLite to confirm all earlier stage outputs are preserved intact
    with SessionFactory() as db:
        persisted = get_invoice_by_id(db, created.id)
        assert persisted is not None
        assert persisted.raw_ocr_text == "Vendor: Titan\nTotal INR 120000"
        assert persisted.vendor_name == "Titan Corp"
        assert persisted.invoice_number == "TT-500"
        assert persisted.total_amount == Decimal("120000.00")
        assert persisted.currency == "INR"
        assert persisted.approval_status == "needs_approval"
        assert persisted.email_draft is not None
        assert "Titan Corp" in persisted.email_draft


def test_unconfirmed_zero_chunk_indexing_result_marked_failed(isolated_env):
    SessionFactory, uploads_dir = isolated_env
    created = _init_sample_invoice(SessionFactory, uploads_dir, "zero_chunk.pdf", "Vendor: Zero")

    final = run_invoice_workflow(
        created.id,
        session_factory=SessionFactory,
        ocr_runner=MagicMock(return_value=_make_ocr_success("zero_chunk.pdf", "Vendor: Zero")),
        extraction_runner=MagicMock(return_value=_make_extraction_success(total_amount=Decimal("10000.00"))),
        indexing_runner=MagicMock(return_value=IndexingResult(persisted=True, chunks_indexed=0)),
    )

    assert final is not None
    assert final.indexing_status == "failed"
    assert final.overall_status == "failed"


def test_workflow_with_missing_invoice_id_returns_none_gracefully(isolated_env):
    SessionFactory, _ = isolated_env
    result = run_invoice_workflow(999999, session_factory=SessionFactory)
    assert result is None

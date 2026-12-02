"""Isolated SQLite tests for Phase 4 Invoice ORM model and persistence layer."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import inspect, text

from app.database import (
    ApprovalStatus,
    DatabasePersistenceError,
    DuplicateInvoiceError,
    InvalidInvoiceStateError,
    Invoice,
    InvoiceNotFoundError,
    OverallStatus,
    StageStatus,
    create_db_engine,
    create_invoice,
    create_session_factory,
    get_invoice_by_id,
    init_db,
    list_invoices,
    update_approval_info,
    update_email_draft,
    update_extracted_fields,
    update_ocr_result,
    update_stage_statuses,
)


@pytest.fixture()
def isolated_db(tmp_path):
    """Create an isolated SQLite database per test; never touch production invoices.db."""
    db_file = tmp_path / "test_invoices.db"
    test_engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(test_engine)
    SessionFactory = create_session_factory(test_engine)
    try:
        yield test_engine, SessionFactory
    finally:
        test_engine.dispose()


@pytest.fixture()
def db_session(isolated_db):
    _, SessionFactory = isolated_db
    session = SessionFactory()
    try:
        yield session
    finally:
        session.close()


def _create_sample_file(tmp_path, name: str, content: bytes) -> str:
    file_path = tmp_path / name
    file_path.write_bytes(content)
    return str(file_path)


# ---------------------------------------------------------------------------
# 1. Invoice Creation, File Verification & Duplicate Protection
# ---------------------------------------------------------------------------


def test_create_invoice_persists_defaults_and_verifies_file(isolated_db, db_session, tmp_path):
    test_engine, SessionFactory = isolated_db
    inspector = inspect(test_engine)
    assert "invoices" in inspector.get_table_names()

    sample_path = _create_sample_file(tmp_path, "inv_001.pdf", b"%PDF-1.7 sample invoice 1")

    created = create_invoice(
        db_session,
        file_name="inv_001.pdf",
        stored_file_path=sample_path,
    )

    assert created.id is not None and created.id > 0
    assert created.file_name == "inv_001.pdf"
    assert created.file_hash is not None and len(created.file_hash) == 64
    assert created.ocr_status == StageStatus.PENDING.value
    assert created.extraction_status == StageStatus.PENDING.value
    assert created.indexing_status == StageStatus.PENDING.value
    assert created.overall_status == OverallStatus.PROCESSING.value
    assert created.approval_status == ApprovalStatus.PENDING.value
    assert created.missing_fields == []
    assert created.review_required is False
    assert created.created_at is not None

    # Verify persistence across a separate session
    with SessionFactory() as verify_session:
        fetched = get_invoice_by_id(verify_session, created.id)
        assert fetched is not None
        assert fetched.file_name == "inv_001.pdf"
        assert fetched.stored_file_path == created.stored_file_path


def test_create_invoice_rejects_missing_file_and_blank_filename(db_session, tmp_path):
    missing_path = tmp_path / "does_not_exist.pdf"
    with pytest.raises(InvalidInvoiceStateError):
        create_invoice(db_session, file_name="missing.pdf", stored_file_path=missing_path)

    real_path = _create_sample_file(tmp_path, "valid.pdf", b"%PDF-1.7 valid")
    with pytest.raises(InvalidInvoiceStateError):
        create_invoice(db_session, file_name="   ", stored_file_path=real_path)


def test_create_invoice_prevents_accidental_duplicates(db_session, tmp_path):
    path_a = _create_sample_file(tmp_path, "invoice_a.pdf", b"%PDF-1.7 identical content")
    path_b = _create_sample_file(tmp_path, "invoice_b.pdf", b"%PDF-1.7 identical content")

    first = create_invoice(db_session, file_name="invoice_a.pdf", stored_file_path=path_a)
    assert first.id > 0

    # Same stored file path -> duplicate rejected
    with pytest.raises(DuplicateInvoiceError):
        create_invoice(db_session, file_name="invoice_a.pdf", stored_file_path=path_a)

    # Different path, identical file bytes -> duplicate hash rejected by default
    with pytest.raises(DuplicateInvoiceError):
        create_invoice(db_session, file_name="invoice_b.pdf", stored_file_path=path_b)

    # Explicit opt-in allows storing identical content at a distinct path
    second = create_invoice(
        db_session,
        file_name="invoice_b.pdf",
        stored_file_path=path_b,
        allow_duplicate_hash=True,
    )
    assert second.id != first.id


# ---------------------------------------------------------------------------
# 2. Saving OCR Text
# ---------------------------------------------------------------------------


def test_update_ocr_result_saves_text_and_pages(isolated_db, db_session, tmp_path):
    _, SessionFactory = isolated_db
    path = _create_sample_file(tmp_path, "scan.png", b"\x89PNG\r\n\x1a\nfake-png-bytes")
    inv = create_invoice(db_session, file_name="scan.png", stored_file_path=path)

    pages_payload = json.dumps([{"page_number": 1, "text": "Acme Corp Total INR 59000.00"}])
    updated = update_ocr_result(
        db_session,
        inv.id,
        ocr_status=StageStatus.COMPLETED,
        raw_ocr_text="Acme Corp\nInvoice #INV-10\nTotal INR 59000.00",
        ocr_pages_json=pages_payload,
    )

    assert updated.ocr_status == "completed"
    assert "Acme Corp" in (updated.raw_ocr_text or "")
    assert updated.ocr_pages_json == pages_payload
    assert updated.overall_status == "processing"

    with SessionFactory() as verify_session:
        reloaded = get_invoice_by_id(verify_session, inv.id)
        assert reloaded is not None
        assert reloaded.raw_ocr_text == updated.raw_ocr_text
        assert reloaded.ocr_pages_json == pages_payload


def test_update_ocr_failure_sets_overall_failed_and_error(db_session, tmp_path):
    path = _create_sample_file(tmp_path, "blank.png", b"\x89PNG\r\n\x1a\nblank")
    inv = create_invoice(db_session, file_name="blank.png", stored_file_path=path)

    failed = update_ocr_result(
        db_session,
        inv.id,
        ocr_status=StageStatus.FAILED,
        error_message="No meaningful text could be extracted.",
    )

    assert failed.ocr_status == "failed"
    assert failed.overall_status == "failed"
    assert failed.error_message == "No meaningful text could be extracted."


# ---------------------------------------------------------------------------
# 3. Saving Extracted Fields & Exact Decimal Monetary Storage
# ---------------------------------------------------------------------------


def test_update_extracted_fields_preserves_exact_decimal_and_missing_fields(
    isolated_db, db_session, tmp_path
):
    _, SessionFactory = isolated_db
    path = _create_sample_file(tmp_path, "acme.pdf", b"%PDF-1.7 acme invoice")
    inv = create_invoice(db_session, file_name="acme.pdf", stored_file_path=path)
    update_ocr_result(db_session, inv.id, ocr_status=StageStatus.COMPLETED, raw_ocr_text="OCR text")

    exact_total = Decimal("98765432109876.55")
    updated = update_extracted_fields(
        db_session,
        inv.id,
        extraction_status=StageStatus.COMPLETED,
        vendor_name="Acme Cloud Services",
        invoice_number="INV-2026-042",
        invoice_date=date(2026, 11, 18),
        total_amount=exact_total,
        currency="inr",
        missing_fields=[],
        review_required=False,
    )

    assert updated.extraction_status == "completed"
    assert updated.vendor_name == "Acme Cloud Services"
    assert updated.invoice_number == "INV-2026-042"
    assert updated.invoice_date == date(2026, 11, 18)
    assert isinstance(updated.total_amount, Decimal)
    assert updated.total_amount == exact_total
    assert updated.currency == "INR"
    assert updated.missing_fields == []
    assert updated.review_required is False

    # Reload from SQLite in a brand new session to prove exact Decimal round-trip
    with SessionFactory() as verify_session:
        reloaded = get_invoice_by_id(verify_session, inv.id)
        assert reloaded is not None
        assert isinstance(reloaded.total_amount, Decimal)
        assert reloaded.total_amount == exact_total
        assert reloaded.raw_ocr_text == "OCR text"


def test_partial_extracted_fields_serializes_missing_fields_and_rejects_float(
    isolated_db, db_session, tmp_path
):
    _, SessionFactory = isolated_db
    path = _create_sample_file(tmp_path, "partial.pdf", b"%PDF-1.7 partial invoice")
    inv = create_invoice(db_session, file_name="partial.pdf", stored_file_path=path)

    # Reject binary float for monetary total
    with pytest.raises(InvalidInvoiceStateError):
        update_extracted_fields(
            db_session,
            inv.id,
            extraction_status=StageStatus.COMPLETED,
            total_amount=50000.25,  # type: ignore[arg-type]
        )

    updated = update_extracted_fields(
        db_session,
        inv.id,
        extraction_status=StageStatus.COMPLETED,
        vendor_name="Partial Vendor",
        invoice_number=None,
        invoice_date=None,
        total_amount=Decimal("25000.00"),
        currency="INR",
        missing_fields=["invoice_number", "invoice_date"],
    )

    assert updated.missing_fields == ["invoice_number", "invoice_date"]
    assert updated.review_required is True

    with SessionFactory() as verify_session:
        reloaded = get_invoice_by_id(verify_session, inv.id)
        assert reloaded is not None
        assert reloaded.missing_fields == ["invoice_number", "invoice_date"]


# ---------------------------------------------------------------------------
# 4. Workflow Statuses, Stage Isolation & Separate Approval Status
# ---------------------------------------------------------------------------


def test_failed_indexing_preserves_completed_ocr_and_extracted_fields(db_session, tmp_path):
    path = _create_sample_file(tmp_path, "keep_data.pdf", b"%PDF-1.7 keep data")
    inv = create_invoice(db_session, file_name="keep_data.pdf", stored_file_path=path)

    update_ocr_result(
        db_session,
        inv.id,
        ocr_status=StageStatus.COMPLETED,
        raw_ocr_text="Vendor: Horizon\nTotal: INR 75000.00",
    )
    update_extracted_fields(
        db_session,
        inv.id,
        extraction_status=StageStatus.COMPLETED,
        vendor_name="Horizon",
        invoice_number="HZ-77",
        invoice_date=date(2026, 11, 20),
        total_amount=Decimal("75000.00"),
        currency="INR",
        missing_fields=[],
        review_required=False,
    )

    # Later vector indexing stage fails
    after_fail = update_stage_statuses(
        db_session,
        inv.id,
        indexing_status=StageStatus.FAILED,
        overall_status=OverallStatus.FAILED,
        error_message="ChromaDB storage unavailable",
    )

    assert after_fail.ocr_status == "completed"
    assert after_fail.extraction_status == "completed"
    assert after_fail.indexing_status == "failed"
    assert after_fail.overall_status == "failed"
    assert after_fail.raw_ocr_text == "Vendor: Horizon\nTotal: INR 75000.00"
    assert after_fail.vendor_name == "Horizon"
    assert after_fail.total_amount == Decimal("75000.00")


def test_approval_status_and_email_draft_stay_separate_from_processing_status(
    db_session, tmp_path
):
    path = _create_sample_file(tmp_path, "high_value.pdf", b"%PDF-1.7 high value")
    inv = create_invoice(db_session, file_name="high_value.pdf", stored_file_path=path)

    update_stage_statuses(
        db_session,
        inv.id,
        ocr_status=StageStatus.COMPLETED,
        extraction_status=StageStatus.COMPLETED,
        indexing_status=StageStatus.COMPLETED,
        overall_status=OverallStatus.COMPLETED,
    )

    updated = update_approval_info(
        db_session,
        inv.id,
        approval_status=ApprovalStatus.NEEDS_APPROVAL,
    )
    assert updated.overall_status == "completed"
    assert updated.approval_status == "needs_approval"

    drafted = update_email_draft(
        db_session,
        inv.id,
        "Subject: Approval Required - Invoice INV-2026-042\nPlease approve INR 59,000.00.",
    )
    assert drafted.overall_status == "completed"
    assert drafted.approval_status == "needs_approval"
    assert "Approval Required" in (drafted.email_draft or "")


# ---------------------------------------------------------------------------
# 5. Retrieving & Listing Invoices
# ---------------------------------------------------------------------------


def test_list_invoices_orders_newest_first_and_supports_pagination(db_session, tmp_path):
    p1 = _create_sample_file(tmp_path, "first.pdf", b"%PDF-1.7 one")
    p2 = _create_sample_file(tmp_path, "second.pdf", b"%PDF-1.7 two")
    p3 = _create_sample_file(tmp_path, "third.pdf", b"%PDF-1.7 three")

    i1 = create_invoice(db_session, file_name="first.pdf", stored_file_path=p1)
    i2 = create_invoice(db_session, file_name="second.pdf", stored_file_path=p2)
    i3 = create_invoice(db_session, file_name="third.pdf", stored_file_path=p3)

    all_records = list_invoices(db_session)
    assert [inv.id for inv in all_records] == [i3.id, i2.id, i1.id]

    paged = list_invoices(db_session, limit=2, offset=1)
    assert [inv.id for inv in paged] == [i2.id, i1.id]


# ---------------------------------------------------------------------------
# 6. Missing / Invalid Database Records & Constraint Safety
# ---------------------------------------------------------------------------


def test_missing_or_invalid_invoice_ids_handled_gracefully(db_session):
    assert get_invoice_by_id(db_session, 999999) is None
    assert get_invoice_by_id(db_session, 0) is None
    assert get_invoice_by_id(db_session, -10) is None

    with pytest.raises(InvoiceNotFoundError):
        update_ocr_result(db_session, 999999, ocr_status=StageStatus.COMPLETED)

    with pytest.raises(InvoiceNotFoundError):
        update_extracted_fields(db_session, 999999, extraction_status=StageStatus.COMPLETED)

    with pytest.raises(InvoiceNotFoundError):
        update_stage_statuses(db_session, 999999, indexing_status=StageStatus.COMPLETED)

    with pytest.raises(InvoiceNotFoundError):
        update_approval_info(db_session, 999999, approval_status=ApprovalStatus.NEEDS_APPROVAL)

    with pytest.raises(InvoiceNotFoundError):
        update_email_draft(db_session, 999999, "Draft")

    with pytest.raises(InvalidInvoiceStateError):
        update_stage_statuses(db_session, -1, ocr_status=StageStatus.COMPLETED)


def test_invalid_status_values_rejected_and_db_check_constraint_enforced(
    isolated_db, db_session, tmp_path
):
    test_engine, _ = isolated_db
    path = _create_sample_file(tmp_path, "status_check.pdf", b"%PDF-1.7 status check")
    inv = create_invoice(db_session, file_name="status_check.pdf", stored_file_path=path)

    with pytest.raises(InvalidInvoiceStateError):
        update_stage_statuses(db_session, inv.id, ocr_status="done")

    with pytest.raises(InvalidInvoiceStateError):
        update_stage_statuses(db_session, inv.id, overall_status="finished")

    with pytest.raises(InvalidInvoiceStateError):
        update_approval_info(db_session, inv.id, approval_status="approved")

    # Verify SQLite CHECK constraint also blocks invalid direct SQL updates
    with pytest.raises(Exception):
        with test_engine.begin() as conn:
            conn.execute(
                text("UPDATE invoices SET ocr_status = 'bogus' WHERE id = :id"),
                {"id": inv.id},
            )

    # Confirm session remains healthy after invalid calls
    reloaded = get_invoice_by_id(db_session, inv.id)
    assert reloaded is not None
    assert reloaded.ocr_status == "pending"


def test_database_error_rolls_back_session_cleanly(db_session, tmp_path):
    path = _create_sample_file(tmp_path, "rollback.pdf", b"%PDF-1.7 rollback test")
    inv = create_invoice(db_session, file_name="rollback.pdf", stored_file_path=path)

    # Simulate an integrity failure on direct model mutation (null file_name)
    inv.file_name = None  # type: ignore[assignment]
    with pytest.raises((DuplicateInvoiceError, DatabasePersistenceError)):
        update_email_draft(db_session, inv.id, "Draft")

    # Session must have rolled back cleanly and remain usable
    reloaded = get_invoice_by_id(db_session, inv.id)
    assert reloaded is not None
    assert reloaded.file_name == "rollback.pdf"

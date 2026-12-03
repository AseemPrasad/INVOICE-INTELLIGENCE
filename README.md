# Invoice Intelligence Assistant: OCR, RAG & Workflow Automation

A minimal, full-stack invoice intelligence application that extracts text and structured fields from uploaded PDF and image invoices, persists validated records in SQLite, automates threshold-based finance approval email drafts using deterministic Python rules, and answers grounded natural-language questions with verified source citations via ChromaDB, Sentence Transformers, and Groq.

---

## 1. Project Overview

**Invoice Intelligence Assistant** provides a single-page financial productivity workspace for:

- Uploading PDF, PNG, JPG, and JPEG invoices with strict file validation.
- Running asynchronous three-stage document processing (**OCR → Extraction & Storage → Vector Indexing**).
- Validating structured invoice data strictly with Pydantic + `Decimal` (never guessing missing fields).
- Evaluating approval rules deterministically in Python (default threshold: **INR 50,000**) and drafting approval emails without automatically sending them.
- Asking natural-language questions grounded exclusively in uploaded invoices, with source citations and exact SQL/Python financial aggregations.

---

## 2. Features

- **Hybrid Document Processing & OCR**: Extracts embedded text natively from digital PDFs via PyMuPDF without unnecessary OCR, and falls back to 300-DPI rasterization + Tesseract OCR for scanned PDFs and PNG/JPG/JPEG images while preserving page numbers.
- **Strict Structured Extraction**: Uses Groq with `temperature=0` and JSON mode, validated by Pydantic (`vendor_name`, `invoice_number`, `invoice_date`, `total_amount` as `Decimal`, `currency` as 3-letter ISO-4217). Nullable fields stay `null` when unavailable and flag `review_required`.
- **SQLite Persistence**: Stores invoices, raw OCR text, page-level OCR JSON, exact `Decimal` totals (stored as canonical strings to prevent binary floating-point rounding), serialized `missing_fields`, separate processing stage statuses, and approval status.
- **Deterministic Approval Automation**:
  - `INR` total `> 50,000` → `needs_approval` + professional finance email draft (never sent).
  - `INR` total `<= 50,000` → `no_approval_required`.
  - Missing total, missing currency, or non-`INR` currency → `needs_review`.
- **Persistent Vector Indexing & Grounded RAG**:
  - Page-aware chunking (~500 tokens, ~80-token overlap) with deterministic chunk IDs (`invoice_{id}_chunk_{index}`) for idempotent retries.
  - Singleton local `all-MiniLM-L6-v2` embeddings and persistent local ChromaDB (`backend/chroma_db`).
  - Relevance filtering before invoking Groq, strict citation construction from actual retrieved metadata (`invoice_id`, `file_name`, `page_number`), and explicit `"I couldn't find this information in the uploaded invoices."` fallback.
  - Exact SQL/Python `Decimal` calculations for counts, sums, averages, and approval lists (separating mixed currencies rather than combining them).
- **Single-Page React UI**: Drag-and-drop upload, live 1.8s polling while processing is active, inline extracted-field and email-draft inspection, and grounded Q&A chat with clickable citations.

---

## 3. Architecture

```text
React + Vite + Tailwind UI (http://localhost:5173)
        │
        ├── POST /api/invoices/upload ──► Validate file (size, MIME, magic bytes, pages)
        │                                 Save under UUID filename + create SQLite row
        │                                 Enqueue FastAPI BackgroundTasks (HTTP 202)
        │                                       │
        │                                       ▼
        │                          Stage 1: OCR (PyMuPDF / Pillow + Tesseract)
        │                                       │
        │                                       ▼
        │                          Stage 2: Groq JSON Extraction + Pydantic Validation
        │                                   + Python Decimal Approval Rules & Email Draft
        │                                   + SQLite Persistence
        │                                       │
        │                                       ▼
        │                          Stage 3: Page-Aware Chunking + all-MiniLM-L6-v2
        │                                   + Persistent ChromaDB Upsert & Confirmation
        │
        ├── GET  /api/invoices ─────────► SQLite records (fields, stage statuses, approval, draft)
        │
        └── POST /api/ask ──────────────► Deterministic SQL/Python (counts, sums, averages)
                                          OR
                                          Query Embedding → ChromaDB (indexed only, top-4)
                                          → Relevance Gate → Grounded Groq Answer + Citations
```

### Detailed Flow Summary

- **Upload flow**: `routes.py` streams upload bytes up to `MAX_FILE_SIZE_MB`, calls `workflow_service.initialize_uploaded_invoice` (validates extension/MIME/magic bytes/structure/page limit, stores file under a unique UUID filename, checks SHA-256 duplicates, inserts pending SQLite row), registers `run_invoice_workflow` with `BackgroundTasks`, and returns HTTP `202`.
- **OCR flow**: `ocr_service.py` checks embedded text page-by-page in PyMuPDF; digital pages use native text directly (`pdf_text`), while scanned/text-sparse pages rasterize at 300 DPI and run `pytesseract` (`pdf_ocr`). Images convert safely to RGB (compositing alpha onto white) before `pytesseract`. Blank/noise-only OCR marks `ocr_status="failed"` and stops dependent stages.
- **Extraction flow**: `extraction_service.py` calls Groq (`GROQ_MODEL`) with a strict zero-hallucination JSON prompt, parses JSON, validates via `ExtractedInvoiceData` (`Decimal` amounts, strict `YYYY-MM-DD` dates, ISO-4217 currencies, nonblank strings), records `missing_fields` and `review_required`, and fails safely on malformed responses or Groq API errors while preserving OCR text.
- **Database persistence**: `database/models.py` and `database/repository.py` persist `Invoice` records in SQLite (`backend/invoices.db`) with `CHECK` constraints on statuses, `ExactDecimal` string storage for money, `StringListJSON` for `missing_fields`, and rollback-safe commits.
- **Approval automation**: `workflow_service.evaluate_approval_decision` computes `approval_status` deterministically in Python with `Decimal`, independent of `overall_status`, and `generate_finance_email_draft` stores a draft only for `needs_approval` invoices using actual extracted values.
- **Vector indexing**: `embedding_service.py` loads `all-MiniLM-L6-v2` once in a thread-safe singleton, splits OCR pages into ~500-token / ~80-token-overlap chunks preserving page boundaries, upserts deterministic IDs into persistent ChromaDB (`backend/chroma_db`), prunes stale trailing chunks on retry, and verifies persistence via `collection.get(ids=...)` before setting `indexing_status="completed"`.
- **Retrieval, answer generation & citations**: `rag_service.py` routes count/sum/average/approval queries to deterministic SQLite + Python `Decimal` math (never combining mixed currencies). All other questions retrieve top-4 chunks strictly from indexed invoices, filter below cosine similarity threshold `0.25` (short-circuiting without calling Groq if insufficient evidence), synthesize JSON answers via Groq using only supplied excerpts, and map citations strictly from retrieved chunk metadata.
- **Failure handling**: Each stage catches errors, commits stage-specific `failed` status + `error_message`, preserves completed earlier stages, excludes unindexed/failed documents from RAG, and never exposes API keys or stack traces over HTTP.

### Key Technical Decisions

- **Hybrid PDF extraction before OCR**: Digital PDFs extract embedded text directly via PyMuPDF (`pdf_text`), avoiding slow and error-prone OCR when crisp text already exists, while scanned/text-sparse pages rasterize at 300 DPI for Tesseract OCR (`pdf_ocr`).
- **Exact `Decimal` storage in SQLite (`ExactDecimal`)**: SQLite stores numeric values as binary IEEE-754 floats; storing canonical decimal strings via a custom SQLAlchemy `TypeDecorator` guarantees zero floating-point rounding errors across persistence and financial math.
- **Deterministic Python/SQL for business rules & aggregations**: Approval thresholds (`> INR 50,000`), invoice counts, sums, and averages run strictly in Python/`Decimal` + SQLite—never delegated to the LLM—and mixed currencies are reported separately instead of combined without FX rates.
- **Separate processing vs. approval statuses**: An invoice can finish processing cleanly (`overall_status="completed"`) while still requiring finance sign-off (`approval_status="needs_approval"`), avoiding conflation of pipeline health with business policy.
- **Singleton local embeddings + deterministic ChromaDB IDs**: `all-MiniLM-L6-v2` loads once (local-cache-first) and deterministic IDs (`invoice_{id}_chunk_{index}`) with stale-chunk pruning guarantee idempotent retries without duplicate vectors.
- **In-process `BackgroundTasks` instead of Celery/Redis**: Keeps the architecture minimal, zero-broker, and locally reproducible for this assignment while still returning HTTP `202` immediately and exposing real-time stage progress via 1.8s polling.

---

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, Vite 6, Tailwind CSS v4 (`@tailwindcss/vite`), JavaScript / JSX |
| **Backend** | Python 3, FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2, Uvicorn |
| **OCR & Documents** | PyMuPDF (`pymupdf`), Pillow, `pytesseract`, Tesseract OCR |
| **LLM** | Groq Python SDK (`groq`), model configured via `GROQ_MODEL` |
| **Relational DB** | SQLite (`backend/invoices.db`) via SQLAlchemy |
| **Vector DB** | ChromaDB (`PersistentClient` in `backend/chroma_db`) |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`, local singleton) |
| **Async Workflow** | Plain Python services + FastAPI `BackgroundTasks` |
| **Testing** | `pytest`, `httpx`, FastAPI `TestClient` |

---

## 5. Folder Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes.py              # POST /api/invoices/upload, GET /api/invoices, POST /api/ask
│   │   ├── database/
│   │   │   ├── connection.py          # SQLAlchemy engine, SessionLocal, init_db
│   │   │   ├── models.py              # Invoice ORM model, ExactDecimal, status enums
│   │   │   └── repository.py          # Reusable rollback-safe persistence functions
│   │   ├── schemas/
│   │   │   └── invoice.py             # Pydantic extraction, API & Q&A schemas
│   │   ├── services/
│   │   │   ├── ocr_service.py         # Validation, PyMuPDF hybrid PDF & Pillow/Tesseract OCR
│   │   │   ├── extraction_service.py  # Groq JSON extraction & strict validation
│   │   │   ├── embedding_service.py   # Chunking, singleton all-MiniLM-L6-v2 & ChromaDB
│   │   │   ├── rag_service.py         # Grounded RAG, citations & deterministic SQL/Python math
│   │   │   └── workflow_service.py    # 3-stage pipeline, Decimal approval rules & email drafts
│   │   ├── config.py                  # pydantic-settings environment configuration
│   │   └── main.py                    # FastAPI app, lifespan init, scoped CORS, error handler
│   ├── chroma_db/                     # Persistent ChromaDB storage (gitignored)
│   ├── uploads/                       # Saved uploaded invoices (gitignored)
│   ├── tests/                         # 124 pytest unit, persistence, RAG, API & reliability tests
│   ├── .env.example                   # Environment template (safe to commit)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── UploadBox.jsx          # Drag-and-drop + file picker upload with validation
│   │   │   ├── InvoiceTable.jsx       # Invoice table + inline details & email draft viewer
│   │   │   ├── ProcessingStatus.jsx   # 3-stage OCR / Extraction / Indexing indicators
│   │   │   └── ChatPanel.jsx          # Grounded invoice Q&A with clickable source citations
│   │   ├── services/
│   │   │   └── api.js                 # Fetch wrapper for the 3 backend endpoints
│   │   ├── App.jsx                    # Single-page workspace with smart 1.8s polling
│   │   ├── index.css                  # Tailwind CSS v4 entry
│   │   └── main.jsx
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── sample_invoices/                   # 7 sample invoices (5 PDFs + 2 scanned images)
├── .gitignore
├── EXECUTIVE_SUMMARY.md               # ~500-word executive summary with Mermaid diagrams
└── README.md
```

---

## 6. Prerequisites

- **Python 3.11+** (tested on Python 3.14.0)
- **Node.js 20+** and **npm** (tested on Node v22.23.2 / npm 11.6.2)
- **Groq API Key** (free tier available at `https://console.groq.com/`)
- **Tesseract OCR** (required for scanned PDFs and PNG/JPG/JPEG image invoices; native digital PDFs work without it)

---

## 7. Tesseract OCR Installation

### Windows
1. Install via `winget` (fastest):
   ```powershell
   winget install UB-Mannheim.TesseractOCR
   ```
   Or download the UB-Mannheim Windows installer from `https://github.com/UB-Mannheim/tesseract/wiki` and keep the **English (`eng`)** language data selected.
2. Either add `C:\Program Files\Tesseract-OCR` to your Windows `PATH`, **or** set `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe` in `backend/.env` (the backend also auto-detects `C:\Program Files\Tesseract-OCR\tesseract.exe`).
3. Verify in a new terminal:
   ```powershell
   tesseract --version
   tesseract --list-langs
   ```

### macOS
```bash
brew install tesseract
```

### Ubuntu / Debian
```bash
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
```

---

## 8. Environment Setup

### Backend (`backend/.env`)
```powershell
# Windows (PowerShell)
cd backend
Copy-Item .env.example .env
```
```bash
# macOS / Linux
cd backend
cp .env.example .env
```
Add your `GROQ_API_KEY` in `backend/.env` (never commit `.env`):
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
DATABASE_URL=sqlite:///./invoices.db
APPROVAL_THRESHOLD=50000
MAX_FILE_SIZE_MB=10
MAX_PDF_PAGES=10
OCR_LANGUAGE=eng
TESSERACT_CMD=
```

### Frontend (`frontend/.env`)
```powershell
# Windows (PowerShell)
cd frontend
Copy-Item .env.example .env
```
```bash
# macOS / Linux
cd frontend
cp .env.example .env
```
`frontend/.env` contains only the backend URL (never put `GROQ_API_KEY` here):
```env
VITE_API_BASE_URL=http://localhost:8000
```

---

## 9. Backend Installation & Startup

Ensure `backend/.env` exists with your `GROQ_API_KEY` (Section 8), then run:

```powershell
# Windows (PowerShell)
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app.main:app --reload --reload-dir app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --reload-dir app --host 127.0.0.1 --port 8000
```

- Health check: `http://127.0.0.1:8000/`
- Swagger API docs: `http://127.0.0.1:8000/docs`

---

## 10. Frontend Installation & Startup

In a second terminal (after creating `frontend/.env` in Section 8):
```powershell
cd frontend
npm install
npm run dev
```

- Application UI: `http://localhost:5173/`
- Production build check: `npm run build`

---

## 11. Groq API Configuration

1. Create an API key in the Groq Console and set `GROQ_API_KEY` in `backend/.env`.
2. Verify active models available on your Groq account before changing `GROQ_MODEL`:
   ```powershell
   cd backend
   .\.venv\Scripts\python.exe -c "from app.config import settings; from groq import Groq; c = Groq(api_key=settings.groq_api_key); print('\n'.join(sorted(m.id for m in c.models.list().data)))"
   ```
3. Set `GROQ_MODEL` in `backend/.env` to a verified active chat model (verified on this account: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`).

---

## 12. Database & Vector Store Information

- **SQLite Database**: `backend/invoices.db` (created automatically on FastAPI startup via SQLAlchemy `Base.metadata.create_all`). Stores `invoices` table with exact `Decimal` strings, serialized `missing_fields`, OCR text/pages, stage statuses, approval status, and email drafts.
- **ChromaDB Vector Store**: `backend/chroma_db/` (`PersistentClient`, cosine collection `invoice_chunks`). Persists embeddings and chunk metadata (`invoice_id`, `file_name`, `page_number`, `chunk_index`) across restarts.
- **Embeddings**: Local `all-MiniLM-L6-v2` (384-dim) loaded once as a singleton, checking local HuggingFace cache first (`local_files_only=True`) before downloading on first run.
- Both `backend/invoices.db`, `backend/uploads/*`, and `backend/chroma_db/*` are excluded from Git via `.gitignore`.

---

## 13. How the Workflow Works

1. User uploads an invoice (`POST /api/invoices/upload`). File validation runs synchronously; accepted files are saved with a unique UUID filename, inserted into SQLite (`pending` stages, `overall_status="processing"`), and queued with FastAPI `BackgroundTasks` (HTTP `202`).
2. **Stage 1 — OCR**: Updates `ocr_status="processing"`. Runs PyMuPDF native text extraction and/or Tesseract OCR. Saves `raw_ocr_text` and page-level JSON, then marks `ocr_status="completed"` (or `"failed"` and halts dependent stages).
3. **Stage 2 — Extraction & Storage**: Updates `extraction_status="processing"`. Calls Groq for strict JSON extraction, validates with Pydantic, stores nullable fields + `missing_fields`, evaluates deterministic `Decimal` approval rules (`needs_approval`, `no_approval_required`, `needs_review`), generates a finance email draft if `needs_approval`, and marks `extraction_status="completed"`.
4. **Stage 3 — Vector Indexing**: Updates `indexing_status="processing"`. Chunks OCR text per page, embeds locally with `all-MiniLM-L6-v2`, upserts deterministic chunk IDs into persistent ChromaDB, confirms persistence via `get()`, and marks `indexing_status="completed"` and `overall_status="completed"` (or `"needs_review"` when extracted fields are missing).
5. The React UI polls `GET /api/invoices` every 1.8s while any invoice has `overall_status="processing"` and automatically stops polling once processing finishes.

---

## 14. Public API Endpoints

| Method & Path | Purpose | Status Codes |
|---|---|---|
| `POST /api/invoices/upload` | Multipart file upload (`file`). Validates, stores, queues background workflow. Returns `{invoice_id, file_name, overall_status, ocr_status, extraction_status, indexing_status, approval_status, message}`. | `202` Accepted, `400` Empty/corrupt/page limit, `409` Duplicate, `413` Too large, `415` Unsupported media type, `422` Missing file, `500` Server error |
| `GET /api/invoices` | Lists all stored invoices (newest first) with extracted fields, `missing_fields`, `review_required`, 3 stage statuses, `overall_status`, `approval_status`, `email_draft`, `error_message`, `created_at`. | `200` OK, `500` Server error |
| `POST /api/ask` | Accepts `{"question": "..."}` (1–1000 chars). Returns `{"answer": "...", "found": bool, "sources": [{"invoice_id", "file_name", "page_number", "chunk_index"}]}`. | `200` OK, `422` Empty/invalid body, `500` Server error |

*(A minimal `GET /` root health endpoint and FastAPI's built-in `/docs` Swagger UI are also available.)*

---

## 15. How to Run Tests

### Backend Test Suite (124 tests)
```powershell
# Windows (PowerShell)
cd backend
.\.venv\Scripts\pytest.exe -v
```
```bash
# macOS / Linux
cd backend
.venv/bin/pytest -v
```

### Run Individual Suites
```powershell
cd backend
.\.venv\Scripts\pytest.exe tests/test_ocr_service.py -v
.\.venv\Scripts\pytest.exe tests/test_extraction_service.py -v
.\.venv\Scripts\pytest.exe tests/test_database_persistence.py -v
.\.venv\Scripts\pytest.exe tests/test_workflow_service.py -v
.\.venv\Scripts\pytest.exe tests/test_embedding_service.py -v
.\.venv\Scripts\pytest.exe tests/test_rag_service.py -v
.\.venv\Scripts\pytest.exe tests/test_api_endpoints.py -v
.\.venv\Scripts\pytest.exe tests/test_phase10_reliability.py -v
```

### Verified Test Summary

| Test / Check | Expected Result | Actual Result | Pass/Fail |
|---|---|---|---|
| **Field extraction & validation** (`test_extraction_service.py`, `test_mandatory_1_extraction_validation`) | Valid fields parsed (`date`, `Decimal`, 3-letter ISO currency), missing fields saved as `null` + `review_required=True`, invalid dates/currencies/amounts rejected | `35/35` extraction tests + mandatory check passed; live Groq (`openai/gpt-oss-20b`) extracted exact fields cleanly | **Pass** |
| **Automation threshold rule** (`test_workflow_service.py`, `test_mandatory_2_threshold_rules_*`) | INR `60,000` → `needs_approval` + email draft; INR `50,000` & `40,000` → `no_approval_required`; missing total/currency & non-INR → `needs_review` | `16/16` workflow tests + mandatory threshold check passed; live INR `68,500` generated stored draft | **Pass** |
| **API validation** (`test_api_endpoints.py`, `test_mandatory_3_api_validation_errors`) | Empty file `400`, unsupported type `415`, oversized file `413`, empty question / malformed JSON / invalid payload `422` | `7/7` API tests + mandatory API validation check passed with exact HTTP codes and messages | **Pass** |
| **OCR / LLM / Indexing failure handling** (`test_ocr_service.py`, `test_mandatory_4_ocr_and_llm_failure_handling`, `test_failure_isolation_*`) | Missing Tesseract, unreadable docs, Groq failures, malformed LLM JSON, and ChromaDB failures mark only the failing stage `failed`, preserve earlier data, and never crash | `21/21` OCR tests + failure-handling & multi-invoice isolation tests passed; live missing-Tesseract PNG failed cleanly without affecting other invoices | **Pass** |
| **Database, Vector Indexing & Grounded RAG** (`test_database_persistence.py`, `test_embedding_service.py`, `test_rag_service.py`, `test_end_to_end_integration_*`) | Exact `Decimal` round-trip, persistent ChromaDB without retry duplicates, grounded answers with real citations, exact not-found fallback, mixed-currency SQL/Python totals | `13` DB + `12` embedding + `9` RAG + full end-to-end integration tests passed (**124/124 total**) | **Pass** |
| **Frontend production build** (`npm --prefix frontend run build`) | Clean Vite + Tailwind CSS bundle with zero errors | Built cleanly in `3.16s` (`34 modules transformed`) | **Pass** |

### Frontend Build Verification
```powershell
cd frontend
npm run build
```

---

## 16. Known Limitations

- **Background Processing**: Uses FastAPI in-process `BackgroundTasks`—appropriate for this single-process assignment, not a crash-durable distributed job queue.
- **Tesseract OCR Dependency**: Scanned PDFs and PNG/JPG/JPEG images require the native Tesseract OCR binary installed locally (see Section 7). Digital PDFs with embedded text work without Tesseract.
- **Currency Conversion**: Non-INR invoices (e.g., USD, EUR) are intentionally flagged `needs_review` for approval and separated by currency in total/average queries because FX conversion is outside project scope.
- **OCR & Extraction Accuracy**: Real-world scan quality (blur, skew, handwriting) affects OCR fidelity; ambiguous or missing fields are stored as `null` and flagged for human review rather than guessed.
- **Deterministic Query Patterns**: Exact SQL/Python routing handles standard count, total sum, average, and approval/review list questions; ad-hoc natural-language questions route to vector RAG.

---

## 17. Mandatory Demonstration Instructions

Start both servers (Sections 9 & 10) and open `http://localhost:5173/`. Seven validated sample invoices (including two scanned images — PNG and JPEG) are ready in `sample_invoices/`:

| File | Format | Amount & Currency | Purpose / Expected Behavior |
|---|---|---|---|
| `invoice_scanned_below_threshold.png` | Scanned PNG | `INR 25,000.00` | Demo 1 (Scanned image OCR → `No Approval Required`) |
| `invoice_scanned_above_threshold.jpg` | Scanned JPEG | `INR 82,600.00` | Scanned JPEG OCR → `Needs Approval` + Finance Email Draft |
| `invoice_below_threshold.pdf` | Digital PDF (1p) | `INR 38,500.00` | Demo 2 (RAG Q&A + citation, `No Approval Required`) |
| `invoice_above_threshold.pdf` | Digital PDF (2p) | `INR 68,500.00` | Demo 3 (`Needs Approval` + Email Draft + Page 2 SLA citation) |
| `invoice_exact_threshold.pdf` | Digital PDF (1p) | `INR 50,000.00` | Boundary rule (`<= 50,000` → `No Approval Required`) |
| `invoice_usd_review.pdf` | Digital PDF (1p) | `USD 1,250.00` | Non-INR currency → `Needs Review` + mixed-currency totals |
| `invoice_missing_date_review.pdf` | Digital PDF (1p) | `INR 18,000.00` | Missing `invoice_date` stays `null` → `Needs Review` |

1. **Demonstration 1 — Scanned Invoice Upload**:
   - After installing Tesseract OCR (Section 7), upload `sample_invoices/invoice_scanned_below_threshold.png` or `sample_invoices/invoice_scanned_above_threshold.jpg`.
   - Observe the row appear immediately and poll through **OCR → Extraction → Indexing → Completed** with extracted vendor, invoice number, date, total, and currency.
2. **Demonstration 2 — Grounded RAG Question Answering**:
   - Upload `sample_invoices/invoice_below_threshold.pdf` (and/or `sample_invoices/invoice_above_threshold.pdf`).
   - Ask `"Where is the delivery location for Horizon Logistics?"` → cites `invoice_below_threshold.pdf · p.1` (`Mumbai Central Warehouse`), or `"What is Acme Cloud Services' uptime SLA?"` → cites `invoice_above_threshold.pdf · p.2` (`99.95%`).
3. **Demonstration 3 — Approval Automation (> INR 50,000)**:
   - Upload `sample_invoices/invoice_above_threshold.pdf` (`INR 68,500.00`) or `sample_invoices/invoice_scanned_above_threshold.jpg` (`INR 82,600.00`).
   - Verify `Workflow: Completed` alongside `Approval: Needs Approval`. Click **Inspect** to view and copy the stored **Finance Approval Email Draft** (`Draft only · Not sent`).
4. **Demonstration 4 — Unsupported Question**:
   - Ask: `"What is the vendor's corporate bank SWIFT code?"`
   - Verify the response states exactly: `"I couldn't find this information in the uploaded invoices."` with no fabricated citations.
5. **Demonstration 5 — Invalid / Unreadable File**:
   - Attempt to upload a `.txt` file or corrupt PDF.
   - Verify a clear validation error banner is displayed, existing uploaded invoices remain accessible, and no false `Completed` status appears.
6. **Bonus — Missing Fields, Boundary Rule & Mixed Currencies**:
   - Upload `sample_invoices/invoice_exact_threshold.pdf` (`INR 50,000.00` → `No Approval Required`), `sample_invoices/invoice_missing_date_review.pdf` (null date → `Needs Review`), and `sample_invoices/invoice_usd_review.pdf` (`USD 1,250.00` → `Needs Review`).
   - Ask `"How many invoices are uploaded?"` and `"What is the total invoice amount?"` to verify exact SQL/Python `Decimal` counts and per-currency totals.

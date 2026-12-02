# Executive Summary — Invoice Intelligence Assistant

## Approach & Objectives

Manual invoice entry is slow, error-prone, and difficult to audit. I built **Invoice Intelligence Assistant** as a minimal, single-page full-stack application that ingests scanned image and PDF invoices, extracts validated financial metadata, flags high-value invoices for approval, and answers natural-language questions strictly grounded in uploaded evidence. Rather than introducing heavy orchestration frameworks, I prioritized deterministic correctness, fault isolation, and clean local reproducibility.

## Architecture & Technology Choices

A **React 19 + Vite + Tailwind CSS** single-page frontend communicates with a **FastAPI** backend exposing strictly three business endpoints: `POST /api/invoices/upload`, `GET /api/invoices`, and `POST /api/ask`. Relational state persists in **SQLite** (SQLAlchemy), vector embeddings persist locally in **ChromaDB**, local embeddings use **Sentence Transformers (`all-MiniLM-L6-v2`)**, and structured extraction plus grounded synthesis use the **Groq Python SDK** (`openai/gpt-oss-20b`, configured via environment variables). Plain Python services and FastAPI `BackgroundTasks` keep async execution lightweight without Redis, Celery, or LangChain.

```mermaid
flowchart LR
    UI["React + Vite UI"] -->|"POST /api/invoices/upload (202)"| VAL["File & Magic-Byte Validation"]
    VAL --> DB[("SQLite (invoices.db)")]
    VAL --> BG["FastAPI BackgroundTasks"]
    BG --> S1["1. OCR (PyMuPDF / Tesseract)"]
    S1 --> S2["2. Groq JSON + Pydantic + Decimal Rules"]
    S2 --> DB
    S2 --> S3["3. Chunking + all-MiniLM-L6-v2"]
    S3 --> VDB[("ChromaDB (chroma_db)")]
    UI -->|"GET /api/invoices (1.8s poll)"| DB
    UI -->|"POST /api/ask"| QA["Grounded RAG & SQL Router"]
    QA --> DB
    QA --> VDB
```

## How OCR, Extraction, Workflow & RAG Work

1. **Hybrid OCR (`ocr_service.py`)**: Files pass extension, MIME, size (10 MB), page-limit (10 pages), and magic-byte validation. PyMuPDF extracts native digital PDF text directly without unnecessary OCR, falling back to 300-DPI rendering and Tesseract OCR for scanned pages and PNG/JPEG images while preserving page numbers.
2. **Validated Extraction (`extraction_service.py`)**: OCR text is processed by Groq (`temperature=0`, JSON mode) and validated via Pydantic (`vendor_name`, `invoice_number`, ISO `invoice_date`, non-negative `Decimal` `total_amount`, ISO-4217 `currency`). Missing or ambiguous fields remain `null` and flag `review_required`.
3. **Workflow & Approval Automation (`workflow_service.py`)**: Three stages (**OCR → Extraction & Storage → Vector Indexing**) persist independent statuses (`pending`, `processing`, `completed`, `failed`). Deterministic Python `Decimal` rules evaluate the INR 50,000 threshold separately from processing status: INR totals above 50,000 trigger `needs_approval` with a stored finance email draft (never sent); missing totals or non-INR currencies trigger `needs_review`.
4. **Grounded RAG & Deterministic Math (`embedding_service.py`, `rag_service.py`)**: Pages split into ~500-token chunks (~80-token overlap) with deterministic IDs (`invoice_{id}_chunk_{index}`) and file/page metadata. Counts, sums, and averages run deterministically in SQLite/Python `Decimal` (separating mixed currencies). Document questions query indexed-only ChromaDB chunks, apply a cosine relevance threshold before calling Groq, build citations strictly from retrieved metadata, and return `"I couldn't find this information in the uploaded invoices."` when evidence is absent.

```mermaid
flowchart TD
    Q["User Question (POST /api/ask)"] --> ROUTE{"Exact Count / Sum / Avg?"}
    ROUTE -->|"Yes"| SQL["SQLite + Python Decimal Math (Per Currency)"]
    SQL --> ANS1["Answer + DB Invoice Citations"]
    ROUTE -->|"No"| EMB["Embed Query (Singleton all-MiniLM-L6-v2)"]
    EMB --> RET["ChromaDB Top-4 Query (Indexed Invoices Only)"]
    RET --> GATE{"Relevance >= 0.25?"}
    GATE -->|"No"| NF["Return Exact Not-Found Fallback (Skip Groq)"]
    GATE -->|"Yes"| LLM["Groq Grounded Synthesis (Evidence Only)"]
    LLM --> CIT["Verify Citations from Chunk Metadata"]
    CIT --> ANS2["Answer + File & Page Citations"]
```

## Key Challenges & Solutions

- **SQLite Float Rounding**: I replaced SQLite `NUMERIC` with a custom `ExactDecimal` string-backed SQLAlchemy type for exact financial arithmetic.
- **Idempotent Vector Indexing**: I used deterministic chunk IDs, ChromaDB `upsert`, stale-chunk pruning, and post-upsert `get()` confirmation to prevent duplicate or unconfirmed vectors.
- **Model Availability & Latency**: I verified active Groq models live to avoid deprecated IDs and implemented local-cache-first singleton loading to eliminate repeated embedding startup delays.
- **Failure Isolation**: I structured stage-level commits to preserve prior data on downstream failure and scoped duplicate hashing to exclude failed attempts so retries succeed. I verified all reliability rules with **124 pytest checks**.

## Known Limitations & Future Improvements

In-process `BackgroundTasks` lacks crash recovery across restarts, scanned-image OCR requires a local Tesseract binary, and non-INR invoices require manual review without FX conversion. With more time, I would add a durable worker queue, pre-OCR image deskewing/denoising, inline UI editing for `needs_review` fields, and hybrid BM25 + vector search for exact line-item queries.

"""FastAPI application entry point for Invoice Intelligence Assistant."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.config import settings
from app.database.connection import init_db, verify_db_connection

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize local storage directories and SQLite database on startup."""
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_db_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    description="Invoice Intelligence Assistant: OCR, RAG & Workflow Automation",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

app.include_router(api_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected server errors without leaking stack traces or secrets."""
    logger.exception("Unhandled application error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred."},
    )


@app.get("/", tags=["Health"])
def root_health() -> dict[str, object]:
    """Return basic application and database readiness status."""
    db_ok = verify_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "service": settings.app_name,
        "database_connected": db_ok,
    }

"""Phase 1 initialization tests for FastAPI, configuration, and SQLite."""

from decimal import Decimal

from fastapi.testclient import TestClient

from app.config import settings
from app.database.connection import init_db, verify_db_connection
from app.main import app


def test_settings_defaults():
    assert settings.approval_threshold == Decimal("50000")
    assert settings.max_file_size_mb == 10
    assert settings.max_pdf_pages == 10
    assert settings.ocr_language == "eng"
    assert settings.database_url.startswith("sqlite")


def test_sqlite_initialization_and_query():
    init_db()
    assert verify_db_connection() is True


def test_root_health_and_swagger_docs():
    with TestClient(app) as client:
        root_response = client.get("/")
        assert root_response.status_code == 200
        payload = root_response.json()
        assert payload["status"] == "ok"
        assert payload["database_connected"] is True

        docs_response = client.get("/docs")
        assert docs_response.status_code == 200
        assert "Swagger UI" in docs_response.text or "swagger-ui" in docs_response.text

        openapi_response = client.get("/openapi.json")
        assert openapi_response.status_code == 200
        assert openapi_response.json()["info"]["title"] == settings.app_name

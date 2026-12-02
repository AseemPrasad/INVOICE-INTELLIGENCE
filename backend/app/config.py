"""Application configuration loaded from environment variables."""

from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for the Invoice Intelligence backend."""

    app_name: str = "Invoice Intelligence Assistant"
    groq_api_key: str = ""
    groq_model: str = ""
    database_url: str = "sqlite:///./invoices.db"
    approval_threshold: Decimal = Decimal("50000")
    max_file_size_mb: int = 10
    max_pdf_pages: int = 10
    ocr_language: str = "eng"
    tesseract_cmd: str = ""
    embedding_model_name: str = "all-MiniLM-L6-v2"
    chroma_collection_name: str = "invoice_chunks"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    uploads_dir: Path = BACKEND_DIR / "uploads"
    chroma_db_dir: Path = BACKEND_DIR / "chroma_db"

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()

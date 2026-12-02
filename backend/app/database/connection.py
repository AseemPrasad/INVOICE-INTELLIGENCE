"""SQLAlchemy engine, session factory, and SQLite initialization utilities."""

from collections.abc import Generator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


def create_db_engine(database_url: str) -> Engine:
    """Build a SQLAlchemy engine configured cleanly for SQLite or another DB URL."""
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


def create_session_factory(bind_engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to the given engine."""
    return sessionmaker(autocommit=False, autoflush=False, bind=bind_engine, future=True)


engine = create_db_engine(settings.database_url)
SessionLocal = create_session_factory(engine)


def init_db(bind_engine: Engine | None = None) -> None:
    """Create database tables for registered models and verify connectivity."""
    target_engine = bind_engine or engine
    # Import models so metadata is populated before create_all.
    from app.database import models  # noqa: F401

    Base.metadata.create_all(bind=target_engine)
    verify_db_connection(target_engine)


def verify_db_connection(bind_engine: Engine | None = None) -> bool:
    """Execute a lightweight query to confirm SQLite connectivity."""
    target_engine = bind_engine or engine
    with target_engine.connect() as connection:
        result = connection.execute(text("SELECT 1")).scalar_one()
        return result == 1


def get_db() -> Generator[Session, None, None]:
    """Yield a database session per request and close it afterward."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

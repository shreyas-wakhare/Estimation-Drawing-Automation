"""SQLAlchemy database engine, session factory, and schema initialization."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import STORAGE_ROOT, get_settings


class Base(DeclarativeBase):
    """Base declarative class for all DWEX SQLAlchemy ORM models."""


def _build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine supporting both SQLite and PostgreSQL URLs."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine_instance = create_engine(
        database_url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=True,
    )

    if is_sqlite:
        @event.listens_for(engine_instance, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return engine_instance


STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
engine: Engine = _build_engine(get_settings().get_database_url())
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
)


def _ensure_uploaded_documents_columns(target_engine: Engine) -> None:
    """Idempotently add Phase 3+ DWG/integrity columns to existing SQLite databases."""
    inspector = inspect(target_engine)
    if "uploaded_documents" not in inspector.get_table_names():
        return
    existing_cols = {col["name"] for col in inspector.get_columns("uploaded_documents")}
    migrations: list[tuple[str, str]] = [
        ("file_format", "VARCHAR(16) NOT NULL DEFAULT 'PDF'"),
        ("sha256_checksum", "VARCHAR(64) NOT NULL DEFAULT ''"),
        ("dwg_version", "VARCHAR(32)"),
        ("conversion_status", "VARCHAR(40) NOT NULL DEFAULT 'LOSSLESS_VERIFIED'"),
        ("conversion_engine", "VARCHAR(64)"),
        ("integrity_verified", "BOOLEAN NOT NULL DEFAULT 1"),
        ("integrity_notes", "TEXT"),
        ("converted_dxf_filename", "VARCHAR(255)"),
    ]
    with target_engine.begin() as conn:
        for col_name, col_ddl in migrations:
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE uploaded_documents ADD COLUMN {col_name} {col_ddl}"))


def _ensure_workspace_state_columns(target_engine: Engine) -> None:
    """Idempotently add Phase A adaptive plot-crop columns to existing SQLite databases."""
    inspector = inspect(target_engine)
    if "estimation_workspace_states" not in inspector.get_table_names():
        return
    existing_cols = {col["name"] for col in inspector.get_columns("estimation_workspace_states")}
    migrations: list[tuple[str, str]] = [
        ("plot_crop_box_json", "TEXT"),
        ("has_right_side_notes", "BOOLEAN NOT NULL DEFAULT 0"),
        ("sheet_notes_text", "TEXT"),
        ("datum_status", "VARCHAR(40) NOT NULL DEFAULT 'DMD_DIRECT'"),
        ("datum_offset_m", "VARCHAR(24) NOT NULL DEFAULT '0.00'"),
        ("datum_rule_summary", "VARCHAR(320)"),
        ("site_parameters_json", "TEXT"),
        ("pins_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("pile_items_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("pile_defaults_json", "TEXT"),
    ]
    with target_engine.begin() as conn:
        for col_name, col_ddl in migrations:
            if col_name not in existing_cols:
                conn.execute(
                    text(
                        f"ALTER TABLE estimation_workspace_states ADD COLUMN {col_name} {col_ddl}"
                    )
                )


def init_db() -> None:
    """Create all registered ORM tables if they do not already exist."""
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    # Import domain models before metadata.create_all so every table is registered.
    from app.domains.estimations import models as _estimations_models  # noqa: F401
    from app.domains.level_verification import models as _level_verification_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_uploaded_documents_columns(engine)
    _ensure_workspace_state_columns(engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

"""SQLAlchemy ORM models for uploaded documents and Stage 2/3 workspace state."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.schemas.canonical import DrawingExtractionMode


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UploadedDocumentRecord(Base):
    """Persisted Stage 1 uploaded document metadata linked to an EstimationRecord."""

    __tablename__ = "uploaded_documents"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    estimation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("estimations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    category: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="structural_drawings",
    )
    role: Mapped[str] = mapped_column(String(40), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False, default="PDF")
    content_type: Mapped[str] = mapped_column(String(120), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    dwg_version: Mapped[str | None] = mapped_column(String(32), nullable=True, default=None)
    conversion_status: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default="NATIVE_DOCUMENT",
    )
    conversion_engine: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    integrity_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    integrity_notes: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    converted_dxf_filename: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_vector_pdf: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )


class EstimationWorkspaceStateRecord(Base):
    """Persisted Stage 2 extraction draft and Stage 3 Civil Engineer Verification Gate state."""

    __tablename__ = "estimation_workspace_states"

    estimation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("estimations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    detected_mode: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default=DrawingExtractionMode.AUTO_DETECT.value,
    )
    formula_summary: Mapped[str | None] = mapped_column(String(300), nullable=True)
    plot_base_filename: Mapped[str | None] = mapped_column(String(120), nullable=True)
    plot_image_width_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    plot_image_height_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    plot_crop_box_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    has_right_side_notes: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sheet_notes_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    datum_status: Mapped[str] = mapped_column(String(40), nullable=False, default="DMD_DIRECT")
    datum_offset_m: Mapped[str] = mapped_column(String(24), nullable=False, default="0.00")
    datum_rule_summary: Mapped[str | None] = mapped_column(String(320), nullable=True)
    site_parameters_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    soil_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    levels_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    pins_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    zones_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    pile_items_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    pile_defaults_json: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    engineer_notes_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    is_engineer_approved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )

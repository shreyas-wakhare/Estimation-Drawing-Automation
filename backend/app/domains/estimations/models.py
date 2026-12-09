"""SQLAlchemy ORM persistence model for Stage 0 Estimation Project Cards."""

from __future__ import annotations

from datetime import date, datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, Date, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.config import DEFAULT_SUB_CONTRACTOR
from app.core.database import Base
from app.schemas.canonical import DrawingExtractionMode, EstimationStage


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class EstimationRecord(Base):
    """Persisted DWEX Estimation Project Card and workflow stage tracker."""

    __tablename__ = "estimations"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    estimation_number: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        index=True,
        nullable=False,
    )
    estimation_date: Mapped[date] = mapped_column(Date, nullable=False)
    client_name: Mapped[str] = mapped_column(String(200), nullable=False)
    project_title: Mapped[str] = mapped_column(String(300), nullable=False)
    consultant: Mapped[str] = mapped_column(String(200), nullable=False)
    shoring_contractor: Mapped[str] = mapped_column(String(200), nullable=False)
    sub_contractor: Mapped[str] = mapped_column(
        String(250),
        nullable=False,
        default=DEFAULT_SUB_CONTRACTOR,
    )
    sign_and_stamp_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    use_default_stamp: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
    custom_stamp_filename: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        default=None,
    )
    current_stage: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default=EstimationStage.STAGE_0_METADATA.value,
    )
    drawing_mode: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default=DrawingExtractionMode.AUTO_DETECT.value,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )

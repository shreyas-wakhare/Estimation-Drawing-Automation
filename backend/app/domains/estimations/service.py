"""Business logic service for Stage 0 Estimation Project Cards and DWEX stamp assets."""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path

from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import DEFAULT_SUB_CONTRACTOR
from app.core.storage import (
    delete_estimation_storage,
    get_estimation_dir,
    get_or_create_default_dwex_stamp_path,
    save_estimation_stamp,
)
from app.domains.estimations.models import EstimationRecord
from app.schemas.canonical import (
    DrawingExtractionMode,
    EstimationCreate,
    EstimationListResponse,
    EstimationResponse,
    EstimationStage,
    EstimationUpdate,
    STAGE_TO_WORKFLOW_STATUS,
)

_EST_NUM_RE = re.compile(r"^EST-(\d{4})-(\d+)$", re.IGNORECASE)


class EstimationNotFoundError(LookupError):
    """Raised when a requested estimation project ID does not exist."""


class DuplicateEstimationNumberError(ValueError):
    """Raised when an estimation number is already registered in the database."""


def _to_response(record: EstimationRecord) -> EstimationResponse:
    """Map an ORM EstimationRecord to the canonical Stage 0 API response schema."""
    has_custom_stamp = bool(record.custom_stamp_filename)
    stamp_url: str | None = None
    if record.sign_and_stamp_enabled:
        if has_custom_stamp and not record.use_default_stamp:
            stamp_url = f"/api/estimations/{record.id}/stamp"
        else:
            stamp_url = "/api/estimations/assets/default-stamp"

    stage = EstimationStage(record.current_stage)
    return EstimationResponse(
        id=record.id,
        estimation_number=record.estimation_number,
        estimation_date=record.estimation_date,
        client_name=record.client_name,
        project_title=record.project_title,
        consultant=record.consultant,
        shoring_contractor=record.shoring_contractor,
        sub_contractor=record.sub_contractor,
        sign_and_stamp_enabled=record.sign_and_stamp_enabled,
        use_default_stamp=record.use_default_stamp,
        current_stage=stage,
        workflow_status=STAGE_TO_WORKFLOW_STATUS[stage],
        drawing_mode=DrawingExtractionMode(record.drawing_mode),
        has_custom_stamp=has_custom_stamp,
        stamp_url=stamp_url,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def suggest_next_estimation_number(db: Session) -> str:
    """Compute the next sequential DWEX estimation number for the current year."""
    current_year = date.today().year
    existing_numbers = db.scalars(select(EstimationRecord.estimation_number)).all()

    highest_seq = 0
    for number in existing_numbers:
        match = _EST_NUM_RE.match(number.strip())
        if match and int(match.group(1)) == current_year:
            highest_seq = max(highest_seq, int(match.group(2)))

    return f"EST-{current_year}-{highest_seq + 1:03d}"


def list_estimations(db: Session, search: str | None = None) -> EstimationListResponse:
    """Return all Estimation Project Cards ordered most-recently-updated first."""
    stmt = select(EstimationRecord).order_by(desc(EstimationRecord.updated_at))
    records = list(db.scalars(stmt).all())

    if search and search.strip():
        needle = search.strip().lower()
        records = [
            rec
            for rec in records
            if needle in rec.estimation_number.lower()
            or needle in rec.client_name.lower()
            or needle in rec.project_title.lower()
            or needle in rec.consultant.lower()
        ]

    items = [_to_response(rec) for rec in records]
    return EstimationListResponse(
        items=items,
        total=len(items),
        suggested_next_number=suggest_next_estimation_number(db),
    )


def get_estimation_record(db: Session, estimation_id: str) -> EstimationRecord:
    """Fetch a raw ORM EstimationRecord or raise EstimationNotFoundError."""
    record = db.get(EstimationRecord, estimation_id)
    if record is None:
        raise EstimationNotFoundError(f"Estimation '{estimation_id}' was not found.")
    return record


def get_estimation(db: Session, estimation_id: str) -> EstimationResponse:
    """Fetch a single Estimation Project Card by ID."""
    record = get_estimation_record(db, estimation_id)
    return _to_response(record)


def create_estimation(db: Session, payload: EstimationCreate) -> EstimationResponse:
    """Create and persist a new Stage 0 Estimation Project Card with isolated storage."""
    existing = db.scalar(
        select(EstimationRecord).where(
            EstimationRecord.estimation_number == payload.estimation_number
        )
    )
    if existing is not None:
        raise DuplicateEstimationNumberError(
            f"Estimation number '{payload.estimation_number}' already exists."
        )

    record = EstimationRecord(
        estimation_number=payload.estimation_number,
        estimation_date=payload.estimation_date,
        client_name=payload.client_name,
        project_title=payload.project_title,
        consultant=payload.consultant,
        shoring_contractor=payload.shoring_contractor,
        sub_contractor=DEFAULT_SUB_CONTRACTOR,
        sign_and_stamp_enabled=payload.sign_and_stamp_enabled,
        use_default_stamp=payload.use_default_stamp,
        current_stage=EstimationStage.STAGE_0_METADATA.value,
        drawing_mode=DrawingExtractionMode.AUTO_DETECT.value,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateEstimationNumberError(
            f"Estimation number '{payload.estimation_number}' already exists."
        ) from exc

    db.refresh(record)
    get_estimation_dir(record.id, create=True)
    return _to_response(record)


def update_estimation(
    db: Session,
    estimation_id: str,
    payload: EstimationUpdate,
) -> EstimationResponse:
    """Update editable Stage 0 metadata fields on an existing estimation card."""
    record = get_estimation_record(db, estimation_id)
    updates = payload.model_dump(exclude_unset=True)

    for field_name, value in updates.items():
        setattr(record, field_name, value)

    record.updated_at = datetime.now(timezone.utc)
    db.add(record)
    db.commit()
    db.refresh(record)
    return _to_response(record)


def upload_custom_stamp(
    db: Session,
    estimation_id: str,
    filename: str,
    content_type: str | None,
    content: bytes,
) -> EstimationResponse:
    """Validate and attach a custom DWEX stamp/signature image to an estimation."""
    record = get_estimation_record(db, estimation_id)
    saved_path = save_estimation_stamp(
        estimation_id=record.id,
        filename=filename,
        content_type=content_type,
        content=content,
    )
    record.custom_stamp_filename = saved_path.name
    record.sign_and_stamp_enabled = True
    record.use_default_stamp = False
    record.updated_at = datetime.now(timezone.utc)

    db.add(record)
    db.commit()
    db.refresh(record)
    return _to_response(record)


def resolve_stamp_file_path(db: Session, estimation_id: str) -> Path:
    """Resolve the active stamp PNG/JPEG path for an estimation (custom or default DWEX seal)."""
    record = get_estimation_record(db, estimation_id)
    if record.custom_stamp_filename and not record.use_default_stamp:
        estimation_dir = get_estimation_dir(record.id, create=False)
        custom_path = (estimation_dir / record.custom_stamp_filename).resolve()
        if custom_path.exists() and custom_path.is_relative_to(estimation_dir.resolve()):
            return custom_path
    return get_or_create_default_dwex_stamp_path()


def delete_estimation(db: Session, estimation_id: str) -> None:
    """Delete an Estimation Project Card and clean up its isolated storage directory."""
    record = get_estimation_record(db, estimation_id)
    db.delete(record)
    db.commit()
    delete_estimation_storage(estimation_id)

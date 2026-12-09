"""FastAPI HTTP router for Stage 0 Estimation Project Cards and DWEX stamp assets."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.storage import StorageValidationError, get_or_create_default_dwex_stamp_path
from app.domains.estimations import service
from app.domains.estimations.service import (
    DuplicateEstimationNumberError,
    EstimationNotFoundError,
)
from app.schemas.canonical import (
    EstimationCreate,
    EstimationListResponse,
    EstimationResponse,
    EstimationUpdate,
)

router = APIRouter(prefix="/api/estimations", tags=["Stage 0 — Estimations"])


@router.get(
    "/assets/default-stamp",
    summary="Fetch built-in DWEX company seal & engineer signature PNG",
)
def get_default_stamp_asset() -> FileResponse:
    """Serve the deterministic built-in DWEX Dubai company seal and signature PNG."""
    stamp_path = get_or_create_default_dwex_stamp_path()
    return FileResponse(path=stamp_path, media_type="image/png")


@router.get(
    "",
    response_model=EstimationListResponse,
    summary="List all Estimation Project Cards",
)
def list_estimations_endpoint(
    search: str | None = Query(default=None, max_length=120),
    db: Session = Depends(get_db),
) -> EstimationListResponse:
    return service.list_estimations(db, search=search)


@router.post(
    "",
    response_model=EstimationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new Estimation Project Card",
)
def create_estimation_endpoint(
    payload: EstimationCreate,
    db: Session = Depends(get_db),
) -> EstimationResponse:
    try:
        return service.create_estimation(db, payload)
    except DuplicateEstimationNumberError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/{estimation_id}",
    response_model=EstimationResponse,
    summary="Get a single Estimation Project Card by ID",
)
def get_estimation_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> EstimationResponse:
    try:
        return service.get_estimation(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{estimation_id}",
    response_model=EstimationResponse,
    summary="Update editable Stage 0 metadata on an Estimation Project Card",
)
def update_estimation_endpoint(
    estimation_id: str,
    payload: EstimationUpdate,
    db: Session = Depends(get_db),
) -> EstimationResponse:
    try:
        return service.update_estimation(db, estimation_id, payload)
    except EstimationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/{estimation_id}/stamp",
    response_model=EstimationResponse,
    summary="Upload a custom PNG/JPG DWEX seal or engineer signature",
)
async def upload_stamp_endpoint(
    estimation_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> EstimationResponse:
    content = await file.read()
    try:
        return service.upload_custom_stamp(
            db=db,
            estimation_id=estimation_id,
            filename=file.filename or "",
            content_type=file.content_type,
            content=content,
        )
    except EstimationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except StorageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get(
    "/{estimation_id}/stamp",
    summary="Fetch the active stamp image (custom or built-in DWEX seal) for an estimation",
)
def get_estimation_stamp_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    try:
        stamp_path = service.resolve_stamp_file_path(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    media_type = "image/jpeg" if stamp_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return FileResponse(path=stamp_path, media_type=media_type)


@router.delete(
    "/{estimation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an Estimation Project Card and its isolated storage",
)
def delete_estimation_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> Response:
    try:
        service.delete_estimation(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)

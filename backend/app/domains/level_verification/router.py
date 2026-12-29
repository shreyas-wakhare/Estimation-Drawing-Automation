"""FastAPI router for Stage 1 Document Upload, Stage 2 Extraction, and Stage 3 Verification Gate."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.storage import DwgValidationError, StorageValidationError
from app.domains.estimations.service import EstimationNotFoundError
from app.domains.level_verification import condition2_service, service
from app.domains.level_verification.service import (
    DocumentNotFoundError,
    ExtractionPreconditionError,
)
from app.schemas.canonical import (
    ApplyDatumOffsetRequest,
    ApproveLevelsPayload,
    Condition2DefaultsUpdateRequest,
    CreatePileItemRequest,
    CropPlotRequest,
    DocumentListResponse,
    DrawingExtractionMode,
    EstimationWorkspace,
    ExtractionRequest,
    SiteParametersRequest,
    UpdatePileItemRequest,
)

router = APIRouter(prefix="/api/estimations", tags=["Stages 1–3 — Upload, Extraction & Verification"])


@router.put(
    "/{estimation_id}/site-parameters",
    response_model=EstimationWorkspace,
    summary="Stage 1A: Save pre-upload site datum, GWT, plot dimensions, and extraction condition",
)
def save_site_parameters_endpoint(
    estimation_id: str,
    payload: SiteParametersRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return service.save_site_parameters(db=db, estimation_id=estimation_id, payload=payload)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{estimation_id}/documents",
    response_model=DocumentListResponse,
    summary="List uploaded Soil Report and Structural Drawings for an estimation",
)
def get_documents_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    try:
        return service.list_documents(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{estimation_id}/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload Soil Report PDF and/or Plot/Structural Drawings (PDF/DXF)",
)
async def upload_documents_endpoint(
    estimation_id: str,
    soil_report: UploadFile | None = File(default=None),
    structural_drawings: list[UploadFile] = File(default=[]),
    extraction_mode: DrawingExtractionMode = Form(default=DrawingExtractionMode.AUTO_DETECT),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    soil_tuple: tuple[str, str | None, bytes] | None = None
    if soil_report is not None and (soil_report.filename or "").strip():
        soil_tuple = (
            soil_report.filename or "",
            soil_report.content_type,
            await soil_report.read(),
        )

    drawings_list: list[tuple[str, str | None, bytes]] = []
    for item in structural_drawings:
        if (item.filename or "").strip():
            drawings_list.append((item.filename or "", item.content_type, await item.read()))

    try:
        return service.upload_documents(
            db=db,
            estimation_id=estimation_id,
            soil_report_upload=soil_tuple,
            structural_uploads=drawings_list,
            extraction_mode=extraction_mode,
        )
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DwgValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except StorageValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete(
    "/{estimation_id}/documents/{document_id}",
    response_model=DocumentListResponse,
    summary="Delete an uploaded document from an estimation",
)
def delete_document_endpoint(
    estimation_id: str,
    document_id: str,
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    try:
        return service.delete_document(db, estimation_id, document_id)
    except (EstimationNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{estimation_id}/plot-base",
    summary="Fetch rendered 2400px plot_base.png for Stage 3 preview and Stage 4 polygon overlays",
)
def get_plot_base_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    try:
        plot_path = service.resolve_plot_base_path(db, estimation_id)
    except (EstimationNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FileResponse(path=plot_path, media_type="image/png")


@router.post(
    "/{estimation_id}/crop-plot",
    response_model=EstimationWorkspace,
    summary="Focus/crop or reset the primary plot viewport and re-render plot_base.png at 2400px",
)
def crop_plot_endpoint(
    estimation_id: str,
    payload: CropPlotRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return service.crop_plot(db=db, estimation_id=estimation_id, payload=payload)
    except (EstimationNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ExtractionPreconditionError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/{estimation_id}/extract",
    response_model=EstimationWorkspace,
    summary="Run Stage 2 Soil + 3-Condition Drawing Extraction + Polygon Detection pipeline",
)
def run_extraction_endpoint(
    estimation_id: str,
    payload: ExtractionRequest | None = None,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return service.run_extraction(
            db=db,
            estimation_id=estimation_id,
            extraction_mode_override=payload.extraction_mode if payload else None,
            condition1_sub_mode_override=payload.condition1_sub_mode if payload else None,
        )
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ExtractionPreconditionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get(
    "/{estimation_id}/workspace",
    response_model=EstimationWorkspace,
    summary="Return canonical EstimationWorkspace state across Stages 0–3",
)
def get_workspace_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return service.get_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{estimation_id}/apply-datum-offset",
    response_model=EstimationWorkspace,
    summary="Apply or clear a local-to-DMD datum offset across extracted levels using Decimal math",
)
def apply_datum_offset_endpoint(
    estimation_id: str,
    payload: ApplyDatumOffsetRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return service.apply_workspace_datum_offset(
            db=db,
            estimation_id=estimation_id,
            payload=payload,
        )
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.put(
    "/{estimation_id}/pile-defaults",
    response_model=EstimationWorkspace,
    summary="Condition 2 Stage 3: Update global Datum, GWT, default PCC (0.15m), Roadbase, and Plot Area",
)
def update_condition2_defaults_endpoint(
    estimation_id: str,
    payload: Condition2DefaultsUpdateRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return condition2_service.update_condition2_defaults(
            db=db,
            estimation_id=estimation_id,
            payload=payload,
        )
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{estimation_id}/piles",
    response_model=EstimationWorkspace,
    status_code=status.HTTP_201_CREATED,
    summary="Condition 2 Stage 3: Add a manual pile/cap row or canvas pin",
)
def create_condition2_pile_endpoint(
    estimation_id: str,
    payload: CreatePileItemRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return condition2_service.create_condition2_pile_item(
            db=db,
            estimation_id=estimation_id,
            payload=payload,
        )
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.patch(
    "/{estimation_id}/piles/{pile_id}",
    response_model=EstimationWorkspace,
    summary="Condition 2 Stage 3: Update a pile row's 4 fields (Top/Thickness/PCC/Roadbase) and ✓/✗ status",
)
def update_condition2_pile_endpoint(
    estimation_id: str,
    pile_id: str,
    payload: UpdatePileItemRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return condition2_service.update_condition2_pile_item(
            db=db,
            estimation_id=estimation_id,
            pile_id=pile_id,
            payload=payload,
        )
    except (EstimationNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{estimation_id}/piles/{pile_id}",
    response_model=EstimationWorkspace,
    summary="Condition 2 Stage 3: Delete a pile/cap row",
)
def delete_condition2_pile_endpoint(
    estimation_id: str,
    pile_id: str,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return condition2_service.delete_condition2_pile_item(
            db=db,
            estimation_id=estimation_id,
            pile_id=pile_id,
        )
    except (EstimationNotFoundError, DocumentNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.put(
    "/{estimation_id}/approve-levels",
    response_model=EstimationWorkspace,
    summary="Stage 3 Hard Gate: Save Civil Engineer edits, lock approval, and unlock Stage 4",
)
def approve_levels_endpoint(
    estimation_id: str,
    payload: ApproveLevelsPayload,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        return service.approve_levels(db=db, estimation_id=estimation_id, payload=payload)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

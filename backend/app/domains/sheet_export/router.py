"""FastAPI router for Stage 4 zone paint/edit/drag CRUD and Stage 5 Summary, PDF & Excel exports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.storage import get_estimation_dir, sanitize_filename
from app.domains.drawing_extraction.callout_layout import compute_collision_free_labels
from app.domains.drawing_extraction.zone_detector import (
    PDF_POINT_TO_METERS,
    compute_polygon_area_and_perimeter_m,
    compute_polygon_centroid,
    resolve_polygon_nesting_and_net_areas,
)
from app.domains.estimations.service import (
    EstimationNotFoundError,
    get_estimation_record,
    resolve_stamp_file_path,
)
from app.domains.level_verification import service as verification_service
from app.domains.level_verification.models import EstimationWorkspaceStateRecord
from app.domains.level_verification.sorter import attach_zone_metrics_to_levels
from app.domains.sheet_export.boq_calculator import compute_boq_summary
from app.domains.sheet_export.boq_excel import build_boq_excel_bytes
from app.domains.sheet_export.landscape_renderer import render_landscape_sheet_pdf
from app.domains.sheet_export.schemas import (
    BoqSummaryResponse,
    ZoneCreateRequest,
    ZoneReassignRequest,
)
from app.schemas.canonical import (
    DetectionSource,
    EstimationStage,
    EstimationWorkspace,
    PixelPoint,
    PlotZone,
    UniqueLevel,
)

router = APIRouter(prefix="/api/estimations", tags=["Stages 4–5 — Landscape Sheet & Exports"])


def _require_approved_workspace(db: Session, estimation_id: str) -> EstimationWorkspace:
    """Enforce the Stage 3 Hard Gate before any Stage 4/5 operation."""
    workspace = verification_service.get_workspace(db, estimation_id)
    if not workspace.is_engineer_approved:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Stage 3 Civil Engineer Verification Gate is not approved yet. "
                "Confirm and approve excavation levels before rendering or exporting."
            ),
        )
    return workspace


def _mark_estimation_completed(db: Session, estimation_id: str) -> None:
    """Transition estimation workflow status to COMPLETED (`STAGE_5_EXPORTED`) upon export."""
    record = get_estimation_record(db, estimation_id)
    if record.current_stage != EstimationStage.STAGE_5_EXPORTED.value:
        record.current_stage = EstimationStage.STAGE_5_EXPORTED.value
        record.updated_at = datetime.now(timezone.utc)
        db.add(record)
        db.commit()


def _safe_plot_base_path(estimation_id: str) -> Path | None:
    candidate = get_estimation_dir(estimation_id, create=False) / "plot_base.png"
    return candidate if candidate.exists() else None


def _estimate_viewport_meters(workspace: EstimationWorkspace) -> tuple[Decimal, Decimal]:
    """Compute real-world width & height (m) of the active cropped plot viewport."""
    w_px = workspace.plot_image_width_px or 2400
    h_px = workspace.plot_image_height_px or 1697
    aspect = Decimal(str(max(h_px, 1))) / Decimal(str(max(w_px, 1)))

    # Honor engineer-entered Stage 1A Plot Dimensions / Total Area when configured
    params = workspace.site_parameters
    if params is not None:
        if params.plot_length_m and params.plot_width_m:
            # Align longer dimension with wider viewport axis
            long_dim = max(params.plot_length_m, params.plot_width_m)
            short_dim = min(params.plot_length_m, params.plot_width_m)
            if w_px >= h_px:
                return long_dim, short_dim
            return short_dim, long_dim
        if params.plot_area_sqm and params.plot_area_sqm > Decimal("0"):
            area_f = float(params.plot_area_sqm)
            asp_f = max(float(aspect), 0.1)
            est_w = Decimal(str(round((area_f / asp_f) ** 0.5, 4)))
            est_h = Decimal(str(round(est_w * aspect, 4)))
            return est_w, est_h

    crop = workspace.plot_crop_box
    crop_w = Decimal(str(max(crop.x_max - crop.x_min, 0.02)))
    crop_h = Decimal(str(max(crop.y_max - crop.y_min, 0.02)))
    base_w_m = Decimal("842.0") * PDF_POINT_TO_METERS * Decimal("100") * crop_w
    base_h_m = max(
        base_w_m * aspect,
        Decimal("595.0") * PDF_POINT_TO_METERS * Decimal("100") * crop_h * Decimal("0.5"),
    )
    return base_w_m, base_h_m


def _next_zone_id(existing_zones: list[PlotZone]) -> str:
    highest = 0
    for z in existing_zones:
        parts = z.zone_id.split("-")
        if len(parts) == 2 and parts[1].isdigit():
            highest = max(highest, int(parts[1]))
    return f"Z-{highest + 1:02d}"


def _persist_zones_and_levels(
    db: Session,
    state: EstimationWorkspaceStateRecord,
    levels: list[UniqueLevel],
    zones: list[PlotZone],
    force_rearrange_labels: bool = False,
) -> None:
    resolved_zones = resolve_polygon_nesting_and_net_areas(zones)
    resolved_zones = compute_collision_free_labels(
        resolved_zones, force_recompute=force_rearrange_labels
    )
    enriched_levels: list[UniqueLevel] = attach_zone_metrics_to_levels(levels, resolved_zones)
    state.levels_json = json.dumps([lvl.model_dump(mode="json") for lvl in enriched_levels])
    state.zones_json = json.dumps([z.model_dump(mode="json") for z in resolved_zones])
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()


@router.post(
    "/{estimation_id}/zones",
    response_model=EstimationWorkspace,
    status_code=status.HTTP_201_CREATED,
    summary="Paint a new custom zone polygon on the Stage 4 plot canvas and update BOQ totals",
)
def create_zone_endpoint(
    estimation_id: str,
    payload: ZoneCreateRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    state = db.get(EstimationWorkspaceStateRecord, estimation_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

    level_by_id = {lvl.level_id: lvl for lvl in workspace.levels}
    target_level = level_by_id.get(payload.level_id)
    if target_level is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Level '{payload.level_id}' does not exist in approved levels.",
        )

    page_w_m, page_h_m = _estimate_viewport_meters(workspace)
    raw_area, perimeter = compute_polygon_area_and_perimeter_m(payload.points, page_w_m, page_h_m)
    anchor = compute_polygon_centroid(payload.points)
    w_px = workspace.plot_image_width_px or 2400
    h_px = workspace.plot_image_height_px or 1697
    pixel_pts = [
        PixelPoint(x=round(pt.x * w_px, 2), y=round(pt.y * h_px, 2)) for pt in payload.points
    ]

    new_zone = PlotZone(
        zone_id=_next_zone_id(workspace.zones),
        level_id=target_level.level_id,
        source_tag=(payload.source_tag or target_level.source_member_tag).strip()[:120],
        excavation_level_dmd=target_level.excavation_level_dmd,
        raw_elevation_m=target_level.raw_elevation_m or target_level.excavation_level_dmd,
        datum_offset_m=target_level.datum_offset_m,
        detection_source=DetectionSource.ENGINEER_PIN.value,
        x_ratio=round(anchor.x, 4),
        y_ratio=round(anchor.y, 4),
        color_hex=target_level.color_hex,
        points=payload.points,
        pixel_points=pixel_pts,
        label_anchor=anchor,
        raw_area_sqm=raw_area,
        area_sqm=raw_area,
        perimeter_m=perimeter,
    )

    _persist_zones_and_levels(
        db=db,
        state=state,
        levels=workspace.levels,
        zones=[*workspace.zones, new_zone],
        force_rearrange_labels=False,
    )
    return verification_service.get_workspace(db, estimation_id)


@router.post(
    "/{estimation_id}/zones/auto-arrange-labels",
    response_model=EstimationWorkspace,
    summary="Re-run the deterministic collision-free callout label solver for all zones",
)
def auto_arrange_labels_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    state = db.get(EstimationWorkspaceStateRecord, estimation_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

    _persist_zones_and_levels(
        db=db,
        state=state,
        levels=workspace.levels,
        zones=workspace.zones,
        force_rearrange_labels=True,
    )
    return verification_service.get_workspace(db, estimation_id)


@router.patch(
    "/{estimation_id}/zones/{zone_id}",
    response_model=EstimationWorkspace,
    summary="Reassign level, persist dragged callout pill (label_x, label_y), or edit polygon vertices",
)
def reassign_zone_endpoint(
    estimation_id: str,
    zone_id: str,
    payload: ZoneReassignRequest,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    state = db.get(EstimationWorkspaceStateRecord, estimation_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

    level_by_id = {lvl.level_id: lvl for lvl in workspace.levels}
    target_level: UniqueLevel | None = None
    if payload.target_level_id is not None:
        target_level = level_by_id.get(payload.target_level_id)
        if target_level is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Target level '{payload.target_level_id}' does not exist in approved levels.",
            )

    page_w_m, page_h_m = _estimate_viewport_meters(workspace)
    w_px = workspace.plot_image_width_px or 2400
    h_px = workspace.plot_image_height_px or 1697

    found = False
    updated_zones: list[PlotZone] = []
    for zone in workspace.zones:
        if zone.zone_id == zone_id:
            found = True
            updates: dict[str, object] = {}
            if target_level is not None:
                updates["level_id"] = target_level.level_id
                updates["excavation_level_dmd"] = target_level.excavation_level_dmd
                updates["raw_elevation_m"] = target_level.raw_elevation_m
                updates["datum_offset_m"] = target_level.datum_offset_m
                updates["color_hex"] = target_level.color_hex
            if payload.reset_label_position:
                updates["label_x"] = None
                updates["label_y"] = None
            elif payload.label_x is not None and payload.label_y is not None:
                updates["label_x"] = round(float(payload.label_x), 4)
                updates["label_y"] = round(float(payload.label_y), 4)
            if payload.polygon_points is not None:
                raw_area, perimeter = compute_polygon_area_and_perimeter_m(
                    payload.polygon_points, page_w_m, page_h_m
                )
                anchor = compute_polygon_centroid(payload.polygon_points)
                updates["points"] = payload.polygon_points
                updates["pixel_points"] = [
                    PixelPoint(x=round(pt.x * w_px, 2), y=round(pt.y * h_px, 2))
                    for pt in payload.polygon_points
                ]
                updates["label_anchor"] = anchor
                updates["raw_area_sqm"] = raw_area
                updates["area_sqm"] = raw_area
                updates["perimeter_m"] = perimeter
            updated_zones.append(zone.model_copy(update=updates))
        else:
            updated_zones.append(zone)

    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Zone '{zone_id}' not found in estimation workspace.",
        )

    _persist_zones_and_levels(
        db=db,
        state=state,
        levels=workspace.levels,
        zones=updated_zones,
        force_rearrange_labels=False,
    )
    return verification_service.get_workspace(db, estimation_id)


@router.delete(
    "/{estimation_id}/zones/{zone_id}",
    response_model=EstimationWorkspace,
    summary="Delete a zone polygon and immediately recalculate parent net areas and BOQ totals",
)
def delete_zone_endpoint(
    estimation_id: str,
    zone_id: str,
    db: Session = Depends(get_db),
) -> EstimationWorkspace:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    state = db.get(EstimationWorkspaceStateRecord, estimation_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

    remaining = [z for z in workspace.zones if z.zone_id != zone_id]
    if len(remaining) == len(workspace.zones):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Zone '{zone_id}' not found in estimation workspace.",
        )

    _persist_zones_and_levels(
        db=db,
        state=state,
        levels=workspace.levels,
        zones=remaining,
        force_rearrange_labels=False,
    )
    return verification_service.get_workspace(db, estimation_id)


@router.get(
    "/{estimation_id}/summary",
    response_model=BoqSummaryResponse,
    summary="Compute Stage 5 Dewatering BOQ & Cost Summary JSON",
)
def get_boq_summary_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> BoqSummaryResponse:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return compute_boq_summary(workspace)


@router.get(
    "/{estimation_id}/export/pdf",
    summary="Download 1:1 A3 Horizontal Landscape Color-Coded Plot PDF",
)
def export_landscape_pdf_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> Response:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
        stamp_path = resolve_stamp_file_path(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    plot_base_path = _safe_plot_base_path(estimation_id)
    pdf_bytes = render_landscape_sheet_pdf(
        workspace=workspace,
        plot_base_path=plot_base_path,
        stamp_path=stamp_path,
    )
    _mark_estimation_completed(db, estimation_id)

    safe_est_no = sanitize_filename(workspace.estimation.estimation_number)
    filename = f"{safe_est_no}_Landscape_Plot.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get(
    "/{estimation_id}/export/excel",
    summary="Download Formatted Multi-Sheet Dewatering BOQ Excel (.xlsx)",
)
def export_boq_excel_endpoint(
    estimation_id: str,
    db: Session = Depends(get_db),
) -> Response:
    try:
        workspace = _require_approved_workspace(db, estimation_id)
    except EstimationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    summary = compute_boq_summary(workspace)
    xlsx_bytes = build_boq_excel_bytes(workspace=workspace, summary=summary)
    _mark_estimation_completed(db, estimation_id)

    safe_est_no = sanitize_filename(workspace.estimation.estimation_number)
    filename = f"{safe_est_no}_Dewatering_BOQ.xlsx"
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

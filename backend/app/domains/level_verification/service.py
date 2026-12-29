"""Orchestration service for Stage 1 Document Upload, Stage 2 Extraction, and Stage 3 Approval."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from sqlalchemy import asc, select
from sqlalchemy.orm import Session

from app.core.config import ALLOWED_DOCUMENT_EXTENSIONS
from app.core.storage import (
    StorageValidationError,
    get_estimation_dir,
    get_estimation_working_converted_dir,
    render_plot_base_png,
    resolve_stored_document_path,
    save_estimation_document,
)
from app.domains.drawing_extraction.callout_layout import compute_collision_free_labels
from app.domains.drawing_extraction.datum_resolver import apply_datum_offset
from app.domains.drawing_extraction.dwg_handler import (
    process_uploaded_dwg,
    render_dwg_or_converted_preview,
    verify_dxf_geometry_integrity,
)
from app.domains.drawing_extraction.router_engine import DrawingExtractionRouter
from app.domains.drawing_extraction.sheet_layout_isolator import (
    analyze_sheet_layout,
    remap_point_between_crops,
    render_cropped_high_dpi_plot_base,
)
from app.domains.drawing_extraction.zone_detector import (
    detect_and_bind_zones,
    resolve_polygon_nesting_and_net_areas,
)
from app.domains.estimations.service import get_estimation, get_estimation_record
from app.domains.level_verification.models import (
    EstimationWorkspaceStateRecord,
    UploadedDocumentRecord,
)
from app.domains.level_verification.sorter import (
    LEVEL_MERGE_TOLERANCE_M,
    attach_zone_metrics_to_levels,
    build_level_pins,
    compute_required_drawdown_m,
    deduplicate_and_sort_levels,
    quantize_m,
)
from app.domains.soil_analysis.parser import parse_soil_report_pdf
from app.domains.soil_analysis.schemas import SoilData
from app.schemas.canonical import (
    CONDITION_2_DEFAULT_PCC_M,
    CONDITION_2_DEFAULT_ROADBASE_M,
    EXTRACTION_CONDITION_TO_MODE,
    ApplyDatumOffsetRequest,
    ApproveLevelsPayload,
    Condition1SubMode,
    Condition2DefaultsConfig,
    ConfidenceLevel,
    CropPlotRequest,
    DatumStatus,
    DetectionSource,
    DocumentListResponse,
    DocumentRole,
    DrawingExtractionMode,
    EstimationStage,
    EstimationWorkspace,
    ExtractionCondition,
    LevelPin,
    NormalizedPoint,
    PileCapItem,
    PixelPoint,
    PlotCropBox,
    PlotZone,
    SiteDatumMode,
    SiteParametersConfig,
    SiteParametersRequest,
    UniqueLevel,
    UploadedDocumentResponse,
)


class DocumentNotFoundError(LookupError):
    """Raised when an uploaded document ID does not exist for an estimation."""


class ExtractionPreconditionError(ValueError):
    """Raised when Stage 2 extraction is invoked without required uploaded source files."""


def _doc_to_response(rec: UploadedDocumentRecord) -> UploadedDocumentResponse:
    return UploadedDocumentResponse(
        id=rec.id,
        estimation_id=rec.estimation_id,
        category=rec.category,
        role=DocumentRole(rec.role),
        original_filename=rec.original_filename,
        file_format=rec.file_format,
        content_type=rec.content_type,
        file_size_bytes=rec.file_size_bytes,
        sha256_checksum=rec.sha256_checksum,
        dwg_version=rec.dwg_version,
        conversion_status=rec.conversion_status,
        conversion_engine=rec.conversion_engine,
        integrity_verified=rec.integrity_verified,
        integrity_notes=rec.integrity_notes,
        page_count=rec.page_count,
        is_vector_pdf=rec.is_vector_pdf,
        uploaded_at=rec.uploaded_at,
    )


def _parse_crop_box(state: EstimationWorkspaceStateRecord | None) -> PlotCropBox:
    """Deserialize persisted `PlotCropBox` or return full-sheet default `(0, 0, 1, 1)`."""
    if state is None or not state.plot_crop_box_json:
        return PlotCropBox()
    try:
        return PlotCropBox.model_validate_json(state.plot_crop_box_json)
    except Exception:  # noqa: BLE001
        return PlotCropBox()


def _parse_site_parameters(
    state: EstimationWorkspaceStateRecord | None,
) -> SiteParametersConfig | None:
    """Deserialize persisted Stage 1A `SiteParametersConfig` or return `None` if not configured."""
    if state is None or not state.site_parameters_json:
        return None
    try:
        return SiteParametersConfig.model_validate_json(state.site_parameters_json)
    except Exception:  # noqa: BLE001
        return None


def _parse_pile_items(
    state: EstimationWorkspaceStateRecord | None,
) -> list[PileCapItem]:
    """Deserialize persisted Condition 2 `PileCapItem` list."""
    if state is None or not state.pile_items_json:
        return []
    try:
        return [PileCapItem.model_validate(item) for item in json.loads(state.pile_items_json)]
    except Exception:  # noqa: BLE001
        return []


def _parse_pile_defaults(
    state: EstimationWorkspaceStateRecord | None,
) -> Condition2DefaultsConfig | None:
    """Deserialize persisted Condition 2 global Stage 3 defaults config."""
    if state is None or not state.pile_defaults_json:
        return None
    try:
        return Condition2DefaultsConfig.model_validate_json(state.pile_defaults_json)
    except Exception:  # noqa: BLE001
        return None


def _is_condition1_2_mode(
    site_params: SiteParametersConfig | None,
    sub_mode_override: Condition1SubMode | None = None,
) -> bool:
    """Return True strictly when Condition 1.2 (Embedded Swatch + Level Table) is active.

    Keeps Condition 1.1 (Direct Labels) and Conditions 2/3 completely isolated on the
    exact `06719ad` baseline layout isolation and DXF rendering pipeline.
    """
    if sub_mode_override is not None:
        return sub_mode_override == Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH
    return (
        site_params is not None
        and site_params.extraction_condition == ExtractionCondition.CONDITION_1_DIRECT
        and site_params.condition1_sub_mode == Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH
    )


def save_site_parameters(
    db: Session,
    estimation_id: str,
    payload: SiteParametersRequest,
) -> EstimationWorkspace:
    """Persist Stage 1A Pre-Upload Site & Engineering Parameters and sync datum/GWT defaults."""
    est = get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)
    now_utc = datetime.now(timezone.utc)

    config = SiteParametersConfig(
        configured_at=now_utc,
        **payload.model_dump(),
    )
    mapped_mode = EXTRACTION_CONDITION_TO_MODE[config.extraction_condition]

    if config.datum_mode == SiteDatumMode.LOCAL_OFFSET:
        datum_status = DatumStatus.MANUAL_OFFSET_APPLIED.value
        datum_label = config.datum_label or "Local Gate Level / FFL"
        datum_rule = (
            f"Pre-Configured Site Datum: {datum_label} ±0.00 = {config.datum_offset_m:+.2f} M DMD"
        )
    else:
        datum_status = DatumStatus.DMD_DIRECT.value
        datum_rule = "Pre-Configured Site Datum: Already in DMD (±0.00 m)"

    existing_soil = (
        SoilData.model_validate_json(state.soil_json) if state.soil_json else SoilData()
    )
    synced_soil = existing_soil.model_copy(
        update={
            "natural_water_level_dmd": quantize_m(config.gwt_dmd),
            "existing_ground_level_dmd": (
                quantize_m(config.egl_dmd) if config.egl_dmd is not None else None
            ),
            "confidence": ConfidenceLevel.HIGH,
            "needs_review": False,
            "extraction_notes": [
                "Natural Water Level (GWT) configured directly by Civil Engineer in Stage 1A."
            ],
        }
    )

    state.site_parameters_json = config.model_dump_json()
    state.detected_mode = mapped_mode.value
    state.datum_status = datum_status
    state.datum_offset_m = f"{quantize_m(config.datum_offset_m):.2f}"
    state.datum_rule_summary = datum_rule
    state.soil_json = synced_soil.model_dump_json()
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = now_utc

    est.drawing_mode = mapped_mode.value
    if est.current_stage == EstimationStage.STAGE_0_METADATA.value:
        est.current_stage = EstimationStage.STAGE_1_UPLOAD.value
    est.updated_at = now_utc

    db.add(state)
    db.add(est)
    db.commit()
    return get_workspace(db, estimation_id)


def _get_or_create_workspace_state(
    db: Session,
    estimation_id: str,
) -> EstimationWorkspaceStateRecord:
    state = db.get(EstimationWorkspaceStateRecord, estimation_id)
    if state is None:
        state = EstimationWorkspaceStateRecord(estimation_id=estimation_id)
        db.add(state)
        db.commit()
        db.refresh(state)
    return state


def list_documents(db: Session, estimation_id: str) -> DocumentListResponse:
    """Return all Stage 1 uploaded documents and plot preview URL for an estimation."""
    est = get_estimation_record(db, estimation_id)
    stmt = (
        select(UploadedDocumentRecord)
        .where(UploadedDocumentRecord.estimation_id == estimation_id)
        .order_by(asc(UploadedDocumentRecord.uploaded_at))
    )
    records = list(db.scalars(stmt).all())

    soil_doc: UploadedDocumentResponse | None = None
    drawings: list[UploadedDocumentResponse] = []
    for rec in records:
        mapped = _doc_to_response(rec)
        if rec.category == "soil_report":
            soil_doc = mapped
        else:
            drawings.append(mapped)

    plot_base_path = get_estimation_dir(estimation_id, create=False) / "plot_base.png"
    plot_base_url = (
        f"/api/estimations/{estimation_id}/plot-base" if plot_base_path.exists() else None
    )

    return DocumentListResponse(
        estimation_id=estimation_id,
        extraction_mode=DrawingExtractionMode(est.drawing_mode),
        soil_report=soil_doc,
        structural_drawings=drawings,
        plot_base_url=plot_base_url,
    )


def upload_documents(
    db: Session,
    estimation_id: str,
    soil_report_upload: tuple[str, str | None, bytes] | None,
    structural_uploads: list[tuple[str, str | None, bytes]],
    extraction_mode: DrawingExtractionMode,
) -> DocumentListResponse:
    """Validate and store Stage 1 Soil Report and Plot/Structural Drawings (PDF/DXF/DWG)."""
    est = get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    if soil_report_upload is None and not structural_uploads:
        existing_docs = db.scalars(
            select(UploadedDocumentRecord).where(
                UploadedDocumentRecord.estimation_id == estimation_id
            )
        ).all()
        if not existing_docs:
            raise StorageValidationError(
                "Please attach at least a Soil Investigation Report (PDF) or Structural Drawing (PDF/DXF/DWG)."
            )

    # 1. Save Soil Report (PDF only, byte-for-byte into documents/originals/)
    if soil_report_upload is not None:
        filename, content_type, content = soil_report_upload
        (
            saved_path,
            safe_name,
            sha256_hex,
            _dwg_ver,
            page_count,
            is_vector,
        ) = save_estimation_document(
            estimation_id=estimation_id,
            filename=filename,
            content_type=content_type,
            content=content,
            allowed_extensions=frozenset({".pdf"}),
        )
        old_soils = db.scalars(
            select(UploadedDocumentRecord).where(
                UploadedDocumentRecord.estimation_id == estimation_id,
                UploadedDocumentRecord.category == "soil_report",
            )
        ).all()
        for old in old_soils:
            resolve_stored_document_path(estimation_id, old.stored_filename).unlink(missing_ok=True)
            db.delete(old)

        db.add(
            UploadedDocumentRecord(
                estimation_id=estimation_id,
                category="soil_report",
                role=DocumentRole.SOIL_REPORT.value,
                original_filename=safe_name,
                stored_filename=saved_path.name,
                file_format="PDF",
                content_type=content_type or "application/pdf",
                file_size_bytes=len(content),
                sha256_checksum=sha256_hex,
                dwg_version=None,
                conversion_status="LOSSLESS_VERIFIED",
                conversion_engine="PYMUPDF_NATIVE_PDF",
                integrity_verified=True,
                integrity_notes="Original PDF preserved byte-for-byte with SHA-256 verification.",
                converted_dxf_filename=None,
                page_count=page_count,
                is_vector_pdf=is_vector,
            )
        )

    # 2. Save Plot / Structural Drawings (PDF, DXF, or AutoCAD DWG)
    is_c12_upload = _is_condition1_2_mode(_parse_site_parameters(state))
    preview_rendered = False
    for filename, content_type, content in structural_uploads:
        (
            saved_path,
            safe_name,
            sha256_hex,
            dwg_version_code,
            page_count,
            is_vector,
        ) = save_estimation_document(
            estimation_id=estimation_id,
            filename=filename,
            content_type=content_type,
            content=content,
            allowed_extensions=ALLOWED_DOCUMENT_EXTENSIONS,
        )
        ext = saved_path.suffix.lower()
        file_format = ext.lstrip(".").upper()

        conversion_status = "LOSSLESS_VERIFIED"
        conversion_engine: str | None = "PYMUPDF_NATIVE_PDF"
        integrity_verified = True
        integrity_notes: str | None = "Original file preserved untouched with SHA-256 checksum."
        converted_dxf_filename: str | None = None

        if ext == ".dwg":
            dwg_result = process_uploaded_dwg(
                estimation_id=estimation_id,
                original_dwg_path=saved_path,
                original_filename=safe_name,
                expected_sha256=sha256_hex,
                dwg_version_code=dwg_version_code or "AC1032",
            )
            conversion_status = dwg_result.conversion_status
            conversion_engine = dwg_result.conversion_engine
            integrity_verified = dwg_result.integrity_verified
            integrity_notes = dwg_result.integrity_notes
            if dwg_result.converted_dxf_path is not None:
                converted_dxf_filename = dwg_result.converted_dxf_path.name

            if not preview_rendered:
                active_for_layout = dwg_result.converted_dxf_path
                if active_for_layout is not None and active_for_layout.exists():
                    layout = analyze_sheet_layout(
                        active_for_layout,
                        legend_swatch_mode=is_c12_upload,
                    )
                    state.plot_crop_box_json = layout.plot_crop_box.model_dump_json()
                    state.has_right_side_notes = layout.has_right_side_notes
                    state.sheet_notes_text = layout.sheet_notes_text
                    active_crop = layout.plot_crop_box
                else:
                    active_crop = PlotCropBox()
                    state.plot_crop_box_json = active_crop.model_dump_json()
                    state.has_right_side_notes = False
                    state.sheet_notes_text = None

                base_png_path, width_px, height_px = render_dwg_or_converted_preview(
                    estimation_id=estimation_id,
                    original_dwg_path=saved_path,
                    original_filename=safe_name,
                    file_size_bytes=len(content),
                    dwg_result=dwg_result,
                    crop_box=active_crop,
                    legend_swatch_mode=is_c12_upload,
                )
                state.plot_base_filename = base_png_path.name
                state.plot_image_width_px = width_px
                state.plot_image_height_px = height_px
                preview_rendered = True
        elif ext == ".dxf":
            dxf_audit = verify_dxf_geometry_integrity(saved_path)
            conversion_status = "LOSSLESS_VERIFIED" if dxf_audit.is_valid else "READ_ONLY_FALLBACK"
            conversion_engine = "EZDXF_NATIVE_DXF"
            integrity_verified = dxf_audit.is_valid
            integrity_notes = dxf_audit.summary_note
            if not preview_rendered:
                layout = analyze_sheet_layout(saved_path, legend_swatch_mode=is_c12_upload)
                state.plot_crop_box_json = layout.plot_crop_box.model_dump_json()
                state.has_right_side_notes = layout.has_right_side_notes
                state.sheet_notes_text = layout.sheet_notes_text
                base_png_path, width_px, height_px = render_cropped_high_dpi_plot_base(
                    source_path=saved_path,
                    estimation_id=estimation_id,
                    crop_box=layout.plot_crop_box,
                    legend_swatch_mode=is_c12_upload,
                )
                state.plot_base_filename = base_png_path.name
                state.plot_image_width_px = width_px
                state.plot_image_height_px = height_px
                preview_rendered = True
        else:
            if ext in {".png", ".jpg", ".jpeg"}:
                conversion_engine = "RASTER_IMAGE_NATIVE"
                integrity_notes = (
                    "Original raster drawing preserved byte-for-byte with SHA-256 verification."
                )
            if not preview_rendered:
                layout = analyze_sheet_layout(saved_path, legend_swatch_mode=is_c12_upload)
                state.plot_crop_box_json = layout.plot_crop_box.model_dump_json()
                state.has_right_side_notes = layout.has_right_side_notes
                state.sheet_notes_text = layout.sheet_notes_text
                base_png_path, width_px, height_px = render_cropped_high_dpi_plot_base(
                    source_path=saved_path,
                    estimation_id=estimation_id,
                    crop_box=layout.plot_crop_box,
                    legend_swatch_mode=is_c12_upload,
                )
                state.plot_base_filename = base_png_path.name
                state.plot_image_width_px = width_px
                state.plot_image_height_px = height_px
                preview_rendered = True

        lower_name = safe_name.lower()
        role = (
            DocumentRole.SCHEDULE_DRAWING
            if "schedule" in lower_name
            else DocumentRole.PLOT_DRAWING
        )
        db.add(
            UploadedDocumentRecord(
                estimation_id=estimation_id,
                category="structural_drawings",
                role=role.value,
                original_filename=safe_name,
                stored_filename=saved_path.name,
                file_format=file_format,
                content_type=content_type or "application/octet-stream",
                file_size_bytes=len(content),
                sha256_checksum=sha256_hex,
                dwg_version=dwg_version_code,
                conversion_status=conversion_status,
                conversion_engine=conversion_engine,
                integrity_verified=integrity_verified,
                integrity_notes=integrity_notes,
                converted_dxf_filename=converted_dxf_filename,
                page_count=page_count,
                is_vector_pdf=is_vector,
            )
        )

    est.drawing_mode = extraction_mode.value
    est.updated_at = datetime.now(timezone.utc)
    if est.current_stage == EstimationStage.STAGE_0_METADATA.value:
        est.current_stage = EstimationStage.STAGE_1_UPLOAD.value

    if soil_report_upload is not None or structural_uploads:
        state.is_engineer_approved = False
        state.approved_at = None
        state.updated_at = datetime.now(timezone.utc)

    db.add(est)
    db.add(state)
    db.commit()
    return list_documents(db, estimation_id)


def _resolve_active_drawing_path(
    estimation_id: str,
    record: UploadedDocumentRecord,
) -> Path:
    """Return losslessly converted DXF when available for a DWG, else immutable original file."""
    if record.converted_dxf_filename:
        working_candidate = (
            get_estimation_working_converted_dir(estimation_id, create=False)
            / record.converted_dxf_filename
        )
        if working_candidate.exists():
            return working_candidate
    return resolve_stored_document_path(estimation_id, record.stored_filename)


def delete_document(db: Session, estimation_id: str, document_id: str) -> DocumentListResponse:
    """Remove an uploaded Stage 1 document and refresh plot_base.png if needed."""
    get_estimation_record(db, estimation_id)
    record = db.get(UploadedDocumentRecord, document_id)
    if record is None or record.estimation_id != estimation_id:
        raise DocumentNotFoundError(f"Document '{document_id}' not found for this estimation.")

    resolve_stored_document_path(estimation_id, record.stored_filename).unlink(missing_ok=True)
    if record.converted_dxf_filename:
        (
            get_estimation_working_converted_dir(estimation_id, create=False)
            / record.converted_dxf_filename
        ).unlink(missing_ok=True)
    db.delete(record)
    db.commit()

    remaining_drawings = list(
        db.scalars(
            select(UploadedDocumentRecord)
            .where(
                UploadedDocumentRecord.estimation_id == estimation_id,
                UploadedDocumentRecord.category == "structural_drawings",
            )
            .order_by(asc(UploadedDocumentRecord.uploaded_at))
        ).all()
    )
    state = _get_or_create_workspace_state(db, estimation_id)
    plot_base_path = get_estimation_dir(estimation_id, create=False) / "plot_base.png"
    if remaining_drawings:
        is_c12_del = _is_condition1_2_mode(_parse_site_parameters(state))
        first_rec = remaining_drawings[0]
        first_path = _resolve_active_drawing_path(estimation_id, first_rec)
        if first_path.exists():
            if first_path.suffix.lower() == ".dwg":
                dwg_res = process_uploaded_dwg(
                    estimation_id=estimation_id,
                    original_dwg_path=first_path,
                    original_filename=first_rec.original_filename,
                    expected_sha256=first_rec.sha256_checksum,
                    dwg_version_code=first_rec.dwg_version or "AC1032",
                )
                base_png, w_px, h_px = render_dwg_or_converted_preview(
                    estimation_id=estimation_id,
                    original_dwg_path=first_path,
                    original_filename=first_rec.original_filename,
                    file_size_bytes=first_rec.file_size_bytes,
                    dwg_result=dwg_res,
                    legend_swatch_mode=is_c12_del,
                )
            else:
                layout = analyze_sheet_layout(first_path, legend_swatch_mode=is_c12_del)
                state.plot_crop_box_json = layout.plot_crop_box.model_dump_json()
                state.has_right_side_notes = layout.has_right_side_notes
                state.sheet_notes_text = layout.sheet_notes_text
                base_png, w_px, h_px = render_cropped_high_dpi_plot_base(
                    source_path=first_path,
                    estimation_id=estimation_id,
                    crop_box=layout.plot_crop_box,
                    legend_swatch_mode=is_c12_del,
                )
            state.plot_base_filename = base_png.name
            state.plot_image_width_px = w_px
            state.plot_image_height_px = h_px
    else:
        plot_base_path.unlink(missing_ok=True)
        state.plot_base_filename = None
        state.plot_image_width_px = None
        state.plot_image_height_px = None
        state.plot_crop_box_json = None
        state.has_right_side_notes = False
        state.sheet_notes_text = None

    state.is_engineer_approved = False
    state.approved_at = None
    db.add(state)
    db.commit()
    return list_documents(db, estimation_id)


def resolve_plot_base_path(db: Session, estimation_id: str) -> Path:
    """Return the rendered `plot_base.png` path for an estimation."""
    get_estimation_record(db, estimation_id)
    plot_path = (get_estimation_dir(estimation_id, create=False) / "plot_base.png").resolve()
    if not plot_path.exists():
        raise DocumentNotFoundError("Plot base preview image has not been generated yet.")
    return plot_path


def run_extraction(
    db: Session,
    estimation_id: str,
    extraction_mode_override: DrawingExtractionMode | None = None,
    condition1_sub_mode_override: Condition1SubMode | None = None,
) -> EstimationWorkspace:
    """Execute the full Stage 2 Soil + 3-Condition Drawing + Polygon Detection pipeline."""
    est = get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    site_params = _parse_site_parameters(state)

    doc_records = list(
        db.scalars(
            select(UploadedDocumentRecord)
            .where(UploadedDocumentRecord.estimation_id == estimation_id)
            .order_by(asc(UploadedDocumentRecord.uploaded_at))
        ).all()
    )
    if not doc_records:
        raise ExtractionPreconditionError(
            "Upload a Plot or Structural Drawing (PDF / DXF / DWG) before running extraction."
            if site_params is not None
            else "Upload a Soil Investigation Report and/or Structural Drawing before running extraction."
        )

    soil_record = next((d for d in doc_records if d.category == "soil_report"), None)
    drawing_records = [d for d in doc_records if d.category == "structural_drawings"]

    if extraction_mode_override is not None:
        requested_mode = extraction_mode_override
    elif site_params is not None:
        requested_mode = EXTRACTION_CONDITION_TO_MODE[site_params.extraction_condition]
    else:
        requested_mode = DrawingExtractionMode(est.drawing_mode)
    est.drawing_mode = requested_mode.value

    warnings: list[str] = []

    # 1. Geotechnical Parameters: Use Stage 1A Pre-Upload Parameters directly when configured
    if site_params is not None:
        soil_data = SoilData(
            natural_water_level_dmd=quantize_m(site_params.gwt_dmd),
            existing_ground_level_dmd=(
                quantize_m(site_params.egl_dmd) if site_params.egl_dmd is not None else None
            ),
            confidence=ConfidenceLevel.HIGH,
            needs_review=False,
            extraction_notes=[
                f"Configured in Stage 1A Site Parameters (GWT {site_params.gwt_dmd:+.2f} M DMD)."
            ],
        )
    elif soil_record is not None:
        soil_path = resolve_stored_document_path(estimation_id, soil_record.stored_filename)
        soil_data = parse_soil_report_pdf(soil_path)
    elif requested_mode == DrawingExtractionMode.PILE_LAYOUT:
        soil_data = SoilData(
            confidence=ConfidenceLevel.MEDIUM,
            needs_review=True,
            extraction_notes=[
                "Condition 2 direct upload active: verify Datum, Natural Water Level (GWT), and "
                "default PCC (0.15m) in the Stage 3 Global Defaults strip."
            ],
        )
    else:
        soil_data = SoilData(
            confidence=ConfidenceLevel.LOW,
            needs_review=True,
            extraction_notes=[
                "No Soil Investigation Report PDF uploaded. Please enter Natural Water Level (M DMD) in Stage 3."
            ],
        )
        warnings.append("Soil Investigation Report was not uploaded; GWT requires manual entry.")

    # 2. 3-Condition Drawing Extraction (uses lossless converted DXF when available for DWG)
    drawing_paths = [
        _resolve_active_drawing_path(estimation_id, d)
        for d in drawing_records
        if _resolve_active_drawing_path(estimation_id, d).exists()
    ]
    router_engine = DrawingExtractionRouter()

    if drawing_paths:
        # Resolve Condition 1 sub-mode up front so Condition 1.1 stays 100% on baseline 06719ad
        # layout isolation & DXF rendering while Condition 1.2 opts into hatch/multi-zone framing.
        active_c1_sub_mode = (
            condition1_sub_mode_override
            or (
                site_params.condition1_sub_mode
                if site_params is not None
                else Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
            )
        )
        is_c12_extract = _is_condition1_2_mode(site_params, condition1_sub_mode_override)

        active_crop_box = _parse_crop_box(state)
        plot_base_path = get_estimation_dir(estimation_id, create=True) / "plot_base.png"

        # Auto-isolate Main Plot Plan viewport if an uploaded PDF/DXF still has an uncropped full sheet
        is_uncropped_full = (
            active_crop_box.x_min <= 0.001
            and active_crop_box.y_min <= 0.001
            and active_crop_box.x_max >= 0.999
            and active_crop_box.y_max >= 0.999
        )
        need_rerender = (not plot_base_path.exists()) or (state.plot_image_width_px is None)
        if (
            is_uncropped_full
            and not state.has_right_side_notes
            and drawing_paths[0].suffix.lower() in {".pdf", ".dxf"}
        ):
            fresh_layout = analyze_sheet_layout(
                drawing_paths[0],
                legend_swatch_mode=is_c12_extract,
            )
            if fresh_layout.has_right_side_notes or (
                fresh_layout.plot_crop_box.x_max - fresh_layout.plot_crop_box.x_min < 0.98
                or fresh_layout.plot_crop_box.y_max - fresh_layout.plot_crop_box.y_min < 0.98
            ):
                active_crop_box = fresh_layout.plot_crop_box
                state.plot_crop_box_json = active_crop_box.model_dump_json()
                state.has_right_side_notes = fresh_layout.has_right_side_notes
                if fresh_layout.sheet_notes_text:
                    state.sheet_notes_text = fresh_layout.sheet_notes_text
                need_rerender = True

        # Ensure plot_base.png exists at 2400px for the isolated primary drawing viewport
        if need_rerender:
            first_rec = drawing_records[0]
            if drawing_paths[0].suffix.lower() == ".dwg":
                dwg_res = process_uploaded_dwg(
                    estimation_id=estimation_id,
                    original_dwg_path=drawing_paths[0],
                    original_filename=first_rec.original_filename,
                    expected_sha256=first_rec.sha256_checksum,
                    dwg_version_code=first_rec.dwg_version or "AC1032",
                )
                rendered_path, w_px, h_px = render_dwg_or_converted_preview(
                    estimation_id=estimation_id,
                    original_dwg_path=drawing_paths[0],
                    original_filename=first_rec.original_filename,
                    file_size_bytes=first_rec.file_size_bytes,
                    dwg_result=dwg_res,
                    crop_box=active_crop_box,
                    legend_swatch_mode=is_c12_extract,
                )
            else:
                rendered_path, w_px, h_px = render_cropped_high_dpi_plot_base(
                    source_path=drawing_paths[0],
                    estimation_id=estimation_id,
                    crop_box=active_crop_box,
                    legend_swatch_mode=is_c12_extract,
                )
            state.plot_base_filename = rendered_path.name
            state.plot_image_width_px = w_px
            state.plot_image_height_px = h_px

        # Condition 2 (CONDITION_2_PILE_CAP / PILE_LAYOUT): Polygon + Pile extraction pipeline
        use_condition2_pile_engine = (
            requested_mode == DrawingExtractionMode.PILE_LAYOUT
            or (
                site_params is not None
                and site_params.extraction_condition == ExtractionCondition.CONDITION_2_PILE_CAP
            )
        )
        # Condition 1 (CONDITION_1_DIRECT): Route cleanly across sub-modes
        # (`1.1` Direct Labels baseline, `1.2` Embedded Legend Swatch Matcher).
        use_condition1_box_first = (
            not use_condition2_pile_engine
            and (
                (
                    site_params is not None
                    and site_params.extraction_condition == ExtractionCondition.CONDITION_1_DIRECT
                )
                or requested_mode == DrawingExtractionMode.DIRECT_EXCAVATION
                or condition1_sub_mode_override is not None
            )
        )
        used_box_first_result = False
        pile_items: list[PileCapItem] = []
        pile_defaults: Condition2DefaultsConfig | None = None

        if use_condition2_pile_engine:
            c2_result, _c2_content, _c2_dwg_fb = router_engine.extract_condition2_pile_layout(
                file_paths=drawing_paths,
                plot_image_path=plot_base_path,
                plot_width_px=state.plot_image_width_px or 2400,
                plot_height_px=state.plot_image_height_px or 1697,
                natural_water_level_dmd=soil_data.natural_water_level_dmd,
                primary_crop_box=active_crop_box,
                sheet_notes_text=state.sheet_notes_text,
                site_parameters=site_params,
            )
            detected_mode = DrawingExtractionMode.PILE_LAYOUT
            formula_summary = c2_result.formula_summary
            warnings.extend(c2_result.warnings)
            unique_levels = c2_result.levels
            pins = c2_result.pins
            zones = c2_result.zones
            pile_items = c2_result.pile_items
            pile_defaults = c2_result.pile_defaults
            datum_status_val = c2_result.datum_status.value
            datum_offset_str = f"{quantize_m(c2_result.datum_offset_m):.2f}"
            datum_rule_summary = c2_result.datum_rule_summary
            used_box_first_result = True

        if use_condition1_box_first:
            box_result, _box_doc_content, _used_dwg_fb = router_engine.extract_condition1_box_grouped(
                file_paths=drawing_paths,
                plot_image_path=plot_base_path,
                plot_width_px=state.plot_image_width_px or 2400,
                plot_height_px=state.plot_image_height_px or 1697,
                natural_water_level_dmd=soil_data.natural_water_level_dmd,
                primary_crop_box=active_crop_box,
                sheet_notes_text=state.sheet_notes_text,
                site_parameters=site_params,
                condition1_sub_mode=active_c1_sub_mode,
            )
            if box_result.levels or is_c12_extract:
                detected_mode = DrawingExtractionMode.DIRECT_EXCAVATION
                formula_summary = box_result.formula_summary
                warnings.extend(box_result.warnings)
                unique_levels = box_result.levels
                pins = box_result.pins
                zones = box_result.zones
                datum_status_val = box_result.datum_status.value
                datum_offset_str = f"{quantize_m(box_result.datum_offset_m):.2f}"
                datum_rule_summary = box_result.datum_rule_summary
                used_box_first_result = True
            elif box_result.warnings:
                for w in box_result.warnings:
                    if w not in warnings:
                        warnings.append(w)

        if not used_box_first_result:
            extraction_output, doc_content = router_engine.extract_from_files(
                file_paths=drawing_paths,
                requested_mode=requested_mode,
                primary_crop_box=active_crop_box,
                sheet_notes_text=state.sheet_notes_text,
                plot_image_path=plot_base_path,
                site_parameters=site_params,
            )
            detected_mode = extraction_output.mode
            formula_summary = extraction_output.formula_summary
            warnings.extend(extraction_output.warnings)

            # 3. Deduplicate (0.01m tolerance), sort shallowest-to-deepest (Level 01..N), assign colors & pins
            unique_levels, level_lookup = deduplicate_and_sort_levels(
                callouts=extraction_output.callouts,
                natural_water_level_dmd=soil_data.natural_water_level_dmd,
            )
            pins = build_level_pins(extraction_output.callouts, level_lookup)
            pins_by_level: dict[str, list[str]] = {}
            for pin in pins:
                pins_by_level.setdefault(pin.level_id, []).append(pin.pin_id)
            unique_levels = [
                lvl.model_copy(update={"pin_ids": pins_by_level.get(lvl.level_id, [])})
                for lvl in unique_levels
            ]

            # 4. Detect plot polygons, clip exterior anchors, calibrate to Stage 1A area, and bind to levels
            zones = detect_and_bind_zones(
                primary_drawing_path=drawing_paths[0],
                plot_image_path=plot_base_path,
                plot_width_px=state.plot_image_width_px or 2400,
                plot_height_px=state.plot_image_height_px or 1697,
                drawing_scale=doc_content.drawing_scale,
                callouts=extraction_output.callouts,
                level_lookup=level_lookup,
                crop_box=active_crop_box,
                target_plot_area_sqm=site_params.plot_area_sqm if site_params else None,
            )
            unique_levels = attach_zone_metrics_to_levels(unique_levels, zones)
            datum_status_val = extraction_output.datum_status.value
            datum_offset_str = f"{quantize_m(extraction_output.datum_offset_m):.2f}"
            datum_rule_summary = extraction_output.datum_rule_summary
    else:
        detected_mode = requested_mode
        formula_summary = "No structural/plot drawings uploaded yet."
        unique_levels = []
        pins = []
        zones = []
        pile_items = []
        pile_defaults = (
            Condition2DefaultsConfig(
                gwt_dmd=soil_data.natural_water_level_dmd,
                egl_dmd=soil_data.existing_ground_level_dmd,
            )
            if requested_mode == DrawingExtractionMode.PILE_LAYOUT
            else None
        )
        datum_status_val = DatumStatus.DMD_DIRECT.value
        datum_offset_str = "0.00"
        datum_rule_summary = None
        warnings.append(
            "No Plot / Structural Drawings were uploaded. Upload a drawing or add levels manually in Stage 3."
        )

    # Persist Stage 2 draft workspace state (Stage 3 Hard Gate remains locked until approved)
    state.detected_mode = detected_mode.value
    state.formula_summary = formula_summary
    state.datum_status = datum_status_val
    state.datum_offset_m = datum_offset_str
    state.datum_rule_summary = datum_rule_summary
    state.soil_json = soil_data.model_dump_json()
    state.levels_json = json.dumps([lvl.model_dump(mode="json") for lvl in unique_levels])
    state.pins_json = json.dumps([p.model_dump(mode="json") for p in pins])
    state.zones_json = json.dumps([z.model_dump(mode="json") for z in zones])
    state.pile_items_json = json.dumps([p.model_dump(mode="json") for p in pile_items])
    state.pile_defaults_json = pile_defaults.model_dump_json() if pile_defaults else None
    state.warnings_json = json.dumps(warnings)
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = datetime.now(timezone.utc)

    est.current_stage = EstimationStage.STAGE_2_EXTRACTED.value
    est.updated_at = datetime.now(timezone.utc)

    db.add(state)
    db.add(est)
    db.commit()

    return get_workspace(db, estimation_id)


def get_workspace(db: Session, estimation_id: str) -> EstimationWorkspace:
    """Assemble and return the full canonical EstimationWorkspace payload."""
    estimation_resp = get_estimation(db, estimation_id)
    documents_resp = list_documents(db, estimation_id)
    state = db.get(EstimationWorkspaceStateRecord, estimation_id)

    if state is None:
        return EstimationWorkspace(
            estimation=estimation_resp,
            documents=documents_resp,
            detected_mode=estimation_resp.drawing_mode,
            plot_base_url=documents_resp.plot_base_url,
        )

    soil_dict: dict[str, object] | None = (
        json.loads(state.soil_json) if state.soil_json else None
    )
    levels = [UniqueLevel.model_validate(item) for item in json.loads(state.levels_json or "[]")]
    pins = [LevelPin.model_validate(item) for item in json.loads(state.pins_json or "[]")]
    zones = [PlotZone.model_validate(item) for item in json.loads(state.zones_json or "[]")]
    pile_items = _parse_pile_items(state)
    pile_defaults = _parse_pile_defaults(state)
    if pile_defaults is None and state.detected_mode == DrawingExtractionMode.PILE_LAYOUT.value:
        site_p = _parse_site_parameters(state)
        soil_gwt = (
            quantize_m(Decimal(str(soil_dict["natural_water_level_dmd"])))
            if soil_dict and soil_dict.get("natural_water_level_dmd") is not None
            else None
        )
        pile_defaults = Condition2DefaultsConfig(
            datum_mode=(
                site_p.datum_mode
                if site_p
                else (
                    SiteDatumMode.LOCAL_OFFSET
                    if Decimal(state.datum_offset_m or "0.00") != Decimal("0.00")
                    else SiteDatumMode.DMD_DIRECT
                )
            ),
            datum_offset_m=quantize_m(Decimal(state.datum_offset_m or "0.00")),
            datum_label=site_p.datum_label if site_p else None,
            gwt_dmd=soil_gwt,
            default_pcc_thickness_m=(
                site_p.default_pcc_thickness_m if site_p else CONDITION_2_DEFAULT_PCC_M
            ),
            default_roadbase_thickness_m=CONDITION_2_DEFAULT_ROADBASE_M,
            plot_length_m=site_p.plot_length_m if site_p else None,
            plot_width_m=site_p.plot_width_m if site_p else None,
            plot_area_sqm=site_p.plot_area_sqm if site_p else None,
        )
    warnings = list(json.loads(state.warnings_json or "[]"))
    engineer_notes = list(json.loads(state.engineer_notes_json or "[]"))

    plot_base_url = (
        f"/api/estimations/{estimation_id}/plot-base"
        if state.plot_base_filename
        and (get_estimation_dir(estimation_id, create=False) / state.plot_base_filename).exists()
        else documents_resp.plot_base_url
    )

    try:
        offset_dec = quantize_m(Decimal(state.datum_offset_m or "0.00"))
    except Exception:  # noqa: BLE001
        offset_dec = Decimal("0.00")

    return EstimationWorkspace(
        estimation=estimation_resp,
        documents=documents_resp,
        site_parameters=_parse_site_parameters(state),
        detected_mode=DrawingExtractionMode(state.detected_mode),
        formula_summary=state.formula_summary,
        plot_base_url=plot_base_url,
        plot_image_width_px=state.plot_image_width_px,
        plot_image_height_px=state.plot_image_height_px,
        plot_crop_box=_parse_crop_box(state),
        has_right_side_notes=bool(state.has_right_side_notes),
        sheet_notes_text=state.sheet_notes_text,
        datum_status=state.datum_status or DatumStatus.DMD_DIRECT.value,
        datum_offset_m=offset_dec,
        datum_rule_summary=state.datum_rule_summary,
        soil=soil_dict,
        levels=levels,
        pins=pins,
        zones=zones,
        pile_items=pile_items,
        pile_defaults=pile_defaults,
        warnings=warnings,
        engineer_notes=engineer_notes,
        is_engineer_approved=state.is_engineer_approved,
        approved_at=state.approved_at,
    )


def apply_workspace_datum_offset(
    db: Session,
    estimation_id: str,
    payload: ApplyDatumOffsetRequest,
) -> EstimationWorkspace:
    """Apply or clear a local-to-DMD datum offset across all extracted levels, pins, and zones."""
    get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    new_offset = Decimal("0.00") if payload.use_dmd_direct else quantize_m(payload.datum_offset_m)
    new_status = (
        DatumStatus.DMD_DIRECT.value
        if payload.use_dmd_direct
        else DatumStatus.MANUAL_OFFSET_APPLIED.value
    )
    rule_summary = payload.datum_rule_summary or (
        "Already in DMD (+0.00 m)"
        if payload.use_dmd_direct
        else f"Engineer Datum Offset Applied: ±0.00 = {new_offset:+.2f} M DMD"
    )

    existing_soil = (
        SoilData.model_validate_json(state.soil_json) if state.soil_json else SoilData()
    )
    gwt = existing_soil.natural_water_level_dmd

    existing_levels = [
        UniqueLevel.model_validate(item) for item in json.loads(state.levels_json or "[]")
    ]
    existing_pins = [
        LevelPin.model_validate(item) for item in json.loads(state.pins_json or "[]")
    ]
    existing_zones = [
        PlotZone.model_validate(item) for item in json.loads(state.zones_json or "[]")
    ]

    # Recompute each level from its preserved `raw_elevation_m` + `new_offset` using Decimal
    recalculated: list[tuple[str, UniqueLevel]] = []
    for lvl in existing_levels:
        raw_elev = lvl.raw_elevation_m if lvl.raw_elevation_m is not None else lvl.excavation_level_dmd
        new_dmd = apply_datum_offset(raw_elev, new_offset)
        drawdown = compute_required_drawdown_m(gwt, new_dmd)
        updated_lvl = lvl.model_copy(
            update={
                "raw_elevation_m": quantize_m(raw_elev),
                "datum_offset_m": new_offset,
                "excavation_level_dmd": new_dmd,
                "required_drawdown_m": drawdown,
                "formula_audit": (
                    f"Raw ({raw_elev:+.2f}) + Offset ({new_offset:+.2f}) = {new_dmd:+.2f} m DMD"
                ),
            }
        )
        recalculated.append((lvl.level_id, updated_lvl))

    # Re-sort shallowest to deepest
    recalculated.sort(key=lambda pair: pair[1].excavation_level_dmd, reverse=True)
    old_to_new_id: dict[str, str] = {}
    sorted_levels: list[UniqueLevel] = []
    for idx, (old_id, lvl) in enumerate(recalculated):
        new_id = f"Level {idx + 1:02d}"
        old_to_new_id[old_id] = new_id
        sorted_levels.append(lvl.model_copy(update={"level_id": new_id}))

    level_by_id = {lvl.level_id: lvl for lvl in sorted_levels}

    updated_pins: list[LevelPin] = []
    for pin in existing_pins:
        mapped_id = old_to_new_id.get(pin.level_id, pin.level_id)
        new_dmd = apply_datum_offset(pin.raw_elevation_m, new_offset)
        updated_pins.append(
            pin.model_copy(
                update={
                    "level_id": mapped_id,
                    "excavation_level_dmd": new_dmd,
                }
            )
        )

    updated_zones: list[PlotZone] = []
    for zone in existing_zones:
        mapped_id = old_to_new_id.get(zone.level_id, zone.level_id)
        target_lvl = level_by_id.get(mapped_id)
        raw_z = zone.raw_elevation_m if zone.raw_elevation_m is not None else zone.excavation_level_dmd
        new_dmd = target_lvl.excavation_level_dmd if target_lvl else apply_datum_offset(raw_z, new_offset)
        updated_zones.append(
            zone.model_copy(
                update={
                    "level_id": mapped_id,
                    "raw_elevation_m": quantize_m(raw_z),
                    "datum_offset_m": new_offset,
                    "excavation_level_dmd": new_dmd,
                    "color_hex": target_lvl.color_hex if target_lvl else zone.color_hex,
                }
            )
        )

    resolved_zones = resolve_polygon_nesting_and_net_areas(updated_zones)
    enriched_levels = attach_zone_metrics_to_levels(sorted_levels, resolved_zones)

    state.datum_status = new_status
    state.datum_offset_m = f"{new_offset:.2f}"
    state.datum_rule_summary = rule_summary
    state.levels_json = json.dumps([lvl.model_dump(mode="json") for lvl in enriched_levels])
    state.pins_json = json.dumps([p.model_dump(mode="json") for p in updated_pins])
    state.zones_json = json.dumps([z.model_dump(mode="json") for z in resolved_zones])
    state.is_engineer_approved = False
    state.approved_at = None
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    return get_workspace(db, estimation_id)


def crop_plot(
    db: Session,
    estimation_id: str,
    payload: CropPlotRequest,
) -> EstimationWorkspace:
    """Re-render `plot_base.png` at 2400px wide for a manual or reset crop box (zero mutation)."""
    get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    drawing_records = list(
        db.scalars(
            select(UploadedDocumentRecord)
            .where(
                UploadedDocumentRecord.estimation_id == estimation_id,
                UploadedDocumentRecord.category == "structural_drawings",
            )
            .order_by(asc(UploadedDocumentRecord.uploaded_at))
        ).all()
    )
    if not drawing_records:
        raise ExtractionPreconditionError(
            "Upload a Plot or Structural Drawing before cropping the plot viewport."
        )

    primary_rec = drawing_records[0]
    active_path = _resolve_active_drawing_path(estimation_id, primary_rec)
    if not active_path.exists():
        raise DocumentNotFoundError("Primary drawing source file is missing from storage.")

    is_c12_crop = _is_condition1_2_mode(_parse_site_parameters(state))
    old_crop = _parse_crop_box(state)
    if payload.reset_full:
        new_crop = PlotCropBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0)
    elif payload.auto_isolate:
        if active_path.suffix.lower() in {".pdf", ".dxf"}:
            layout = analyze_sheet_layout(active_path, legend_swatch_mode=is_c12_crop)
            new_crop = layout.plot_crop_box
            state.has_right_side_notes = layout.has_right_side_notes
            state.sheet_notes_text = layout.sheet_notes_text
        else:
            new_crop = PlotCropBox()
    else:
        if None in (payload.x_min, payload.y_min, payload.x_max, payload.y_max):
            raise ExtractionPreconditionError(
                "Provide x_min, y_min, x_max, and y_max, or set reset_full=true / auto_isolate=true."
            )
        new_crop = PlotCropBox(
            x_min=float(payload.x_min),
            y_min=float(payload.y_min),
            x_max=float(payload.x_max),
            y_max=float(payload.y_max),
        )

    # Non-destructive 2400px re-render from immutable original PDF or lossless converted DXF
    if active_path.suffix.lower() == ".dwg":
        dwg_res = process_uploaded_dwg(
            estimation_id=estimation_id,
            original_dwg_path=active_path,
            original_filename=primary_rec.original_filename,
            expected_sha256=primary_rec.sha256_checksum,
            dwg_version_code=primary_rec.dwg_version or "AC1032",
        )
        base_png, w_px, h_px = render_dwg_or_converted_preview(
            estimation_id=estimation_id,
            original_dwg_path=active_path,
            original_filename=primary_rec.original_filename,
            file_size_bytes=primary_rec.file_size_bytes,
            dwg_result=dwg_res,
            crop_box=new_crop,
            legend_swatch_mode=is_c12_crop,
        )
    else:
        base_png, w_px, h_px = render_cropped_high_dpi_plot_base(
            source_path=active_path,
            estimation_id=estimation_id,
            crop_box=new_crop,
            legend_swatch_mode=is_c12_crop,
        )

    # Keep any existing Stage 2/3/4 PlotZones 1:1 synchronized with the new crop frame
    existing_zones = [
        PlotZone.model_validate(item) for item in json.loads(state.zones_json or "[]")
    ]
    if existing_zones:
        remapped_zones: list[PlotZone] = []
        for zone in existing_zones:
            new_pts = [
                remap_point_between_crops(pt, old_crop, new_crop) for pt in zone.points
            ]
            new_anchor = remap_point_between_crops(zone.label_anchor, old_crop, new_crop)
            new_px_pts = [
                PixelPoint(x=round(pt.x * max(w_px, 1), 2), y=round(pt.y * max(h_px, 1), 2))
                for pt in new_pts
            ]
            remapped_zones.append(
                zone.model_copy(
                    update={
                        "points": new_pts,
                        "pixel_points": new_px_pts,
                        "label_anchor": new_anchor,
                    }
                )
            )
        state.zones_json = json.dumps([z.model_dump(mode="json") for z in remapped_zones])

    # Keep any existing pins 1:1 synchronized with the new crop frame as well
    existing_pins = [
        LevelPin.model_validate(item) for item in json.loads(state.pins_json or "[]")
    ]
    if existing_pins:
        remapped_pins = [
            pin.model_copy(
                update={
                    "x_ratio": round(
                        remap_point_between_crops(
                            NormalizedPoint(x=pin.x_ratio, y=pin.y_ratio), old_crop, new_crop
                        ).x,
                        4,
                    ),
                    "y_ratio": round(
                        remap_point_between_crops(
                            NormalizedPoint(x=pin.x_ratio, y=pin.y_ratio), old_crop, new_crop
                        ).y,
                        4,
                    ),
                }
            )
            for pin in existing_pins
        ]
        state.pins_json = json.dumps([p.model_dump(mode="json") for p in remapped_pins])

    state.plot_base_filename = base_png.name
    state.plot_image_width_px = w_px
    state.plot_image_height_px = h_px
    state.plot_crop_box_json = new_crop.model_dump_json()
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    return get_workspace(db, estimation_id)


def approve_levels(
    db: Session,
    estimation_id: str,
    payload: ApproveLevelsPayload,
) -> EstimationWorkspace:
    """Civil Engineer Stage 3 Hard Gate approval: re-sort, recalculate, lock, and unlock Stage 4."""
    est = get_estimation_record(db, estimation_id)
    state = _get_or_create_workspace_state(db, estimation_id)

    existing_soil = (
        SoilData.model_validate_json(state.soil_json)
        if state.soil_json
        else SoilData()
    )
    existing_zones = [
        PlotZone.model_validate(item) for item in json.loads(state.zones_json or "[]")
    ]

    gwt = quantize_m(payload.natural_water_level_dmd)
    updated_soil = existing_soil.model_copy(
        update={
            "natural_water_level_dmd": gwt,
            "existing_ground_level_dmd": (
                quantize_m(payload.existing_ground_level_dmd)
                if payload.existing_ground_level_dmd is not None
                else existing_soil.existing_ground_level_dmd
            ),
            "confidence": ConfidenceLevel.HIGH,
            "needs_review": False,
        }
    )

    # Sort engineer-submitted levels strictly shallowest to deepest (descending DMD)
    # and merge any identical/near-identical elevations (`<= 0.01m`) into one canonical Level XX
    sorted_inputs = sorted(
        payload.levels,
        key=lambda item: quantize_m(item.excavation_level_dmd),
        reverse=True,
    )
    merged_groups: list[tuple[Decimal, list]] = []
    for item in sorted_inputs:
        q_elev = quantize_m(item.excavation_level_dmd)
        if merged_groups and abs(merged_groups[-1][0] - q_elev) <= LEVEL_MERGE_TOLERANCE_M:
            merged_groups[-1][1].append(item)
        else:
            merged_groups.append((q_elev, [item]))

    old_to_new_level_id: dict[str, str] = {}
    zone_to_new_level: dict[str, str] = {}
    approved_levels: list[UniqueLevel] = []
    approved_pins: list[LevelPin] = []

    try:
        current_offset = quantize_m(Decimal(state.datum_offset_m or "0.00"))
    except Exception:  # noqa: BLE001
        current_offset = Decimal("0.00")

    for idx, (q_elev, group_items) in enumerate(merged_groups):
        new_level_id = f"Level {idx + 1:02d}"
        primary_item = group_items[0]
        q_raw = (
            quantize_m(primary_item.raw_elevation_m)
            if primary_item.raw_elevation_m is not None
            else q_elev
        )
        drawdown = compute_required_drawdown_m(gwt, q_elev)
        source_val = primary_item.detection_source or DetectionSource.ENGINEER_PIN.value

        merged_tags: list[str] = []
        pin_ids_for_lvl: list[str] = []
        for item in group_items:
            tag = item.source_member_tag.strip()
            if tag and tag not in merged_tags:
                merged_tags.append(tag)
            if item.level_id:
                old_to_new_level_id[item.level_id] = new_level_id
            for zid in item.zone_ids:
                zone_to_new_level[zid] = new_level_id
            if item.x_ratio is not None and item.y_ratio is not None:
                pin_id = f"P-{len(approved_pins) + 1:02d}"
                item_raw = (
                    quantize_m(item.raw_elevation_m)
                    if item.raw_elevation_m is not None
                    else q_elev
                )
                approved_pins.append(
                    LevelPin(
                        pin_id=pin_id,
                        level_id=new_level_id,
                        raw_elevation_m=item_raw,
                        excavation_level_dmd=q_elev,
                        raw_text=tag or new_level_id,
                        x_ratio=round(item.x_ratio, 4),
                        y_ratio=round(item.y_ratio, 4),
                        detection_source=item.detection_source or source_val,
                        confidence=ConfidenceLevel.HIGH,
                    )
                )
                pin_ids_for_lvl.append(pin_id)

        approved_levels.append(
            UniqueLevel(
                level_id=new_level_id,
                excavation_level_dmd=q_elev,
                raw_elevation_m=q_raw,
                datum_offset_m=current_offset,
                source_member_tag=(", ".join(merged_tags) or "Engineer Verified")[:200],
                required_drawdown_m=drawdown,
                color_hex=primary_item.color_hex.upper(),
                x_ratio=(
                    round(primary_item.x_ratio, 4) if primary_item.x_ratio is not None else None
                ),
                y_ratio=(
                    round(primary_item.y_ratio, 4) if primary_item.y_ratio is not None else None
                ),
                detection_source=source_val,
                pin_ids=pin_ids_for_lvl,
                zone_ids=[],
                zones_count=0,
                net_area_sqm=Decimal("0.00"),
                confidence=ConfidenceLevel.HIGH,
                needs_review=False,
                formula_audit=f"Engineer verified: {q_elev:+.2f} m DMD (Drawdown {drawdown:.2f} m)",
                pile_tag=primary_item.pile_tag,
                top_level_m=primary_item.top_level_m,
                thickness_m=primary_item.thickness_m,
                pcc_thickness_m=primary_item.pcc_thickness_m,
                roadbase_thickness_m=primary_item.roadbase_thickness_m,
                verification_status=primary_item.verification_status,
                is_verified=bool(primary_item.is_verified or primary_item.pile_tag),
                is_excluded=False,
                computed_excavation_level_dmd=primary_item.computed_excavation_level_dmd or q_elev,
            )
        )

    # Apply explicit zone reassignments if provided
    for reassignment in payload.zone_reassignments:
        mapped_target = old_to_new_level_id.get(
            reassignment.target_level_id, reassignment.target_level_id
        )
        zone_to_new_level[reassignment.zone_id] = mapped_target

    level_by_id = {lvl.level_id: lvl for lvl in approved_levels}
    excluded_zone_ids = {
        zid for p in _parse_pile_items(state) if p.is_excluded for zid in p.zone_ids
    }

    # Remap surviving zones to their updated level_id, elevation, and color (skip excluded pile zones)
    updated_zones: list[PlotZone] = []
    for zone in existing_zones:
        if zone.zone_id in excluded_zone_ids:
            continue
        target_level_id = zone_to_new_level.get(
            zone.zone_id, old_to_new_level_id.get(zone.level_id)
        )
        if target_level_id is None or target_level_id not in level_by_id:
            continue
        target_level = level_by_id[target_level_id]
        updated_zones.append(
            zone.model_copy(
                update={
                    "level_id": target_level.level_id,
                    "excavation_level_dmd": target_level.excavation_level_dmd,
                    "raw_elevation_m": target_level.raw_elevation_m,
                    "datum_offset_m": target_level.datum_offset_m,
                    "color_hex": target_level.color_hex,
                }
            )
        )

    recalculated_zones = resolve_polygon_nesting_and_net_areas(updated_zones)
    recalculated_zones = compute_collision_free_labels(recalculated_zones, force_recompute=False)
    enriched_levels = attach_zone_metrics_to_levels(approved_levels, recalculated_zones)

    now_utc = datetime.now(timezone.utc)
    state.soil_json = updated_soil.model_dump_json()
    state.levels_json = json.dumps([lvl.model_dump(mode="json") for lvl in enriched_levels])
    state.pins_json = json.dumps([p.model_dump(mode="json") for p in approved_pins])
    state.zones_json = json.dumps([z.model_dump(mode="json") for z in recalculated_zones])
    state.engineer_notes_json = json.dumps([n.strip() for n in payload.engineer_notes if n.strip()])
    state.is_engineer_approved = True
    state.approved_at = now_utc
    state.updated_at = now_utc

    est.current_stage = EstimationStage.STAGE_3_VERIFIED.value
    est.updated_at = now_utc

    db.add(state)
    db.add(est)
    db.commit()

    return get_workspace(db, estimation_id)

"""Single Source of Truth Pydantic v2 contracts across Stages 0 through 5.

All elevation, groundwater table, depth, and drawdown quantities use Python `Decimal`
quantized to 2 decimal places (centimeter precision in meters) to eliminate
floating-point drift in geotechnical engineering calculations.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Annotated

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.core.config import DEFAULT_SUB_CONTRACTOR, LANDSCAPE_SHEET_GRID

TWO_DECIMAL_PLACES = Decimal("0.01")
CONDITION_2_DEFAULT_PCC_M = Decimal("0.15")
CONDITION_2_DEFAULT_ROADBASE_M = Decimal("0.00")


def _quantize_meters(value: Decimal) -> Decimal:
    """Round any metric Decimal value to exactly two decimal places (0.01 m)."""
    return value.quantize(TWO_DECIMAL_PLACES, rounding=ROUND_HALF_UP)


MeterDecimal = Annotated[Decimal, AfterValidator(_quantize_meters)]


# ---------------------------------------------------------------------------
# Domain Enumerations
# ---------------------------------------------------------------------------


class EstimationStage(str, Enum):
    """Workflow lifecycle stage of an estimation project."""

    STAGE_0_METADATA = "STAGE_0_METADATA"
    STAGE_1_UPLOAD = "STAGE_1_UPLOAD"
    STAGE_2_EXTRACTED = "STAGE_2_EXTRACTED"
    STAGE_3_VERIFIED = "STAGE_3_VERIFIED"
    STAGE_4_SHEET_READY = "STAGE_4_SHEET_READY"
    STAGE_5_EXPORTED = "STAGE_5_EXPORTED"


class WorkflowStatus(str, Enum):
    """Human-readable lifecycle status synchronized with EstimationStage."""

    CREATED = "CREATED"
    DOCS_UPLOADED = "DOCS_UPLOADED"
    LEVELS_EXTRACTED = "LEVELS_EXTRACTED"
    ENGINEER_APPROVED = "ENGINEER_APPROVED"
    SHEET_READY = "SHEET_READY"
    COMPLETED = "COMPLETED"


STAGE_TO_WORKFLOW_STATUS: dict[EstimationStage, WorkflowStatus] = {
    EstimationStage.STAGE_0_METADATA: WorkflowStatus.CREATED,
    EstimationStage.STAGE_1_UPLOAD: WorkflowStatus.DOCS_UPLOADED,
    EstimationStage.STAGE_2_EXTRACTED: WorkflowStatus.LEVELS_EXTRACTED,
    EstimationStage.STAGE_3_VERIFIED: WorkflowStatus.ENGINEER_APPROVED,
    EstimationStage.STAGE_4_SHEET_READY: WorkflowStatus.SHEET_READY,
    EstimationStage.STAGE_5_EXPORTED: WorkflowStatus.COMPLETED,
}


class DatumType(str, Enum):
    """Geotechnical vertical elevation reference datum."""

    DMD = "DMD"  # Dubai Municipality Datum
    NGL = "NGL"  # Natural Ground Level


class DatumStatus(str, Enum):
    """Resolution status of local-to-DMD datum offset for extracted drawing levels."""

    DMD_DIRECT = "DMD_DIRECT"
    AUTO_OFFSET_DETECTED = "AUTO_OFFSET_DETECTED"
    MANUAL_OFFSET_APPLIED = "MANUAL_OFFSET_APPLIED"
    UNSPECIFIED_CHECK_OFFSET = "UNSPECIFIED_CHECK_OFFSET"


class DetectionSource(str, Enum):
    """Provenance of an extracted excavation level detection."""

    CAD_ENTITY = "CAD_ENTITY"
    PDF_TEXT = "PDF_TEXT"
    VISION_TILE = "VISION_TILE"
    OCR_TILE = "OCR_TILE"
    SHEET_NOTE = "SHEET_NOTE"
    ENGINEER_PIN = "ENGINEER_PIN"
    LEGEND_SWATCH = "LEGEND_SWATCH"
    PILE_CAP = "PILE_CAP"


class PileVerificationStatus(str, Enum):
    """Per-pile Stage 3 verification state for Condition 2 (Pile Cap / Pile Layout)."""

    PENDING = "PENDING"
    VERIFIED = "VERIFIED"
    EXCLUDED = "EXCLUDED"


class DrawingExtractionMode(str, Enum):
    """3-Condition drawing extraction strategy selector."""

    AUTO_DETECT = "AUTO_DETECT"
    DIRECT_EXCAVATION = "DIRECT_EXCAVATION"
    PILE_LAYOUT = "PILE_LAYOUT"
    FOUNDATION_LAYOUT = "FOUNDATION_LAYOUT"


class SiteDatumMode(str, Enum):
    """Pre-upload Stage 1A reference datum selector."""

    DMD_DIRECT = "DMD_DIRECT"
    LOCAL_OFFSET = "LOCAL_OFFSET"


class ExtractionCondition(str, Enum):
    """Explicit 3-condition engineering calculation mode chosen in Stage 1A."""

    CONDITION_1_DIRECT = "CONDITION_1_DIRECT"
    CONDITION_2_PILE_CAP = "CONDITION_2_PILE_CAP"
    CONDITION_3_FOUNDATION_BOF = "CONDITION_3_FOUNDATION_BOF"


class Condition1SubMode(str, Enum):
    """Sub-mode under Condition 1 (Direct Excavation Levels).

    - `CONDITION_1_1_DIRECT_LABELS` (`1.1`): Default baseline reading direct callouts on the plot.
    - `CONDITION_1_2_LEGEND_SWATCH` (`1.2`): Embedded legend table swatches matched to plot fills/patterns.
    """

    CONDITION_1_1_DIRECT_LABELS = "CONDITION_1_1_DIRECT_LABELS"
    CONDITION_1_2_LEGEND_SWATCH = "CONDITION_1_2_LEGEND_SWATCH"


_CONDITION1_SUBMODE_ALIASES: dict[str, Condition1SubMode] = {
    "1.1": Condition1SubMode.CONDITION_1_1_DIRECT_LABELS,
    "condition_1_1": Condition1SubMode.CONDITION_1_1_DIRECT_LABELS,
    "direct_labels": Condition1SubMode.CONDITION_1_1_DIRECT_LABELS,
    "condition_1_1_direct_labels": Condition1SubMode.CONDITION_1_1_DIRECT_LABELS,
    "1.2": Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH,
    "condition_1_2": Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH,
    "legend_swatch": Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH,
    "condition_1_2_legend_swatch": Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH,
}


def _normalize_condition1_sub_mode(
    value: object,
    *,
    fallback_unknown_to_default: bool = False,
) -> object:
    """Allow concise sub-mode aliases ('1.1', '1.2') alongside canonical enum names.

    When `fallback_unknown_to_default=True` (used for persisted DB records), any retired or
    unrecognized sub-mode value safely coerces to `CONDITION_1_1_DIRECT_LABELS`.
    """
    if value is None or isinstance(value, Condition1SubMode):
        return value
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "_").replace(" ", "_")
        if key in _CONDITION1_SUBMODE_ALIASES:
            return _CONDITION1_SUBMODE_ALIASES[key]
        if fallback_unknown_to_default:
            return Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
    elif fallback_unknown_to_default:
        return Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
    return value


EXTRACTION_CONDITION_TO_MODE: dict[ExtractionCondition, DrawingExtractionMode] = {
    ExtractionCondition.CONDITION_1_DIRECT: DrawingExtractionMode.DIRECT_EXCAVATION,
    ExtractionCondition.CONDITION_2_PILE_CAP: DrawingExtractionMode.PILE_LAYOUT,
    ExtractionCondition.CONDITION_3_FOUNDATION_BOF: DrawingExtractionMode.FOUNDATION_LAYOUT,
}


class ConfidenceLevel(str, Enum):
    """Parser certainty grade; LOW triggers mandatory engineer attention in Stage 3."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class DocumentRole(str, Enum):
    """Uploaded source document classification."""

    SOIL_REPORT = "SOIL_REPORT"
    PLOT_DRAWING = "PLOT_DRAWING"
    STRUCTURAL_DRAWING = "STRUCTURAL_DRAWING"
    SCHEDULE_DRAWING = "SCHEDULE_DRAWING"


class DewateringMethod(str, Enum):
    """Recommended dewatering engineering methodology based on drawdown and soil."""

    NONE_REQUIRED = "NONE_REQUIRED"
    SUMP_PUMPING = "SUMP_PUMPING"
    WELLPOINT_SYSTEM = "WELLPOINT_SYSTEM"
    DEEP_WELL_SYSTEM = "DEEP_WELL_SYSTEM"
    COMBINED_WELLPOINT_DEEP_WELL = "COMBINED_WELLPOINT_DEEP_WELL"


# ---------------------------------------------------------------------------
# Stage 0: Estimation Project Card & Metadata Contracts
# ---------------------------------------------------------------------------


class EstimationBase(BaseModel):
    """Shared Stage 0 metadata attributes for DWEX Estimation Project Cards."""

    estimation_number: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Unique DWEX estimation reference number, e.g., EST-2026-042.",
    )
    estimation_date: date = Field(
        default_factory=date.today,
        validation_alias=AliasChoices("estimation_date", "date"),
        description="Estimation sheet issue date.",
    )
    client_name: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description="Client / Developer organization name.",
    )
    project_title: str = Field(
        ...,
        min_length=2,
        max_length=300,
        description="Full construction project title and plot reference.",
    )
    consultant: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description="Engineering or architectural consultant.",
    )
    shoring_contractor: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description="Appointed shoring & enabling works contractor.",
    )
    sub_contractor: str = Field(
        default=DEFAULT_SUB_CONTRACTOR,
        min_length=2,
        max_length=250,
        description="Dewatering sub-contractor block (pre-filled & locked to DWEX).",
    )
    sign_and_stamp_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("sign_and_stamp_enabled", "sign_and_stamp"),
        description="Whether to display the DWEX official seal & engineer signature block.",
    )
    use_default_stamp: bool = Field(
        default=True,
        description="Use built-in DWEX seal/signature PNG unless a custom stamp is uploaded.",
    )

    @field_validator(
        "estimation_number",
        "client_name",
        "project_title",
        "consultant",
        "shoring_contractor",
        "sub_contractor",
    )
    @classmethod
    def _strip_required_strings(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be empty or whitespace only.")
        return stripped


class EstimationCreate(EstimationBase):
    """Request payload for creating a new Estimation Project Card (Stage 0)."""

    @field_validator("sub_contractor", mode="before")
    @classmethod
    def _enforce_default_dwex_subcontractor(cls, value: object) -> str:
        # Sub-contractor defaults to the canonical DWEX Dubai legal title block string.
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_SUB_CONTRACTOR
        return str(value).strip()


class EstimationUpdate(BaseModel):
    """Partial update payload for editable Stage 0 project metadata."""

    estimation_date: date | None = None
    client_name: str | None = Field(default=None, min_length=2, max_length=200)
    project_title: str | None = Field(default=None, min_length=2, max_length=300)
    consultant: str | None = Field(default=None, min_length=2, max_length=200)
    shoring_contractor: str | None = Field(default=None, min_length=2, max_length=200)
    sign_and_stamp_enabled: bool | None = None
    use_default_stamp: bool | None = None

    @field_validator("client_name", "project_title", "consultant", "shoring_contractor")
    @classmethod
    def _strip_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped


class EstimationResponse(EstimationBase):
    """API response representing a persisted DWEX Estimation Project Card."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    current_stage: EstimationStage
    workflow_status: WorkflowStatus = WorkflowStatus.CREATED
    drawing_mode: DrawingExtractionMode = DrawingExtractionMode.AUTO_DETECT
    has_custom_stamp: bool = False
    stamp_url: str | None = None
    created_at: datetime
    updated_at: datetime


class EstimationListResponse(BaseModel):
    """Paginated/summary list of Estimation Project Cards for the Stage 0 Dashboard."""

    items: list[EstimationResponse]
    total: int
    suggested_next_number: str


# ---------------------------------------------------------------------------
# Stage 1: Multi-Document Upload Contracts
# ---------------------------------------------------------------------------


class UploadedDocumentResponse(BaseModel):
    """Metadata and cryptographic integrity telemetry for an uploaded Stage 1 document."""

    id: str
    estimation_id: str
    category: str = Field(
        default="structural_drawings",
        description="Upload bucket: 'soil_report' or 'structural_drawings'.",
    )
    role: DocumentRole
    original_filename: str
    file_format: str = Field(default="PDF", description="Normalized file format: PDF, DXF, or DWG.")
    content_type: str
    file_size_bytes: int
    sha256_checksum: str = Field(
        default="",
        description="Immutable SHA-256 hex digest computed on the exact original uploaded bytes.",
    )
    dwg_version: str | None = Field(
        default=None,
        description="Detected AutoCAD DWG binary header signature (e.g., AC1032).",
    )
    conversion_status: str = Field(
        default="LOSSLESS_VERIFIED",
        description="Conversion/verification status: LOSSLESS_VERIFIED, READ_ONLY_FALLBACK, or NATIVE_DOCUMENT.",
    )
    conversion_engine: str | None = Field(
        default=None,
        description="CAD conversion engine used (e.g., ODA_LOSSLESS_DXF, AUTOCAD_CORE_CONSOLE, READ_ONLY_BINARY_FALLBACK).",
    )
    integrity_verified: bool = Field(
        default=True,
        description="True when original bytes are SHA-256 locked and vector geometry integrity was verified.",
    )
    integrity_notes: str | None = Field(
        default=None,
        description="Human-readable engineering note on conversion/integrity status.",
    )
    page_count: int | None = None
    is_vector_pdf: bool | None = None
    uploaded_at: datetime


class DocumentListResponse(BaseModel):
    """Uploaded document inventory and preview metadata for Stage 1."""

    estimation_id: str
    extraction_mode: DrawingExtractionMode
    soil_report: UploadedDocumentResponse | None = None
    structural_drawings: list[UploadedDocumentResponse] = Field(default_factory=list)
    plot_base_url: str | None = None


class ExtractionRequest(BaseModel):
    """Optional Stage 2 extraction trigger payload."""

    extraction_mode: DrawingExtractionMode | None = None
    condition1_sub_mode: Condition1SubMode | None = None

    @field_validator("condition1_sub_mode", mode="before")
    @classmethod
    def _coerce_sub_mode(cls, value: object) -> object:
        return _normalize_condition1_sub_mode(value)


# ---------------------------------------------------------------------------
# Stage 2: Soil Analysis & 3-Condition Drawing Extraction Contracts
# ---------------------------------------------------------------------------


class SoilStratum(BaseModel):
    """Single geotechnical soil layer extracted from borehole logs."""

    layer_name: str
    depth_from_m: MeterDecimal
    depth_to_m: MeterDecimal
    permeability_note: str | None = None


class SoilAnalysisResult(BaseModel):
    """Normalized geotechnical parameters parsed from the Soil Investigation Report."""

    datum: DatumType = DatumType.DMD
    gwt_level_dmd: MeterDecimal | None = None
    existing_ground_level_dmd: MeterDecimal | None = None
    strata: list[SoilStratum] = Field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.LOW
    needs_review: bool = True
    extraction_notes: list[str] = Field(default_factory=list)


class NormalizedPoint(BaseModel):
    """2D coordinate normalized to [0.0, 1.0] relative to the plot page bounds."""

    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class DetectedPolygon(BaseModel):
    """Closed excavation zone polygon detected from vector paths or OpenCV contours."""

    polygon_id: str
    points: list[NormalizedPoint] = Field(..., min_length=3)
    raw_area_m2: MeterDecimal | None = None
    net_area_m2: MeterDecimal | None = None
    perimeter_m: MeterDecimal | None = None
    parent_polygon_id: str | None = None
    nesting_depth: int = Field(default=0, ge=0)
    label_anchor: NormalizedPoint | None = None


class ExtractedLevelCandidate(BaseModel):
    """Raw level candidate produced by one of the 3 drawing extraction strategies."""

    source_tag: str = Field(..., description="Drawing member/callout tag, e.g., F1, Lift Pit, B2.")
    condition_used: DrawingExtractionMode
    excavation_level_dmd: MeterDecimal | None = None
    pile_cutoff_level_dmd: MeterDecimal | None = None
    pile_cap_depth_m: MeterDecimal | None = None
    bof_level_dmd: MeterDecimal | None = None
    pcc_thickness_m: MeterDecimal = Decimal("0.10")
    confidence: ConfidenceLevel = ConfidenceLevel.LOW
    needs_review: bool = True
    polygon_ids: list[str] = Field(default_factory=list)
    formula_audit: str | None = None


class DrawingExtractionResult(BaseModel):
    """Combined Stage 2 extraction output handed off to the Stage 3 Verification Gate."""

    estimation_id: str
    detected_mode: DrawingExtractionMode
    soil: SoilAnalysisResult
    polygons: list[DetectedPolygon] = Field(default_factory=list)
    candidates: list[ExtractedLevelCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 3: Civil Engineer Verification Gate Contracts (Hard Gate)
# ---------------------------------------------------------------------------


class VerifiedLevel(BaseModel):
    """Deduplicated, sorted (Level 01..N), color-assigned excavation level row."""

    level_id: str = Field(..., description="Ordered label, e.g., Level 01, Level 02.")
    excavation_level_dmd: MeterDecimal
    source_member_tag: str = Field(..., min_length=1, max_length=120)
    drawdown_required_m: MeterDecimal
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    polygon_ids: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.HIGH
    needs_review: bool = False


class VerificationGatePayload(BaseModel):
    """Engineer-edited dataset submitted to lock Stage 3 and unlock Stage 4."""

    datum: DatumType = DatumType.DMD
    gwt_level_dmd: MeterDecimal
    existing_ground_level_dmd: MeterDecimal | None = None
    levels: list[VerifiedLevel] = Field(..., min_length=1)
    engineer_notes: list[str] = Field(default_factory=list)


class VerificationGateResponse(VerificationGatePayload):
    """Persisted verification state indicating whether the Stage 3 Hard Gate is locked."""

    estimation_id: str
    is_approved: bool = False
    approved_at: datetime | None = None


class PixelPoint(BaseModel):
    """2D pixel coordinate matching the rendered `plot_base.png` dimensions."""

    x: float = Field(..., ge=0.0)
    y: float = Field(..., ge=0.0)


class LevelPin(BaseModel):
    """Exact positioned elevation callout pin rendered on Stage 3 DetectedPlotPinMap."""

    pin_id: str
    level_id: str
    raw_elevation_m: MeterDecimal
    excavation_level_dmd: MeterDecimal
    raw_text: str = ""
    x_ratio: float = Field(..., ge=0.0, le=1.0)
    y_ratio: float = Field(..., ge=0.0, le=1.0)
    detection_source: str = DetectionSource.PDF_TEXT.value
    confidence: ConfidenceLevel = ConfidenceLevel.HIGH
    zone_id: str | None = None


class PlotZone(BaseModel):
    """Detected closed excavation zone polygon linked to a UniqueLevel."""

    zone_id: str
    level_id: str
    source_tag: str
    excavation_level_dmd: MeterDecimal
    raw_elevation_m: MeterDecimal | None = None
    datum_offset_m: MeterDecimal = Decimal("0.00")
    detection_source: str = DetectionSource.PDF_TEXT.value
    x_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    y_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    points: list[NormalizedPoint] = Field(..., min_length=3)
    pixel_points: list[PixelPoint] = Field(default_factory=list)
    label_anchor: NormalizedPoint
    label_x: float | None = Field(default=None, ge=0.0, le=1.0)
    label_y: float | None = Field(default=None, ge=0.0, le=1.0)
    show_callout: bool = Field(
        default=True,
        description="Whether to display a callout pill for this zone (primary zone per level when >8 levels).",
    )
    raw_area_sqm: MeterDecimal = Decimal("0.00")
    area_sqm: MeterDecimal = Decimal("0.00")
    perimeter_m: MeterDecimal = Decimal("0.00")
    parent_zone_id: str | None = None
    nesting_depth: int = Field(default=0, ge=0)
    z_index: int = Field(default=0, ge=0)


class UniqueLevel(BaseModel):
    """Canonical deduplicated excavation level row displayed in Stage 3 & Stage 4 Legend."""

    level_id: str = Field(..., description="Ordered label from shallowest to deepest (Level 01..N).")
    excavation_level_dmd: MeterDecimal
    raw_elevation_m: MeterDecimal | None = None
    datum_offset_m: MeterDecimal = Decimal("0.00")
    source_member_tag: str = Field(..., min_length=1, max_length=200)
    required_drawdown_m: MeterDecimal
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    x_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    y_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_source: str = DetectionSource.PDF_TEXT.value
    pin_ids: list[str] = Field(default_factory=list)
    zone_ids: list[str] = Field(default_factory=list)
    zones_count: int = Field(default=0, ge=0)
    net_area_sqm: MeterDecimal = Decimal("0.00")
    confidence: ConfidenceLevel = ConfidenceLevel.HIGH
    needs_review: bool = False
    formula_audit: str | None = None
    # Optional Condition 2 (Pile Cap / Pile Layout) engineering metadata
    pile_tag: str | None = None
    top_level_m: MeterDecimal | None = None
    thickness_m: MeterDecimal | None = None
    pcc_thickness_m: MeterDecimal | None = None
    roadbase_thickness_m: MeterDecimal | None = None
    verification_status: PileVerificationStatus | None = None
    is_verified: bool = False
    is_excluded: bool = False
    computed_excavation_level_dmd: MeterDecimal | None = None


class Condition2DefaultsConfig(BaseModel):
    """Global Stage 3 defaults strip configuration for Condition 2 (Pile Cap / Pile Layout)."""

    datum_mode: SiteDatumMode = SiteDatumMode.DMD_DIRECT
    datum_offset_m: MeterDecimal = Decimal("0.00")
    datum_label: str | None = Field(default=None, max_length=80)
    gwt_dmd: MeterDecimal | None = None
    egl_dmd: MeterDecimal | None = None
    default_pcc_thickness_m: MeterDecimal = Field(
        default=CONDITION_2_DEFAULT_PCC_M,
        ge=Decimal("0"),
    )
    default_roadbase_thickness_m: MeterDecimal = Field(
        default=CONDITION_2_DEFAULT_ROADBASE_M,
        ge=Decimal("0"),
    )
    plot_length_m: MeterDecimal | None = Field(default=None, gt=Decimal("0"))
    plot_width_m: MeterDecimal | None = Field(default=None, gt=Decimal("0"))
    plot_area_sqm: MeterDecimal | None = Field(default=None, gt=Decimal("0"))

    @model_validator(mode="after")
    def _normalize_defaults(self) -> Condition2DefaultsConfig:
        if self.datum_mode == SiteDatumMode.DMD_DIRECT:
            self.datum_offset_m = Decimal("0.00")
            self.datum_label = None
        if self.plot_length_m is not None and self.plot_width_m is not None:
            self.plot_area_sqm = _quantize_meters(self.plot_length_m * self.plot_width_m)
        return self


class Condition2DefaultsUpdateRequest(Condition2DefaultsConfig):
    """Payload for `PUT /api/estimations/{id}/pile-defaults` with guarded verified-row recalculation."""

    recalculate_verified: bool = Field(
        default=False,
        description=(
            "When False (default), updates only un-ticked PENDING rows and preserves VERIFIED locks. "
            "When True, recalculates all non-excluded rows including VERIFIED rows."
        ),
    )


class PileCapItem(BaseModel):
    """Single detected or manually added pile/cap entry in Condition 2 Stage 3 verification."""

    pile_id: str
    pile_tag: str = Field(..., min_length=1, max_length=120)
    top_level_m: MeterDecimal | None = None
    thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    pcc_thickness_m: MeterDecimal = Field(default=CONDITION_2_DEFAULT_PCC_M, ge=Decimal("0"))
    roadbase_thickness_m: MeterDecimal = Field(
        default=CONDITION_2_DEFAULT_ROADBASE_M,
        ge=Decimal("0"),
    )
    datum_offset_m: MeterDecimal = Decimal("0.00")
    explicit_dmd: bool = False
    computed_excavation_level_dmd: MeterDecimal | None = None
    required_drawdown_m: MeterDecimal = Decimal("0.00")
    verification_status: PileVerificationStatus = PileVerificationStatus.PENDING
    is_verified: bool = False
    is_excluded: bool = False
    color_hex: str = Field(default="#2563EB", pattern=r"^#[0-9A-Fa-f]{6}$")
    x_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    y_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    pin_ids: list[str] = Field(default_factory=list)
    zone_ids: list[str] = Field(default_factory=list)
    zones_count: int = Field(default=0, ge=0)
    net_area_sqm: MeterDecimal = Decimal("0.00")
    detection_source: str = DetectionSource.PILE_CAP.value
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    formula_audit: str | None = None
    raw_text: str | None = None


class CreatePileItemRequest(BaseModel):
    """Payload for `POST /api/estimations/{id}/piles` to add a manual pile/cap row or pin."""

    pile_tag: str = Field(..., min_length=1, max_length=120)
    top_level_m: MeterDecimal | None = None
    thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    pcc_thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    roadbase_thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    explicit_dmd: bool = False
    color_hex: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    x_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    y_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    zone_ids: list[str] = Field(default_factory=list)
    verification_status: PileVerificationStatus = PileVerificationStatus.PENDING


class UpdatePileItemRequest(BaseModel):
    """Payload for `PATCH /api/estimations/{id}/piles/{pile_id}` (4-field edits + ✓/✗ actions)."""

    pile_tag: str | None = Field(default=None, min_length=1, max_length=120)
    top_level_m: MeterDecimal | None = None
    thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    pcc_thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    roadbase_thickness_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    explicit_dmd: bool | None = None
    color_hex: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    zone_ids: list[str] | None = None
    verification_status: PileVerificationStatus | None = None


class ApproveLevelItem(BaseModel):
    """Single editable level row submitted by the Civil Engineer in Stage 3."""

    level_id: str | None = None
    excavation_level_dmd: MeterDecimal
    raw_elevation_m: MeterDecimal | None = None
    source_member_tag: str = Field(..., min_length=1, max_length=200)
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    x_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    y_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    detection_source: str | None = None
    zone_ids: list[str] = Field(default_factory=list)
    # Optional Condition 2 pile audit metadata
    pile_id: str | None = None
    pile_tag: str | None = None
    top_level_m: MeterDecimal | None = None
    thickness_m: MeterDecimal | None = None
    pcc_thickness_m: MeterDecimal | None = None
    roadbase_thickness_m: MeterDecimal | None = None
    verification_status: PileVerificationStatus | None = None
    is_verified: bool = False
    is_excluded: bool = False
    computed_excavation_level_dmd: MeterDecimal | None = None


class ApplyDatumOffsetRequest(BaseModel):
    """Stage 3 request to apply or clear a local-to-DMD datum offset across all levels."""

    datum_offset_m: MeterDecimal = Decimal("0.00")
    use_dmd_direct: bool = Field(
        default=False,
        description="When True, resets offset to 0.00m and marks levels as already in DMD.",
    )
    datum_rule_summary: str | None = None


class ZoneReassignmentItem(BaseModel):
    """Optional explicit reassignment of a plot zone to a target level."""

    zone_id: str
    target_level_id: str


class ApproveLevelsPayload(BaseModel):
    """Civil Engineer Stage 3 Hard Gate approval payload (`PUT /approve-levels`)."""

    natural_water_level_dmd: MeterDecimal
    existing_ground_level_dmd: MeterDecimal | None = None
    levels: list[ApproveLevelItem] = Field(..., min_length=1)
    zone_reassignments: list[ZoneReassignmentItem] = Field(default_factory=list)
    engineer_notes: list[str] = Field(default_factory=list)


class PlotCropBox(BaseModel):
    """Normalized [0..1] viewport bounds framing the active Main Plot Plan on a sheet."""

    x_min: float = Field(default=0.0, ge=0.0, le=1.0)
    y_min: float = Field(default=0.0, ge=0.0, le=1.0)
    x_max: float = Field(default=1.0, ge=0.0, le=1.0)
    y_max: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds_order(self) -> PlotCropBox:
        if self.x_max - self.x_min < 0.02:
            raise ValueError("Crop box width (x_max - x_min) must be at least 0.02.")
        if self.y_max - self.y_min < 0.02:
            raise ValueError("Crop box height (y_max - y_min) must be at least 0.02.")
        return self


class CropPlotRequest(BaseModel):
    """Request payload for `POST /api/estimations/{id}/crop-plot`."""

    x_min: float | None = Field(default=None, ge=0.0, le=1.0)
    y_min: float | None = Field(default=None, ge=0.0, le=1.0)
    x_max: float | None = Field(default=None, ge=0.0, le=1.0)
    y_max: float | None = Field(default=None, ge=0.0, le=1.0)
    reset_full: bool = Field(
        default=False,
        description="Reset viewport to 100% of original sheet extents (0, 0, 1, 1).",
    )
    auto_isolate: bool = Field(
        default=False,
        description="Re-run automatic primary plot cluster isolation.",
    )


class SiteParametersRequest(BaseModel):
    """Stage 1A pre-upload engineering parameters submitted by the Civil Engineer."""

    datum_mode: SiteDatumMode = SiteDatumMode.DMD_DIRECT
    datum_offset_m: MeterDecimal = Decimal("0.00")
    datum_label: str | None = Field(
        default=None,
        max_length=80,
        description="Optional local benchmark name (e.g., Gate Level, FFL) when LOCAL_OFFSET is used.",
    )
    gwt_dmd: MeterDecimal = Field(
        ...,
        description="Known Natural Groundwater Table (GWT) in M DMD.",
    )
    egl_dmd: MeterDecimal | None = Field(
        default=None,
        description="Optional Existing Ground Level (EGL) in M DMD.",
    )
    plot_length_m: MeterDecimal | None = Field(default=None, gt=Decimal("0"))
    plot_width_m: MeterDecimal | None = Field(default=None, gt=Decimal("0"))
    plot_area_sqm: MeterDecimal | None = Field(default=None, gt=Decimal("0"))
    extraction_condition: ExtractionCondition = ExtractionCondition.CONDITION_1_DIRECT
    condition1_sub_mode: Condition1SubMode = Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
    default_pile_cap_depth_m: MeterDecimal | None = Field(default=None, ge=Decimal("0"))
    default_pcc_thickness_m: MeterDecimal = Field(default=Decimal("0.10"), ge=Decimal("0"))

    @field_validator("condition1_sub_mode", mode="before")
    @classmethod
    def _coerce_condition1_sub_mode(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
        return _normalize_condition1_sub_mode(value)

    @model_validator(mode="after")
    def _normalize_parameters(self) -> SiteParametersRequest:
        if self.datum_mode == SiteDatumMode.DMD_DIRECT:
            self.datum_offset_m = Decimal("0.00")
            self.datum_label = None
        if self.plot_length_m is not None and self.plot_width_m is not None:
            self.plot_area_sqm = _quantize_meters(self.plot_length_m * self.plot_width_m)
        return self


class SiteParametersConfig(SiteParametersRequest):
    """Persisted Stage 1A site engineering parameters stored on EstimationWorkspaceState."""

    configured_at: datetime | None = None

    @field_validator("condition1_sub_mode", mode="before")
    @classmethod
    def _coerce_condition1_sub_mode(cls, value: object) -> object:
        # Backward compatibility: legacy persisted DB rows with retired sub-mode values
        # normalize safely to Condition 1.1 instead of failing workspace hydration.
        if value is None or (isinstance(value, str) and not value.strip()):
            return Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
        return _normalize_condition1_sub_mode(value, fallback_unknown_to_default=True)


class EstimationWorkspace(BaseModel):
    """Full canonical workspace state returned by `GET /api/estimations/{id}/workspace`."""

    estimation: EstimationResponse
    documents: DocumentListResponse
    site_parameters: SiteParametersConfig | None = None
    detected_mode: DrawingExtractionMode = DrawingExtractionMode.AUTO_DETECT
    formula_summary: str | None = None
    plot_base_url: str | None = None
    plot_image_width_px: int | None = None
    plot_image_height_px: int | None = None
    plot_crop_box: PlotCropBox = Field(default_factory=PlotCropBox)
    has_right_side_notes: bool = False
    sheet_notes_text: str | None = None
    datum_status: str = DatumStatus.DMD_DIRECT.value
    datum_offset_m: MeterDecimal = Decimal("0.00")
    datum_rule_summary: str | None = None
    soil: dict[str, object] | None = None
    levels: list[UniqueLevel] = Field(default_factory=list)
    pins: list[LevelPin] = Field(default_factory=list)
    zones: list[PlotZone] = Field(default_factory=list)
    pile_items: list[PileCapItem] = Field(default_factory=list)
    pile_defaults: Condition2DefaultsConfig | None = None
    warnings: list[str] = Field(default_factory=list)
    engineer_notes: list[str] = Field(default_factory=list)
    is_engineer_approved: bool = False
    approved_at: datetime | None = None


# ---------------------------------------------------------------------------
# Stage 4: Horizontal Landscape Sheet (1.414:1 — 78% Plot | 22% Right Strip)
# ---------------------------------------------------------------------------


class LandscapeLayoutSpec(BaseModel):
    """Exact proportional geometry shared by React-Konva Stage 4 and ReportLab PDF."""

    aspect_ratio: float = LANDSCAPE_SHEET_GRID.aspect_ratio
    page_width_mm: float = LANDSCAPE_SHEET_GRID.page_width_mm
    page_height_mm: float = LANDSCAPE_SHEET_GRID.page_height_mm
    outer_margin_mm: float = LANDSCAPE_SHEET_GRID.outer_margin_mm
    plot_canvas_width_ratio: float = LANDSCAPE_SHEET_GRID.plot_canvas_width_ratio
    right_panel_width_ratio: float = LANDSCAPE_SHEET_GRID.right_panel_width_ratio


class PlotZoneRenderItem(BaseModel):
    """Single polygon render directive sorted by depth so deeper inner zones draw on top."""

    polygon_id: str
    level_id: str
    excavation_level_dmd: MeterDecimal
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    fill_opacity: float = Field(default=0.45, ge=0.05, le=0.95)
    z_index: int = Field(default=0, ge=0)
    points: list[NormalizedPoint] = Field(..., min_length=3)
    callout_text: str
    label_anchor: NormalizedPoint


class LandscapeSheetPayload(BaseModel):
    """Canonical payload rendered identically on screen (Stage 4) and in PDF (Stage 5)."""

    estimation: EstimationResponse
    layout_spec: LandscapeLayoutSpec = Field(default_factory=LandscapeLayoutSpec)
    datum: DatumType = DatumType.DMD
    gwt_level_dmd: MeterDecimal
    plot_background_url: str | None = None
    zones: list[PlotZoneRenderItem] = Field(default_factory=list)
    levels: list[VerifiedLevel] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 5: Cost Estimation & BOQ Export Contracts
# ---------------------------------------------------------------------------


class BOQLineItem(BaseModel):
    """Per-level dewatering Bill of Quantities entry using net non-overlapping areas."""

    level_id: str
    excavation_level_dmd: MeterDecimal
    drawdown_required_m: MeterDecimal
    net_area_m2: MeterDecimal
    perimeter_m: MeterDecimal
    recommended_method: DewateringMethod
    estimated_rate_aed: MeterDecimal
    estimated_cost_aed: MeterDecimal


class ExportSummaryResponse(BaseModel):
    """Summary of Stage 5 BOQ calculations and downloadable deliverable links."""

    estimation_id: str
    total_net_area_m2: MeterDecimal
    max_drawdown_m: MeterDecimal
    total_estimated_cost_aed: MeterDecimal
    items: list[BOQLineItem] = Field(default_factory=list)
    pdf_download_url: str
    boq_excel_download_url: str

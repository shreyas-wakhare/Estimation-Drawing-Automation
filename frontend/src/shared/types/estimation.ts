/**
 * Single Source of Truth TypeScript contracts mirroring `backend/app/schemas/canonical.py`
 * across Stages 0 through 5. Strict typing enforced (no `any`).
 */

export const DEFAULT_SUB_CONTRACTOR =
  'DWEX - Dewatering & Specialized Equipment Experts, PO BOX: 20634, DUBAI UAE' as const

export const CONDITION_2_DEFAULT_PCC_M = '0.15' as const
export const CONDITION_2_DEFAULT_ROADBASE_M = '0.00' as const

export const LANDSCAPE_SHEET_GRID = {
  aspectRatio: 1.414,
  pageWidthMm: 420.0,
  pageHeightMm: 297.0,
  outerMarginMm: 8.0,
  plotCanvasWidthRatio: 0.78,
  rightPanelWidthRatio: 0.22,
} as const

export type EstimationStage =
  | 'STAGE_0_METADATA'
  | 'STAGE_1_UPLOAD'
  | 'STAGE_2_EXTRACTED'
  | 'STAGE_3_VERIFIED'
  | 'STAGE_4_SHEET_READY'
  | 'STAGE_5_EXPORTED'

export type WorkflowStatus =
  | 'CREATED'
  | 'DOCS_UPLOADED'
  | 'LEVELS_EXTRACTED'
  | 'ENGINEER_APPROVED'
  | 'SHEET_READY'
  | 'COMPLETED'

export type DatumType = 'DMD' | 'NGL'

export type DatumStatus =
  | 'DMD_DIRECT'
  | 'AUTO_OFFSET_DETECTED'
  | 'MANUAL_OFFSET_APPLIED'
  | 'UNSPECIFIED_CHECK_OFFSET'

export type DetectionSource =
  | 'CAD_ENTITY'
  | 'PDF_TEXT'
  | 'VISION_TILE'
  | 'OCR_TILE'
  | 'SHEET_NOTE'
  | 'ENGINEER_PIN'
  | 'LEGEND_SWATCH'
  | 'PILE_CAP'

export type PileVerificationStatus = 'PENDING' | 'VERIFIED' | 'EXCLUDED'

export type DrawingExtractionMode =
  | 'AUTO_DETECT'
  | 'DIRECT_EXCAVATION'
  | 'PILE_LAYOUT'
  | 'FOUNDATION_LAYOUT'

export type SiteDatumMode = 'DMD_DIRECT' | 'LOCAL_OFFSET'

export type ExtractionCondition =
  | 'CONDITION_1_DIRECT'
  | 'CONDITION_2_PILE_CAP'
  | 'CONDITION_3_FOUNDATION_BOF'

export type Condition1SubMode =
  | 'CONDITION_1_1_DIRECT_LABELS'
  | 'CONDITION_1_2_LEGEND_SWATCH'

export const DEFAULT_CONDITION1_SUB_MODE: Condition1SubMode = 'CONDITION_1_1_DIRECT_LABELS'

export interface Condition1SubModeMeta {
  value: Condition1SubMode
  code: '1.1' | '1.2'
  label: string
  badge: string
  description: string
}

export const CONDITION1_SUB_MODE_OPTIONS: readonly Condition1SubModeMeta[] = [
  {
    value: 'CONDITION_1_1_DIRECT_LABELS',
    code: '1.1',
    label: '1.1',
    badge: 'Default Baseline',
    description:
      'Reads direct excavation elevation callouts (-0.97, -5.50, EL., BOT. OF EXC.) printed directly on the plot.',
  },
  {
    value: 'CONDITION_1_2_LEGEND_SWATCH',
    code: '1.2',
    label: '1.2(Embedded Swatch + Level Table)',
    badge: 'Legend Matcher',
    description:
      'Reads embedded color/hatch swatches and excavation levels from the drawing legend table and maps matching plot zones.',
  },
] as const

export const CONDITION1_SUB_MODE_META: Record<Condition1SubMode, Condition1SubModeMeta> = {
  CONDITION_1_1_DIRECT_LABELS: CONDITION1_SUB_MODE_OPTIONS[0],
  CONDITION_1_2_LEGEND_SWATCH: CONDITION1_SUB_MODE_OPTIONS[1],
}

export function normalizeCondition1SubMode(subMode?: string | null): Condition1SubMode {
  if (subMode && subMode in CONDITION1_SUB_MODE_META) {
    return subMode as Condition1SubMode
  }
  return DEFAULT_CONDITION1_SUB_MODE
}

export function getCondition1SubModeMeta(
  subMode?: Condition1SubMode | string | null,
): Condition1SubModeMeta {
  return CONDITION1_SUB_MODE_META[normalizeCondition1SubMode(subMode)]
}

export interface SiteParametersRequest {
  datum_mode: SiteDatumMode
  datum_offset_m: string
  datum_label: string | null
  gwt_dmd: string
  egl_dmd: string | null
  plot_length_m: string | null
  plot_width_m: string | null
  plot_area_sqm: string | null
  extraction_condition: ExtractionCondition
  condition1_sub_mode: Condition1SubMode
  default_pile_cap_depth_m: string | null
  default_pcc_thickness_m: string
}

export interface SiteParametersConfig extends SiteParametersRequest {
  configured_at: string | null
}

export interface ExtractionRequest {
  extraction_mode?: DrawingExtractionMode
  condition1_sub_mode?: Condition1SubMode
}

export type ConfidenceLevel = 'HIGH' | 'MEDIUM' | 'LOW'

export type DocumentRole =
  | 'SOIL_REPORT'
  | 'PLOT_DRAWING'
  | 'STRUCTURAL_DRAWING'
  | 'SCHEDULE_DRAWING'

export type DewateringMethod =
  | 'NONE_REQUIRED'
  | 'SUMP_PUMPING'
  | 'WELLPOINT_SYSTEM'
  | 'DEEP_WELL_SYSTEM'
  | 'COMBINED_WELLPOINT_DEEP_WELL'

// ---------------------------------------------------------------------------
// Stage 0: Estimation Project Card & Metadata
// ---------------------------------------------------------------------------

export interface EstimationCreatePayload {
  estimation_number: string
  estimation_date: string // ISO YYYY-MM-DD
  client_name: string
  project_title: string
  consultant: string
  shoring_contractor: string
  sub_contractor: string
  sign_and_stamp_enabled: boolean
  use_default_stamp: boolean
}

export interface EstimationUpdatePayload {
  estimation_date?: string
  client_name?: string
  project_title?: string
  consultant?: string
  shoring_contractor?: string
  sign_and_stamp_enabled?: boolean
  use_default_stamp?: boolean
}

export interface EstimationCard {
  id: string
  estimation_number: string
  estimation_date: string
  client_name: string
  project_title: string
  consultant: string
  shoring_contractor: string
  sub_contractor: string
  sign_and_stamp_enabled: boolean
  use_default_stamp: boolean
  current_stage: EstimationStage
  workflow_status: WorkflowStatus
  drawing_mode: DrawingExtractionMode
  has_custom_stamp: boolean
  stamp_url: string | null
  created_at: string
  updated_at: string
}

export interface EstimationListResponse {
  items: EstimationCard[]
  total: number
  suggested_next_number: string
}

// ---------------------------------------------------------------------------
// Stage 1: Multi-Document Upload
// ---------------------------------------------------------------------------

export interface UploadedDocument {
  id: string
  estimation_id: string
  category: 'soil_report' | 'structural_drawings'
  role: DocumentRole
  original_filename: string
  file_format: 'PDF' | 'DXF' | 'DWG' | 'PNG' | 'JPG' | 'JPEG' | string
  content_type: string
  file_size_bytes: number
  sha256_checksum: string
  dwg_version: string | null
  conversion_status: string
  conversion_engine: string | null
  integrity_verified: boolean
  integrity_notes: string | null
  page_count: number | null
  is_vector_pdf: boolean | null
  uploaded_at: string
}

export interface DocumentListResponse {
  estimation_id: string
  extraction_mode: DrawingExtractionMode
  soil_report: UploadedDocument | null
  structural_drawings: UploadedDocument[]
  plot_base_url: string | null
}

export interface SoilData {
  natural_water_level_dmd: string | null
  existing_ground_level_dmd: string | null
  raw_gwt_value: string | null
  raw_gwt_datum: DatumType
  datum: DatumType
  soil_strata_summary: string | null
  strata: SoilStratum[]
  confidence: ConfidenceLevel
  needs_review: boolean
  extraction_notes: string[]
}

export interface PixelPoint {
  x: number
  y: number
}

export interface LevelPin {
  pin_id: string
  level_id: string
  raw_elevation_m: string
  excavation_level_dmd: string
  raw_text: string
  x_ratio: number
  y_ratio: number
  detection_source: DetectionSource | string
  confidence: ConfidenceLevel
  zone_id: string | null
}

export interface PlotZone {
  zone_id: string
  level_id: string
  source_tag: string
  excavation_level_dmd: string
  raw_elevation_m: string | null
  datum_offset_m: string
  detection_source: DetectionSource | string
  x_ratio: number | null
  y_ratio: number | null
  color_hex: string
  points: NormalizedPoint[]
  pixel_points: PixelPoint[]
  label_anchor: NormalizedPoint
  label_x: number | null
  label_y: number | null
  show_callout?: boolean
  raw_area_sqm: string
  area_sqm: string
  perimeter_m: string
  parent_zone_id: string | null
  nesting_depth: number
  z_index: number
}

export interface UniqueLevel {
  level_id: string
  excavation_level_dmd: string
  raw_elevation_m: string | null
  datum_offset_m: string
  source_member_tag: string
  required_drawdown_m: string
  color_hex: string
  x_ratio: number | null
  y_ratio: number | null
  detection_source: DetectionSource | string
  pin_ids: string[]
  zone_ids: string[]
  zones_count: number
  net_area_sqm: string
  confidence: ConfidenceLevel
  needs_review: boolean
  formula_audit: string | null
  pile_tag?: string | null
  top_level_m?: string | null
  thickness_m?: string | null
  pcc_thickness_m?: string | null
  roadbase_thickness_m?: string | null
  verification_status?: PileVerificationStatus | null
  is_verified?: boolean
  is_excluded?: boolean
  computed_excavation_level_dmd?: string | null
}

export interface Condition2DefaultsConfig {
  datum_mode: SiteDatumMode
  datum_offset_m: string
  datum_label: string | null
  gwt_dmd: string | null
  egl_dmd: string | null
  default_pcc_thickness_m: string
  default_roadbase_thickness_m: string
  plot_length_m: string | null
  plot_width_m: string | null
  plot_area_sqm: string | null
}

export interface Condition2DefaultsUpdateRequest extends Condition2DefaultsConfig {
  recalculate_verified: boolean
}

export interface PileCapItem {
  pile_id: string
  pile_tag: string
  top_level_m: string | null
  thickness_m: string | null
  pcc_thickness_m: string
  roadbase_thickness_m: string
  datum_offset_m: string
  explicit_dmd: boolean
  computed_excavation_level_dmd: string | null
  required_drawdown_m: string
  verification_status: PileVerificationStatus
  is_verified: boolean
  is_excluded: boolean
  color_hex: string
  x_ratio: number | null
  y_ratio: number | null
  pin_ids: string[]
  zone_ids: string[]
  zones_count: number
  net_area_sqm: string
  detection_source: DetectionSource | string
  confidence: ConfidenceLevel
  formula_audit: string | null
  raw_text: string | null
}

export interface CreatePileItemRequest {
  pile_tag: string
  top_level_m?: string | null
  thickness_m?: string | null
  pcc_thickness_m?: string | null
  roadbase_thickness_m?: string | null
  explicit_dmd?: boolean
  color_hex?: string | null
  x_ratio?: number | null
  y_ratio?: number | null
  zone_ids?: string[]
  verification_status?: PileVerificationStatus
}

export interface UpdatePileItemRequest {
  pile_tag?: string
  top_level_m?: string | null
  thickness_m?: string | null
  pcc_thickness_m?: string | null
  roadbase_thickness_m?: string | null
  explicit_dmd?: boolean
  color_hex?: string
  zone_ids?: string[]
  verification_status?: PileVerificationStatus
}

export interface ApproveLevelItem {
  level_id: string | null
  excavation_level_dmd: string
  raw_elevation_m?: string | null
  source_member_tag: string
  color_hex: string
  x_ratio?: number | null
  y_ratio?: number | null
  detection_source?: string | null
  zone_ids: string[]
  pile_id?: string | null
  pile_tag?: string | null
  top_level_m?: string | null
  thickness_m?: string | null
  pcc_thickness_m?: string | null
  roadbase_thickness_m?: string | null
  verification_status?: PileVerificationStatus | null
  is_verified?: boolean
  is_excluded?: boolean
  computed_excavation_level_dmd?: string | null
}

export interface ApplyDatumOffsetRequest {
  datum_offset_m: string
  use_dmd_direct?: boolean
  datum_rule_summary?: string | null
}

export interface ZoneReassignmentItem {
  zone_id: string
  target_level_id: string
}

export interface ApproveLevelsPayload {
  natural_water_level_dmd: string
  existing_ground_level_dmd: string | null
  levels: ApproveLevelItem[]
  zone_reassignments: ZoneReassignmentItem[]
  engineer_notes: string[]
}

export interface PlotCropBox {
  x_min: number
  y_min: number
  x_max: number
  y_max: number
}

export interface CropPlotRequest {
  x_min?: number
  y_min?: number
  x_max?: number
  y_max?: number
  reset_full?: boolean
  auto_isolate?: boolean
}

export interface EstimationWorkspace {
  estimation: EstimationCard
  documents: DocumentListResponse
  site_parameters: SiteParametersConfig | null
  detected_mode: DrawingExtractionMode
  formula_summary: string | null
  plot_base_url: string | null
  plot_image_width_px: number | null
  plot_image_height_px: number | null
  plot_crop_box: PlotCropBox
  has_right_side_notes: boolean
  sheet_notes_text: string | null
  datum_status: DatumStatus | string
  datum_offset_m: string
  datum_rule_summary: string | null
  soil: SoilData | null
  levels: UniqueLevel[]
  pins: LevelPin[]
  zones: PlotZone[]
  pile_items: PileCapItem[]
  pile_defaults: Condition2DefaultsConfig | null
  warnings: string[]
  engineer_notes: string[]
  is_engineer_approved: boolean
  approved_at: string | null
}

// ---------------------------------------------------------------------------
// Stage 2: Soil Analysis & 3-Condition Drawing Extraction
// ---------------------------------------------------------------------------

export interface SoilStratum {
  layer_name: string
  depth_from_m: string
  depth_to_m: string
  permeability_note: string | null
}

export interface SoilAnalysisResult {
  datum: DatumType
  gwt_level_dmd: string | null
  existing_ground_level_dmd: string | null
  strata: SoilStratum[]
  confidence: ConfidenceLevel
  needs_review: boolean
  extraction_notes: string[]
}

export interface NormalizedPoint {
  x: number
  y: number
}

export interface DetectedPolygon {
  polygon_id: string
  points: NormalizedPoint[]
  raw_area_m2: string | null
  net_area_m2: string | null
  perimeter_m: string | null
  parent_polygon_id: string | null
  nesting_depth: number
  label_anchor: NormalizedPoint | null
}

export interface ExtractedLevelCandidate {
  source_tag: string
  condition_used: DrawingExtractionMode
  excavation_level_dmd: string | null
  pile_cutoff_level_dmd: string | null
  pile_cap_depth_m: string | null
  bof_level_dmd: string | null
  pcc_thickness_m: string
  confidence: ConfidenceLevel
  needs_review: boolean
  polygon_ids: string[]
  formula_audit: string | null
}

export interface DrawingExtractionResult {
  estimation_id: string
  detected_mode: DrawingExtractionMode
  soil: SoilAnalysisResult
  polygons: DetectedPolygon[]
  candidates: ExtractedLevelCandidate[]
  warnings: string[]
}

// ---------------------------------------------------------------------------
// Stage 3: Civil Engineer Verification Gate (Hard Gate)
// ---------------------------------------------------------------------------

export interface VerifiedLevel {
  level_id: string
  excavation_level_dmd: string
  source_member_tag: string
  drawdown_required_m: string
  color_hex: string
  polygon_ids: string[]
  confidence: ConfidenceLevel
  needs_review: boolean
}

export interface VerificationGatePayload {
  datum: DatumType
  gwt_level_dmd: string
  existing_ground_level_dmd: string | null
  levels: VerifiedLevel[]
  engineer_notes: string[]
}

export interface VerificationGateResponse extends VerificationGatePayload {
  estimation_id: string
  is_approved: boolean
  approved_at: string | null
}

// ---------------------------------------------------------------------------
// Stage 4: Horizontal Landscape Sheet (1.414:1 — 78% Plot | 22% Right Strip)
// ---------------------------------------------------------------------------

export interface LandscapeLayoutSpec {
  aspect_ratio: number
  page_width_mm: number
  page_height_mm: number
  outer_margin_mm: number
  plot_canvas_width_ratio: number
  right_panel_width_ratio: number
}

export interface PlotZoneRenderItem {
  polygon_id: string
  level_id: string
  excavation_level_dmd: string
  color_hex: string
  fill_opacity: number
  z_index: number
  points: NormalizedPoint[]
  callout_text: string
  label_anchor: NormalizedPoint
}

export interface LandscapeSheetPayload {
  estimation: EstimationCard
  layout_spec: LandscapeLayoutSpec
  datum: DatumType
  gwt_level_dmd: string
  plot_background_url: string | null
  zones: PlotZoneRenderItem[]
  levels: VerifiedLevel[]
  notes: string[]
}

// ---------------------------------------------------------------------------
// Stage 5: Cost Estimation & BOQ Export
// ---------------------------------------------------------------------------

export interface BOQLineItem {
  level_id: string
  excavation_level_dmd: string
  drawdown_required_m: string
  net_area_m2: string
  perimeter_m: string
  recommended_method: DewateringMethod
  estimated_rate_aed: string
  estimated_cost_aed: string
}

export interface ExportSummaryResponse {
  estimation_id: string
  total_net_area_m2: string
  max_drawdown_m: string
  total_estimated_cost_aed: string
  items: BOQLineItem[]
  pdf_download_url: string
  boq_excel_download_url: string
}

export interface BoqLevelRow {
  level_id: string
  excavation_level_dmd: string
  source_member_tag: string
  required_drawdown_m: string
  color_hex: string
  zone_count: number
  net_area_sqm: string
  perimeter_m: string
  recommended_system: string
  estimated_equipment_count: number
  equipment_unit_label: string
  unit_rate_aed: string
  tentative_cost_aed: string
}

export interface BoqZoneRow {
  zone_id: string
  level_id: string
  source_tag: string
  excavation_level_dmd: string
  gross_area_sqm: string
  net_area_sqm: string
  perimeter_m: string
  required_drawdown_m: string
  nesting_depth: number
  parent_zone_id: string | null
}

export interface BoqSummaryResponse {
  estimation_id: string
  estimation_number: string
  natural_water_level_dmd: string
  max_drawdown_m: string
  total_net_area_sqm: string
  total_perimeter_m: string
  overall_recommended_system: string
  total_equipment_count: number
  total_tentative_cost_aed: string
  levels: BoqLevelRow[]
  zones: BoqZoneRow[]
  pdf_download_url: string
  excel_download_url: string
}

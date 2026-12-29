"""Universal Vector-Polygonize Condition 1 (`CONDITION_1_DIRECT`) Engine.

100% image-independent 4-stage pipeline across native `.dxf`/`.dwg`, vector SHX PDFs,
and monochrome/colored raster scans:

- **Stage A (`extract_universal_elevation_anchors`):** Number-First discovery fusing
  native CAD/PDF text spans, shading-invariant luminance-flattened `3×3` tile OCR
  (`18%` overlap, `1450px` cap), and `3.5×` micro-cropped annotation-box OCR.
- **Stage B (`vector_polygonizer.extract_candidate_cad_polygons`):** Vector segment
  extraction (`PyMuPDF` `page.get_drawings()`, `ezdxf`) with SHX stroke filtering,
  angle-independent collinear dash-chain bridging, endpoint extension, `unary_union`,
  `shapely.snap`, and `shapely.ops.polygonize()`, supplemented by erased-text OpenCV
  contours for raster/scanned PDFs.
- **Stage C (`assign_anchors_to_smallest_enclosing_polygons`):** Smallest enclosing
  `Shapely` polygon containment (`Point.within(Polygon)`), supporting nested pits
  inside outer slabs (`P_j.area < 0.75 * P.area`), with Voronoi-bounded wall
  flood-fill fallback only for open-boundary anchors, and same-elevation `IoU > 0.85`
  polygon deduplication.
- **Stage D (`group_zones_by_elevation`):** Exact `±0.01 m` `Decimal` grouping into
  `Level 01..N` with uniform per-group colors from the 24-color DWEX palette, exact
  Shapely `outer.difference(inner)` net areas, and non-overlapping callout layout.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
)
from shapely.ops import unary_union

from app.core.config import get_settings
from app.domains.drawing_extraction.base import (
    DrawingDocumentContent,
    ExtractedCallout,
    quantize_m,
)
from app.domains.drawing_extraction.callout_layout import compute_collision_free_labels
from app.domains.drawing_extraction.datum_resolver import (
    apply_datum_offset,
    resolve_sheet_datum,
)
from app.domains.drawing_extraction.dwg_converter import (
    DWG_CONVERTER_MISSING_WARNING,
    convert_dwg_to_working_dxf,
)
from app.domains.drawing_extraction.hybrid_level_extractor import (
    DxfPointerVector,
    HybridLevelDetection,
    _get_rapid_ocr,
    _run_gemini_vision_on_tile,
    _run_rapidocr_on_array,
    extract_dxf_pointer_vectors,
    extract_layer1_cad_and_pdf_detections,
    merge_and_deduplicate_detections,
    parse_elevation_detections_from_string,
)
from app.domains.drawing_extraction.vector_polygonizer import (
    CandidateCadPolygon,
    VectorPolygonizeResult,
    extract_vector_stage_only,
    merge_raster_contours_into_candidates,
)
from app.domains.drawing_extraction.zone_detector import (
    PDF_POINT_TO_METERS,
    compute_polygon_area_and_perimeter_m,
    compute_polygon_centroid,
    resolve_polygon_nesting_and_net_areas,
)
from app.domains.level_verification.color_assigner import ENGINEERING_PALETTE
from app.domains.level_verification.sorter import (
    LEVEL_MERGE_TOLERANCE_M,
    attach_zone_metrics_to_levels,
    compute_required_drawdown_m,
)
from app.schemas.canonical import (
    ConfidenceLevel,
    DatumStatus,
    DetectionSource,
    DrawingExtractionMode,
    LevelPin,
    NormalizedPoint,
    PixelPoint,
    PlotCropBox,
    PlotZone,
    SiteDatumMode,
    SiteParametersConfig,
    UniqueLevel,
)

# Universal geometry & OCR constants (zero image-specific hardcoding)
ANCHOR_DEDUPE_DISTANCE = 0.010   # 1.0% Euclidean distance (never collapses adjacent steps/pits)
MAX_OCR_TILE_SIDE_PX = 1450      # Crisp tile resolution for SHX/raster digits
LAYER1_FAST_SHORT_CIRCUIT = 8    # Skip heavy tile OCR when native CAD/PDF already yields >= 8 anchors
VIEWPORT_MARGIN_MIN = 0.025
VIEWPORT_MARGIN_MAX = 0.975

WORK_GRID_WIDTH_PX = 1200        # Fast sub-millimeter region-growing working resolution
MIN_ZONE_AREA_RATIO = 0.0008     # 0.08% minimum valid excavation pit area
MAX_FLOOD_ZONE_AREA = 0.30       # 30% max single-zone flood-fill area (prevents runaway wall leaks)
MAX_FALLBACK_ZONE_AREA = 0.12    # 12% cap for fallback boxes when walls are open/fragmented
MIN_FALLBACK_WIDTH = 0.040       # 4.0% minimum clean fallback box width
MIN_FALLBACK_HEIGHT = 0.032      # 3.2% minimum clean fallback box height
SAME_SLAB_MERGE_IOU = 0.85       # Merge duplicate flooded polygons from two same-level anchors in one slab
APPROX_POLY_EPS_FACTOR = 0.004   # Crisp polygon approximation preserving rotated/L-shaped walls

# Extensible 24-color high-contrast DWEX palette shared with color_assigner.py
CONDITION1_PALETTE: tuple[str, ...] = ENGINEERING_PALETTE

# Domain-universal non-elevation annotation rejection regex
_UNIVERSAL_NOISE_RE = re.compile(
    r"(?:\broad\b|boundary(?:\s+wall)?|existing\s+neighbou?r|neighbou?r(?:ing)?|plot\s+limit|"
    r"\baway\b|set\s*back|\b3\.0\s*m\b|mm\b|cm\b|m2\b|m²|sq\.?\s*m|\bkn\b|\br\s*[:=]\s*\d|"
    r"detail\s+[a-z0-9]|sec(?:tion)?\.?\s*[a-z0-9]|scale\s*1\s*:|dia\.?\s*\d|c/c|@\s*\d|"
    r"\b(?:sh|bh|dw)[\-\s]?\d+\b|\bstrut\b|gate\s*level\s*(?:±|\+/-)?\s*0|"
    r"ground\s*water|water\s*table|g\.?w\.?t\.?|e\.?g\.?l\.?)",
    re.IGNORECASE,
)


@dataclass
class DetectedInteriorBox:
    """Single closed structural excavation polygon in normalized [0..1] cropped plot space."""

    box_id: str
    points: list[NormalizedPoint]
    centroid: NormalizedPoint
    normalized_area: float
    solidity: float
    bbox: tuple[float, float, float, float]


@dataclass
class ElevationAnchor:
    """Single verified excavation elevation anchor `(x_ratio, y_ratio)` inside the plot."""

    anchor_id: str
    x_ratio: float
    y_ratio: float
    raw_elevation_m: Decimal
    excavation_level_dmd: Decimal
    datum_offset_m: Decimal
    raw_text: str
    source_tag: str
    detection_source: str
    confidence: ConfidenceLevel
    explicit_dmd: bool
    text_bbox: tuple[float, float, float, float] | None = None


@dataclass
class BoxLevelReading:
    """An elevation anchor paired with its wall-bounded structural zone polygon."""

    box: DetectedInteriorBox
    raw_elevation_m: Decimal
    excavation_level_dmd: Decimal
    datum_offset_m: Decimal
    raw_text: str
    source_tag: str
    detection_source: str
    confidence: ConfidenceLevel
    explicit_dmd: bool
    anchor: NormalizedPoint
    extra_pin_anchors: list[NormalizedPoint] = field(default_factory=list)


@dataclass
class GroupedLevelBucket:
    """Group of structural polygons sharing the exact same excavation elevation (±0.01 m)."""

    level_id: str
    excavation_level_dmd: Decimal
    raw_elevation_m: Decimal
    datum_offset_m: Decimal
    color_hex: str
    readings: list[BoxLevelReading] = field(default_factory=list)


@dataclass
class Condition1BoxGroupingResult:
    """Complete deterministic Condition 1 output driving Stage 3 pins and Stage 4/5 color zones."""

    buckets: list[GroupedLevelBucket]
    levels: list[UniqueLevel]
    zones: list[PlotZone]
    pins: list[LevelPin]
    callouts: list[ExtractedCallout]
    datum_status: DatumStatus
    datum_offset_m: Decimal
    datum_rule_summary: str
    formula_summary: str
    warnings: list[str]
    total_interior_boxes_detected: int
    unnumbered_boxes_discarded: int
    vector_polygons_reconstructed: int = 0


def _build_shapely_polygon(points: list[NormalizedPoint]) -> ShapelyPolygon | None:
    if len(points) < 3:
        return None
    try:
        poly = ShapelyPolygon([(p.x, p.y) for p in points])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or not isinstance(poly, ShapelyPolygon):
            return None
        return poly
    except Exception:  # noqa: BLE001
        return None


def _polygon_iou(pts_a: list[NormalizedPoint], pts_b: list[NormalizedPoint]) -> float:
    pa = _build_shapely_polygon(pts_a)
    pb = _build_shapely_polygon(pts_b)
    if pa is None or pb is None:
        return 0.0
    try:
        inter = pa.intersection(pb).area
        union = pa.union(pb).area
        return float(inter / union) if union > 1e-9 else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def _clip_pts_to_shapely(
    points: list[NormalizedPoint],
    clip_poly: ShapelyPolygon | None,
) -> list[NormalizedPoint]:
    if clip_poly is None:
        return points
    poly = _build_shapely_polygon(points)
    if poly is None:
        return points
    try:
        inter = poly.intersection(clip_poly)
        if inter.is_empty:
            return points
        target: ShapelyPolygon | None = None
        if isinstance(inter, ShapelyPolygon):
            target = inter
        elif isinstance(inter, MultiPolygon):
            target = max(inter.geoms, key=lambda g: g.area, default=None)
        elif isinstance(inter, GeometryCollection):
            polys = [g for g in inter.geoms if isinstance(g, ShapelyPolygon)]
            target = max(polys, key=lambda g: g.area, default=None)
        if target is None or target.area < 1e-6:
            return points
        coords = list(target.exterior.coords)
        if len(coords) >= 2 and coords[0] == coords[-1]:
            coords = coords[:-1]
        if len(coords) < 3:
            return points
        return [
            NormalizedPoint(
                x=round(min(max(float(cx), 0.0), 1.0), 6),
                y=round(min(max(float(cy), 0.0), 1.0), 6),
            )
            for cx, cy in coords
        ]
    except Exception:  # noqa: BLE001
        return points


# ---------------------------------------------------------------------------
# Stage A: Color- & Format-Independent Elevation Anchor Extraction
# ---------------------------------------------------------------------------


def _build_3x3_tile_grid() -> list[tuple[str, float, float, float, float]]:
    """Build single fast `3×3` overlapping tile grid (`18%` overlap, 9 tiles)."""
    tiles: list[tuple[str, float, float, float, float]] = []
    step = 1.0 / 3.0
    ov = 0.09  # ±9% on each interior seam = 18% total overlap band
    for r in range(3):
        for c in range(3):
            x0 = max(0.0, c * step - (ov if c > 0 else 0.0))
            x1 = min(1.0, (c + 1) * step + (ov if c < 2 else 0.0))
            y0 = max(0.0, r * step - (ov if r > 0 else 0.0))
            y1 = min(1.0, (r + 1) * step + (ov if r < 2 else 0.0))
            tiles.append((f"grid3x3_r{r}c{c}", x0, y0, x1, y1))
    return tiles


def _flatten_tile_luminance_universal(
    tile_bgr: np.ndarray,
    max_side_px: int = MAX_OCR_TILE_SIDE_PX,
    upscale_cap: float = 2.0,
) -> np.ndarray:
    """Color- & shading-independent luminance background flattening for OCR.

    Uses morphological background division (`lum / morph_close(lum)`) + `CLAHE`:
    - Monochrome B&W scans: uneven paper shadows flatten to 255 white while gray/black text sharpens.
    - Colored CAD layers (red/green/blue/cyan): channel-minimum drops any saturated stroke dark.
    - Gray or pastel highlight tags behind numbers: uniform tag fill divides out to 255 pure white
      while text strokes remain jet-black—without a single fixed RGB color assumption.
    """
    th, tw = tile_bgr.shape[:2]
    longest = max(th, tw, 1)
    scale = min(upscale_cap, float(max_side_px) / float(longest))
    if abs(scale - 1.0) > 0.02:
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(tile_bgr, None, fx=scale, fy=scale, interpolation=interp)
    else:
        resized = tile_bgr

    # Channel-minimum luminance: color-independent darkness across monochrome & colored CAD strokes
    lum = np.min(resized, axis=2)

    # Estimate smooth local background (captures both white paper AND uniform shaded callout fills)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    local_bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, bg_kernel)
    local_bg_safe = np.maximum(local_bg.astype(np.float32), 1.0)

    # Background division normalizes paper & shaded callout boxes cleanly to 255 white
    flattened = np.clip((lum.astype(np.float32) / local_bg_safe) * 255.0, 0.0, 255.0).astype(np.uint8)

    # Local adaptive contrast enhancement + soft contrast stretch for crisp strokes
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(flattened)
    # Clean white paper floor (>= 215 -> 255) & crisp dark strokes (<= 175 -> sharpened)
    norm_f = np.clip((enhanced.astype(np.float32) - 110.0) / 105.0, 0.0, 1.0)
    crisp = (norm_f * 255.0).astype(np.uint8)
    return cv2.cvtColor(crisp, cv2.COLOR_GRAY2BGR)


def _run_ocr_collecting_bboxes(
    enhanced_bgr: np.ndarray,
    tile_bounds: tuple[float, float, float, float],
    rotated_90_cw: bool = False,
) -> tuple[list[HybridLevelDetection], list[tuple[float, float, float, float]]]:
    """Run RapidOCR on a tile and return BOTH valid elevation hits and all text bounding boxes."""
    ocr = _get_rapid_ocr()
    if ocr is None or enhanced_bgr is None or enhanced_bgr.size == 0:
        return [], []

    orig_h, orig_w = enhanced_bgr.shape[:2]
    if orig_w < 16 or orig_h < 16:
        return [], []

    work_img = cv2.rotate(enhanced_bgr, cv2.ROTATE_90_CLOCKWISE) if rotated_90_cw else enhanced_bgr
    try:
        ocr_result, _ = ocr(work_img)
    except Exception:  # noqa: BLE001
        return [], []

    if not ocr_result:
        return [], []

    tx0, ty0, tx1, ty1 = tile_bounds
    hits: list[HybridLevelDetection] = []
    bboxes: list[tuple[float, float, float, float]] = []

    for entry in ocr_result:
        if not entry or len(entry) < 3:
            continue
        box_pts, text_str, score_raw = entry[0], str(entry[1] or ""), entry[2]
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.75
        if score < 0.50 or not box_pts:
            continue

        orig_xs: list[float] = []
        orig_ys: list[float] = []
        for pt in box_pts:
            wx, wy = float(pt[0]), float(pt[1])
            if rotated_90_cw:
                ox = wy
                oy = max(0.0, float(orig_h - 1) - wx)
            else:
                ox, oy = wx, wy
            orig_xs.append(min(max(ox / max(float(orig_w), 1.0), 0.0), 1.0))
            orig_ys.append(min(max(oy / max(float(orig_h), 1.0), 0.0), 1.0))

        bx0 = tx0 + min(orig_xs) * (tx1 - tx0)
        bx1 = tx0 + max(orig_xs) * (tx1 - tx0)
        by0 = ty0 + min(orig_ys) * (ty1 - ty0)
        by1 = ty0 + max(orig_ys) * (ty1 - ty0)
        bboxes.append((bx0, by0, bx1, by1))

        gx = (bx0 + bx1) * 0.5
        gy = (by0 + by1) * 0.5
        conf = (
            ConfidenceLevel.HIGH
            if score >= 0.86
            else ConfidenceLevel.MEDIUM
            if score >= 0.65
            else ConfidenceLevel.LOW
        )
        for det in parse_elevation_detections_from_string(
            text=text_str,
            x_ratio=gx,
            y_ratio=gy,
            detection_source=DetectionSource.OCR_TILE.value,
            base_confidence=conf,
        ):
            if not _UNIVERSAL_NOISE_RE.search(det.raw_text):
                hits.append(det)

    return hits, bboxes


def _run_small_annotation_box_micro_crops(
    plot_bgr: np.ndarray,
    existing_detections: list[HybridLevelDetection],
    max_micro_crops: int = 16,
) -> tuple[list[HybridLevelDetection], list[tuple[float, float, float, float]]]:
    """Channel C: Detect small rectangular annotation tags (`0.8%–7.0%` × `0.5%–3.2%`) via
    luminance/edge contrast (zero RGB color assumption), upscale 3.5×, flatten shading & OCR."""
    img_h, img_w = plot_bgr.shape[:2]
    gray = cv2.cvtColor(plot_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 130)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        rw = w / float(img_w)
        rh = h / float(img_h)
        if not (0.008 <= rw <= 0.070 and 0.005 <= rh <= 0.032):
            continue
        if rw / max(rh, 1e-6) < 1.15:
            continue
        area = cv2.contourArea(cnt)
        rect_area = float(w * h)
        if rect_area <= 0 or (area / rect_area) < 0.72:
            continue
        cx = (x + w * 0.5) / float(img_w)
        cy = (y + h * 0.5) / float(img_h)
        if not (VIEWPORT_MARGIN_MIN <= cx <= VIEWPORT_MARGIN_MAX and VIEWPORT_MARGIN_MIN <= cy <= VIEWPORT_MARGIN_MAX):
            continue
        # Skip tag boxes already covered by Channel A or Channel B detections
        if any(math.hypot(cx - d.x_ratio, cy - d.y_ratio) <= 0.025 for d in existing_detections):
            continue
        # Require actual interior text stroke activity inside the tag box
        inner = gray[y + 2 : y + h - 2, x + 2 : x + w - 2]
        if inner.size < 20 or float(np.std(inner)) < 14.0:
            continue
        candidates.append((float(np.std(inner)), x, y, w, h))

    if not candidates:
        return [], []

    # Sort by highest interior contrast variance, deduplicate overlapping candidates, cap to 16
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[int, int, int, int]] = []
    for _, x, y, w, h in candidates:
        cx, cy = x + w * 0.5, y + h * 0.5
        if any(abs(cx - (sx + sw * 0.5)) < max(w, sw) * 0.6 and abs(cy - (sy + sh * 0.5)) < max(h, sh) * 0.6 for sx, sy, sw, sh in selected):
            continue
        selected.append((x, y, w, h))
        if len(selected) >= max_micro_crops:
            break

    hits: list[HybridLevelDetection] = []
    bboxes: list[tuple[float, float, float, float]] = []
    for x, y, w, h in selected:
        pad_x = max(6, int(w * 0.18))
        pad_y = max(4, int(h * 0.25))
        px0, py0 = max(0, x - pad_x), max(0, y - pad_y)
        px1, py1 = min(img_w, x + w + pad_x), min(img_h, y + h + pad_y)
        crop = plot_bgr[py0:py1, px0:px1]
        if crop.size == 0:
            continue
        flat = _flatten_tile_luminance_universal(crop, max_side_px=720, upscale_cap=3.5)
        bounds = (px0 / float(img_w), py0 / float(img_h), px1 / float(img_w), py1 / float(img_h))
        c_hits, c_boxes = _run_ocr_collecting_bboxes(flat, bounds, rotated_90_cw=False)
        hits.extend(c_hits)
        bboxes.extend(c_boxes)
    return hits, bboxes


def _run_relaxed_fallback_ocr(
    plot_bgr: np.ndarray,
) -> tuple[list[HybridLevelDetection], list[tuple[float, float, float, float]]]:
    """Safety fallback: full-plot + 2×2 luminance-flattened OCR pass if primary pass found 0 anchors."""
    img_h, img_w = plot_bgr.shape[:2]
    fallback_tiles = [
        ("fb_full", 0.0, 0.0, 1.0, 1.0),
        ("fb_tl", 0.0, 0.0, 0.56, 0.56),
        ("fb_tr", 0.44, 0.0, 1.0, 0.56),
        ("fb_bl", 0.0, 0.44, 0.56, 1.0),
        ("fb_br", 0.44, 0.44, 1.0, 1.0),
    ]
    hits: list[HybridLevelDetection] = []
    bboxes: list[tuple[float, float, float, float]] = []
    for _name, tx0, ty0, tx1, ty1 in fallback_tiles:
        px0, py0 = max(0, int(round(tx0 * img_w))), max(0, int(round(ty0 * img_h)))
        px1, py1 = min(img_w, int(round(tx1 * img_w))), min(img_h, int(round(ty1 * img_h)))
        tile_bgr = plot_bgr[py0:py1, px0:px1]
        if tile_bgr.size == 0 or tile_bgr.shape[0] < 24 or tile_bgr.shape[1] < 24:
            continue
        flat = _flatten_tile_luminance_universal(tile_bgr, max_side_px=1450)
        t_hits, t_boxes = _run_ocr_collecting_bboxes(flat, (tx0, ty0, tx1, ty1), rotated_90_cw=False)
        hits.extend(t_hits)
        bboxes.extend(t_boxes)
    return hits, bboxes


def _infer_consensus_median_offset(
    diffs: list[Decimal],
    agreement_tol: Decimal = Decimal("0.05"),
    min_consistent_pairs: int = 2,
) -> Decimal | None:
    """Self-calibrate dominant `DMD - Local` offset when >= `min_consistent_pairs` agree within ±0.05 m."""
    if len(diffs) < min_consistent_pairs:
        return None
    best_cluster: list[Decimal] = []
    for pivot in diffs:
        cluster = [d for d in diffs if abs(d - pivot) <= agreement_tol]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster
    if len(best_cluster) < min_consistent_pairs:
        return None
    best_cluster.sort()
    mid = len(best_cluster) // 2
    if len(best_cluster) % 2 == 1:
        return quantize_m(best_cluster[mid])
    return quantize_m((best_cluster[mid - 1] + best_cluster[mid]) / Decimal("2"))


def _resolve_active_sheet_offset(
    detections: list[HybridLevelDetection],
    datum_offset: Decimal,
    max_distance: float = 0.075,
    offset_tolerance: Decimal = Decimal("0.05"),
    min_consistent_pairs: int = 2,
) -> Decimal | None:
    """Resolve the sheet's active `DMD - Local` consensus offset using exact `Decimal` arithmetic.

    Priority:
    1. Return configured non-zero `datum_offset` (from Stage 1A `site_parameters` or sheet datum note).
    2. Otherwise infer the dominant `DMD - Local` median offset dynamically across all
       `(local_reference_m, raw_elevation_m)` equation pairs and nearby `(non-DMD, explicit-DMD)`
       spatial pairs when `>= min_consistent_pairs` agree within `±offset_tolerance`.
    """
    q_configured = quantize_m(datum_offset)
    if abs(q_configured) >= Decimal("0.05"):
        return q_configured

    dmd_indices = [i for i, d in enumerate(detections) if d.explicit_dmd]
    local_indices = [i for i, d in enumerate(detections) if not d.explicit_dmd]
    if not dmd_indices:
        return None

    inferred_diffs: list[Decimal] = []
    for idx in dmd_indices:
        d = detections[idx]
        if d.local_reference_m is not None:
            diff = quantize_m(d.raw_elevation_m - d.local_reference_m)
            if abs(diff) >= Decimal("0.05"):
                inferred_diffs.append(diff)
    for li in local_indices:
        dl = detections[li]
        for di in dmd_indices:
            dd = detections[di]
            if math.hypot(dl.x_ratio - dd.x_ratio, dl.y_ratio - dd.y_ratio) <= max_distance:
                diff = quantize_m(dd.raw_elevation_m - dl.raw_elevation_m)
                if abs(diff) >= Decimal("0.05"):
                    inferred_diffs.append(diff)

    return _infer_consensus_median_offset(
        inferred_diffs,
        agreement_tol=offset_tolerance,
        min_consistent_pairs=min_consistent_pairs,
    )


def _suppress_spatial_local_dmd_twins(
    detections: list[HybridLevelDetection],
    datum_offset: Decimal,
    max_distance: float = 0.075,
    offset_tolerance: Decimal = Decimal("0.05"),
    active_offset: Decimal | None = None,
) -> list[HybridLevelDetection]:
    """Self-calibrating 2D spatial twin fusion.

    Priority:
    1. Use configured non-zero `datum_offset` (from Stage 1A `site_parameters` / sheet datum).
    2. Otherwise infer the dominant `DMD - Local` offset dynamically via `_resolve_active_sheet_offset`.

    Transfers `A_local.raw_elevation_m` onto `A_dmd.local_reference_m` and suppresses `A_local`
    so only ONE unified anchor (`Local = DMD`) survives per physical excavation callout.
    """
    if len(detections) < 2:
        return detections

    dmd_indices = [i for i, d in enumerate(detections) if d.explicit_dmd]
    local_indices = [i for i, d in enumerate(detections) if not d.explicit_dmd]
    if not dmd_indices or not local_indices:
        return detections

    resolved_offset = (
        active_offset
        if active_offset is not None
        else _resolve_active_sheet_offset(
            detections,
            datum_offset=datum_offset,
            max_distance=max_distance,
            offset_tolerance=offset_tolerance,
        )
    )
    if resolved_offset is None or abs(resolved_offset) < Decimal("0.05"):
        return detections

    suppressed_locals: set[int] = set()
    for li in local_indices:
        dl = detections[li]
        best_di = -1
        best_dist = float("inf")
        for di in dmd_indices:
            dd = detections[di]
            dist = math.hypot(dl.x_ratio - dd.x_ratio, dl.y_ratio - dd.y_ratio)
            if dist > max_distance:
                continue
            projected_dmd = quantize_m(dl.raw_elevation_m + resolved_offset)
            if abs(projected_dmd - dd.raw_elevation_m) <= offset_tolerance and dist < best_dist:
                best_dist = dist
                best_di = di
        if best_di >= 0:
            dd = detections[best_di]
            # Replace missing OR offset-mismatched local_reference_m with the verified companion
            has_valid_local = (
                dd.local_reference_m is not None
                and abs(quantize_m(dd.local_reference_m + resolved_offset) - quantize_m(dd.raw_elevation_m))
                <= Decimal("0.02")
            )
            if not has_valid_local:
                dd.local_reference_m = quantize_m(dl.raw_elevation_m)
            # Re-center fused anchor at geometric midpoint of the Local & DMD pair
            dd.x_ratio = min(max((dl.x_ratio + dd.x_ratio) * 0.5, 0.01), 0.99)
            dd.y_ratio = min(max((dl.y_ratio + dd.y_ratio) * 0.5, 0.01), 0.99)
            suppressed_locals.add(li)

    if not suppressed_locals:
        return detections
    return [d for idx, d in enumerate(detections) if idx not in suppressed_locals]


def extract_universal_elevation_anchors(
    content: DrawingDocumentContent,
    plot_bgr: np.ndarray | None,
    drawing_primitives_count: int,
    sheet_notes_text: str | None = None,
    site_parameters: SiteParametersConfig | None = None,
    skip_tile_ocr: bool = False,
    cad_path: Path | None = None,
    crop_box: PlotCropBox | None = None,
) -> tuple[
    list[ElevationAnchor],
    list[tuple[float, float, float, float]],
    DatumStatus,
    Decimal,
    str,
    list[str],
]:
    """Rule 1: Color- & format-independent elevation anchor extraction across Channels A, B, and C."""
    warnings: list[str] = []
    tag_bboxes: list[tuple[float, float, float, float]] = []

    # Channel A: Native CAD TEXT/MTEXT/ATTRIB (including expanded INSERT blocks) & selectable PDF spans
    layer1_raw = extract_layer1_cad_and_pdf_detections(
        content,
        cad_path=cad_path,
        crop_box=crop_box,
    )
    layer1 = [d for d in layer1_raw if not _UNIVERSAL_NOISE_RE.search(d.raw_text)]
    for span in content.spans:
        # Approximate text bounding box around every native span so Rule 2 erases text from wall_mask
        est_hw = min(max(len(span.text.strip()) * 0.0042, 0.014), 0.065)
        est_hh = 0.012
        tag_bboxes.append(
            (
                max(0.0, span.center.x - est_hw),
                max(0.0, span.center.y - est_hh),
                min(1.0, span.center.x + est_hw),
                min(1.0, span.center.y + est_hh),
            )
        )
    if not content.spans and layer1:
        for det in layer1:
            est_hw = min(max(len(det.raw_text.strip()) * 0.0038, 0.012), 0.055)
            est_hh = 0.010
            tag_bboxes.append(
                (
                    max(0.0, det.x_ratio - est_hw),
                    max(0.0, det.y_ratio - est_hh),
                    min(1.0, det.x_ratio + est_hw),
                    min(1.0, det.y_ratio + est_hh),
                )
            )

    # Channel B: Shading-invariant luminance-flattened 3×3 tile OCR
    gemini_key = get_settings().get_gemini_api_key()
    is_likely_shx_cad = drawing_primitives_count > 150 and len(layer1) < LAYER1_FAST_SHORT_CIRCUIT
    should_run_tile_scan = (
        not skip_tile_ocr
        and len(layer1) < LAYER1_FAST_SHORT_CIRCUIT
        and plot_bgr is not None
        and plot_bgr.size > 0
        and (bool(gemini_key) or len(layer1) == 0 or is_likely_shx_cad)
    )

    layer2: list[HybridLevelDetection] = []
    if should_run_tile_scan and plot_bgr is not None:
        img_h, img_w = plot_bgr.shape[:2]
        tiles = _build_3x3_tile_grid()
        rotated_candidates: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []

        for _tile_name, tx0, ty0, tx1, ty1 in tiles:
            px0 = max(0, int(round(tx0 * img_w)))
            py0 = max(0, int(round(ty0 * img_h)))
            px1 = min(img_w, int(round(tx1 * img_w)))
            py1 = min(img_h, int(round(ty1 * img_h)))
            tile_bgr = plot_bgr[py0:py1, px0:px1]
            if tile_bgr.size == 0 or tile_bgr.shape[0] < 24 or tile_bgr.shape[1] < 24:
                continue

            # Skip blank exterior margin tiles quickly
            if int(np.count_nonzero(np.min(tile_bgr, axis=2) < 215)) < 40:
                continue

            flattened = _flatten_tile_luminance_universal(tile_bgr, max_side_px=MAX_OCR_TILE_SIDE_PX)

            if gemini_key:
                ok, encoded = cv2.imencode(".png", flattened)
                if ok:
                    v_hits = _run_gemini_vision_on_tile(
                        tile_png_bytes=encoded.tobytes(),
                        tile_bounds=(tx0, ty0, tx1, ty1),
                        api_key=gemini_key,
                    )
                    valid_v = [h for h in v_hits if not _UNIVERSAL_NOISE_RE.search(h.raw_text)]
                    if valid_v:
                        layer2.extend(valid_v)
                        continue

            ocr_0, boxes_0 = _run_ocr_collecting_bboxes(
                flattened, (tx0, ty0, tx1, ty1), rotated_90_cw=False
            )
            layer2.extend(ocr_0)
            tag_bboxes.extend(boxes_0)
            if len(ocr_0) < 2:
                rotated_candidates.append((flattened, (tx0, ty0, tx1, ty1)))

        # Conditional 90° rotated pass if horizontal scan found sparse callouts (< 4 total)
        if len(layer2) < 4 and rotated_candidates:
            for flattened, bounds in rotated_candidates:
                ocr_90, boxes_90 = _run_ocr_collecting_bboxes(
                    flattened, bounds, rotated_90_cw=True
                )
                layer2.extend(ocr_90)
                tag_bboxes.extend(boxes_90)

        # Channel C: Small annotation-box micro-crop pass (triggers when Channels A+B found < 12 hits)
        if len(layer1) + len(layer2) < 12:
            micro_hits, micro_boxes = _run_small_annotation_box_micro_crops(
                plot_bgr=plot_bgr,
                existing_detections=[*layer1, *layer2],
            )
            layer2.extend(micro_hits)
            tag_bboxes.extend(micro_boxes)

    # Spatial deduplication within 1.0% Euclidean distance
    merged = merge_and_deduplicate_detections(
        [*layer1, *layer2],
        distance_threshold=ANCHOR_DEDUPE_DISTANCE,
    )

    # Safe non-destructive viewport margin filter ([0.025, 0.975])
    in_margin = [
        d
        for d in merged
        if VIEWPORT_MARGIN_MIN <= d.x_ratio <= VIEWPORT_MARGIN_MAX
        and VIEWPORT_MARGIN_MIN <= d.y_ratio <= VIEWPORT_MARGIN_MAX
    ]
    if in_margin:
        merged = in_margin

    # Safety fallback: relaxed full-plot + 2×2 pass if 0 anchors survived
    if not merged and not skip_tile_ocr and plot_bgr is not None and plot_bgr.size > 0:
        fb_hits, fb_boxes = _run_relaxed_fallback_ocr(plot_bgr)
        tag_bboxes.extend(fb_boxes)
        merged = merge_and_deduplicate_detections(fb_hits, distance_threshold=ANCHOR_DEDUPE_DISTANCE)

    # Datum resolution (honoring Stage 1A SiteParameters)
    if site_parameters is not None:
        if site_parameters.datum_mode == SiteDatumMode.LOCAL_OFFSET:
            datum_status = DatumStatus.MANUAL_OFFSET_APPLIED
            datum_offset = quantize_m(site_parameters.datum_offset_m)
            lbl = site_parameters.datum_label or "Local Gate Level / FFL"
            datum_rule_summary = f"Pre-Configured Local Datum: {lbl} ±0.00 = {datum_offset:+.2f} M DMD"
        else:
            datum_status = DatumStatus.DMD_DIRECT
            datum_offset = Decimal("0.00")
            datum_rule_summary = "Pre-Configured Reference Datum: Already in DMD (±0.00 m)."
    else:
        has_explicit_dmd = any(d.explicit_dmd for d in merged)
        datum_res = resolve_sheet_datum(
            sheet_notes_text=sheet_notes_text,
            full_drawing_text=content.full_text,
            has_explicit_dmd_callouts=has_explicit_dmd,
        )
        datum_status = datum_res.datum_status
        datum_offset = quantize_m(datum_res.datum_offset_m)
        datum_rule_summary = datum_res.datum_rule_summary
        if datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET:
            warnings.append(datum_rule_summary)

    # Self-calibrate sheet-level consensus `DMD - Local` offset before spatial twin fusion
    active_offset = _resolve_active_sheet_offset(merged, datum_offset=datum_offset)

    # Spatial Local-vs-DMD twin suppression: fuse split pairs into ONE anchor
    # while preserving the verified local elevation on `local_reference_m` for dual-datum display!
    merged = _suppress_spatial_local_dmd_twins(
        merged,
        datum_offset=datum_offset,
        active_offset=active_offset,
    )

    merged.sort(key=lambda d: (round(d.y_ratio, 3), round(d.x_ratio, 3)))
    explicit_dmd_values = {quantize_m(d.raw_elevation_m) for d in merged if d.explicit_dmd}

    anchors: list[ElevationAnchor] = []
    for idx, det in enumerate(merged, start=1):
        parsed_val = quantize_m(det.raw_elevation_m)
        # Dual-datum consistency: split OCR tokens matching an explicit DMD level stay in DMD
        is_already_dmd = det.explicit_dmd or (
            len(explicit_dmd_values) >= 3
            and any(abs(parsed_val - ev) <= Decimal("0.02") for ev in explicit_dmd_values)
        )
        if is_already_dmd:
            elev_dmd = parsed_val
            if active_offset is not None and abs(active_offset) >= Decimal("0.05"):
                # Validate fused local_reference_m against consensus offset (±0.02 m);
                # discard any cross-pit mismatch and derive exact `elev_dmd - active_offset`.
                if (
                    det.local_reference_m is not None
                    and abs(quantize_m(det.local_reference_m + active_offset) - elev_dmd) <= Decimal("0.02")
                ):
                    raw_elev = quantize_m(det.local_reference_m)
                    applied_offset = quantize_m(elev_dmd - raw_elev)
                else:
                    raw_elev = quantize_m(elev_dmd - active_offset)
                    applied_offset = quantize_m(active_offset)
            elif det.local_reference_m is not None and abs(elev_dmd - det.local_reference_m) >= Decimal("0.01"):
                raw_elev = quantize_m(det.local_reference_m)
                applied_offset = quantize_m(elev_dmd - raw_elev)
            else:
                raw_elev = elev_dmd
                applied_offset = Decimal("0.00")
        elif datum_offset != Decimal("0.00"):
            raw_elev = parsed_val
            elev_dmd = apply_datum_offset(raw_elev, datum_offset)
            applied_offset = quantize_m(elev_dmd - raw_elev)
        else:
            raw_elev = parsed_val
            elev_dmd = parsed_val
            applied_offset = Decimal("0.00")

        anchors.append(
            ElevationAnchor(
                anchor_id=f"A-{idx:02d}",
                x_ratio=round(det.x_ratio, 4),
                y_ratio=round(det.y_ratio, 4),
                raw_elevation_m=raw_elev,
                excavation_level_dmd=elev_dmd,
                datum_offset_m=applied_offset,
                raw_text=det.raw_text,
                source_tag=det.source_tag or f"Zone {idx:02d}",
                detection_source=det.detection_source,
                confidence=det.confidence,
                explicit_dmd=is_already_dmd,
            )
        )

    return anchors, tag_bboxes, datum_status, datum_offset, datum_rule_summary, warnings


# ---------------------------------------------------------------------------
# Rule 2: Orientation- & Shape-Independent Wall-Bounded Region Growing
# ---------------------------------------------------------------------------


def _contains_different_level_anchor(
    poly: ShapelyPolygon,
    current_idx: int,
    all_anchors: list[ElevationAnchor],
) -> bool:
    """Return True if `poly` encloses any anchor whose `elevation_dmd` differs by > 0.01 m."""
    cur_elev = all_anchors[current_idx].excavation_level_dmd
    for j, other in enumerate(all_anchors):
        if j == current_idx:
            continue
        if abs(other.excavation_level_dmd - cur_elev) <= LEVEL_MERGE_TOLERANCE_M:
            continue
        if poly.buffer(1e-4).contains(ShapelyPoint(other.x_ratio, other.y_ratio)):
            return True
    return False


def _build_structural_wall_and_interior_masks(
    plot_bgr: np.ndarray,
    anchors: list[ElevationAnchor],
    tag_bboxes: list[tuple[float, float, float, float]],
    vector_outer_perimeter: ShapelyPolygon | None,
) -> tuple[np.ndarray, np.ndarray, ShapelyPolygon | None]:
    """Build working-grid (`1200px` wide) `clean_wall_mask` (real CAD walls with text erased)
    and `voronoi_wall_mask` (with localized Voronoi bisectors between different-level anchors)."""
    orig_h, orig_w = plot_bgr.shape[:2]
    scale = min(1.0, float(WORK_GRID_WIDTH_PX) / float(max(orig_w, 1)))
    work_w = max(120, int(round(orig_w * scale)))
    work_h = max(120, int(round(orig_h * scale)))
    work_bgr = cv2.resize(plot_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

    # Color-independent structural line extraction via background luminance division
    lum = np.min(work_bgr, axis=2)
    bg_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    local_bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, bg_k)
    flat = np.clip((lum.astype(np.float32) / np.maximum(local_bg.astype(np.float32), 1.0)) * 255.0, 0, 255).astype(np.uint8)
    _, raw_walls = cv2.threshold(flat, 205, 255, cv2.THRESH_BINARY_INV)

    # Erase detected text/tag bounding boxes so text labels inside a room never block region growth
    clean_walls = raw_walls.copy()
    for bx0, by0, bx1, by1 in tag_bboxes:
        x0 = max(0, int(math.floor(bx0 * work_w)) - 2)
        y0 = max(0, int(math.floor(by0 * work_h)) - 2)
        x1 = min(work_w, int(math.ceil(bx1 * work_w)) + 2)
        y1 = min(work_h, int(math.ceil(by1 * work_h)) + 2)
        if x1 > x0 and y1 > y0:
            clean_walls[y0:y1, x0:x1] = 0

    # Also clear a tiny seed pad around each anchor center so seeds always start on open interior
    for a in anchors:
        sx = min(max(int(round(a.x_ratio * work_w)), 2), work_w - 3)
        sy = min(max(int(round(a.y_ratio * work_h)), 2), work_h - 3)
        cv2.circle(clean_walls, (sx, sy), 5, 0, thickness=-1)

    # Bridge small dashed-line gaps (works at arbitrary angles + horizontal/vertical)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
    clean_wall_mask = cv2.bitwise_or(
        cv2.morphologyEx(clean_walls, cv2.MORPH_CLOSE, k_close),
        cv2.bitwise_or(
            cv2.morphologyEx(clean_walls, cv2.MORPH_CLOSE, k_h),
            cv2.morphologyEx(clean_walls, cv2.MORPH_CLOSE, k_v),
        ),
    )

    # Re-clear seed points after closing so no seed is accidentally walled over
    for a in anchors:
        sx = min(max(int(round(a.x_ratio * work_w)), 2), work_w - 3)
        sy = min(max(int(round(a.y_ratio * work_h)), 2), work_h - 3)
        cv2.circle(clean_wall_mask, (sx, sy), 4, 0, thickness=-1)

    # Compute closed outer plot interior mask (enclosing >= 60% of anchors, excluding exterior anchors)
    interior_poly: ShapelyPolygon | None = None
    if vector_outer_perimeter is not None and anchors:
        inside_cnt = sum(
            1
            for a in anchors
            if vector_outer_perimeter.buffer(0.01).contains(ShapelyPoint(a.x_ratio, a.y_ratio))
        )
        if inside_cnt / len(anchors) >= 0.60:
            interior_poly = vector_outer_perimeter

    if interior_poly is None and anchors:
        cnts, _ = cv2.findContours(clean_wall_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_area = 0.0
        for cnt in cnts:
            rel = cv2.contourArea(cnt) / float(work_w * work_h)
            if not (0.20 <= rel <= 0.96):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 40 or bh < 40:
                continue
            loc = np.zeros((bh + 6, bw + 6), dtype=np.uint8)
            cv2.drawContours(loc, [cnt - np.array([[[bx - 3, by - 3]]])], -1, 255, thickness=cv2.FILLED)
            opened = cv2.morphologyEx(loc, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
            ext_c, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not ext_c:
                continue
            biggest = max(ext_c, key=cv2.contourArea) + np.array([[[bx - 3, by - 3]]])
            peri = cv2.arcLength(biggest, True)
            approx = cv2.approxPolyDP(biggest, 0.008 * peri, True)
            if len(approx) < 3:
                continue
            pts = [
                NormalizedPoint(
                    x=min(max(float(p[0][0]) / work_w, 0.0), 1.0),
                    y=min(max(float(p[0][1]) / work_h, 0.0), 1.0),
                )
                for p in approx
            ]
            cand = _build_shapely_polygon(pts)
            if cand is None:
                continue
            inside_cnt = sum(
                1 for a in anchors if cand.buffer(0.01).contains(ShapelyPoint(a.x_ratio, a.y_ratio))
            )
            if inside_cnt / len(anchors) >= 0.60 and float(cand.area) > best_area:
                interior_poly = cand
                best_area = float(cand.area)

    plot_interior_mask = np.zeros((work_h, work_w), dtype=np.uint8)
    if interior_poly is not None:
        ext_coords = list(interior_poly.exterior.coords)
        poly_px = np.array(
            [[int(round(cx * work_w)), int(round(cy * work_h))] for cx, cy in ext_coords],
            dtype=np.int32,
        )
        cv2.fillPoly(plot_interior_mask, [poly_px], 255)
    else:
        mx, my = max(2, int(work_w * 0.02)), max(2, int(work_h * 0.02))
        plot_interior_mask[my : work_h - my, mx : work_w - mx] = 255

    # Paint exterior of plot_interior_mask as solid barrier on BOTH masks
    clean_wall_mask[plot_interior_mask == 0] = 255

    # Build Voronoi-separated barrier mask for open/unwalled regions where flood-fill would leak
    voronoi_wall_mask = clean_wall_mask.copy()
    n_anchors = len(anchors)
    for i in range(n_anchors):
        ai = anchors[i]
        xi, yi = ai.x_ratio * work_w, ai.y_ratio * work_h
        for j in range(i + 1, n_anchors):
            aj = anchors[j]
            if abs(ai.excavation_level_dmd - aj.excavation_level_dmd) <= LEVEL_MERGE_TOLERANCE_M:
                continue
            xj, yj = aj.x_ratio * work_w, aj.y_ratio * work_h
            dx, dy = xj - xi, yj - yi
            dist = math.hypot(dx, dy)
            if dist < 4.0 or dist > max(work_w, work_h) * 0.45:
                continue
            mx, my = (xi + xj) * 0.5, (yi + yj) * 0.5
            nx, ny = -dy / dist, dx / dist
            half_seg = dist * 0.72
            p1 = (int(round(mx - nx * half_seg)), int(round(my - ny * half_seg)))
            p2 = (int(round(mx + nx * half_seg)), int(round(my + ny * half_seg)))
            cv2.line(voronoi_wall_mask, p1, p2, 255, thickness=2)

    return clean_wall_mask, voronoi_wall_mask, interior_poly


def _compute_voronoi_diff_window(
    current_idx: int,
    all_anchors: list[ElevationAnchor],
) -> tuple[float, float, float, float]:
    """Compute Voronoi window bounded by nearest DIFFERENT-level neighbors (for fallback clamping)."""
    cur = all_anchors[current_idx]
    cx, cy = cur.x_ratio, cur.y_ratio
    diff_neighbors = [
        other
        for j, other in enumerate(all_anchors)
        if j != current_idx
        and abs(other.excavation_level_dmd - cur.excavation_level_dmd) > LEVEL_MERGE_TOLERANCE_M
    ]
    all_others = [other for j, other in enumerate(all_anchors) if j != current_idx]
    ref_neighbors = diff_neighbors if diff_neighbors else all_others

    d_nearest = (
        min(math.hypot(o.x_ratio - cx, o.y_ratio - cy) for o in ref_neighbors)
        if ref_neighbors
        else 0.40
    )
    max_half = min(0.14, max(0.020, 0.55 * d_nearest))
    vx0, vx1 = max(0.01, cx - max_half), min(0.99, cx + max_half)
    vy0, vy1 = max(0.01, cy - max_half), min(0.99, cy + max_half)

    pad = 0.004
    for other in ref_neighbors:
        dx, dy = other.x_ratio - cx, other.y_ratio - cy
        if abs(dx) >= abs(dy):
            mid_x = (cx + other.x_ratio) * 0.5
            if dx > 0 and abs(dy) < max_half * 1.1:
                vx1 = min(vx1, max(cx + 0.010, mid_x - pad))
            elif dx < 0 and abs(dy) < max_half * 1.1:
                vx0 = max(vx0, min(cx - 0.010, mid_x + pad))
        else:
            mid_y = (cy + other.y_ratio) * 0.5
            if dy > 0 and abs(dx) < max_half * 1.1:
                vy1 = min(vy1, max(cy + 0.010, mid_y - pad))
            elif dy < 0 and abs(dx) < max_half * 1.1:
                vy0 = max(vy0, min(cy - 0.010, mid_y + pad))
    return vx0, vy0, vx1, vy1


def _flood_fill_zone_from_seed(
    anchor: ElevationAnchor,
    current_idx: int,
    all_anchors: list[ElevationAnchor],
    wall_mask: np.ndarray,
    local_bounds: tuple[float, float, float, float] | None = None,
    max_area_ratio: float = MAX_FLOOD_ZONE_AREA,
) -> list[NormalizedPoint] | None:
    """Seeded `cv2.floodFill` region growing constrained by `wall_mask` + `approxPolyDP` (0.004)."""
    work_h, work_w = wall_mask.shape[:2]
    sx = min(max(int(round(anchor.x_ratio * work_w)), 1), work_w - 2)
    sy = min(max(int(round(anchor.y_ratio * work_h)), 1), work_h - 2)

    # Copy wall mask (optionally fenced to a local Voronoi window when retrying an open room)
    grid = wall_mask.copy()
    if local_bounds is not None:
        lx0 = max(0, int(math.floor(local_bounds[0] * work_w)))
        ly0 = max(0, int(math.floor(local_bounds[1] * work_h)))
        lx1 = min(work_w - 1, int(math.ceil(local_bounds[2] * work_w)))
        ly1 = min(work_h - 1, int(math.ceil(local_bounds[3] * work_h)))
        cv2.rectangle(grid, (lx0, ly0), (lx1, ly1), 255, thickness=2)

    # Ensure seed pixel is open (0)
    if grid[sy, sx] != 0:
        cv2.circle(grid, (sx, sy), 3, 0, thickness=-1)

    ff_mask = np.zeros((work_h + 2, work_w + 2), dtype=np.uint8)
    filled_count, _, _, _ = cv2.floodFill(grid, ff_mask, (sx, sy), 128, flags=4 | (255 << 8))
    rel_area = float(filled_count) / float(max(work_w * work_h, 1))
    if not (MIN_ZONE_AREA_RATIO <= rel_area <= max_area_ratio):
        return None

    region = ff_mask[1:-1, 1:-1]

    # Exact pixel-level swallow check: did flood-fill actually leak across walls into any
    # different-level anchor's seed pixel? (Nested pits enclosed by their own walls stay 0 in `region`!)
    cur_elev = all_anchors[current_idx].excavation_level_dmd
    for j, other in enumerate(all_anchors):
        if j == current_idx:
            continue
        if abs(other.excavation_level_dmd - cur_elev) <= LEVEL_MERGE_TOLERANCE_M:
            continue
        ox = min(max(int(round(other.x_ratio * work_w)), 0), work_w - 1)
        oy = min(max(int(round(other.y_ratio * work_h)), 0), work_h - 1)
        if region[oy, ox] > 0:
            return None

    # Slightly close internal hairline gaps (e.g., erased text speckles) for a clean single polygon
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, APPROX_POLY_EPS_FACTOR * peri, True)
    if len(approx) < 3:
        rect = cv2.minAreaRect(largest)
        box_pts = cv2.boxPoints(rect)
        pts = [
            NormalizedPoint(
                x=round(min(max(float(p[0]) / work_w, 0.0), 1.0), 6),
                y=round(min(max(float(p[1]) / work_h, 0.0), 1.0), 6),
            )
            for p in box_pts
        ]
    else:
        pts = [
            NormalizedPoint(
                x=round(min(max(float(p[0][0]) / work_w, 0.0), 1.0), 6),
                y=round(min(max(float(p[0][1]) / work_h, 0.0), 1.0), 6),
            )
            for p in approx
        ]

    poly = _build_shapely_polygon(pts)
    if poly is None or float(poly.area) < MIN_ZONE_AREA_RATIO or float(poly.area) > max_area_ratio:
        return None
    return pts


def _fallback_rotated_or_orthogonal_box(
    anchor: ElevationAnchor,
    current_idx: int,
    all_anchors: list[ElevationAnchor],
    voronoi_win: tuple[float, float, float, float],
    wall_mask: np.ndarray | None,
) -> list[NormalizedPoint]:
    """Fallback when room walls are open/fragmented: rotated `minAreaRect` or Voronoi box."""
    vx0, vy0, vx1, vy1 = voronoi_win
    cx, cy = anchor.x_ratio, anchor.y_ratio

    # Try local directional dashed closing + minAreaRect on surrounding strokes inside Voronoi window
    if wall_mask is not None and wall_mask.size > 0:
        work_h, work_w = wall_mask.shape[:2]
        px0 = max(0, int(math.floor(vx0 * work_w)))
        py0 = max(0, int(math.floor(vy0 * work_h)))
        px1 = min(work_w, int(math.ceil(vx1 * work_w)))
        py1 = min(work_h, int(math.ceil(vy1 * work_h)))
        if px1 - px0 >= 20 and py1 - py0 >= 20:
            sub = wall_mask[py0:py1, px0:px1].copy()
            k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3))
            k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 13))
            bridged = cv2.bitwise_or(
                cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k_h),
                cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k_v),
            )
            cnts, _ = cv2.findContours(bridged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            ax_l = int(round(cx * work_w)) - px0
            ay_l = int(round(cy * work_h)) - py0
            best_pts: list[NormalizedPoint] | None = None
            best_area = float("inf")
            for cnt in cnts:
                if cv2.pointPolygonTest(cnt, (float(ax_l), float(ay_l)), False) < 0:
                    continue
                rect = cv2.minAreaRect(cnt)
                box_pts = cv2.boxPoints(rect)
                pts = [
                    NormalizedPoint(
                        x=round(min(max((float(p[0]) + px0) / work_w, 0.0), 1.0), 6),
                        y=round(min(max((float(p[1]) + py0) / work_h, 0.0), 1.0), 6),
                    )
                    for p in box_pts
                ]
                poly = _build_shapely_polygon(pts)
                if poly is None:
                    continue
                area = float(poly.area)
                if (
                    MIN_ZONE_AREA_RATIO <= area <= MAX_FALLBACK_ZONE_AREA
                    and not _contains_different_level_anchor(poly, current_idx, all_anchors)
                    and area < best_area
                ):
                    best_area = area
                    best_pts = pts
            if best_pts is not None:
                return best_pts

    # Clean Voronoi-bounded orthogonal footing box (>= 4.0% x 3.2% where space allows, <= 12% area)
    hw = min((vx1 - vx0) * 0.46, max(MIN_FALLBACK_WIDTH * 0.5, min(0.055, (vx1 - vx0) * 0.40)))
    hh = min((vy1 - vy0) * 0.46, max(MIN_FALLBACK_HEIGHT * 0.5, min(0.048, (vy1 - vy0) * 0.40)))
    x0, x1 = max(vx0, cx - hw), min(vx1, cx + hw)
    y0, y1 = max(vy0, cy - hh), min(vy1, cy + hh)
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    if area > MAX_FALLBACK_ZONE_AREA:
        s = math.sqrt(MAX_FALLBACK_ZONE_AREA / area)
        x0, x1 = max(vx0, cx - (x1 - x0) * 0.5 * s), min(vx1, cx + (x1 - x0) * 0.5 * s)
        y0, y1 = max(vy0, cy - (y1 - y0) * 0.5 * s), min(vy1, cy + (y1 - y0) * 0.5 * s)

    return [
        NormalizedPoint(x=round(x0, 6), y=round(y0, 6)),
        NormalizedPoint(x=round(x1, 6), y=round(y0, 6)),
        NormalizedPoint(x=round(x1, 6), y=round(y1, 6)),
        NormalizedPoint(x=round(x0, 6), y=round(y1, 6)),
    ]


def _different_level_anchors_inside(
    poly: ShapelyPolygon,
    current_idx: int,
    all_anchors: list[ElevationAnchor],
) -> list[int]:
    """Return indices of all anchors inside `poly` whose `elevation_dmd` differs by > 0.01 m.

    Hole-aware: checks `exterior.buffer(1e-4)` while explicitly excluding points lying inside
    any punched `poly.interiors` hole ring (`buffer(5e-4)`), so an outer slab planar face with
    punched-out nested pit holes passes Pass 1 cleanly without falsely flagging nested pits.
    """
    cur_elev = all_anchors[current_idx].excavation_level_dmd
    ext_buf = ShapelyPolygon(poly.exterior.coords).buffer(1e-4)
    hole_bufs = [
        ShapelyPolygon(ring.coords).buffer(5e-4)
        for ring in poly.interiors
        if len(ring.coords) >= 4
    ]
    diff_indices: list[int] = []
    for j, other in enumerate(all_anchors):
        if j == current_idx:
            continue
        if abs(other.excavation_level_dmd - cur_elev) <= LEVEL_MERGE_TOLERANCE_M:
            continue
        pt = ShapelyPoint(other.x_ratio, other.y_ratio)
        if not ext_buf.contains(pt):
            continue
        if hole_bufs and any(hb.contains(pt) for hb in hole_bufs):
            continue
        diff_indices.append(j)
    return diff_indices


def _is_text_tag_wrapper(
    cand: CandidateCadPolygon,
    anchor: ElevationAnchor,
    tag_bboxes: list[tuple[float, float, float, float]],
) -> bool:
    """Return True if a small flat horizontal polygon merely wraps a text annotation label box.

    Guards against false positives on both:
    - Compact square lift/sump pits (`cw / ch < 2.0`, e.g., `Level 16` deep pit), AND
    - Long narrow structural excavation strips/trenches (`cw > 0.095` or `area >= 0.0025` or
      anchor off-center relative to the strip).
    """
    if cand.normalized_area >= 0.0025:
        return False
    cx0, cy0, cx1, cy1 = cand.bbox
    cw, ch = cx1 - cx0, cy1 - cy0
    # Real lift/sump pits are blocky; long structural excavation trenches span > 9.5% of plot width
    if cw / max(ch, 1e-6) < 2.0 or cw > 0.095 or ch > 0.035:
        return False
    # A genuine text label box closely frames & centers on the elevation text
    if abs(cand.centroid.x - anchor.x_ratio) > cw * 0.25:
        return False
    for bx0, by0, bx1, by1 in tag_bboxes:
        if not (bx0 - 0.005 <= anchor.x_ratio <= bx1 + 0.005 and by0 - 0.005 <= anchor.y_ratio <= by1 + 0.005):
            continue
        tw = max(bx1 - bx0, 1e-4)
        th = max(by1 - by0, 1e-4)
        if cw <= tw * 1.45 and ch <= th * 1.85:
            return True
    return False


def _is_corridor_spillover_face(
    cand: CandidateCadPolygon,
    all_candidates: list[CandidateCadPolygon],
    shoring_hull: ShapelyPolygon | None,
) -> bool:
    """Return True if a reconstructed planar/polygonized face is a leaky white-corridor background sea.

    100% drawing-independent topological guard (never rejects native closed `vec-dxf-loop-*` slabs):
    A corridor spillover face occurs when an open wall gap allows a numbered bay to flood into
    the surrounding unnumbered plot background/corridor network, producing a large (`> 7.5%` plot
    area or `> 24%` of shoring hull), low-solidity (`< 0.60`) non-convex sea that either has
    `>= 2` punched interior holes OR wraps around `>= 2` separate closed structural bays/pits
    inside its convex hull.
    """
    if cand.poly_id.startswith("vec-dxf-loop-"):
        return False
    hull_area = float(shoring_hull.area) if shoring_hull is not None and not shoring_hull.is_empty else None
    is_large = cand.normalized_area > 0.075 or (
        hull_area is not None and hull_area > 1e-6 and cand.normalized_area > 0.24 * hull_area
    )
    if not is_large or cand.solidity >= 0.60:
        return False

    poly = cand.shapely_poly
    if len(poly.interiors) >= 2:
        return True

    # Count smaller closed structural polygons embedded inside this face OR wrapped inside its
    # convex hull (Swiss-cheese corridor topology meandering around multiple separate bays/pits)
    try:
        cand_buf = poly.buffer(1e-3)
        cand_hull = poly.convex_hull.buffer(1e-3)
    except Exception:  # noqa: BLE001
        return False

    wrapped_bays = 0
    for other in all_candidates:
        if other.poly_id == cand.poly_id or other.source == "RASTER_CONTOUR":
            continue
        if other.normalized_area >= cand.normalized_area * 0.50 or other.normalized_area < 0.0006:
            continue
        if other.solidity < 0.72:
            continue
        # Fast bbox rejection
        b1, b2 = cand.bbox, other.bbox
        if b2[2] < b1[0] or b2[0] > b1[2] or b2[3] < b1[1] or b2[1] > b1[3]:
            continue
        try:
            in_hull = float(cand_hull.intersection(other.shapely_poly).area) / max(other.normalized_area, 1e-9)
            if in_hull < 0.80:
                continue
            in_face = float(cand_buf.intersection(other.shapely_poly).area) / max(other.normalized_area, 1e-9)
            # Either a bay carved out of the corridor (in_face < 0.25) or a native closed loop swallowed inside
            if in_face < 0.25 or (other.poly_id.startswith("vec-dxf-loop-") and in_face >= 0.80):
                wrapped_bays += 1
                if wrapped_bays >= 2:
                    return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _pick_smallest_candidate(
    matches: list[CandidateCadPolygon],
    prefer_closed_loops: bool = False,
) -> CandidateCadPolygon:
    """Select smallest enclosing polygon, strictly preferring layer-filtered Vector CAD polygons
    (`VECTOR_DXF` / `VECTOR_PDF`) over `RASTER_CONTOUR` — and preferring native closed CAD
    `LWPOLYLINE` loops (`vec-dxf-loop-*`) over `planar-face-*` fragments when `prefer_closed_loops`
    is enabled on loop-rich DXF/DWG drawings."""
    vec_matches = [c for c in matches if c.source in ("VECTOR_DXF", "VECTOR_PDF")]
    active = vec_matches if vec_matches else matches
    if prefer_closed_loops:
        closed_loops = [c for c in active if c.poly_id.startswith("vec-dxf-loop-")]
        if closed_loops:
            min_all = min(c.normalized_area for c in active)
            comparable_loops = [c for c in closed_loops if c.normalized_area <= min_all * 1.15]
            if comparable_loops:
                return min(comparable_loops, key=lambda c: c.normalized_area)
    min_area = min(c.normalized_area for c in active)
    near_best = [c for c in active if c.normalized_area <= min_area * 1.05]
    source_rank = {"VECTOR_DXF": 0, "VECTOR_PDF": 1, "RASTER_CONTOUR": 2}
    return min(near_best, key=lambda c: (source_rank.get(c.source, 3), c.normalized_area))


def resolve_leader_tip_anchors(
    anchors: list[ElevationAnchor],
    pointer_vectors: list[DxfPointerVector],
    candidates: list[CandidateCadPolygon],
    shoring_hull: ShapelyPolygon | None = None,
    tag_bboxes: list[tuple[float, float, float, float]] | None = None,
    max_tail_dist: float = 0.035,
    min_tip_extension: float = 0.006,
) -> tuple[list[ElevationAnchor], int]:
    """Snap exterior or edge-placed elevation callouts to their CAD LEADER/MLEADER/LINE arrowhead tip.

    Rules (100% drawing-independent):
    1. If anchor `A` already lies strictly inside a small/medium pure structural candidate polygon
       (`area <= 0.12`, zero different-level anchors inside, and inside `shoring_hull` if locked),
       preserve `A` at its interior coordinate.
    2. Otherwise, check pointer vectors whose `tail` lies within `max_tail_dist` (`0.035`) of `A`
       and whose `tip` extends further from `A` (`dist_tip > dist_tail + 0.006` — automatically
       rejecting centered text underlines where `dist_p1 ≈ dist_p2`).
    3. When `tip` (or slight forward extension `tip + 0.12 * (tip - tail)`) lands inside a valid
       target candidate polygon `P_target` (or inside `shoring_hull` when `A` was placed outside
       `shoring_hull`), snap `A`'s `(x_ratio, y_ratio)` to the interior target point so `P_target`
       is filled cleanly while neighboring unnumbered faces remain white.
    """
    if not anchors or not pointer_vectors:
        return anchors, 0

    tb = tag_bboxes or []
    hull_buf = shoring_hull.buffer(0.005) if shoring_hull is not None else None
    snapped_count = 0

    for idx, anchor in enumerate(anchors):
        ax, ay = anchor.x_ratio, anchor.y_ratio
        a_pt = ShapelyPoint(ax, ay)
        is_inside_hull = True if hull_buf is None else bool(hull_buf.contains(a_pt))

        # Rule 1: Keep anchors already cleanly inside a pure structural slab/pit polygon (<= 0.32)
        # so multi-zone leader propagation colors the companion pit without stripping the host slab!
        if is_inside_hull:
            already_clean = False
            for cand in candidates:
                if cand.normalized_area > 0.32:
                    continue
                bx0, by0, bx1, by1 = cand.bbox
                if ax < bx0 - 1e-3 or ax > bx1 + 1e-3 or ay < by0 - 1e-3 or ay > by1 + 1e-3:
                    continue
                if not cand.shapely_poly.buffer(1e-4).contains(a_pt):
                    continue
                if _is_text_tag_wrapper(cand, anchor, tb):
                    continue
                if not _different_level_anchors_inside(cand.shapely_poly, idx, anchors):
                    already_clean = True
                    break
            if already_clean:
                continue

        # Rule 2 & 3: Search matching pointer vectors whose tail is near `A` and tip hits a target
        # Rank tuple: (tier, kind_rank, target_area, dist_tail)
        #   tier 0: tip lands inside a pure candidate polygon `P_target`
        #   tier 1: anchor was outside `shoring_hull` and tip lands inside `shoring_hull`
        best_rank: tuple[int, int, float, float] | None = None
        best_snap: tuple[float, float] | None = None

        for pv in pointer_vectors:
            if pv.directed:
                orientations = [(pv.tail_x, pv.tail_y, pv.tip_x, pv.tip_y)]
            else:
                orientations = [
                    (pv.tail_x, pv.tail_y, pv.tip_x, pv.tip_y),
                    (pv.tip_x, pv.tip_y, pv.tail_x, pv.tail_y),
                ]

            kind_rank = 0 if pv.source_kind in {"LEADER", "MLEADER"} else 1

            for tl_x, tl_y, tp_x, tp_y in orientations:
                dist_tail = math.hypot(ax - tl_x, ay - tl_y)
                if dist_tail > max_tail_dist:
                    continue
                dist_tip = math.hypot(ax - tp_x, ay - tp_y)
                if dist_tip <= dist_tail + min_tip_extension:
                    continue

                # Evaluate exact tip first, then slight 12% forward nudge past polygon border edge
                vx, vy = tp_x - tl_x, tp_y - tl_y
                probe_pts = [
                    (tp_x, tp_y),
                    (tp_x + 0.12 * vx, tp_y + 0.12 * vy),
                ]

                matched_poly: CandidateCadPolygon | None = None
                matched_probe: tuple[float, float] | None = None
                for px, py in probe_pts:
                    if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                        continue
                    pt = ShapelyPoint(px, py)
                    if hull_buf is not None and not hull_buf.contains(pt):
                        continue
                    pure_hits: list[CandidateCadPolygon] = []
                    for cand in candidates:
                        bx0, by0, bx1, by1 = cand.bbox
                        if px < bx0 - 1e-3 or px > bx1 + 1e-3 or py < by0 - 1e-3 or py > by1 + 1e-3:
                            continue
                        if not cand.shapely_poly.buffer(1e-4).contains(pt):
                            continue
                        if _is_text_tag_wrapper(cand, anchor, tb):
                            continue
                        if not _different_level_anchors_inside(cand.shapely_poly, idx, anchors):
                            pure_hits.append(cand)
                    if pure_hits:
                        matched_poly = _pick_smallest_candidate(pure_hits)
                        matched_probe = (px, py)
                        break

                if matched_poly is not None and matched_probe is not None:
                    rank = (0, kind_rank, matched_poly.normalized_area, dist_tail)
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_snap = matched_probe
                elif not is_inside_hull and hull_buf is not None:
                    for px, py in probe_pts:
                        if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0 and hull_buf.contains(ShapelyPoint(px, py)):
                            rank = (1, kind_rank, 1.0, dist_tail)
                            if best_rank is None or rank < best_rank:
                                best_rank = rank
                                best_snap = (px, py)
                            break

        if best_snap is not None:
            anchor.x_ratio = round(min(max(best_snap[0], 0.005), 0.995), 4)
            anchor.y_ratio = round(min(max(best_snap[1], 0.005), 0.995), 4)
            snapped_count += 1

    return anchors, snapped_count


def _shapely_poly_to_norm_points(poly: ShapelyPolygon) -> list[NormalizedPoint]:
    """Convert a valid ShapelyPolygon exterior ring to clamped NormalizedPoint vertices."""
    coords = list(poly.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [
        NormalizedPoint(
            x=round(min(max(float(cx), 0.0), 1.0), 6),
            y=round(min(max(float(cy), 0.0), 1.0), 6),
        )
        for cx, cy in coords
    ]


def _extract_dominant_polygon(geom: object) -> ShapelyPolygon | None:
    """Return the largest valid non-empty ShapelyPolygon from any Shapely geometry result."""
    if geom is None or getattr(geom, "is_empty", True):
        return None
    poly: ShapelyPolygon | None = None
    if isinstance(geom, ShapelyPolygon):
        poly = geom
    elif isinstance(geom, MultiPolygon):
        poly = max(geom.geoms, key=lambda g: g.area, default=None)
    elif isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, ShapelyPolygon)]
        poly = max(polys, key=lambda g: g.area, default=None)
    if poly is None or poly.is_empty:
        return None
    if not poly.is_valid:
        fixed = poly.buffer(0)
        if isinstance(fixed, ShapelyPolygon) and not fixed.is_empty:
            poly = fixed
        elif isinstance(fixed, MultiPolygon):
            poly = max(fixed.geoms, key=lambda g: g.area, default=None)
        else:
            return None
    if poly is None or poly.is_empty or float(poly.area) <= 1e-9:
        return None
    return poly


def _has_genuine_shared_edge(
    poly_a: ShapelyPolygon,
    poly_b: ShapelyPolygon,
    min_shared_len: float = 0.008,
    min_buf_inter_area: float = 1e-5,
) -> bool:
    """Return True iff two polygons share a genuine common boundary edge (never corner-only touches)."""
    try:
        inter = poly_a.intersection(poly_b)
        if float(getattr(inter, "length", 0.0)) >= min_shared_len:
            return True
        if float(getattr(inter, "area", 0.0)) >= min_buf_inter_area:
            return True
        buf_area = float(poly_a.buffer(1e-3).intersection(poly_b).area)
        return buf_area >= min_buf_inter_area
    except Exception:  # noqa: BLE001
        return False


def _absorb_single_level_closed_slab_subfaces(
    anchors: list[ElevationAnchor],
    candidates: list[CandidateCadPolygon],
    assigned_cand: dict[int, CandidateCadPolygon],
    shoring_hull: ShapelyPolygon | None,
    max_loop_area: float = 0.065,
    min_loop_solidity: float = 0.70,
    max_unnumbered_inner_face_area: float = 0.012,
) -> dict[int, CandidateCadPolygon]:
    """Promote small/medium isolated single-level closed CAD footing/pit loops (`<= 6.5%` plot
    area, `solidity >= 0.70`) containing ZERO unnumbered planar faces `>= 0.012` inside them.

    Never promotes large outer CAD loops (`area > 0.065`) over exact Shapely planar faces so
    outer loops cannot swallow adjacent white corridors or neighboring excavation bays.
    """
    if not anchors or not candidates:
        return dict(assigned_cand)

    updated: dict[int, CandidateCadPolygon] = dict(assigned_cand)
    hull_area = float(shoring_hull.area) if shoring_hull is not None and not shoring_hull.is_empty else None
    hull_buf = shoring_hull.buffer(0.01) if shoring_hull is not None and not shoring_hull.is_empty else None

    # Pre-index unnumbered planar faces >= 0.012 so no loop can ever swallow a significant white corridor
    unnumbered_large_faces: list[CandidateCadPolygon] = []
    for c in candidates:
        if not c.poly_id.startswith("planar-face-") or c.normalized_area < max_unnumbered_inner_face_area:
            continue
        c_buf = c.shapely_poly.buffer(1e-4)
        if not any(c_buf.contains(ShapelyPoint(a.x_ratio, a.y_ratio)) for a in anchors):
            unnumbered_large_faces.append(c)

    loop_cands = [
        c
        for c in candidates
        if c.poly_id.startswith(("vec-dxf-loop-", "vec-pdf-path-"))
        and c.normalized_area <= max_loop_area
        and c.solidity >= min_loop_solidity
    ]
    if not loop_cands:
        return updated
    loop_cands.sort(key=lambda c: c.normalized_area, reverse=True)

    for loop_cand in loop_cands:
        loop_poly = loop_cand.shapely_poly
        if not loop_poly.is_valid:
            loop_poly = _extract_dominant_polygon(loop_poly)
            if loop_poly is None:
                continue

        # Re-verify compactness/solidity and hull containment
        loop_area = float(loop_poly.area)
        loop_sol = loop_area / max(float(loop_poly.convex_hull.area), 1e-9)
        if loop_area > max_loop_area or loop_sol < min_loop_solidity:
            continue

        if hull_buf is not None and hull_area is not None:
            if loop_area >= 0.85 * hull_area:
                continue
            try:
                inside_frac = float(loop_poly.intersection(hull_buf).area) / max(loop_area, 1e-9)
            except Exception:  # noqa: BLE001
                inside_frac = 0.0
            if inside_frac < 0.90:
                continue

        # Collect all anchors enclosed by this closed loop
        loop_buf = loop_poly.buffer(1e-4)
        enclosed_indices = [
            idx
            for idx, a in enumerate(anchors)
            if loop_buf.contains(ShapelyPoint(a.x_ratio, a.y_ratio))
        ]
        if not enclosed_indices:
            continue

        # Require EXACTLY ONE unique excavation level (±0.01 m) across all enclosed anchors
        ref_elev = quantize_m(anchors[enclosed_indices[0]].excavation_level_dmd)
        if any(
            abs(quantize_m(anchors[k].excavation_level_dmd) - ref_elev) > LEVEL_MERGE_TOLERANCE_M
            for k in enclosed_indices[1:]
        ):
            continue

        # Reject loop if it swallows any unnumbered planar face >= 0.012
        swallows_white_face = False
        for uf in unnumbered_large_faces:
            try:
                if (
                    float(loop_buf.intersection(uf.shapely_poly).area) / max(uf.normalized_area, 1e-9)
                    >= 0.85
                ):
                    swallows_white_face = True
                    break
            except Exception:  # noqa: BLE001
                continue
        if swallows_white_face:
            continue

        expands_any = any(
            k not in updated or loop_area > updated[k].normalized_area * 1.05
            for k in enclosed_indices
        )
        if not expands_any:
            continue

        pts = _shapely_poly_to_norm_points(loop_poly)
        if len(pts) < 3:
            continue
        promoted = CandidateCadPolygon(
            poly_id=loop_cand.poly_id,
            shapely_poly=loop_poly,
            points=pts,
            centroid=compute_polygon_centroid(pts),
            normalized_area=loop_area,
            solidity=loop_sol,
            bbox=loop_poly.bounds,
            source=loop_cand.source,
        )
        for k in enclosed_indices:
            if k not in updated or loop_area >= updated[k].normalized_area:
                updated[k] = promoted

    return updated


def _recover_edge_or_bbox_planar_face_assignments(
    anchors: list[ElevationAnchor],
    candidates: list[CandidateCadPolygon],
    assigned_cand: dict[int, CandidateCadPolygon],
    shoring_hull: ShapelyPolygon | None,
    tag_bboxes: list[tuple[float, float, float, float]],
    pointer_vectors: list[DxfPointerVector] | None = None,
    max_face_area: float = 0.32,
    max_edge_dist: float = 0.025,
    max_tail_dist: float = 0.060,
) -> dict[int, CandidateCadPolygon]:
    """Case 2 recovery: For anchors not strictly inside any Stage B polygon (e.g., text insertion
    point sits on a shared step line or just outside a slab border), match to the exact unassigned
    pure planar face via pointer arrowhead tip, text-bbox overlap, or nearest face (`<= 0.025`)."""
    if not anchors or not candidates:
        return dict(assigned_cand)

    updated = dict(assigned_cand)
    hull_buf = shoring_hull.buffer(0.01) if shoring_hull is not None and not shoring_hull.is_empty else None
    ptrs = pointer_vectors or []

    def _is_valid_unassigned_face(
        cand: CandidateCadPolygon,
        anchor_idx: int,
    ) -> bool:
        if not (0.0005 <= cand.normalized_area <= max_face_area):
            return False
        if _is_text_tag_wrapper(cand, anchors[anchor_idx], tag_bboxes):
            return False
        if hull_buf is not None:
            try:
                if float(cand.shapely_poly.intersection(hull_buf).area) / max(cand.normalized_area, 1e-9) < 0.85:
                    return False
            except Exception:  # noqa: BLE001
                return False
        if _different_level_anchors_inside(cand.shapely_poly, anchor_idx, anchors):
            return False
        # Do not steal a face already claimed by a different-level anchor
        cur_elev = quantize_m(anchors[anchor_idx].excavation_level_dmd)
        for j, existing_c in updated.items():
            if abs(quantize_m(anchors[j].excavation_level_dmd) - cur_elev) <= LEVEL_MERGE_TOLERANCE_M:
                continue
            try:
                inter_a = cand.shapely_poly.intersection(existing_c.shapely_poly).area
                union_a = cand.shapely_poly.union(existing_c.shapely_poly).area
                if union_a > 1e-9 and (inter_a / union_a) >= 0.35:
                    return False
            except Exception:  # noqa: BLE001
                continue
        return True

    for idx, anchor in enumerate(anchors):
        if idx in updated:
            continue
        ax, ay = anchor.x_ratio, anchor.y_ratio
        a_pt = ShapelyPoint(ax, ay)

        # Priority 1: CAD pointer vector with tail <= 0.045 whose tip lands inside an unassigned pure face
        best_ptr_match: tuple[int, float, float, CandidateCadPolygon] | None = None
        for pv in ptrs:
            orients = (
                [(pv.tail_x, pv.tail_y, pv.tip_x, pv.tip_y)]
                if pv.directed
                else [
                    (pv.tail_x, pv.tail_y, pv.tip_x, pv.tip_y),
                    (pv.tip_x, pv.tip_y, pv.tail_x, pv.tail_y),
                ]
            )
            kind_rank = 0 if pv.source_kind in {"LEADER", "MLEADER"} else 1
            for tlx, tly, tpx, tpy in orients:
                dt = math.hypot(ax - tlx, ay - tly)
                if dt > max_tail_dist:
                    continue
                dp = math.hypot(ax - tpx, ay - tpy)
                if dp <= dt + 0.006:
                    continue
                vx, vy = tpx - tlx, tpy - tly
                for px, py in ((tpx, tpy), (tpx + 0.15 * vx, tpy + 0.15 * vy)):
                    if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                        continue
                    pt = ShapelyPoint(px, py)
                    hits = [
                        c
                        for c in candidates
                        if c.shapely_poly.buffer(1e-4).contains(pt) and _is_valid_unassigned_face(c, idx)
                    ]
                    if hits:
                        chosen = _pick_smallest_candidate(hits)
                        rank = (kind_rank, chosen.normalized_area, dt, chosen)
                        if best_ptr_match is None or rank[:3] < best_ptr_match[:3]:
                            best_ptr_match = rank
                        break
        if best_ptr_match is not None:
            updated[idx] = best_ptr_match[3]
            continue

        # Priority 2: Text bounding box overlap with an unassigned pure planar face
        matching_bbox: tuple[float, float, float, float] | None = None
        for bx0, by0, bx1, by1 in tag_bboxes:
            if bx0 - 0.004 <= ax <= bx1 + 0.004 and by0 - 0.004 <= ay <= by1 + 0.004:
                matching_bbox = (bx0, by0, bx1, by1)
                break
        if matching_bbox is None:
            matching_bbox = (
                max(0.0, ax - 0.020),
                max(0.0, ay - 0.012),
                min(1.0, ax + 0.020),
                min(1.0, ay + 0.012),
            )
        bx0, by0, bx1, by1 = matching_bbox
        bbox_poly = ShapelyPolygon([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)])
        bbox_area = max(float(bbox_poly.area), 1e-9)

        best_bbox_match: tuple[float, float, CandidateCadPolygon] | None = None
        for cand in candidates:
            if not _is_valid_unassigned_face(cand, idx):
                continue
            try:
                ov = float(cand.shapely_poly.intersection(bbox_poly).area) / bbox_area
            except Exception:  # noqa: BLE001
                ov = 0.0
            if ov >= 0.15:
                # Prefer highest bbox overlap, breaking ties by smallest face area
                cand_rank = (-ov, cand.normalized_area, cand)
                if best_bbox_match is None or cand_rank[:2] < best_bbox_match[:2]:
                    best_bbox_match = cand_rank
        if best_bbox_match is not None:
            updated[idx] = best_bbox_match[2]
            continue

        # Priority 3: Nearest unassigned pure planar face within `max_edge_dist` (0.025),
        # preferring closed native `vec-dxf-loop-*` slabs (`0.001 <= area <= 0.28`) when available
        best_near: tuple[int, float, float, CandidateCadPolygon] | None = None
        for cand in candidates:
            if not _is_valid_unassigned_face(cand, idx):
                continue
            try:
                dist = float(cand.shapely_poly.distance(a_pt))
            except Exception:  # noqa: BLE001
                continue
            if dist <= max_edge_dist:
                loop_rank = (
                    0
                    if cand.poly_id.startswith("vec-dxf-loop-") and 0.001 <= cand.normalized_area <= 0.28
                    else 1
                )
                near_rank = (loop_rank, dist, cand.normalized_area, cand)
                if best_near is None or near_rank[:3] < best_near[:3]:
                    best_near = near_rank
        if best_near is not None:
            updated[idx] = best_near[3]

    return updated


def _propagate_leader_pointed_companion_faces(
    anchors: list[ElevationAnchor],
    candidates: list[CandidateCadPolygon],
    readings: list[BoxLevelReading],
    used_candidate_ids: set[str],
    pointer_vectors: list[DxfPointerVector] | None,
    shoring_hull: ShapelyPolygon | None,
    tag_bboxes: list[tuple[float, float, float, float]],
    assigned_cand: dict[int, CandidateCadPolygon] | None = None,
    max_tail_dist: float = 0.060,
    max_face_area: float = 0.32,
) -> list[BoxLevelReading]:
    """Case 1 multi-zone leader propagation: When a CAD `LEADER`, `MLEADER`, or pointer `LINE`
    near an extracted `ElevationAnchor` (`dist_tail <= 0.045`) points its arrowhead tip into an
    unassigned pure planar face (`0.0005 <= area <= 0.22`, strictly inside `shoring_hull`, zero
    different-level anchors), assign that companion face to the anchor's excavation level."""
    if not anchors or not candidates or not pointer_vectors:
        return readings

    hull_buf = shoring_hull.buffer(0.01) if shoring_hull is not None and not shoring_hull.is_empty else None
    existing_polys: list[ShapelyPolygon] = []
    for r in readings:
        rp = _build_shapely_polygon(r.box.points)
        if rp is not None:
            existing_polys.append(rp)

    # Identify strictly unassigned pure planar/CAD faces containing ZERO anchors of any level
    unassigned_faces: list[CandidateCadPolygon] = []
    for cand in candidates:
        if cand.poly_id in used_candidate_ids:
            continue
        if not (0.0005 <= cand.normalized_area <= max_face_area):
            continue
        if cand.source == "RASTER_CONTOUR":
            continue
        if hull_buf is not None:
            try:
                if float(cand.shapely_poly.intersection(hull_buf).area) / max(cand.normalized_area, 1e-9) < 0.85:
                    continue
            except Exception:  # noqa: BLE001
                continue
        c_buf = cand.shapely_poly.buffer(1e-4)
        # Skip faces that already enclose any anchor (handled by Pass 1 / Pass 2)
        if any(c_buf.contains(ShapelyPoint(a.x_ratio, a.y_ratio)) for a in anchors):
            continue
        # Skip faces already covered by or overlapping an existing assigned polygon
        already_covered = False
        for ep in existing_polys:
            try:
                inter_a = cand.shapely_poly.intersection(ep).area
                union_a = cand.shapely_poly.union(ep).area
                iou = float(inter_a / union_a) if union_a > 1e-9 else 0.0
                ov_self = float(inter_a / max(cand.normalized_area, 1e-9))
                if iou >= 0.35 or ov_self >= 0.85:
                    already_covered = True
                    break
            except Exception:  # noqa: BLE001
                continue
        if already_covered:
            continue
        unassigned_faces.append(cand)

    if not unassigned_faces:
        return readings

    # Map each unassigned face_id -> best claiming (kind_rank, dist_tail, anchor_idx, cand)
    claims: dict[str, tuple[int, float, int, CandidateCadPolygon]] = {}

    for pv in pointer_vectors:
        orients = (
            [(pv.tail_x, pv.tail_y, pv.tip_x, pv.tip_y)]
            if pv.directed
            else [
                (pv.tail_x, pv.tail_y, pv.tip_x, pv.tip_y),
                (pv.tip_x, pv.tip_y, pv.tail_x, pv.tail_y),
            ]
        )
        kind_rank = 0 if pv.source_kind in {"LEADER", "MLEADER"} else 1
        # Directed CAD LEADER/MLEADER entities carry explicit arrowhead semantics (up to 0.055);
        # undirected POINTER_LINE segments require tighter proximity (<= 0.032) to prevent false
        # cross-wall stealing from nearby unrelated annotation ticks.
        eff_max_tail = min(max_tail_dist, 0.055) if pv.directed else min(max_tail_dist, 0.032)

        for tlx, tly, tpx, tpy in orients:
            # Find the single closest anchor to this pointer's tail (prevents cross-anchor stealing)
            nearest_idx = -1
            nearest_dt = float("inf")
            for idx, a in enumerate(anchors):
                dt = math.hypot(a.x_ratio - tlx, a.y_ratio - tly)
                if dt < nearest_dt:
                    nearest_dt = dt
                    nearest_idx = idx
            if nearest_idx < 0 or nearest_dt > eff_max_tail:
                continue
            a_win = anchors[nearest_idx]
            dp = math.hypot(a_win.x_ratio - tpx, a_win.y_ratio - tpy)
            if dp <= nearest_dt + 0.006:
                continue

            vx, vy = tpx - tlx, tpy - tly
            tail_pt = ShapelyPoint(tlx, tly)
            host_cand = assigned_cand.get(nearest_idx) if assigned_cand else None
            for px, py in ((tpx, tpy), (tpx + 0.15 * vx, tpy + 0.15 * vy)):
                if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                    continue
                pt = ShapelyPoint(px, py)
                hits = [
                    c
                    for c in unassigned_faces
                    if c.shapely_poly.buffer(1e-4).contains(pt)
                    and not _is_text_tag_wrapper(c, a_win, tag_bboxes)
                    # Reject internal detail/note leaders whose tail & tip BOTH lie strictly inside
                    # the target face across a structural wall from the anchor's own matched polygon
                    and not (
                        host_cand is not None
                        and not host_cand.shapely_poly.buffer(0.004).contains(tail_pt)
                        and c.shapely_poly.buffer(-1e-4).contains(tail_pt)
                    )
                ]
                if not hits:
                    continue
                target_face = _pick_smallest_candidate(hits)
                rank = (kind_rank, nearest_dt, nearest_idx, target_face)
                prev = claims.get(target_face.poly_id)
                if prev is None or rank[:2] < prev[:2]:
                    claims[target_face.poly_id] = rank
                break

    if not claims:
        return readings

    updated_readings = list(readings)
    for _face_id, (_kr, _dt, anchor_idx, cand) in sorted(claims.items(), key=lambda kv: kv[1][:2]):
        a = anchors[anchor_idx]
        poly = cand.shapely_poly
        if shoring_hull is not None:
            clipped = _extract_dominant_polygon(poly.intersection(shoring_hull))
            if clipped is not None:
                poly = clipped
        pts = _shapely_poly_to_norm_points(poly)
        if len(pts) < 3:
            continue
        area = float(poly.area)
        sol = area / max(float(poly.convex_hull.area), 1e-9)
        centroid = compute_polygon_centroid(pts)
        if not poly.contains(ShapelyPoint(centroid.x, centroid.y)):
            rp = poly.representative_point()
            centroid = NormalizedPoint(
                x=round(min(max(float(rp.x), 0.0), 1.0), 6),
                y=round(min(max(float(rp.y), 0.0), 1.0), 6),
            )
        used_candidate_ids.add(cand.poly_id)
        updated_readings.append(
            BoxLevelReading(
                box=DetectedInteriorBox(
                    box_id=f"zone-{len(updated_readings) + 1:02d}",
                    points=pts,
                    centroid=centroid,
                    normalized_area=area,
                    solidity=sol,
                    bbox=poly.bounds,
                ),
                raw_elevation_m=a.raw_elevation_m,
                excavation_level_dmd=a.excavation_level_dmd,
                datum_offset_m=a.datum_offset_m,
                raw_text=a.raw_text,
                source_tag=a.source_tag,
                detection_source=a.detection_source,
                confidence=a.confidence,
                explicit_dmd=a.explicit_dmd,
                anchor=centroid,
            )
        )

    return updated_readings


def _merge_adjacent_same_level_readings(
    readings: list[BoxLevelReading],
    all_anchors: list[ElevationAnchor],
    shoring_hull: ShapelyPolygon | None,
    touch_tol: float = 1.5e-3,
) -> list[BoxLevelReading]:
    """Step 1B: Merge connected components of touching/overlapping same-elevation polygons
    (`±0.01 m`) via Shapely `unary_union`, preserving nested deeper pits and all `LevelPin`s.

    - Connects same-level readings `P_a, P_b` iff `P_a.buffer(1.5e-3).intersects(P_b)`.
    - Hard-clips merged polygons inside `shoring_hull` and verifies `is_valid`.
    - Rejects a component merge if it would newly swallow a non-nested different-level anchor
      or bridge over an unnumbered interior courtyard (`hole.area >= 0.004` with zero anchors).
    """
    if len(readings) < 2:
        return readings

    polys: list[ShapelyPolygon | None] = [_build_shapely_polygon(r.box.points) for r in readings]

    # Group reading indices by canonical elevation bucket (±0.01 m Decimal tolerance)
    sorted_indices = sorted(
        range(len(readings)),
        key=lambda i: quantize_m(readings[i].excavation_level_dmd),
        reverse=True,
    )
    elev_groups: list[tuple[Decimal, list[int]]] = []
    for idx in sorted_indices:
        q_dmd = quantize_m(readings[idx].excavation_level_dmd)
        if elev_groups and abs(elev_groups[-1][0] - q_dmd) <= LEVEL_MERGE_TOLERANCE_M:
            elev_groups[-1][1].append(idx)
        else:
            elev_groups.append((q_dmd, [idx]))

    merged_results: list[tuple[int, BoxLevelReading]] = []

    for group_elev, group_idxs in elev_groups:
        if len(group_idxs) == 1:
            i = group_idxs[0]
            merged_results.append((i, readings[i]))
            continue

        # Build connectivity graph among readings sharing a GENUINE common boundary edge
        # (never corner-only point touches!)
        adj: dict[int, list[int]] = {i: [] for i in group_idxs}
        for pos_a, ia in enumerate(group_idxs):
            pa = polys[ia]
            if pa is None:
                continue
            for ib in group_idxs[pos_a + 1 :]:
                pb = polys[ib]
                if pb is None:
                    continue
                if _has_genuine_shared_edge(pa, pb):
                    adj[ia].append(ib)
                    adj[ib].append(ia)

        visited: set[int] = set()
        for start in group_idxs:
            if start in visited:
                continue
            comp: list[int] = []
            stack = [start]
            visited.add(start)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)

            if len(comp) == 1:
                merged_results.append((comp[0], readings[comp[0]]))
                continue

            comp_polys = [polys[k] for k in comp if polys[k] is not None]
            if len(comp_polys) < 2:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            try:
                raw_union = unary_union(comp_polys).buffer(0)
                if isinstance(raw_union, MultiPolygon):
                    # Close hairline shared-edge gaps (<= touch_tol) without distorting outer walls
                    closed_u = raw_union.buffer(touch_tol * 0.6).buffer(-touch_tol * 0.6).buffer(0)
                    if isinstance(closed_u, ShapelyPolygon) and not closed_u.is_empty:
                        raw_union = closed_u
            except Exception:  # noqa: BLE001
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            # If still disjoint MultiPolygon after hairline close, keep individual readings intact
            if not isinstance(raw_union, ShapelyPolygon) or raw_union.is_empty:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            # Guard against bridging over an unnumbered interior courtyard/void
            closes_unnumbered_courtyard = False
            for hole_ring in raw_union.interiors:
                hole_poly = _extract_dominant_polygon(ShapelyPolygon(hole_ring))
                if hole_poly is None or float(hole_poly.area) < 0.004:
                    continue
                has_anchor_in_hole = any(
                    hole_poly.buffer(1e-4).contains(ShapelyPoint(a.x_ratio, a.y_ratio))
                    for a in all_anchors
                )
                if not has_anchor_in_hole:
                    closes_unnumbered_courtyard = True
                    break
            if closes_unnumbered_courtyard:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            # Materialize exterior ring (enclosed nested deeper pits will be subtracted cleanly by
            # `resolve_polygon_nesting_and_net_areas` with `nesting_depth = 1` & higher `z_index`)
            outer_poly = _extract_dominant_polygon(ShapelyPolygon(raw_union.exterior.coords))
            if outer_poly is None:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            if shoring_hull is not None:
                try:
                    clipped = _extract_dominant_polygon(outer_poly.intersection(shoring_hull))
                    if clipped is not None:
                        outer_poly = clipped
                except Exception:  # noqa: BLE001
                    pass

            # Guard against narrow corridor-bridging unions (solidity must remain >= 0.45)
            outer_area = float(outer_poly.area)
            outer_sol = outer_area / max(float(outer_poly.convex_hull.area), 1e-9)
            if outer_sol < 0.45:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            # Safety guard: reject union only if it newly swallows a different-level anchor that
            # is NOT already a valid smaller nested pit (`child.area < 0.75 * merged.area`)
            outer_buf = outer_poly.buffer(2e-3)
            comp_set = set(comp)
            swallows_non_nested = False
            for a in all_anchors:
                if abs(quantize_m(a.excavation_level_dmd) - group_elev) <= LEVEL_MERGE_TOLERANCE_M:
                    continue
                a_pt = ShapelyPoint(a.x_ratio, a.y_ratio)
                if not outer_poly.buffer(1e-4).contains(a_pt):
                    continue
                # Verify this enclosed different-level anchor belongs to a valid smaller nested pit
                is_valid_nested_child = False
                for other_idx, other_r in enumerate(readings):
                    if other_idx in comp_set:
                        continue
                    if abs(quantize_m(other_r.excavation_level_dmd) - quantize_m(a.excavation_level_dmd)) > LEVEL_MERGE_TOLERANCE_M:
                        continue
                    other_p = polys[other_idx]
                    if other_p is None:
                        continue
                    if not other_p.buffer(1e-4).contains(a_pt):
                        continue
                    if float(other_p.area) < 0.75 * outer_area:
                        try:
                            ov_frac = float(outer_buf.intersection(other_p).area) / max(float(other_p.area), 1e-9)
                        except Exception:  # noqa: BLE001
                            ov_frac = 0.0
                        if ov_frac >= 0.85:
                            is_valid_nested_child = True
                            break
                if not is_valid_nested_child:
                    swallows_non_nested = True
                    break

            if swallows_non_nested:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            # Simplify collinear seam vertices gently without altering corners/rotations
            simplified = outer_poly.simplify(0.0005, preserve_topology=True)
            if isinstance(simplified, ShapelyPolygon) and simplified.is_valid and not simplified.is_empty:
                outer_poly = simplified

            merged_pts = _shapely_poly_to_norm_points(outer_poly)
            if len(merged_pts) < 3:
                for k in comp:
                    merged_results.append((k, readings[k]))
                continue

            # Pick primary reading: largest member (preferring one carrying dual-datum raw != dmd)
            rep_idx = max(
                comp,
                key=lambda k: (
                    1
                    if abs(
                        quantize_m(readings[k].excavation_level_dmd)
                        - quantize_m(readings[k].raw_elevation_m)
                    )
                    >= Decimal("0.01")
                    else 0,
                    readings[k].box.normalized_area,
                ),
            )
            rep = readings[rep_idx]

            # Ensure centroid sits strictly inside non-convex L-shaped slabs for clean leader anchors
            centroid = compute_polygon_centroid(merged_pts)
            if not outer_poly.contains(ShapelyPoint(centroid.x, centroid.y)):
                rep_pt = outer_poly.representative_point()
                centroid = NormalizedPoint(
                    x=round(min(max(float(rep_pt.x), 0.0), 1.0), 6),
                    y=round(min(max(float(rep_pt.y), 0.0), 1.0), 6),
                )

            # Conserve every LevelPin from all merged readings
            extra_pins: list[NormalizedPoint] = list(rep.extra_pin_anchors)
            for k in sorted(comp):
                if k == rep_idx:
                    continue
                extra_pins.append(readings[k].anchor)
                extra_pins.extend(readings[k].extra_pin_anchors)

            merged_area = float(outer_poly.area)
            merged_sol = merged_area / max(float(outer_poly.convex_hull.area), 1e-9)
            merged_box = DetectedInteriorBox(
                box_id=rep.box.box_id,
                points=merged_pts,
                centroid=centroid,
                normalized_area=merged_area,
                solidity=merged_sol,
                bbox=outer_poly.bounds,
            )
            merged_results.append(
                (
                    min(comp),
                    BoxLevelReading(
                        box=merged_box,
                        raw_elevation_m=rep.raw_elevation_m,
                        excavation_level_dmd=rep.excavation_level_dmd,
                        datum_offset_m=rep.datum_offset_m,
                        raw_text=rep.raw_text,
                        source_tag=rep.source_tag,
                        detection_source=rep.detection_source,
                        confidence=rep.confidence,
                        explicit_dmd=rep.explicit_dmd,
                        anchor=centroid,
                        extra_pin_anchors=extra_pins,
                    ),
                )
            )

    # Restore deterministic reading order and assign clean sequential zone IDs
    merged_results.sort(key=lambda item: item[0])
    final_readings: list[BoxLevelReading] = []
    for seq, (_orig_idx, r) in enumerate(merged_results, start=1):
        r.box.box_id = f"zone-{seq:02d}"
        final_readings.append(r)
    return final_readings


def assign_anchors_to_smallest_enclosing_polygons(
    anchors: list[ElevationAnchor],
    poly_result: VectorPolygonizeResult,
    plot_bgr: np.ndarray | None,
    tag_bboxes: list[tuple[float, float, float, float]],
    pointer_vectors: list[DxfPointerVector] | None = None,
) -> tuple[list[BoxLevelReading], int]:
    """Stage C: Match each elevation anchor to its smallest enclosing CAD polygon (`Point.within`).

    1. **Pass 1 (Pure Enclosing Polygons):** Find smallest Stage B candidate enclosing `A_i`
       with zero different-level anchors inside.
    2. **Pass 2 (Nested Enclosing Polygons):** For anchors in outer slabs surrounding deeper
       nested pits, accept candidate `P` enclosing `A_i` when every different-level anchor `A_j`
       inside `P` has its own smaller nested polygon `P_j` strictly inside `P`
       (`P_j.area < 0.75 * P.area`).
    3. **Pass 3 (Open-Boundary Fallback):** Only when zero Stage B candidates enclose `A_i`,
       fall back to Voronoi-separated wall-bounded `cv2.floodFill` (`approxPolyDP`) or rotated
       `minAreaRect` / orthogonal footing box.
    4. **Pass 4 (Same-Elevation Deduplication):** Merge multiple same-elevation anchors that
       resolve to the same polygon (`IoU > 0.85`) while keeping all `LevelPin` coordinates.
    """
    candidates = poly_result.candidates
    vector_outer_perimeter = poly_result.outer_perimeter
    if not anchors:
        return [], len(candidates)

    # Native closed `LWPOLYLINE` priority & anti-leak white-corridor spillover guard:
    # Prefer native closed loops on comparable area ties, and reject any leaky white-corridor
    # background sea face (large, low-solidity, Swiss-cheese multi-bay wrapper) across ALL passes.
    closed_dxf_loops = [c for c in candidates if c.poly_id.startswith("vec-dxf-loop-")]
    prefer_closed_loops = len(closed_dxf_loops) >= 8
    spillover_face_ids: set[str] = {
        cand.poly_id
        for cand in candidates
        if _is_corridor_spillover_face(cand, candidates, vector_outer_perimeter)
    }
    active_candidates = [c for c in candidates if c.poly_id not in spillover_face_ids]

    # Pre-index enclosing candidates per anchor via fast bbox + Shapely buffer containment
    enclosing_by_anchor: list[list[CandidateCadPolygon]] = []
    for anchor in anchors:
        ax, ay = anchor.x_ratio, anchor.y_ratio
        pt = ShapelyPoint(ax, ay)
        hits: list[CandidateCadPolygon] = []
        for cand in active_candidates:
            bx0, by0, bx1, by1 = cand.bbox
            if ax < bx0 - 1e-3 or ax > bx1 + 1e-3 or ay < by0 - 1e-3 or ay > by1 + 1e-3:
                continue
            if cand.shapely_poly.buffer(1e-4).contains(pt):
                hits.append(cand)
        enclosing_by_anchor.append(hits)

    # Pass 1: Smallest PURE enclosing candidate polygon per anchor (contains zero different-level anchors)
    pure_assigned: dict[int, CandidateCadPolygon] = {}
    for idx, anchor in enumerate(anchors):
        pure_matches = [
            cand
            for cand in enclosing_by_anchor[idx]
            if not _different_level_anchors_inside(cand.shapely_poly, idx, anchors)
        ]
        if not pure_matches:
            continue
        non_tag = [c for c in pure_matches if not _is_text_tag_wrapper(c, anchor, tag_bboxes)]
        pool = non_tag if non_tag else pure_matches
        pure_assigned[idx] = _pick_smallest_candidate(pool, prefer_closed_loops=prefer_closed_loops)

    # Pass 2: Smallest enclosing polygon allowing nested different-level children (P_j.area < 0.75 * P.area)
    assigned_cand: dict[int, CandidateCadPolygon] = dict(pure_assigned)
    for idx, anchor in enumerate(anchors):
        if idx in assigned_cand:
            continue
        nested_matches: list[CandidateCadPolygon] = []
        for cand in enclosing_by_anchor[idx]:
            diff_indices = _different_level_anchors_inside(cand.shapely_poly, idx, anchors)
            if not diff_indices:
                nested_matches.append(cand)
                continue
            cand_buf = cand.shapely_poly.buffer(2e-3)
            all_children_nested = True
            for j in diff_indices:
                child_cand = pure_assigned.get(j)
                if child_cand is None:
                    all_children_nested = False
                    break
                if child_cand.normalized_area >= 0.75 * cand.normalized_area:
                    all_children_nested = False
                    break
                try:
                    overlap_frac = (
                        cand_buf.intersection(child_cand.shapely_poly).area
                        / max(child_cand.normalized_area, 1e-9)
                    )
                except Exception:  # noqa: BLE001
                    overlap_frac = 0.0
                if overlap_frac < 0.85:
                    all_children_nested = False
                    break
            if all_children_nested:
                nested_matches.append(cand)

        if nested_matches:
            non_tag = [c for c in nested_matches if not _is_text_tag_wrapper(c, anchor, tag_bboxes)]
            pool = non_tag if non_tag else nested_matches
            assigned_cand[idx] = _pick_smallest_candidate(pool, prefer_closed_loops=prefer_closed_loops)

    # Step 1A (Anti-Swallow): Promote ONLY small/medium isolated single-level footing/pit loops (<= 6.5%)
    assigned_cand = _absorb_single_level_closed_slab_subfaces(
        anchors=anchors,
        candidates=active_candidates,
        assigned_cand=assigned_cand,
        shoring_hull=vector_outer_perimeter,
    )

    # Case 2 Recovery: Match edge-placed / off-face anchors to exact unassigned planar faces via
    # pointer arrowhead tip, text-bbox overlap, or nearest pure face (<= 0.025) BEFORE Pass 3 fallback
    assigned_cand = _recover_edge_or_bbox_planar_face_assignments(
        anchors=anchors,
        candidates=active_candidates,
        assigned_cand=assigned_cand,
        shoring_hull=vector_outer_perimeter,
        tag_bboxes=tag_bboxes,
        pointer_vectors=pointer_vectors,
    )

    # Lazily build OpenCV wall masks ONLY if at least one open-boundary anchor needs fallback
    clean_wall_mask: np.ndarray | None = None
    voronoi_wall_mask: np.ndarray | None = None
    interior_poly: ShapelyPolygon | None = vector_outer_perimeter
    needs_fallback = any(idx not in assigned_cand for idx in range(len(anchors)))
    if needs_fallback and plot_bgr is not None and plot_bgr.size > 0:
        clean_wall_mask, voronoi_wall_mask, interior_poly = _build_structural_wall_and_interior_masks(
            plot_bgr=plot_bgr,
            anchors=anchors,
            tag_bboxes=tag_bboxes,
            vector_outer_perimeter=vector_outer_perimeter,
        )

    readings: list[BoxLevelReading] = []
    used_candidate_ids: set[str] = set()
    assigned_stage_b_polys: list[tuple[int, ShapelyPolygon, Decimal]] = [
        (j, cand.shapely_poly, anchors[j].excavation_level_dmd)
        for j, cand in assigned_cand.items()
    ]

    for idx, anchor in enumerate(anchors):
        anchor_pt = ShapelyPoint(anchor.x_ratio, anchor.y_ratio)
        chosen_pts: list[NormalizedPoint] | None = None
        is_fallback_box = False

        matched = assigned_cand.get(idx)
        if matched is not None:
            used_candidate_ids.add(matched.poly_id)
            chosen_pts = matched.points
        else:
            is_fallback_box = True
            # Pass 3: Open-boundary fallback (Voronoi-bounded wall flood-fill -> minAreaRect/box)
            voronoi_win = _compute_voronoi_diff_window(idx, anchors)
            if clean_wall_mask is not None:
                chosen_pts = _flood_fill_zone_from_seed(
                    anchor=anchor,
                    current_idx=idx,
                    all_anchors=anchors,
                    wall_mask=clean_wall_mask,
                    local_bounds=None,
                    max_area_ratio=MAX_FLOOD_ZONE_AREA,
                )
            if chosen_pts is None and voronoi_wall_mask is not None:
                chosen_pts = _flood_fill_zone_from_seed(
                    anchor=anchor,
                    current_idx=idx,
                    all_anchors=anchors,
                    wall_mask=voronoi_wall_mask,
                    local_bounds=None,
                    max_area_ratio=MAX_FLOOD_ZONE_AREA,
                )
                if chosen_pts is None:
                    chosen_pts = _flood_fill_zone_from_seed(
                        anchor=anchor,
                        current_idx=idx,
                        all_anchors=anchors,
                        wall_mask=voronoi_wall_mask,
                        local_bounds=voronoi_win,
                        max_area_ratio=MAX_FALLBACK_ZONE_AREA,
                    )
            if chosen_pts is None:
                chosen_pts = _fallback_rotated_or_orthogonal_box(
                    anchor=anchor,
                    current_idx=idx,
                    all_anchors=anchors,
                    voronoi_win=voronoi_win,
                    wall_mask=voronoi_wall_mask,
                )

        # Hard-clip EVERY zone (including open-boundary fallbacks) strictly inside `interior_poly`
        # so zero polygons or slivers ever leak outside the shoring perimeter!
        if interior_poly is not None:
            raw_poly = _build_shapely_polygon(chosen_pts)
            clipped = _clip_pts_to_shapely(chosen_pts, interior_poly)
            clipped_poly = _build_shapely_polygon(clipped) if len(clipped) >= 3 else None
            if clipped_poly is not None and raw_poly is not None and raw_poly.area > 1e-9:
                inter_ratio = float(clipped_poly.area) / float(raw_poly.area)
                if inter_ratio >= 0.35:
                    chosen_pts = clipped
                elif not interior_poly.buffer(0.008).contains(anchor_pt):
                    # Anchor lies strictly outside the shoring wall -> discard exterior stray polygon
                    continue
                else:
                    chosen_pts = clipped
            elif raw_poly is not None and not interior_poly.buffer(0.008).contains(anchor_pt):
                continue

        # Suppress or trim synthetic Pass 3 fallback boxes so they NEVER overlap an already-assigned
        # Stage B planar face / CAD loop (`IoU > 0.20`).
        if is_fallback_box and assigned_stage_b_polys:
            fb_poly = _build_shapely_polygon(chosen_pts)
            suppress_fallback = False
            if fb_poly is not None:
                for _j, assigned_poly, assigned_elev in assigned_stage_b_polys:
                    try:
                        inter_a = fb_poly.intersection(assigned_poly).area
                        union_a = fb_poly.union(assigned_poly).area
                        iou = float(inter_a / union_a) if union_a > 1e-9 else 0.0
                    except Exception:  # noqa: BLE001
                        iou = 0.0
                    if iou <= 0.20:
                        continue
                    if abs(assigned_elev - anchor.excavation_level_dmd) <= LEVEL_MERGE_TOLERANCE_M:
                        suppress_fallback = True
                        break
                    # Trim fallback box cleanly against the already-assigned different-level face
                    try:
                        diff_geom = fb_poly.difference(assigned_poly)
                        trimmed_poly: ShapelyPolygon | None = None
                        if isinstance(diff_geom, ShapelyPolygon):
                            trimmed_poly = diff_geom
                        elif isinstance(diff_geom, MultiPolygon):
                            containing = [g for g in diff_geom.geoms if g.buffer(1e-4).contains(anchor_pt)]
                            trimmed_poly = (
                                max(containing, key=lambda g: g.area)
                                if containing
                                else max(diff_geom.geoms, key=lambda g: g.area, default=None)
                            )
                        elif isinstance(diff_geom, GeometryCollection):
                            polys = [g for g in diff_geom.geoms if isinstance(g, ShapelyPolygon)]
                            containing = [g for g in polys if g.buffer(1e-4).contains(anchor_pt)]
                            trimmed_poly = (
                                max(containing, key=lambda g: g.area)
                                if containing
                                else max(polys, key=lambda g: g.area, default=None)
                            )
                        if trimmed_poly is not None and float(trimmed_poly.area) >= MIN_ZONE_AREA_RATIO:
                            fb_poly = trimmed_poly
                            coords = list(trimmed_poly.exterior.coords)
                            if len(coords) >= 2 and coords[0] == coords[-1]:
                                coords = coords[:-1]
                            if len(coords) >= 3:
                                chosen_pts = [
                                    NormalizedPoint(
                                        x=round(min(max(float(cx), 0.0), 1.0), 6),
                                        y=round(min(max(float(cy), 0.0), 1.0), 6),
                                    )
                                    for cx, cy in coords
                                ]
                        else:
                            suppress_fallback = True
                            break
                    except Exception:  # noqa: BLE001
                        suppress_fallback = True
                        break
            if suppress_fallback:
                continue

        poly = _build_shapely_polygon(chosen_pts)
        area = float(poly.area) if poly is not None else 0.001
        if poly is not None:
            peri = float(poly.length)
            compactness = (4.0 * math.pi * area) / max(peri * peri, 1e-12)
            if compactness < 0.045:
                # Replace razor-thin sliver artifact with a clean compact Voronoi-bounded box clipped to hull
                voronoi_win = _compute_voronoi_diff_window(idx, anchors)
                chosen_pts = _fallback_rotated_or_orthogonal_box(
                    anchor=anchor,
                    current_idx=idx,
                    all_anchors=anchors,
                    voronoi_win=voronoi_win,
                    wall_mask=None,
                )
                if interior_poly is not None:
                    clipped = _clip_pts_to_shapely(chosen_pts, interior_poly)
                    if len(clipped) >= 3:
                        chosen_pts = clipped
                poly = _build_shapely_polygon(chosen_pts)
                area = float(poly.area) if poly is not None else 0.001
        sol = area / max(float(poly.convex_hull.area), 1e-9) if poly is not None else 1.0
        bbox = (
            poly.bounds
            if poly is not None
            else (
                anchor.x_ratio - 0.02,
                anchor.y_ratio - 0.02,
                anchor.x_ratio + 0.02,
                anchor.y_ratio + 0.02,
            )
        )

        # Pass 4: Merge multiple same-elevation anchors resolving to the exact same polygon (IoU > 0.85)
        merged_into_existing = False
        for existing in readings:
            if (
                abs(existing.excavation_level_dmd - anchor.excavation_level_dmd)
                <= LEVEL_MERGE_TOLERANCE_M
                and _polygon_iou(chosen_pts, existing.box.points) > SAME_SLAB_MERGE_IOU
            ):
                existing.extra_pin_anchors.append(
                    NormalizedPoint(x=anchor.x_ratio, y=anchor.y_ratio)
                )
                merged_into_existing = True
                break
        if merged_into_existing:
            continue

        box = DetectedInteriorBox(
            box_id=f"zone-{len(readings) + 1:02d}",
            points=chosen_pts,
            centroid=compute_polygon_centroid(chosen_pts),
            normalized_area=area,
            solidity=sol,
            bbox=bbox,
        )
        readings.append(
            BoxLevelReading(
                box=box,
                raw_elevation_m=anchor.raw_elevation_m,
                excavation_level_dmd=anchor.excavation_level_dmd,
                datum_offset_m=anchor.datum_offset_m,
                raw_text=anchor.raw_text,
                source_tag=anchor.source_tag,
                detection_source=anchor.detection_source,
                confidence=anchor.confidence,
                explicit_dmd=anchor.explicit_dmd,
                anchor=NormalizedPoint(x=anchor.x_ratio, y=anchor.y_ratio),
            )
        )

    # Case 1 Multi-Zone Leader Propagation: Assign unassigned pure planar faces pointed to by CAD
    # LEADER / MLEADER / pointer LINEs near any anchor (even when the anchor also matched its own face)
    readings = _propagate_leader_pointed_companion_faces(
        anchors=anchors,
        candidates=active_candidates,
        readings=readings,
        used_candidate_ids=used_candidate_ids,
        pointer_vectors=pointer_vectors,
        shoring_hull=interior_poly,
        tag_bboxes=tag_bboxes,
        assigned_cand=assigned_cand,
    )

    # Step 1B: Merge edge-adjacent same-elevation polygons into continuous L-shaped / stepped slabs
    readings = _merge_adjacent_same_level_readings(
        readings=readings,
        all_anchors=anchors,
        shoring_hull=interior_poly,
    )

    unnumbered_discarded = max(0, len(candidates) - len(used_candidate_ids))
    return readings, unnumbered_discarded


# ---------------------------------------------------------------------------
# Rule 3: Exact Value-Equivalence Grouping & 24-Color Extensible Palette
# ---------------------------------------------------------------------------


def group_zones_by_elevation(
    readings: list[BoxLevelReading],
    tolerance_m: Decimal = LEVEL_MERGE_TOLERANCE_M,
) -> list[GroupedLevelBucket]:
    """Rule 3: Group all zones sharing identical elevation (±0.01 m) & assign 24 unique colors."""
    if not readings:
        return []

    exact_groups: dict[Decimal, list[BoxLevelReading]] = {}
    for r in readings:
        q_dmd = quantize_m(r.excavation_level_dmd)
        exact_groups.setdefault(q_dmd, []).append(r)

    sorted_keys = sorted(exact_groups.keys(), reverse=True)
    merged: list[tuple[Decimal, list[Decimal], list[BoxLevelReading]]] = []

    for key in sorted_keys:
        items = exact_groups[key]
        if merged and abs(merged[-1][0] - key) <= tolerance_m:
            _rep, member_keys, member_items = merged[-1]
            member_keys.append(key)
            member_items.extend(items)
            best_elev = max(member_keys, key=lambda k: (len(exact_groups[k]), k))
            merged[-1] = (best_elev, member_keys, member_items)
        else:
            merged.append((key, [key], list(items)))

    buckets: list[GroupedLevelBucket] = []
    for idx, (canonical_dmd, _keys, group_readings) in enumerate(merged):
        level_id = f"Level {idx + 1:02d}"
        color_hex = CONDITION1_PALETTE[idx % len(CONDITION1_PALETTE)]
        # Prefer a reading that carries both local & DMD values so the whole bucket preserves dual-datum info
        primary = next(
            (
                r
                for r in group_readings
                if abs(quantize_m(r.excavation_level_dmd) - quantize_m(r.raw_elevation_m)) >= Decimal("0.01")
            ),
            group_readings[0],
        )
        bucket_raw = quantize_m(primary.raw_elevation_m)
        bucket_offset = (
            quantize_m(canonical_dmd - bucket_raw)
            if abs(canonical_dmd - bucket_raw) >= Decimal("0.01")
            else quantize_m(primary.datum_offset_m)
        )
        buckets.append(
            GroupedLevelBucket(
                level_id=level_id,
                excavation_level_dmd=canonical_dmd,
                raw_elevation_m=bucket_raw,
                datum_offset_m=bucket_offset,
                color_hex=color_hex,
                readings=group_readings,
            )
        )
    return buckets


# Backward-compatible alias
group_polygons_by_level = group_zones_by_elevation


def materialize_condition1_result(
    *,
    readings: list[BoxLevelReading],
    poly_result: VectorPolygonizeResult,
    content: DrawingDocumentContent,
    plot_width_px: int,
    plot_height_px: int,
    natural_water_level_dmd: Decimal | None,
    crop_box: PlotCropBox | None,
    site_parameters: SiteParametersConfig | None,
    datum_status: DatumStatus,
    datum_offset: Decimal,
    datum_rule_summary: str,
    warnings: list[str],
    unnumbered_discarded: int,
    formula_summary: str | None = None,
    anchors_count: int = 0,
    preserve_lowest_confidence: bool = False,
) -> Condition1BoxGroupingResult:
    """Shared Condition 1 Stage D output builder (reused identically by 1.1 and 1.2).

    Groups readings within `±0.01 m` Decimal tolerance, calibrates real-world `m²`/`m` dimensions
    (honoring Stage 1A `plot_area_sqm`), builds `UniqueLevel[]`/`PlotZone[]`/`LevelPin[]`,
    resolves parent-child polygon nesting subtraction (`outer.difference(inner)`), computes
    collision-free callout pills, and attaches net area metrics to every level.
    """
    buckets = group_zones_by_elevation(readings, tolerance_m=LEVEL_MERGE_TOLERANCE_M)

    # Calibrate real-world viewport meters (honoring Stage 1A plot_area_sqm when configured)
    active_crop = crop_box or PlotCropBox()
    crop_w_ratio = Decimal(str(max(active_crop.x_max - active_crop.x_min, 0.02)))
    crop_h_ratio = Decimal(str(max(active_crop.y_max - active_crop.y_min, 0.02)))
    dxf_dims_m = poly_result.dxf_dims_m
    page_w_pt = poly_result.page_w_pt
    page_h_pt = poly_result.page_h_pt
    vector_outer_perimeter = poly_result.outer_perimeter

    if dxf_dims_m is not None:
        page_width_m = dxf_dims_m[0] * crop_w_ratio
        page_height_m = dxf_dims_m[1] * crop_h_ratio
    else:
        full_width_m = Decimal(str(page_w_pt)) * PDF_POINT_TO_METERS * Decimal(str(content.drawing_scale))
        full_height_m = Decimal(str(page_h_pt)) * PDF_POINT_TO_METERS * Decimal(str(content.drawing_scale))
        page_width_m = full_width_m * crop_w_ratio
        page_height_m = full_height_m * crop_h_ratio

    target_area = site_parameters.plot_area_sqm if site_parameters else None
    if target_area is not None and target_area > Decimal("0") and readings:
        union_geom = None
        for r in readings:
            p = _build_shapely_polygon(r.box.points)
            if p is not None:
                union_geom = p if union_geom is None else union_geom.union(p)
        ref_norm_area = (
            float(union_geom.area)
            if union_geom is not None and union_geom.area > 1e-6
            else (float(vector_outer_perimeter.area) if vector_outer_perimeter is not None else 0.50)
        )
        raw_footprint_sqm = max(ref_norm_area * float(page_width_m * page_height_m), 1e-6)
        linear_scale = Decimal(str(math.sqrt(float(target_area) / raw_footprint_sqm)))
        page_width_m = page_width_m * linear_scale
        page_height_m = page_height_m * linear_scale

    # Materialize UniqueLevel[], PlotZone[], LevelPin[], and ExtractedCallout[]
    levels: list[UniqueLevel] = []
    zones: list[PlotZone] = []
    pins: list[LevelPin] = []
    callouts: list[ExtractedCallout] = []

    zone_seq = 0
    pin_seq = 0
    for bucket in buckets:
        bucket_pin_ids: list[str] = []
        unique_tags: list[str] = []

        for r in bucket.readings:
            zone_seq += 1
            zone_id = f"Z-{zone_seq:02d}"

            if r.source_tag and r.source_tag not in unique_tags:
                unique_tags.append(r.source_tag)

            raw_area_sqm, perimeter_m = compute_polygon_area_and_perimeter_m(
                points=r.box.points,
                page_width_m=page_width_m,
                page_height_m=page_height_m,
            )
            pixel_points = [
                PixelPoint(
                    x=round(pt.x * max(plot_width_px, 1), 2),
                    y=round(pt.y * max(plot_height_px, 1), 2),
                )
                for pt in r.box.points
            ]

            zone_raw_elev = (
                quantize_m(r.raw_elevation_m)
                if abs(bucket.excavation_level_dmd - quantize_m(r.raw_elevation_m)) >= Decimal("0.01")
                else bucket.raw_elevation_m
            )
            zone_offset = (
                quantize_m(bucket.excavation_level_dmd - zone_raw_elev)
                if abs(bucket.excavation_level_dmd - zone_raw_elev) >= Decimal("0.01")
                else bucket.datum_offset_m
            )

            zones.append(
                PlotZone(
                    zone_id=zone_id,
                    level_id=bucket.level_id,
                    source_tag=r.source_tag[:120],
                    excavation_level_dmd=bucket.excavation_level_dmd,
                    raw_elevation_m=zone_raw_elev,
                    datum_offset_m=zone_offset,
                    detection_source=r.detection_source,
                    x_ratio=round(r.box.centroid.x, 4),
                    y_ratio=round(r.box.centroid.y, 4),
                    color_hex=bucket.color_hex,
                    points=r.box.points,
                    pixel_points=pixel_points,
                    label_anchor=r.box.centroid,
                    raw_area_sqm=raw_area_sqm,
                    area_sqm=raw_area_sqm,
                    perimeter_m=perimeter_m,
                    parent_zone_id=None,
                    nesting_depth=0,
                    z_index=zone_seq - 1,
                )
            )

            all_pin_pts = [r.box.centroid, *r.extra_pin_anchors]
            for pin_pt in all_pin_pts:
                pin_seq += 1
                pin_id = f"P-{pin_seq:02d}"
                bucket_pin_ids.append(pin_id)
                pins.append(
                    LevelPin(
                        pin_id=pin_id,
                        level_id=bucket.level_id,
                        raw_elevation_m=r.raw_elevation_m,
                        excavation_level_dmd=bucket.excavation_level_dmd,
                        raw_text=r.raw_text[:120],
                        x_ratio=round(pin_pt.x, 4),
                        y_ratio=round(pin_pt.y, 4),
                        detection_source=r.detection_source,
                        confidence=r.confidence,
                        zone_id=zone_id,
                    )
                )

            audit_str = (
                f"Region {r.box.box_id}: Raw ({r.raw_elevation_m:+.2f}) + Offset ({r.datum_offset_m:+.2f}) "
                f"= {bucket.excavation_level_dmd:+.2f} m DMD"
                if r.datum_offset_m != Decimal("0.00")
                else f"Region {r.box.box_id}: {bucket.excavation_level_dmd:+.2f} m DMD ({r.detection_source})"
            )
            callouts.append(
                ExtractedCallout(
                    source_tag=r.source_tag,
                    condition_used=DrawingExtractionMode.DIRECT_EXCAVATION,
                    excavation_level_dmd=bucket.excavation_level_dmd,
                    anchor=r.box.centroid,
                    raw_elevation_m=r.raw_elevation_m,
                    datum_offset_m=r.datum_offset_m,
                    detection_source=r.detection_source,
                    raw_text=r.raw_text,
                    explicit_dmd=r.explicit_dmd,
                    confidence=r.confidence,
                    needs_review=(
                        r.confidence != ConfidenceLevel.HIGH
                        or datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET
                    ),
                    formula_audit=audit_str,
                )
            )

        primary_r = bucket.readings[0]
        drawdown = compute_required_drawdown_m(natural_water_level_dmd, bucket.excavation_level_dmd)
        tag_summary = ", ".join(unique_tags)[:160] or f"Grouped Zones ({len(bucket.readings)})"
        # Condition 1.2 preserves LOW/MEDIUM confidence flags across zones; Condition 1.1 matches
        # baseline 06719ad (`primary_r.confidence`).
        if preserve_lowest_confidence:
            level_conf = (
                ConfidenceLevel.LOW
                if any(r.confidence == ConfidenceLevel.LOW for r in bucket.readings)
                else ConfidenceLevel.MEDIUM
                if any(r.confidence == ConfidenceLevel.MEDIUM for r in bucket.readings)
                else primary_r.confidence
            )
            needs_rev = (
                natural_water_level_dmd is None
                or datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET
                or level_conf == ConfidenceLevel.LOW
            )
        else:
            level_conf = primary_r.confidence
            needs_rev = (
                natural_water_level_dmd is None
                or datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET
            )
        levels.append(
            UniqueLevel(
                level_id=bucket.level_id,
                excavation_level_dmd=bucket.excavation_level_dmd,
                raw_elevation_m=bucket.raw_elevation_m,
                datum_offset_m=bucket.datum_offset_m,
                source_member_tag=tag_summary,
                required_drawdown_m=drawdown,
                color_hex=bucket.color_hex,
                x_ratio=round(primary_r.box.centroid.x, 4),
                y_ratio=round(primary_r.box.centroid.y, 4),
                detection_source=primary_r.detection_source,
                pin_ids=bucket_pin_ids,
                zone_ids=[],
                zones_count=0,
                net_area_sqm=Decimal("0.00"),
                confidence=level_conf,
                needs_review=needs_rev,
                formula_audit=(
                    f"Grouped {len(bucket.readings)} structural zone(s) at {bucket.excavation_level_dmd:+.2f} m DMD "
                    f"(Raw {bucket.raw_elevation_m:+.2f}, Offset {bucket.datum_offset_m:+.2f})"
                ),
            )
        )

    # Rule 2/4: Depth-ordered nesting subtraction + adaptive inside/perimeter collision-free labels
    resolved_zones = resolve_polygon_nesting_and_net_areas(zones)
    resolved_zones = compute_collision_free_labels(resolved_zones, force_recompute=True)
    enriched_levels = attach_zone_metrics_to_levels(levels, resolved_zones)

    resolved_summary = formula_summary or (
        f"Condition 1 (Vector-Polygonize + Smallest Enclosing Containment): Extracted {anchors_count} "
        f"elevation anchor(s), reconstructed {poly_result.vector_polygons_count} vector CAD polygon(s), "
        f"and grouped {len(resolved_zones)} zone(s) into {len(enriched_levels)} unique level(s)."
    )

    return Condition1BoxGroupingResult(
        buckets=buckets,
        levels=enriched_levels,
        zones=resolved_zones,
        pins=pins,
        callouts=callouts,
        datum_status=datum_status,
        datum_offset_m=datum_offset,
        datum_rule_summary=datum_rule_summary,
        formula_summary=resolved_summary,
        warnings=warnings,
        total_interior_boxes_detected=len(poly_result.candidates),
        unnumbered_boxes_discarded=unnumbered_discarded,
        vector_polygons_reconstructed=poly_result.vector_polygons_count,
    )


def run_condition1_box_first_pipeline(
    primary_drawing_path: Path | None,
    plot_image_path: Path | None,
    content: DrawingDocumentContent,
    plot_width_px: int,
    plot_height_px: int,
    natural_water_level_dmd: Decimal | None,
    crop_box: PlotCropBox | None = None,
    sheet_notes_text: str | None = None,
    site_parameters: SiteParametersConfig | None = None,
    skip_box_ocr: bool = False,
) -> Condition1BoxGroupingResult:
    """Execute the Universal 4-Stage Condition 1.1 Pipeline (Stages A -> B -> C -> D)."""
    active_drawing_path = primary_drawing_path
    dwg_bridge_warnings: list[str] = []
    is_raw_dwg = False
    if primary_drawing_path is not None and primary_drawing_path.suffix.lower() == ".dwg":
        conv = convert_dwg_to_working_dxf(primary_drawing_path)
        if conv.success and conv.working_dxf_path is not None:
            active_drawing_path = conv.working_dxf_path
            is_raw_dwg = False
        else:
            is_raw_dwg = True
            dwg_bridge_warnings.append(conv.warning_message or DWG_CONVERTER_MISSING_WARNING)

    plot_bgr: np.ndarray | None = None
    if not is_raw_dwg and plot_image_path is not None and plot_image_path.exists():
        plot_bgr = cv2.imread(str(plot_image_path), cv2.IMREAD_COLOR)

    # Stage B (Vector Pass): Run PyMuPDF `get_drawings()` / `ezdxf` + Shapely `polygonize()` once
    vector_stage = extract_vector_stage_only(
        primary_drawing_path=active_drawing_path,
        crop_box=crop_box,
    )

    # Stage A: Number-First anchor & unique level discovery (Channels A + B + C)
    (
        anchors,
        tag_bboxes,
        datum_status,
        datum_offset,
        datum_rule_summary,
        warnings,
    ) = extract_universal_elevation_anchors(
        content=content,
        plot_bgr=plot_bgr,
        drawing_primitives_count=vector_stage.drawing_primitives_count,
        sheet_notes_text=sheet_notes_text,
        site_parameters=site_parameters,
        skip_tile_ocr=skip_box_ocr or is_raw_dwg,
        cad_path=active_drawing_path if not is_raw_dwg else None,
        crop_box=crop_box,
    )
    if dwg_bridge_warnings:
        warnings = [*dwg_bridge_warnings, *warnings]

    # Stage B (Finalize): Merge erased-text OpenCV contours, lock shoring hull, partition planar faces & hard-clip
    poly_result = merge_raster_contours_into_candidates(
        vector_result=vector_stage,
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes,
        anchor_points=[(a.x_ratio, a.y_ratio) for a in anchors],
    )

    # Stage B.5 (Plan 2): Snap exterior/edge CAD LEADER, MLEADER & pointer-LINE callouts to arrowhead tips
    pointer_vectors: list[DxfPointerVector] = []
    if not is_raw_dwg and active_drawing_path is not None and active_drawing_path.suffix.lower() in {".dxf", ".dwg"}:
        pointer_vectors = extract_dxf_pointer_vectors(active_drawing_path, crop_box=crop_box)
        if pointer_vectors:
            anchors, _snapped_leaders = resolve_leader_tip_anchors(
                anchors=anchors,
                pointer_vectors=pointer_vectors,
                candidates=poly_result.candidates,
                shoring_hull=poly_result.outer_perimeter,
                tag_bboxes=tag_bboxes,
            )

    # Stage C: Smallest enclosing CAD polygon containment (`Point.within(Polygon)`) + leader/bbox recovery
    readings, unnumbered_discarded = assign_anchors_to_smallest_enclosing_polygons(
        anchors=anchors,
        poly_result=poly_result,
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes,
        pointer_vectors=pointer_vectors,
    )

    return materialize_condition1_result(
        readings=readings,
        poly_result=poly_result,
        content=content,
        plot_width_px=plot_width_px,
        plot_height_px=plot_height_px,
        natural_water_level_dmd=natural_water_level_dmd,
        crop_box=crop_box,
        site_parameters=site_parameters,
        datum_status=datum_status,
        datum_offset=datum_offset,
        datum_rule_summary=datum_rule_summary,
        warnings=warnings,
        unnumbered_discarded=unnumbered_discarded,
        anchors_count=len(anchors),
    )

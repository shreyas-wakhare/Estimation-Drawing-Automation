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
import os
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
    HybridLevelDetection,
    _get_rapid_ocr,
    _run_gemini_vision_on_tile,
    _run_rapidocr_on_array,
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


def _suppress_spatial_local_dmd_twins(
    detections: list[HybridLevelDetection],
    datum_offset: Decimal,
    max_distance: float = 0.075,
    offset_tolerance: Decimal = Decimal("0.05"),
) -> list[HybridLevelDetection]:
    """Self-calibrating 2D spatial twin fusion (<= 6.5% Euclidean distance).

    Priority:
    1. Use configured non-zero `datum_offset` (from Stage 1A `site_parameters` / sheet datum).
    2. Otherwise infer the dominant `DMD - Local` offset dynamically as the median `Decimal`
       difference across nearby `(non-DMD, explicit-DMD)` pairs within 6.5% Euclidean distance
       (and already-fused equation pairs) when >= 2 consistent pairs agree within `±0.05 m`.

    Transfers `A_local.raw_elevation_m` onto `A_dmd.local_reference_m` and suppresses `A_local`
    so only ONE unified anchor (`Local = DMD`) survives per physical excavation callout.
    """
    if len(detections) < 2:
        return detections

    dmd_indices = [i for i, d in enumerate(detections) if d.explicit_dmd]
    local_indices = [i for i, d in enumerate(detections) if not d.explicit_dmd]
    if not dmd_indices or not local_indices:
        return detections

    active_offset: Decimal | None = datum_offset if datum_offset != Decimal("0.00") else None
    if active_offset is None:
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
        active_offset = _infer_consensus_median_offset(
            inferred_diffs,
            agreement_tol=offset_tolerance,
            min_consistent_pairs=2,
        )

    if active_offset is None or abs(active_offset) < Decimal("0.05"):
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
            projected_dmd = quantize_m(dl.raw_elevation_m + active_offset)
            if abs(projected_dmd - dd.raw_elevation_m) <= offset_tolerance and dist < best_dist:
                best_dist = dist
                best_di = di
        if best_di >= 0:
            dd = detections[best_di]
            if dd.local_reference_m is None:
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

    # Channel B: Shading-invariant luminance-flattened 3×3 tile OCR
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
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

    # Spatial Local-vs-DMD twin suppression (<= 4.5% distance): fuse split pairs into ONE anchor
    # while preserving the local elevation on `local_reference_m` for dual-datum display!
    merged = _suppress_spatial_local_dmd_twins(merged, datum_offset=datum_offset)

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
            if det.local_reference_m is not None and abs(elev_dmd - det.local_reference_m) >= Decimal("0.01"):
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
    """Return indices of all anchors inside `poly` whose `elevation_dmd` differs by > 0.01 m."""
    cur_elev = all_anchors[current_idx].excavation_level_dmd
    poly_buf = poly.buffer(1e-4)
    diff_indices: list[int] = []
    for j, other in enumerate(all_anchors):
        if j == current_idx:
            continue
        if abs(other.excavation_level_dmd - cur_elev) <= LEVEL_MERGE_TOLERANCE_M:
            continue
        if poly_buf.contains(ShapelyPoint(other.x_ratio, other.y_ratio)):
            diff_indices.append(j)
    return diff_indices


def _is_text_tag_wrapper(
    cand: CandidateCadPolygon,
    anchor: ElevationAnchor,
    tag_bboxes: list[tuple[float, float, float, float]],
) -> bool:
    """Return True if a tiny candidate polygon merely wraps the text annotation label box."""
    if cand.normalized_area >= 0.0035:
        return False
    cx0, cy0, cx1, cy1 = cand.bbox
    cw, ch = cx1 - cx0, cy1 - cy0
    for bx0, by0, bx1, by1 in tag_bboxes:
        if not (bx0 - 0.005 <= anchor.x_ratio <= bx1 + 0.005 and by0 - 0.005 <= anchor.y_ratio <= by1 + 0.005):
            continue
        tw = max(bx1 - bx0, 1e-4)
        th = max(by1 - by0, 1e-4)
        if cw <= tw * 1.85 and ch <= th * 2.30:
            return True
    return False


def _pick_smallest_candidate(matches: list[CandidateCadPolygon]) -> CandidateCadPolygon:
    """Select smallest enclosing polygon, preferring Vector CAD over Raster on <= 5% area ties."""
    min_area = min(c.normalized_area for c in matches)
    near_best = [c for c in matches if c.normalized_area <= min_area * 1.05]
    source_rank = {"VECTOR_DXF": 0, "VECTOR_PDF": 1, "RASTER_CONTOUR": 2}
    return min(near_best, key=lambda c: (source_rank.get(c.source, 3), c.normalized_area))


def assign_anchors_to_smallest_enclosing_polygons(
    anchors: list[ElevationAnchor],
    poly_result: VectorPolygonizeResult,
    plot_bgr: np.ndarray | None,
    tag_bboxes: list[tuple[float, float, float, float]],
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

    # Pre-index enclosing candidates per anchor via fast bbox + Shapely buffer containment
    enclosing_by_anchor: list[list[CandidateCadPolygon]] = []
    for anchor in anchors:
        ax, ay = anchor.x_ratio, anchor.y_ratio
        pt = ShapelyPoint(ax, ay)
        hits: list[CandidateCadPolygon] = []
        for cand in candidates:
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
        pure_assigned[idx] = _pick_smallest_candidate(pool)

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
            assigned_cand[idx] = _pick_smallest_candidate(pool)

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

    for idx, anchor in enumerate(anchors):
        anchor_pt = ShapelyPoint(anchor.x_ratio, anchor.y_ratio)
        chosen_pts: list[NormalizedPoint] | None = None

        matched = assigned_cand.get(idx)
        if matched is not None:
            used_candidate_ids.add(matched.poly_id)
            chosen_pts = matched.points
        else:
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

        # Clip cleanly inside closed outer structural perimeter if anchor lies inside it
        if interior_poly is not None and interior_poly.buffer(0.01).contains(anchor_pt):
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
    """Execute the Universal 4-Stage Condition 1 Pipeline (Stages A -> B -> C -> D)."""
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

    # Stage B (Finalize): Merge erased-text OpenCV supplementary contours & deduplicate candidates
    poly_result = merge_raster_contours_into_candidates(
        vector_result=vector_stage,
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes,
    )

    # Stage C: Smallest enclosing CAD polygon containment (`Point.within(Polygon)`) + fallback
    readings, unnumbered_discarded = assign_anchors_to_smallest_enclosing_polygons(
        anchors=anchors,
        poly_result=poly_result,
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes,
    )

    # Stage D: Exact ±0.01 m value-equivalence grouping & 24-color palette assignment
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
                confidence=primary_r.confidence,
                needs_review=(
                    natural_water_level_dmd is None
                    or datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET
                ),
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

    formula_summary = (
        f"Condition 1 (Vector-Polygonize + Smallest Enclosing Containment): Extracted {len(anchors)} "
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
        formula_summary=formula_summary,
        warnings=warnings,
        total_interior_boxes_detected=len(poly_result.candidates),
        unnumbered_boxes_discarded=unnumbered_discarded,
        vector_polygons_reconstructed=poly_result.vector_polygons_count,
    )

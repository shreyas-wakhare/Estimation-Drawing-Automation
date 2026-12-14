"""Universal CAD Vector Polygonizer (Stage B for Condition 1).

Reconstructs exact closed CAD boundary polygons in normalized `[0, 1] x [0, 1]`
cropped plot coordinates from:
1. Vector PDFs (`PyMuPDF` `page.get_drawings()` `'l'`, `'re'`, `'qu'` primitives)
   with SHX text-stroke filtering (`length < 0.004`), angle-independent collinear
   dash-chain bridging, endpoint extension (`min(0.010, 0.45 * length)`),
   `unary_union` -> `shapely.snap(..., tolerance=1e-4)` -> `shapely.ops.polygonize()`.
2. Native `.dxf` / converted `.dwg` (`ezdxf`) closed `LWPOLYLINE`/`POLYLINE`
   entities plus bridged `LINE`/open-polyline networks via `shapely.ops.polygonize()`.
3. Raster / scanned PDFs (and supplementary OpenCV contours) from `plot_base.png`
   after erasing text bounding boxes and applying directional morphological
   closing (`7x3` + `3x7` + `5x5`) + `cv2.approxPolyDP(0.004 * arcLength)`.

100% image-independent: zero hardcoded coordinates, filenames, or color rules.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from shapely import concave_hull as shapely_concave_hull, snap as shapely_snap
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPoint,
    MultiPolygon,
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
)
from shapely.ops import polygonize, unary_union

from app.domains.drawing_extraction.base import quantize_m
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.zone_detector import compute_polygon_centroid
from app.schemas.canonical import NormalizedPoint, PlotCropBox

# Stage B universal geometry parameters (in cropped-plot width units)
MIN_STRUCTURAL_SEG_LEN = 0.004    # Filter tiny SHX glyph & hatch strokes (< 0.4% plot width)
DASH_EXT_RATIO = 0.010            # Endpoint extension in plot-width units to close CAD corner dash gaps
DASH_EXT_LEN_CAP = 0.45           # Never extend more than 45% of a segment's own length
COLLINEAR_ANGLE_BIN_DEG = 1.5     # Angle tolerance for arbitrary-angle dash chaining
COLLINEAR_OFFSET_TOL = 0.0020     # Perpendicular distance tolerance (never merges double-line walls)
COLLINEAR_MAX_GAP = 0.014         # Maximum single dash gap bridged along a collinear edge
SNAP_TOLERANCE = 1e-4             # Shapely snap tolerance before polygonize()
MAX_POLYGONIZE_SEGMENTS = 9000    # Safety cap to keep unary_union < 1s on ultra-dense CAD sheets

# Strut / bracing / waler double-line detection & trim repair (isotropic plot-width units)
STRUT_MIN_LENGTH = 0.10           # Struts span >= 10% of the plot width
STRUT_MAX_PAIR_GAP = 0.016        # Member width separating the two parallel lines
STRUT_MAX_ANGLE_DEG = 2.0         # Near-parallel tolerance
STRUT_MIN_OVERLAP_RATIO = 0.60    # Required longitudinal overlap of the two lines
HACHURE_MAX_LEN = 0.025           # Short slope-batter hachure tick max length
HACHURE_MAX_PITCH = 0.0032        # Perpendicular spacing between adjacent hachure ticks
HACHURE_MIN_CLUSTER = 5           # Minimum parallel bars forming a slope hachure comb
DANGLING_COLLINEAR_MAX_GAP = 0.032  # Repair strut-trimmed / symbol-trimmed collinear wall breaks
STRUT_CORNER_MAX_EXT = 0.045      # Max forward ray extension to close a strut-truncated corner

MIN_CANDIDATE_AREA = 0.0004       # 0.04% minimum valid pit/footing polygon area
MAX_CANDIDATE_AREA = 0.55         # 55% maximum interior candidate polygon area
OUTER_FRAME_AREA_CUTOFF = 0.65    # Giant outer page / title-block frames excluded from candidates
SHORING_HULL_MIN_AREA = 0.15      # Minimum cropped-plot area ratio for shoring interior perimeter hull
SHORING_HULL_MAX_AREA = 0.985     # Maximum cropped-plot area ratio (supports full-bleed plot-only DXFs)
MIN_CLIP_RETENTION_RATIO = 0.35   # Discard stray slivers retaining < 35% area inside shoring hull
MIN_SLIVER_COMPACTNESS = 0.045    # Isoperimetric 4*pi*A/P^2 cutoff (rejects razor-thin triangular slivers)
MAX_SLIVER_ASPECT = 18.0          # Reject hairline wall gaps & ground-anchor slivers
MIN_SLIVER_THICKNESS = 0.004      # Minimum minor dimension of a valid excavation zone
DEDUPE_IOU_THRESHOLD = 0.90       # Deduplicate near-identical vector/raster polygons
RASTER_WORK_WIDTH_PX = 1200       # Fast high-precision contour grid width
APPROX_POLY_EPS = 0.004           # Crisp polygon approximation preserving rotated/L-shapes

# Universal non-structural CAD layer hygiene regex (100% drawing-independent;
# note `\bsec(?![a-z])` excludes section cuts while PRESERVING shoring `SECANT` pile walls!)
_NON_STRUCTURAL_LAYER_RE = re.compile(
    r"(?:grid|axis|dim|dimension|text|txt|anno|note|label|hatch|patt|fill|"
    r"well|\bdw[\-_]?|deepwell|title|border|frame|sheet|viewport|vport|"
    r"defpoints|center|\bcl\b|phantom|section|\bsec(?![a-z])|detail|"
    r"north|legend|table|schedule|stamp|logo|anchor|tie[\-_]?back|strand|"
    r"tag|leader|callout|refer|door|furn|tree|landscape|road|"
    r"util|serv|mep|elec|water|drain|sewer|storm|pipe|cable|duct|"
    r"pave|kerb|curb|plot|limit|setback|temp|\baid\b|symbol|mark|spot|datum|bench|"
    r"strut|brac(?:e|ing)|waler|wale|raker|beam)",
    re.IGNORECASE,
)

# Non-structural CAD linetypes (keeps CONTINUOUS, BYLAYER, DASHED, HIDDEN, DASHDOT!)
_NON_STRUCTURAL_LINETYPES: frozenset[str] = frozenset(
    {
        "CENTER",
        "CENTER2",
        "CENTERX2",
        "PHANTOM",
        "PHANTOM2",
        "PHANTOMX2",
        "DOT",
        "DOT2",
        "DOTX2",
        "DIVIDE",
        "DIVIDE2",
    }
)


def _is_structural_boundary_entity(
    entity: Any,
    layer_linetypes: dict[str, str] | None = None,
) -> bool:
    """Return True if a DXF geometric entity belongs to a structural boundary layer/linetype.

    Strips AutoCAD XREF filename prefixes (`XREF_NAME$0$LAYER` -> `LAYER`) before matching so
    XREF filenames containing words like `DETAIL`, `SHEET`, `PLOT`, or `SECTION` never discard
    genuine structural layers, while filtering grids, dimensions, utilities, text/notes, hatches,
    deepwells, title/borders, centerlines, and exterior tie-back anchor layers.
    """
    layer_name = str(getattr(entity.dxf, "layer", "0") or "0").strip()
    # Strip AutoCAD XREF filename prefix (e.g., "41-1436-SHORING LAYOUT & DETAIL$0$ST-LEVEL" -> "ST-LEVEL")
    base_layer = layer_name.split("$")[-1].strip() or layer_name
    if _NON_STRUCTURAL_LAYER_RE.search(base_layer):
        return False

    raw_lt = str(getattr(entity.dxf, "linetype", "BYLAYER") or "BYLAYER").strip().upper()
    if raw_lt in {"BYLAYER", "BYBLOCK", ""} and layer_linetypes:
        raw_lt = layer_linetypes.get(layer_name.lower(), "CONTINUOUS").upper()
    # Strip AutoCAD xref prefix (e.g., "XREF$0$CENTER" -> "CENTER")
    base_lt = raw_lt.split("$")[-1].strip()
    if base_lt in _NON_STRUCTURAL_LINETYPES:
        return False
    return True

CandidateSource = Literal["VECTOR_PDF", "VECTOR_DXF", "RASTER_CONTOUR"]


@dataclass
class CandidateCadPolygon:
    """Single closed candidate structural polygon in normalized [0..1] cropped plot space."""

    poly_id: str
    shapely_poly: ShapelyPolygon
    points: list[NormalizedPoint]
    centroid: NormalizedPoint
    normalized_area: float
    solidity: float
    bbox: tuple[float, float, float, float]
    source: CandidateSource


@dataclass
class VectorPolygonizeResult:
    """Complete Stage B output from vector PDF, DXF, and supplementary raster contours."""

    candidates: list[CandidateCadPolygon]
    outer_perimeter: ShapelyPolygon | None
    dxf_dims_m: tuple[Decimal, Decimal] | None
    page_w_pt: float
    page_h_pt: float
    drawing_primitives_count: int
    vector_segments_extracted: int
    vector_polygons_count: int
    raster_polygons_count: int
    shoring_pile_hull: ShapelyPolygon | None = None
    outer_candidates: list[ShapelyPolygon] = field(default_factory=list)
    structural_iso_segments: list[tuple[float, float, float, float]] = field(default_factory=list)
    aspect_h_over_w: float = 1.0
    vector_source: CandidateSource = "VECTOR_DXF"
    planar_faces_count: int = 0


def _is_full_crop(crop: PlotCropBox | None) -> bool:
    if crop is None:
        return True
    return (
        crop.x_min <= 0.001
        and crop.y_min <= 0.001
        and crop.x_max >= 0.999
        and crop.y_max >= 0.999
    )


def _clean_shapely_polygon(poly: ShapelyPolygon) -> ShapelyPolygon | None:
    if poly is None or poly.is_empty:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area, default=None)
    if poly is None or poly.is_empty or not isinstance(poly, ShapelyPolygon):
        return None
    return poly


def _shapely_to_norm_points(poly: ShapelyPolygon) -> list[NormalizedPoint]:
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


def _is_valid_structural_polygon(poly: ShapelyPolygon) -> tuple[bool, float, float]:
    """Validate candidate polygon area, solidity, and non-sliver geometry."""
    area = float(poly.area)
    if not (MIN_CANDIDATE_AREA <= area <= MAX_CANDIDATE_AREA):
        return False, area, 0.0

    hull_area = max(float(poly.convex_hull.area), 1e-9)
    solidity = area / hull_area
    if solidity < 0.35:
        return False, area, solidity

    # Reject razor-thin triangular/needle slivers via isoperimetric compactness (4*pi*A / P^2)
    perimeter = float(poly.length)
    compactness = (4.0 * math.pi * area) / max(perimeter * perimeter, 1e-12)
    if compactness < MIN_SLIVER_COMPACTNESS:
        return False, area, solidity

    # Reject thin slivers (e.g., double-line wall cavities or exterior ground anchors)
    try:
        mrr = poly.minimum_rotated_rectangle
        mrr_coords = list(mrr.exterior.coords)
        if len(mrr_coords) >= 4:
            e1 = math.hypot(
                mrr_coords[1][0] - mrr_coords[0][0],
                mrr_coords[1][1] - mrr_coords[0][1],
            )
            e2 = math.hypot(
                mrr_coords[2][0] - mrr_coords[1][0],
                mrr_coords[2][1] - mrr_coords[1][1],
            )
            minor_dim = min(e1, e2)
            major_dim = max(e1, e2)
            if minor_dim < MIN_SLIVER_THICKNESS:
                return False, area, solidity
            if major_dim / max(minor_dim, 1e-6) > MAX_SLIVER_ASPECT:
                return False, area, solidity
    except Exception:  # noqa: BLE001
        pass

    # Reject giant frame touching >= 3 full outer sheet borders
    min_x, min_y, max_x, max_y = poly.bounds
    if area > OUTER_FRAME_AREA_CUTOFF:
        return False, area, solidity
    if (max_x - min_x) > 0.96 and (max_y - min_y) > 0.96:
        return False, area, solidity

    return True, area, solidity


def _make_candidate(
    poly: ShapelyPolygon,
    poly_id: str,
    source: CandidateSource,
) -> CandidateCadPolygon | None:
    cleaned = _clean_shapely_polygon(poly)
    if cleaned is None:
        return None
    # Simplify tiny collinear vertices without altering rotated/L-shaped corners
    simplified = cleaned.simplify(0.0005, preserve_topology=True)
    if isinstance(simplified, ShapelyPolygon) and simplified.is_valid and not simplified.is_empty:
        cleaned = simplified

    ok, area, solidity = _is_valid_structural_polygon(cleaned)
    if not ok:
        return None
    pts = _shapely_to_norm_points(cleaned)
    if len(pts) < 3:
        return None
    return CandidateCadPolygon(
        poly_id=poly_id,
        shapely_poly=cleaned,
        points=pts,
        centroid=compute_polygon_centroid(pts),
        normalized_area=area,
        solidity=solidity,
        bbox=cleaned.bounds,
        source=source,
    )


def _merge_collinear_dashed_segments(
    segments: list[tuple[float, float, float, float]],
    angle_tol_deg: float = COLLINEAR_ANGLE_BIN_DEG,
    offset_tol: float = COLLINEAR_OFFSET_TOL,
    max_gap: float = COLLINEAR_MAX_GAP,
) -> list[tuple[float, float, float, float]]:
    """Merge collinear CAD dashed segments at ANY arbitrary angle with exact line orientation.

    Uses exact per-chain direction vectors (no quantized-angle distortion) so rotated
    16°/18°/22°/32°/45°/90° dashed edges merge into single continuous lines while
    parallel double-line walls separated by > `offset_tol` remain distinct.
    """
    if not segments:
        return []

    cos_tol = math.cos(math.radians(angle_tol_deg))
    # Coarse 3° spatial index buckets (60 buckets) to keep clustering fast on 9k+ segments
    coarse_step = max(angle_tol_deg * 2.0, 3.0)
    num_bins = max(1, int(math.ceil(180.0 / coarse_step)))

    # Each chain: [ax, ay, ux, uy, [(t0, t1), ...]]
    chains: list[list] = []
    chains_by_bin: dict[int, list[int]] = {}

    for x1, y1, x2, y2 in segments:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        if dx < -1e-9 or (abs(dx) <= 1e-9 and dy < 0):
            x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = -dx, -dy
        ux, uy = dx / length, dy / length
        angle_deg = math.degrees(math.atan2(uy, ux)) % 180.0
        b_idx = int(angle_deg // coarse_step) % num_bins

        matched_chain_idx = -1
        for nb in ((b_idx - 1) % num_bins, b_idx, (b_idx + 1) % num_bins):
            for c_idx in chains_by_bin.get(nb, ()):
                chain = chains[c_idx]
                cax, cay, cux, cuy = chain[0], chain[1], chain[2], chain[3]
                if abs(ux * cux + uy * cuy) < cos_tol:
                    continue
                # Signed perpendicular distance of both endpoints from chain's exact line
                cnx, cny = -cuy, cux
                d1 = abs((x1 - cax) * cnx + (y1 - cay) * cny)
                d2 = abs((x2 - cax) * cnx + (y2 - cay) * cny)
                if d1 <= offset_tol and d2 <= offset_tol:
                    matched_chain_idx = c_idx
                    break
            if matched_chain_idx >= 0:
                break

        if matched_chain_idx >= 0:
            chain = chains[matched_chain_idx]
            cax, cay, cux, cuy = chain[0], chain[1], chain[2], chain[3]
            t0 = (x1 - cax) * cux + (y1 - cay) * cuy
            t1 = (x2 - cax) * cux + (y2 - cay) * cuy
            if t1 < t0:
                t0, t1 = t1, t0
            chain[4].append((t0, t1))
        else:
            new_idx = len(chains)
            chains.append([x1, y1, ux, uy, [(0.0, length)]])
            chains_by_bin.setdefault(b_idx, []).append(new_idx)

    merged_segments: list[tuple[float, float, float, float]] = []
    for cax, cay, cux, cuy, intervals in chains:
        if len(intervals) == 1:
            t0, t1 = intervals[0]
            merged_segments.append(
                (
                    cax + t0 * cux,
                    cay + t0 * cuy,
                    cax + t1 * cux,
                    cay + t1 * cuy,
                )
            )
            continue

        intervals.sort(key=lambda iv: iv[0])
        cur_t0, cur_t1 = intervals[0]
        for t0, t1 in intervals[1:]:
            if t0 - cur_t1 <= max_gap:
                cur_t1 = max(cur_t1, t1)
            else:
                merged_segments.append(
                    (
                        cax + cur_t0 * cux,
                        cay + cur_t0 * cuy,
                        cax + cur_t1 * cux,
                        cay + cur_t1 * cuy,
                    )
                )
                cur_t0, cur_t1 = t0, t1

        merged_segments.append(
            (
                cax + cur_t0 * cux,
                cay + cur_t0 * cuy,
                cax + cur_t1 * cux,
                cay + cur_t1 * cuy,
            )
        )

    return merged_segments


def _polygonize_isotropic_segments(
    raw_segments: list[tuple[float, float, float, float]],
    aspect_h_over_w: float,
    min_seg_len: float = MIN_STRUCTURAL_SEG_LEN,
    extension: float = DASH_EXT_RATIO,
    max_ext_ratio: float = DASH_EXT_LEN_CAP,
    snap_tol: float = SNAP_TOLERANCE,
) -> list[ShapelyPolygon]:
    """Bridge dashed-line gaps and reconstruct closed CAD polygons via Shapely `polygonize()`."""
    if not raw_segments:
        return []

    # 1. Filter out tiny SHX character glyphs (< 0.4% of plot width)
    filtered: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in raw_segments:
        length = math.hypot(x2 - x1, y2 - y1)
        if length >= min_seg_len:
            filtered.append((x1, y1, x2, y2))

    if not filtered:
        return []

    # Safety cap for ultra-dense CAD sheets: retain the longest structural segments
    if len(filtered) > MAX_POLYGONIZE_SEGMENTS:
        filtered.sort(key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)
        filtered = filtered[:MAX_POLYGONIZE_SEGMENTS]

    # 2. Chain collinear dashed edges along their exact direction vector
    chained = _merge_collinear_dashed_segments(filtered)

    # 3. Extend endpoints slightly to bridge corner dash gaps (capped at 45% of segment length)
    extended_lines: list[LineString] = []
    for x1, y1, x2, y2 in chained:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_seg_len:
            continue
        ext = min(extension, max_ext_ratio * length)
        ux, uy = dx / length, dy / length
        extended_lines.append(
            LineString(
                [
                    (x1 - ux * ext, y1 - uy * ext),
                    (x2 + ux * ext, y2 + uy * ext),
                ]
            )
        )

    if len(extended_lines) < 3:
        return []

    try:
        noded = unary_union(extended_lines)
        if snap_tol > 0.0:
            noded = unary_union(shapely_snap(noded, noded, tolerance=snap_tol))
        raw_polys = list(polygonize(noded))
    except Exception:  # noqa: BLE001
        return []

    inv_aspect = 1.0 / max(aspect_h_over_w, 1e-6)
    norm_polys: list[ShapelyPolygon] = []
    for iso_poly in raw_polys:
        if iso_poly.is_empty:
            continue
        coords = list(iso_poly.exterior.coords)
        norm_coords = [(float(x), float(y) * inv_aspect) for x, y in coords]
        if len(norm_coords) < 4:
            continue
        norm_holes = [
            [(float(hx), float(hy) * inv_aspect) for hx, hy in ring.coords]
            for ring in iso_poly.interiors
            if len(ring.coords) >= 4
        ]
        try:
            np_poly = _clean_shapely_polygon(ShapelyPolygon(norm_coords, norm_holes))
        except Exception:  # noqa: BLE001
            continue
        if np_poly is not None:
            norm_polys.append(np_poly)

    return norm_polys


def _extract_pdf_vector_polygons(
    pdf_path: Path,
    crop_box: PlotCropBox | None,
) -> tuple[
    list[CandidateCadPolygon],
    ShapelyPolygon | None,
    float,
    float,
    int,
    list[tuple[float, float, float, float]],
    float,
]:
    """Stage B.1: Extract closed PDF paths + Shapely-polygonized dashed vector segments."""
    candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    outer_area = 0.0
    page_w_pt = 842.0
    page_h_pt = 595.0
    aspect_h_over_w = page_h_pt / page_w_pt
    drawing_primitives_count = 0
    raw_iso_segments: list[tuple[float, float, float, float]] = []
    pdf_iso_flagged: list[tuple[tuple[float, float, float, float], bool]] = []

    def _track_outer(poly: ShapelyPolygon) -> None:
        nonlocal outer_perimeter, outer_area
        area = float(poly.area)
        hull_area = max(float(poly.convex_hull.area), 1e-9)
        solidity = area / hull_area
        if 0.25 <= area <= 0.95 and solidity >= 0.55 and area > outer_area:
            outer_perimeter = poly
            outer_area = area

    try:
        with pymupdf.open(pdf_path) as doc:
            if len(doc) == 0:
                return [], None, page_w_pt, page_h_pt, 0, [], aspect_h_over_w
            page = doc[0]
            page_w_pt = max(float(page.rect.width), 1.0)
            page_h_pt = max(float(page.rect.height), 1.0)

            active_crop = crop_box if crop_box is not None else PlotCropBox()
            x0c = active_crop.x_min * page_w_pt
            y0c = active_crop.y_min * page_h_pt
            x1c = active_crop.x_max * page_w_pt
            y1c = active_crop.y_max * page_h_pt
            cw = max(x1c - x0c, 1e-6)
            ch = max(y1c - y0c, 1e-6)
            aspect_h_over_w = ch / cw

            # Small 2% margin in PDF points to avoid clipping border lines
            pad_x = cw * 0.02
            pad_y = ch * 0.02

            drawings = page.get_drawings()
            drawing_primitives_count = len(drawings)

            for drawing in drawings:
                rect = drawing.get("rect")
                if rect is not None and (
                    rect.x1 < x0c - pad_x
                    or rect.x0 > x1c + pad_x
                    or rect.y1 < y0c - pad_y
                    or rect.y0 > y1c + pad_y
                ):
                    continue

                items = drawing.get("items") or []
                if not items:
                    continue

                # Fast path for single open line segments (most AutoCAD strokes)
                if len(items) == 1 and items[0][0] == "l":
                    p1, p2 = items[0][1], items[0][2]
                    ix1, iy1 = (float(p1.x) - x0c) / cw, (float(p1.y) - y0c) / cw
                    ix2, iy2 = (float(p2.x) - x0c) / cw, (float(p2.y) - y0c) / cw
                    if math.hypot(ix2 - ix1, iy2 - iy1) >= MIN_STRUCTURAL_SEG_LEN:
                        pdf_iso_flagged.append(((ix1, iy1, ix2, iy2), True))
                    continue

                verts: list[tuple[float, float]] = []
                for item in items:
                    kind = item[0]
                    if kind == "l":
                        p1, p2 = item[1], item[2]
                        ix1, iy1 = (float(p1.x) - x0c) / cw, (float(p1.y) - y0c) / cw
                        ix2, iy2 = (float(p2.x) - x0c) / cw, (float(p2.y) - y0c) / cw
                        if math.hypot(ix2 - ix1, iy2 - iy1) >= MIN_STRUCTURAL_SEG_LEN:
                            pdf_iso_flagged.append(((ix1, iy1, ix2, iy2), False))
                        if not verts:
                            verts.append((float(p1.x), float(p1.y)))
                        verts.append((float(p2.x), float(p2.y)))
                    elif kind == "re":
                        r = item[1]
                        rx0, ry0 = (float(r.x0) - x0c) / cw, (float(r.y0) - y0c) / ch
                        rx1, ry1 = (float(r.x1) - x0c) / cw, (float(r.y1) - y0c) / ch
                        direct_poly = _clean_shapely_polygon(
                            ShapelyPolygon([(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)])
                        )
                        if direct_poly is not None:
                            _track_outer(direct_poly)
                            cand = _make_candidate(
                                direct_poly,
                                f"vec-pdf-re-{len(candidates) + 1}",
                                "VECTOR_PDF",
                            )
                            if cand is not None:
                                candidates.append(cand)
                        # Also add its 4 edges so intersecting dashed walls node cleanly with it
                        ix0, iy0 = (float(r.x0) - x0c) / cw, (float(r.y0) - y0c) / cw
                        ix1, iy1 = (float(r.x1) - x0c) / cw, (float(r.y1) - y0c) / cw
                        if (ix1 - ix0) >= MIN_STRUCTURAL_SEG_LEN and (iy1 - iy0) >= MIN_STRUCTURAL_SEG_LEN:
                            pdf_iso_flagged.extend(
                                [
                                    ((ix0, iy0, ix1, iy0), False),
                                    ((ix1, iy0, ix1, iy1), False),
                                    ((ix1, iy1, ix0, iy1), False),
                                    ((ix0, iy1, ix0, iy0), False),
                                ]
                            )
                    elif kind == "qu":
                        q = item[1]
                        qpts = [
                            (float(q.ul.x), float(q.ul.y)),
                            (float(q.ur.x), float(q.ur.y)),
                            (float(q.lr.x), float(q.lr.y)),
                            (float(q.ll.x), float(q.ll.y)),
                        ]
                        e1 = math.hypot(qpts[1][0] - qpts[0][0], qpts[1][1] - qpts[0][1])
                        e2 = math.hypot(qpts[2][0] - qpts[1][0], qpts[2][1] - qpts[1][1])
                        major_e = max(e1, e2)
                        minor_e = max(min(e1, e2), 1e-6)
                        if major_e / cw < MIN_STRUCTURAL_SEG_LEN:
                            continue
                        if major_e / minor_e >= 4.0:
                            # AutoCAD thick stroke exported as a thin Quad -> extract its centerline
                            if e1 >= e2:
                                ax = (qpts[0][0] + qpts[3][0]) * 0.5
                                ay = (qpts[0][1] + qpts[3][1]) * 0.5
                                bx = (qpts[1][0] + qpts[2][0]) * 0.5
                                by = (qpts[1][1] + qpts[2][1]) * 0.5
                            else:
                                ax = (qpts[0][0] + qpts[1][0]) * 0.5
                                ay = (qpts[0][1] + qpts[1][1]) * 0.5
                                bx = (qpts[3][0] + qpts[2][0]) * 0.5
                                by = (qpts[3][1] + qpts[2][1]) * 0.5
                            pdf_iso_flagged.append(
                                (
                                    (
                                        (ax - x0c) / cw,
                                        (ay - y0c) / cw,
                                        (bx - x0c) / cw,
                                        (by - y0c) / cw,
                                    ),
                                    True,
                                )
                            )
                        else:
                            q_norm = [((px - x0c) / cw, (py - y0c) / ch) for px, py in qpts]
                            direct_q = _clean_shapely_polygon(ShapelyPolygon(q_norm))
                            if direct_q is not None:
                                _track_outer(direct_q)
                                cand = _make_candidate(
                                    direct_q,
                                    f"vec-pdf-qu-{len(candidates) + 1}",
                                    "VECTOR_PDF",
                                )
                                if cand is not None:
                                    candidates.append(cand)

                # Direct closed multi-segment vector paths (e.g., solid L-shapes or rotated rooms)
                if len(verts) >= 3:
                    is_closed = bool(drawing.get("closePath")) or (
                        math.hypot(verts[0][0] - verts[-1][0], verts[0][1] - verts[-1][1])
                        <= max(cw, ch) * 0.015
                    )
                    if is_closed:
                        if verts[0] == verts[-1] and len(verts) > 3:
                            verts = verts[:-1]
                        if len(verts) >= 3:
                            norm_v = [((vx - x0c) / cw, (vy - y0c) / ch) for vx, vy in verts]
                            direct_p = _clean_shapely_polygon(ShapelyPolygon(norm_v))
                            if direct_p is not None:
                                _track_outer(direct_p)
                                cand = _make_candidate(
                                    direct_p,
                                    f"vec-pdf-path-{len(candidates) + 1}",
                                    "VECTOR_PDF",
                                )
                                if cand is not None:
                                    candidates.append(cand)

            # Filter double-line bracing struts & slope-batter hachure combs, then repair trimmed breaks
            raw_iso_segments = _filter_non_boundary_members_and_repair_trims(pdf_iso_flagged)

            # Reconstruct closed polygons from bridged/snapped dashed vector segments
            polygonized_polys = _polygonize_isotropic_segments(
                raw_segments=raw_iso_segments,
                aspect_h_over_w=aspect_h_over_w,
            )
            for p_poly in polygonized_polys:
                _track_outer(p_poly)
                cand = _make_candidate(
                    p_poly,
                    f"vec-pdf-poly-{len(candidates) + 1}",
                    "VECTOR_PDF",
                )
                if cand is not None:
                    candidates.append(cand)
    except Exception:  # noqa: BLE001
        pass

    return (
        candidates,
        outer_perimeter,
        page_w_pt,
        page_h_pt,
        drawing_primitives_count,
        raw_iso_segments,
        aspect_h_over_w,
    )


def _build_shoring_pile_ring_hull(
    pile_circles_norm: list[tuple[float, float, float]],
    structural_iso_segments: list[tuple[float, float, float, float]],
    aspect_h_over_w: float,
) -> ShapelyPolygon | None:
    """Reconstruct the closed concave shoring interior perimeter hull from hybrid shoring geometry.

    Combines structural secant/soldier pile circles (`CIRCLE`) with sampled vertices along
    already-filtered structural boundary segments (`LWPOLYLINE`/`LINE`, free of tie-back anchors,
    grids, dimensions, and annotation tags) using Shapely 2.x `concave_hull(ratio=0.22)` in
    isotropic space. Works identically for full secant-pile rings AND hybrid secant + sheet/soldier
    pile walls while preserving concave site notches and excluding exterior tie-back anchors.
    """
    iso_coords: list[tuple[float, float]] = []
    med_r = 0.004

    if len(pile_circles_norm) >= 12:
        radii = sorted(c[2] for c in pile_circles_norm)
        med_r = radii[len(radii) // 2]
        if 0.0005 <= med_r <= 0.030:
            for cx, cy, r in pile_circles_norm:
                if med_r * 0.45 <= r <= med_r * 2.40:
                    iso_coords.append((cx, cy * aspect_h_over_w))

    # Only build hybrid shoring hull when we have either a pile ring OR substantial structural geometry
    if len(iso_coords) < 12 and len(structural_iso_segments) < 20:
        return None

    # Sample endpoints & interior points along filtered structural boundary segments so hybrid
    # soldier-pile / sheet-pile / open-cut sides without pile circles close accurately too!
    for ix1, iy1, ix2, iy2 in structural_iso_segments:
        seg_len = math.hypot(ix2 - ix1, iy2 - iy1)
        if seg_len < MIN_STRUCTURAL_SEG_LEN or seg_len > 0.90:
            continue
        steps = max(2, min(16, int(math.ceil(seg_len / 0.025))))
        for s in range(steps + 1):
            t = s / steps
            px = ix1 + (ix2 - ix1) * t
            py = iy1 + (iy2 - iy1) * t
            if -0.01 <= px <= 1.01 and -0.01 <= py / max(aspect_h_over_w, 1e-6) <= 1.01:
                iso_coords.append((px, py))

    if len(iso_coords) < 12:
        return None

    # Quantize & deduplicate points on a 0.003 grid so concave_hull runs in < 50ms
    dedup_pts = list({(round(x, 3), round(y, 3)) for x, y in iso_coords})
    if len(dedup_pts) < 12:
        return None

    try:
        iso_pts = MultiPoint(dedup_pts)
        raw_hull = shapely_concave_hull(iso_pts, ratio=0.22)
        if raw_hull is None or raw_hull.is_empty:
            return None
        if isinstance(raw_hull, MultiPolygon):
            raw_hull = max(raw_hull.geoms, key=lambda g: g.area, default=None)
        if not isinstance(raw_hull, ShapelyPolygon) or raw_hull.is_empty:
            return None

        inv_aspect = 1.0 / max(aspect_h_over_w, 1e-6)
        norm_coords = [
            (min(max(float(x), 0.0), 1.0), min(max(float(y) * inv_aspect, 0.0), 1.0))
            for x, y in raw_hull.exterior.coords
        ]
        hull = _clean_shapely_polygon(ShapelyPolygon(norm_coords))
        if hull is None:
            return None
        hull = hull.simplify(0.0015, preserve_topology=True)
        hull = _clean_shapely_polygon(hull)
        if hull is None:
            return None
        area = float(hull.area)
        if SHORING_HULL_MIN_AREA <= area <= SHORING_HULL_MAX_AREA:
            return hull
    except Exception:  # noqa: BLE001
        return None
    return None


def _detect_strut_double_line_segments(
    segments: list[tuple[float, float, float, float]],
    min_len: float = STRUT_MIN_LENGTH,
    max_pair_gap: float = STRUT_MAX_PAIR_GAP,
    max_angle_deg: float = STRUT_MAX_ANGLE_DEG,
    min_overlap_ratio: float = STRUT_MIN_OVERLAP_RATIO,
) -> set[int]:
    """Return indices of segments forming long near-parallel DOUBLE-LINE struts / bracing / walers.

    A strut is drawn in CAD as two long straight lines of the same orientation, laterally
    separated by the member width (`<= 0.016` plot widths) and overlapping along their length.
    These members span across several excavation bays; they are not slab/pit boundaries and
    must never partition excavation faces. 100% drawing-independent: purely geometric.
    """
    long_idx = [
        i
        for i, (x1, y1, x2, y2) in enumerate(segments)
        if math.hypot(x2 - x1, y2 - y1) >= min_len
    ]
    if len(long_idx) < 2:
        return set()

    cos_tol = math.cos(math.radians(max_angle_deg))
    struts: set[int] = set()
    for a_pos, ia in enumerate(long_idx):
        ax1, ay1, ax2, ay2 = segments[ia]
        a_len = math.hypot(ax2 - ax1, ay2 - ay1)
        aux, auy = (ax2 - ax1) / a_len, (ay2 - ay1) / a_len
        for ib in long_idx[a_pos + 1 :]:
            bx1, by1, bx2, by2 = segments[ib]
            b_len = math.hypot(bx2 - bx1, by2 - by1)
            bux, buy = (bx2 - bx1) / b_len, (by2 - by1) / b_len
            if abs(aux * bux + auy * buy) < cos_tol:
                continue
            # Perpendicular separation of B's midpoint from A's infinite line
            mbx, mby = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
            perp = abs((mbx - ax1) * (-auy) + (mby - ay1) * aux)
            if perp > max_pair_gap or perp < 1e-5:
                continue
            # Overlap of B projected on A's axis
            tb1 = (bx1 - ax1) * aux + (by1 - ay1) * auy
            tb2 = (bx2 - ax1) * aux + (by2 - ay1) * auy
            lo, hi = max(0.0, min(tb1, tb2)), min(a_len, max(tb1, tb2))
            overlap = max(0.0, hi - lo)
            if overlap >= min_overlap_ratio * min(a_len, b_len):
                struts.add(ia)
                struts.add(ib)
    return struts


def _point_to_segment_distance(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Fast Euclidean distance from point `(px, py)` to finite segment `(x1, y1)-(x2, y2)`."""
    dx, dy = x2 - x1, y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / len_sq
    if t <= 0.0:
        return math.hypot(px - x1, py - y1)
    if t >= 1.0:
        return math.hypot(px - x2, py - y2)
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _segments_strictly_cross(
    a1x: float,
    a1y: float,
    a2x: float,
    a2y: float,
    b1x: float,
    b1y: float,
    b2x: float,
    b2y: float,
    eps: float = 0.05,
) -> bool:
    """Return True if segment A crosses segment B strictly in A's interior `(eps < t < 1 - eps)`."""
    if (
        max(a1x, a2x) < min(b1x, b2x) - 1e-6
        or max(b1x, b2x) < min(a1x, a2x) - 1e-6
        or max(a1y, a2y) < min(b1y, b2y) - 1e-6
        or max(b1y, b2y) < min(a1y, a2y) - 1e-6
    ):
        return False
    dax, day = a2x - a1x, a2y - a1y
    dbx, dby = b2x - b1x, b2y - b1y
    denom = dax * dby - day * dbx
    if abs(denom) <= 1e-12:
        return False
    rx, ry = b1x - a1x, b1y - a1y
    t = (rx * dby - ry * dbx) / denom
    u = (rx * day - ry * dax) / denom
    return (eps < t < 1.0 - eps) and (-0.02 <= u <= 1.02)


def _detect_slope_hachure_ticks(
    segments: list[tuple[float, float, float, float]],
    max_len: float = HACHURE_MAX_LEN,
    max_pitch: float = HACHURE_MAX_PITCH,
    min_cluster: int = HACHURE_MIN_CLUSTER,
) -> set[int]:
    """Detect clusters of short parallel tightly-packed CAD slope-batter hachure comb ticks.

    Slope-batter symbols consist of >= 5 parallel short ticks (`<= 0.025` iso) packed side-by-side
    at perpendicular pitch `<= 0.0032`. They are drafting symbols, not structural boundaries, and
    removing them prevents false micro-slivers and reveals genuine dangling slope-line endpoints.
    """
    short_info: list[tuple[int, float, float, float, float, float, float, float]] = []
    for i, (x1, y1, x2, y2) in enumerate(segments):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-6 or length > max_len:
            continue
        if dx < -1e-9 or (abs(dx) <= 1e-9 and dy < 0):
            dx, dy = -dx, -dy
        ux, uy = dx / length, dy / length
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        short_info.append((i, mx, my, ux, uy, length, x1, y1))

    n = len(short_info)
    if n < min_cluster:
        return set()

    cos_tol = math.cos(math.radians(2.5))
    adj: list[list[int]] = [[] for _ in range(n)]
    for a in range(n):
        _ia, amx, amy, aux, auy, alen, _ax1, _ay1 = short_info[a]
        for b in range(a + 1, n):
            _ib, bmx, bmy, bux, buy, blen, _bx1, _by1 = short_info[b]
            if abs(aux * bux + auy * buy) < cos_tol:
                continue
            ddx, ddy = bmx - amx, bmy - amy
            # Longitudinal & perpendicular offsets between tick midpoints
            along = abs(ddx * aux + ddy * auy)
            perp = abs(ddx * (-auy) + ddy * aux)
            if perp <= max_pitch and perp >= 1e-5 and along <= max(alen, blen) * 0.85 + 0.003:
                adj[a].append(b)
                adj[b].append(a)

    visited = [False] * n
    hachure_indices: set[int] = set()
    for start in range(n):
        if visited[start] or not adj[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        if len(comp) >= min_cluster:
            for k in comp:
                hachure_indices.add(short_info[k][0])
    return hachure_indices


def _repair_trimmed_structural_gaps(
    kept_segments: list[tuple[float, float, float, float]],
    strut_segments: list[tuple[float, float, float, float]],
    collinear_max_gap: float = DANGLING_COLLINEAR_MAX_GAP,
    corner_max_ext: float = STRUT_CORNER_MAX_EXT,
) -> list[tuple[float, float, float, float]]:
    """Repair degree-1 dangling boundary breaks caused by CAD `TRIM` around struts or slope symbols.

    Operates strictly on genuine degree-1 dead-end endpoints (never on degree >= 2 closed corners,
    so white corridors between separate rooms are never bridged):
    1. **Collinear Facing Dangling Gap Bridge:** Bridges pairs of strictly collinear, opposing
       degree-1 dead-ends separated by `<= 0.032` iso when no unrelated structural wall crosses
       the gap (repairs strut-crossing trims & slope-symbol breaks).
    2. **Strut-Truncated Corner Closure:** When two remaining non-collinear degree-1 dead-ends
       both terminate on the same removed strut (`dist <= 0.006`), extends their forward rays to
       their exact intersection corner `R` (within `<= 0.045` iso, angle `15°..165°`).
    """
    n_kept = len(kept_segments)
    if n_kept < 2:
        return list(kept_segments)

    # Precompute segment bounding boxes for fast endpoint-degree and crossing checks
    seg_bboxes: list[tuple[float, float, float, float]] = [
        (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        for x1, y1, x2, y2 in kept_segments
    ]
    touch_tol = 0.003

    # Each dangling endpoint: (seg_idx, px, py, ux_out, uy_out)
    dangling: list[tuple[int, float, float, float, float]] = []
    for idx, (x1, y1, x2, y2) in enumerate(kept_segments):
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < 1e-6:
            continue
        for px, py, ox, oy in ((x1, y1, x2, y2), (x2, y2, x1, y1)):
            is_connected = False
            for j in range(n_kept):
                if j == idx:
                    continue
                bx0, by0, bx1, by1 = seg_bboxes[j]
                if (
                    px < bx0 - touch_tol
                    or px > bx1 + touch_tol
                    or py < by0 - touch_tol
                    or py > by1 + touch_tol
                ):
                    continue
                jx1, jy1, jx2, jy2 = kept_segments[j]
                if _point_to_segment_distance(px, py, jx1, jy1, jx2, jy2) <= touch_tol:
                    is_connected = True
                    break
            if not is_connected:
                ux, uy = (px - ox) / seg_len, (py - oy) / seg_len
                dangling.append((idx, px, py, ux, uy))

    if len(dangling) < 2:
        return list(kept_segments)

    def _crosses_any_kept(ax: float, ay: float, bx: float, by: float, skip_a: int, skip_b: int) -> bool:
        minx, maxx = min(ax, bx), max(ax, bx)
        miny, maxy = min(ay, by), max(ay, by)
        for j in range(n_kept):
            if j == skip_a or j == skip_b:
                continue
            bx0, by0, bx1, by1 = seg_bboxes[j]
            if maxx < bx0 or minx > bx1 or maxy < by0 or miny > by1:
                continue
            jx1, jy1, jx2, jy2 = kept_segments[j]
            if _segments_strictly_cross(ax, ay, bx, by, jx1, jy1, jx2, jy2):
                return True
        return False

    repaired: list[tuple[float, float, float, float]] = list(kept_segments)
    used_dangling: set[int] = set()

    # Step 1: Collinear facing dangling pairs (greedy by smallest gap)
    cos_dir = math.cos(math.radians(2.5))
    cos_align = math.cos(math.radians(3.5))
    collinear_candidates: list[tuple[float, int, int]] = []
    for a in range(len(dangling)):
        ia, ax, ay, aux, auy = dangling[a]
        for b in range(a + 1, len(dangling)):
            ib, bx, by, bux, buy = dangling[b]
            if ia == ib:
                continue
            dx, dy = bx - ax, by - ay
            gap = math.hypot(dx, dy)
            if gap < 0.002 or gap > collinear_max_gap:
                continue
            if aux * bux + auy * buy > -cos_dir:
                continue
            if (dx * aux + dy * auy) / gap < cos_align:
                continue
            perp = abs(dx * (-auy) + dy * aux)
            if perp > 0.0025:
                continue
            if _crosses_any_kept(ax, ay, bx, by, ia, ib):
                continue
            collinear_candidates.append((gap, a, b))

    collinear_candidates.sort(key=lambda item: item[0])
    for _gap, a, b in collinear_candidates:
        if a in used_dangling or b in used_dangling:
            continue
        _ia, ax, ay, _aux, _auy = dangling[a]
        _ib, bx, by, _bux, _buy = dangling[b]
        repaired.append((ax, ay, bx, by))
        used_dangling.add(a)
        used_dangling.add(b)

    # Step 2: Strut-truncated corner closure for remaining dangling endpoints touching a removed strut
    if strut_segments:
        # Group removed strut rails into parallel member pairs so corners touching either rail match
        n_struts = len(strut_segments)
        strut_group = list(range(n_struts))

        def _find(x: int) -> int:
            while strut_group[x] != x:
                strut_group[x] = strut_group[strut_group[x]]
                x = strut_group[x]
            return x

        cos_s = math.cos(math.radians(STRUT_MAX_ANGLE_DEG))
        for si in range(n_struts):
            x1, y1, x2, y2 = strut_segments[si]
            la = math.hypot(x2 - x1, y2 - y1)
            if la < 1e-6:
                continue
            uxa, uya = (x2 - x1) / la, (y2 - y1) / la
            for sj in range(si + 1, n_struts):
                bx1, by1, bx2, by2 = strut_segments[sj]
                lb = math.hypot(bx2 - bx1, by2 - by1)
                if lb < 1e-6:
                    continue
                uxb, uyb = (bx2 - bx1) / lb, (by2 - by1) / lb
                if abs(uxa * uxb + uya * uyb) < cos_s:
                    continue
                mbx, mby = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                perp = abs((mbx - x1) * (-uya) + (mby - y1) * uxa)
                if perp <= STRUT_MAX_PAIR_GAP * 1.25:
                    ra, rb = _find(si), _find(sj)
                    if ra != rb:
                        strut_group[rb] = ra

        # Map each remaining dangling endpoint to the strut pair(s) it touches (<= 0.006 iso)
        dangling_strut_groups: dict[int, set[int]] = {}
        for di, (_seg_i, px, py, _ux, _uy) in enumerate(dangling):
            if di in used_dangling:
                continue
            groups_hit: set[int] = set()
            for si, (sx1, sy1, sx2, sy2) in enumerate(strut_segments):
                if _point_to_segment_distance(px, py, sx1, sy1, sx2, sy2) <= 0.006:
                    groups_hit.add(_find(si))
            if groups_hit:
                dangling_strut_groups[di] = groups_hit

        sin_min_angle = math.sin(math.radians(15.0))
        corner_candidates: list[tuple[float, int, int, float, float]] = []
        strut_d_ids = sorted(dangling_strut_groups.keys())
        for pos_a, a in enumerate(strut_d_ids):
            ia, ax, ay, aux, auy = dangling[a]
            ga = dangling_strut_groups[a]
            for b in strut_d_ids[pos_a + 1 :]:
                ib, bx, by, bux, buy = dangling[b]
                if ia == ib or ga.isdisjoint(dangling_strut_groups[b]):
                    continue
                # Solve ray intersection: A + ta * u_a = B + tb * u_b
                det = aux * (-buy) - auy * (-bux)
                if abs(det) < sin_min_angle:
                    continue
                rx, ry = bx - ax, by - ay
                ta = (rx * (-buy) - ry * (-bux)) / det
                tb = (aux * ry - auy * rx) / det
                if not (0.001 <= ta <= corner_max_ext and 0.001 <= tb <= corner_max_ext):
                    continue
                ix = ax + ta * aux
                iy = ay + ta * auy
                if _crosses_any_kept(ax, ay, ix, iy, ia, ib) or _crosses_any_kept(bx, by, ix, iy, ia, ib):
                    continue
                corner_candidates.append((ta + tb, a, b, ix, iy))

        corner_candidates.sort(key=lambda item: item[0])
        for _cost, a, b, ix, iy in corner_candidates:
            if a in used_dangling or b in used_dangling:
                continue
            _ia, ax, ay, _aux, _auy = dangling[a]
            _ib, bx, by, _bux, _buy = dangling[b]
            repaired.append((ax, ay, ix, iy))
            repaired.append((bx, by, ix, iy))
            used_dangling.add(a)
            used_dangling.add(b)

    return repaired


def _filter_non_boundary_members_and_repair_trims(
    iso_flagged: list[tuple[tuple[float, float, float, float], bool]],
) -> list[tuple[float, float, float, float]]:
    """Exclude standalone 2-vertex double-line struts & slope hachure combs, then repair trimmed breaks."""
    if not iso_flagged:
        return []

    standalone_candidates = [
        (idx, seg) for idx, (seg, is_standalone) in enumerate(iso_flagged) if is_standalone
    ]
    standalone_segs = [seg for _idx, seg in standalone_candidates]

    strut_local = _detect_strut_double_line_segments(standalone_segs)
    hachure_local = _detect_slope_hachure_ticks(standalone_segs)

    strut_global = {standalone_candidates[k][0] for k in strut_local}
    hachure_global = {standalone_candidates[k][0] for k in hachure_local}
    excluded = strut_global | hachure_global

    strut_iso_segments = [iso_flagged[idx][0] for idx in sorted(strut_global)]
    kept_iso_segments = [seg for idx, (seg, _flag) in enumerate(iso_flagged) if idx not in excluded]

    return _repair_trimmed_structural_gaps(kept_iso_segments, strut_iso_segments)


def _extract_dxf_vector_polygons(
    dxf_path: Path,
    crop_box: PlotCropBox | None,
) -> tuple[
    list[CandidateCadPolygon],
    ShapelyPolygon | None,
    ShapelyPolygon | None,
    list[ShapelyPolygon],
    tuple[Decimal, Decimal] | None,
    int,
    list[tuple[float, float, float, float]],
    float,
]:
    """Stage B.2: Semantic-layer-filtered DXF polygons, shoring pile hull & bridged LINE polygonization."""
    candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    outer_area = 0.0
    outer_candidates: list[ShapelyPolygon] = []
    shoring_pile_hull: ShapelyPolygon | None = None
    dxf_dims_m: tuple[Decimal, Decimal] | None = None
    primitives_count = 0
    raw_iso_segments: list[tuple[float, float, float, float]] = []
    aspect_h_over_w = 1.0

    def _track_outer(poly: ShapelyPolygon) -> None:
        nonlocal outer_perimeter, outer_area
        area = float(poly.area)
        hull_area = max(float(poly.convex_hull.area), 1e-9)
        solidity = area / hull_area
        if SHORING_HULL_MIN_AREA <= area <= SHORING_HULL_MAX_AREA and solidity >= 0.45:
            outer_candidates.append(poly)
            if area >= 0.25 and solidity >= 0.55 and area > outer_area:
                outer_perimeter = poly
                outer_area = area

    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        layer_linetypes: dict[str, str] = {}
        try:
            for layer in doc.layers:
                layer_linetypes[layer.dxf.name.lower()] = str(
                    getattr(layer.dxf, "linetype", "CONTINUOUS") or "CONTINUOUS"
                ).upper()
        except Exception:  # noqa: BLE001
            pass

        # Collect both semantically filtered structural geometry AND unfiltered safety fallback.
        # Each open segment carries `is_standalone_2pt=True` ONLY for free-standing 2-vertex
        # straight members (`LINE` or 2-vertex open `LWPOLYLINE`/`POLYLINE`), never closed loops
        # or multi-vertex excavation polylines.
        closed_loops: list[list[tuple[float, float]]] = []
        open_segments_world: list[tuple[tuple[float, float, float, float], bool]] = []
        pile_circles_world: list[tuple[float, float, float]] = []
        unfiltered_closed_loops: list[list[tuple[float, float]]] = []
        unfiltered_open_segments: list[tuple[tuple[float, float, float, float], bool]] = []
        all_pts: list[tuple[float, float]] = []

        for entity in iter_expanded_dxf_entities(msp):
            kind = entity.dxftype()
            primitives_count += 1
            if kind not in {"LWPOLYLINE", "POLYLINE", "LINE", "CIRCLE", "ARC"}:
                continue

            is_structural = _is_structural_boundary_entity(entity, layer_linetypes)

            if kind == "LWPOLYLINE":
                pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
                all_pts.extend(pts)
                if len(pts) >= 3 and (
                    entity.closed
                    or math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3
                ):
                    if pts[0] == pts[-1] and len(pts) > 3:
                        pts = pts[:-1]
                    unfiltered_closed_loops.append(pts)
                    segs = [
                        ((pts[i][0], pts[i][1], pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1]), False)
                        for i in range(len(pts))
                    ]
                    unfiltered_open_segments.extend(segs)
                    if is_structural:
                        closed_loops.append(pts)
                        open_segments_world.extend(segs)
                elif len(pts) >= 2:
                    is_standalone = len(pts) == 2
                    segs = [
                        ((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]), is_standalone)
                        for i in range(len(pts) - 1)
                    ]
                    unfiltered_open_segments.extend(segs)
                    if is_structural:
                        open_segments_world.extend(segs)
            elif kind == "POLYLINE":
                try:
                    pts = [
                        (float(v.dxf.location.x), float(v.dxf.location.y))
                        for v in entity.vertices
                    ]
                except Exception:  # noqa: BLE001
                    pts = []
                all_pts.extend(pts)
                if len(pts) >= 3 and (
                    getattr(entity, "is_closed", False)
                    or math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3
                ):
                    if pts[0] == pts[-1] and len(pts) > 3:
                        pts = pts[:-1]
                    unfiltered_closed_loops.append(pts)
                    segs = [
                        ((pts[i][0], pts[i][1], pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1]), False)
                        for i in range(len(pts))
                    ]
                    unfiltered_open_segments.extend(segs)
                    if is_structural:
                        closed_loops.append(pts)
                        open_segments_world.extend(segs)
                elif len(pts) >= 2:
                    is_standalone = len(pts) == 2
                    segs = [
                        ((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]), is_standalone)
                        for i in range(len(pts) - 1)
                    ]
                    unfiltered_open_segments.extend(segs)
                    if is_structural:
                        open_segments_world.extend(segs)
            elif kind == "LINE":
                x1, y1 = float(entity.dxf.start.x), float(entity.dxf.start.y)
                x2, y2 = float(entity.dxf.end.x), float(entity.dxf.end.y)
                all_pts.append((x1, y1))
                all_pts.append((x2, y2))
                unfiltered_open_segments.append(((x1, y1, x2, y2), True))
                if is_structural:
                    open_segments_world.append(((x1, y1, x2, y2), True))
            elif kind == "CIRCLE":
                cx, cy = float(entity.dxf.center.x), float(entity.dxf.center.y)
                r = float(entity.dxf.radius)
                all_pts.append((cx, cy))
                if is_structural and r > 0.0:
                    pile_circles_world.append((cx, cy, r))

        # Graceful safety fallback: if layer/linetype filtering leaves < 4 segments and 0 loops,
        # retain all geometric entities so minimal/single-layer CAD files never fail
        if len(open_segments_world) < 4 and not closed_loops:
            closed_loops = unfiltered_closed_loops
            open_segments_world = unfiltered_open_segments

        if not all_pts:
            return [], None, None, [], None, primitives_count, [], aspect_h_over_w

        ext_box = ezdxf_bbox.extents(msp, fast=True)
        if ext_box.has_data:
            min_x, max_x = float(ext_box.extmin.x), float(ext_box.extmax.x)
            min_y, max_y = float(ext_box.extmin.y), float(ext_box.extmax.y)
        else:
            min_x = min(p[0] for p in all_pts)
            max_x = max(p[0] for p in all_pts)
            min_y = min(p[1] for p in all_pts)
            max_y = max(p[1] for p in all_pts)

        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        insunits = int(doc.header.get("$INSUNITS", 6) or 6)
        unit_to_m = (
            Decimal("0.001")
            if insunits == 4
            else Decimal("0.01")
            if insunits == 5
            else Decimal("1.0")
        )
        dxf_dims_m = (
            quantize_m(max(Decimal(str(span_x)) * unit_to_m, Decimal("1.00"))),
            quantize_m(max(Decimal(str(span_y)) * unit_to_m, Decimal("1.00"))),
        )

        active_crop = crop_box if crop_box is not None else PlotCropBox()
        c_span_x = max(active_crop.x_max - active_crop.x_min, 1e-6)
        c_span_y = max(active_crop.y_max - active_crop.y_min, 1e-6)
        crop_w_world = span_x * c_span_x
        crop_h_world = span_y * c_span_y
        aspect_h_over_w = crop_h_world / max(crop_w_world, 1e-6)

        def _world_to_crop_norm(wx: float, wy: float) -> tuple[float, float]:
            fx = (wx - min_x) / span_x
            fy = 1.0 - (wy - min_y) / span_y
            return (
                (fx - active_crop.x_min) / c_span_x,
                (fy - active_crop.y_min) / c_span_y,
            )

        iso_flagged: list[tuple[tuple[float, float, float, float], bool]] = []
        for wseg, is_standalone in open_segments_world:
            x1, y1, x2, y2 = wseg
            nx1, ny1 = _world_to_crop_norm(x1, y1)
            nx2, ny2 = _world_to_crop_norm(x2, y2)
            if (
                max(nx1, nx2) < -0.02
                or min(nx1, nx2) > 1.02
                or max(ny1, ny2) < -0.02
                or min(ny1, ny2) > 1.02
            ):
                continue
            ix1, iy1 = nx1, ny1 * aspect_h_over_w
            ix2, iy2 = nx2, ny2 * aspect_h_over_w
            if math.hypot(ix2 - ix1, iy2 - iy1) >= MIN_STRUCTURAL_SEG_LEN:
                iso_flagged.append(((ix1, iy1, ix2, iy2), is_standalone))

        # Exclude standalone 2-vertex double-line struts & slope hachure combs, then repair
        # strut-trimmed collinear wall breaks and strut-truncated box corners.
        raw_iso_segments.extend(_filter_non_boundary_members_and_repair_trims(iso_flagged))

        # Build hybrid concave shoring hull from structural pile circles + filtered structural wall segments
        pile_circles_norm: list[tuple[float, float, float]] = []
        for cx, cy, r in pile_circles_world:
            nx, ny = _world_to_crop_norm(cx, cy)
            if -0.02 <= nx <= 1.02 and -0.02 <= ny <= 1.02:
                r_norm = r / max(crop_w_world, 1e-6)
                pile_circles_norm.append((nx, ny, r_norm))
        shoring_pile_hull = _build_shoring_pile_ring_hull(
            pile_circles_norm=pile_circles_norm,
            structural_iso_segments=raw_iso_segments,
            aspect_h_over_w=aspect_h_over_w,
        )
        if shoring_pile_hull is not None:
            outer_candidates.append(shoring_pile_hull)

        for loop in closed_loops:
            norm_coords = [_world_to_crop_norm(vx, vy) for vx, vy in loop]
            if not _is_full_crop(crop_box):
                c_pt = compute_polygon_centroid(
                    [NormalizedPoint(x=min(max(x, 0.0), 1.0), y=min(max(y, 0.0), 1.0)) for x, y in norm_coords]
                )
                if not (0.0 <= c_pt.x <= 1.0 and 0.0 <= c_pt.y <= 1.0):
                    continue
            direct_p = _clean_shapely_polygon(ShapelyPolygon(norm_coords))
            if direct_p is not None:
                _track_outer(direct_p)
                cand = _make_candidate(direct_p, f"vec-dxf-loop-{len(candidates) + 1}", "VECTOR_DXF")
                if cand is not None:
                    candidates.append(cand)

        polygonized = _polygonize_isotropic_segments(
            raw_segments=raw_iso_segments,
            aspect_h_over_w=aspect_h_over_w,
        )
        for p_poly in polygonized:
            _track_outer(p_poly)
            cand = _make_candidate(p_poly, f"vec-dxf-poly-{len(candidates) + 1}", "VECTOR_DXF")
            if cand is not None:
                candidates.append(cand)
    except Exception:  # noqa: BLE001
        pass

    return (
        candidates,
        outer_perimeter,
        shoring_pile_hull,
        outer_candidates,
        dxf_dims_m,
        primitives_count,
        raw_iso_segments,
        aspect_h_over_w,
    )


def _extract_raster_contour_polygons(
    plot_bgr: np.ndarray | None,
    tag_bboxes: list[tuple[float, float, float, float]],
) -> tuple[list[CandidateCadPolygon], ShapelyPolygon | None]:
    """Stage B.3: Extract closed structural contours from `plot_base.png` into Shapely polygons."""
    if plot_bgr is None or plot_bgr.size == 0:
        return [], None

    orig_h, orig_w = plot_bgr.shape[:2]
    scale = min(1.0, float(RASTER_WORK_WIDTH_PX) / float(max(orig_w, 1)))
    work_w = max(120, int(round(orig_w * scale)))
    work_h = max(120, int(round(orig_h * scale)))
    work_bgr = cv2.resize(plot_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

    # Color- & shading-independent luminance background division
    lum = np.min(work_bgr, axis=2)
    bg_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    local_bg = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, bg_k)
    flat = np.clip(
        (lum.astype(np.float32) / np.maximum(local_bg.astype(np.float32), 1.0)) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    _, walls = cv2.threshold(flat, 205, 255, cv2.THRESH_BINARY_INV)

    # Erase detected text bounding boxes so text strokes never split room contours
    for bx0, by0, bx1, by1 in tag_bboxes:
        x0 = max(0, int(math.floor(bx0 * work_w)) - 2)
        y0 = max(0, int(math.floor(by0 * work_h)) - 2)
        x1 = min(work_w, int(math.ceil(bx1 * work_w)) + 2)
        y1 = min(work_h, int(math.ceil(by1 * work_h)) + 2)
        if x1 > x0 and y1 > y0:
            walls[y0:y1, x0:x1] = 0

    # Directional morphological closing (7x3 + 3x7 + 5x5 ellipse) to bridge dashed lines at any angle
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
    k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.bitwise_or(
        cv2.morphologyEx(walls, cv2.MORPH_CLOSE, k_e),
        cv2.bitwise_or(
            cv2.morphologyEx(walls, cv2.MORPH_CLOSE, k_h),
            cv2.morphologyEx(walls, cv2.MORPH_CLOSE, k_v),
        ),
    )

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    total_px = float(max(work_w * work_h, 1))

    candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    outer_area = 0.0

    for cnt in contours:
        px_area = cv2.contourArea(cnt)
        rel_area = px_area / total_px
        if rel_area < MIN_CANDIDATE_AREA or rel_area > 0.95:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 12.0:
            continue
        approx = cv2.approxPolyDP(cnt, APPROX_POLY_EPS * peri, True)
        if len(approx) < 3:
            continue
        coords = [
            (
                min(max(float(pt[0][0]) / work_w, 0.0), 1.0),
                min(max(float(pt[0][1]) / work_h, 0.0), 1.0),
            )
            for pt in approx
        ]
        poly = _clean_shapely_polygon(ShapelyPolygon(coords))
        if poly is None:
            continue

        area = float(poly.area)
        hull_area = max(float(poly.convex_hull.area), 1e-9)
        if 0.25 <= area <= 0.95 and (area / hull_area) >= 0.55 and area > outer_area:
            outer_perimeter = poly
            outer_area = area

        cand = _make_candidate(poly, f"raster-cnt-{len(candidates) + 1}", "RASTER_CONTOUR")
        if cand is not None:
            candidates.append(cand)

    return candidates, outer_perimeter


def _deduplicate_candidates(
    candidates: list[CandidateCadPolygon],
    iou_threshold: float = DEDUPE_IOU_THRESHOLD,
) -> list[CandidateCadPolygon]:
    """Deduplicate near-identical polygons (preferring Vector CAD over Raster Contours)."""
    if len(candidates) <= 1:
        return candidates

    source_rank = {"VECTOR_DXF": 0, "VECTOR_PDF": 1, "RASTER_CONTOUR": 2}
    ordered = sorted(
        candidates,
        key=lambda c: (source_rank.get(c.source, 3), c.normalized_area),
    )
    kept: list[CandidateCadPolygon] = []

    for cand in ordered:
        b1 = cand.bbox
        is_dup = False
        for existing in kept:
            # Fast bounding-box rejection before Shapely intersection
            b2 = existing.bbox
            if b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]:
                continue
            area_ratio = min(cand.normalized_area, existing.normalized_area) / max(
                cand.normalized_area, existing.normalized_area, 1e-9
            )
            if area_ratio < iou_threshold * 0.85:
                continue
            try:
                inter = cand.shapely_poly.intersection(existing.shapely_poly).area
                union = cand.shapely_poly.union(existing.shapely_poly).area
                if union > 1e-9 and (inter / union) >= iou_threshold:
                    is_dup = True
                    break
            except Exception:  # noqa: BLE001
                continue
        if not is_dup:
            kept.append(cand)

    return kept


def _extract_shoring_interior_hull(
    shoring_pile_hull: ShapelyPolygon | None,
    outer_candidates: list[ShapelyPolygon],
    all_candidates: list[CandidateCadPolygon],
    anchor_points: list[tuple[float, float]] | None = None,
) -> ShapelyPolygon | None:
    """Select the dominant closed shoring interior perimeter hull enclosing the excavation plot.

    Priority:
    1. Concave shoring pile-ring hull (`shoring_pile_hull` from secant/soldier piles) when it
       encloses >= 60% of extracted elevation anchors (or >= 55% of candidate polygons when
       no anchors are passed).
    2. Dominant closed structural loop (`0.15 <= area <= 0.92`) enclosing >= 60% of extracted
       elevation anchors (or >= 55% of smaller candidate polygons).
    """
    anchors = anchor_points or []

    def _encloses_plot(hull: ShapelyPolygon) -> tuple[bool, float]:
        area = float(hull.area)
        if not (SHORING_HULL_MIN_AREA <= area <= SHORING_HULL_MAX_AREA):
            return False, 0.0
        hull_buf = hull.buffer(0.012)
        if anchors:
            inside = sum(1 for ax, ay in anchors if hull_buf.contains(ShapelyPoint(ax, ay)))
            frac = inside / len(anchors)
            return frac >= 0.60, frac
        smaller = [c for c in all_candidates if c.normalized_area < area * 0.92]
        if not smaller:
            return False, 0.0
        inside = 0
        for c in smaller:
            try:
                if (c.shapely_poly.intersection(hull_buf).area / max(c.normalized_area, 1e-9)) >= 0.50:
                    inside += 1
            except Exception:  # noqa: BLE001
                continue
        frac = inside / len(smaller)
        return frac >= 0.55, frac

    # Priority 1: Physical shoring secant/soldier pile ring hull
    if shoring_pile_hull is not None:
        ok, _frac = _encloses_plot(shoring_pile_hull)
        if ok:
            return shoring_pile_hull

    # Priority 2: Dominant closed structural boundary polygon enclosing >= 60% of anchors
    valid_loops: list[tuple[float, float, ShapelyPolygon]] = []
    for cand in outer_candidates:
        ok, frac = _encloses_plot(cand)
        if ok:
            valid_loops.append((frac, float(cand.area), cand))
    if not valid_loops:
        return None
    # Prefer highest anchor coverage, then tightest enclosing structural loop (avoids outer page frames)
    max_frac = max(item[0] for item in valid_loops)
    top_loops = [item for item in valid_loops if item[0] >= max_frac - 0.05]
    return min(top_loops, key=lambda item: item[1])[2]


def _hard_clip_candidate_to_hull(
    cand: CandidateCadPolygon,
    shoring_hull: ShapelyPolygon,
) -> CandidateCadPolygon | None:
    """Hard-clip a candidate polygon against the shoring interior perimeter hull.

    - Polygons outside `shoring_hull` are discarded completely.
    - Partially crossing polygons are trimmed cleanly along the shoring wall edge, discarding
      stray slivers whose retained area is < 35% of the original polygon or whose compactness
      drops below `MIN_SLIVER_COMPACTNESS` (`0.045`).
    """
    try:
        inter = cand.shapely_poly.intersection(shoring_hull)
        if inter.is_empty:
            return None
        clipped: ShapelyPolygon | None = None
        if isinstance(inter, ShapelyPolygon):
            clipped = inter
        elif isinstance(inter, MultiPolygon):
            clipped = max(inter.geoms, key=lambda g: g.area, default=None)
        elif isinstance(inter, GeometryCollection):
            polys = [g for g in inter.geoms if isinstance(g, ShapelyPolygon)]
            clipped = max(polys, key=lambda g: g.area, default=None)
        if clipped is None:
            return None
        if float(clipped.area) < MIN_CLIP_RETENTION_RATIO * max(cand.normalized_area, 1e-9):
            return None
        return _make_candidate(clipped, cand.poly_id, cand.source)
    except Exception:  # noqa: BLE001
        return None


def _partition_shoring_interior_faces(
    shoring_hull: ShapelyPolygon,
    raw_iso_segments: list[tuple[float, float, float, float]],
    aspect_h_over_w: float,
    source: CandidateSource = "VECTOR_DXF",
) -> list[CandidateCadPolygon]:
    """Subdivide `shoring_hull` into mutually-disjoint edge-to-edge planar faces using Shapely.

    Unions the locked `shoring_hull` exterior boundary with all filtered structural interior
    segments (slab drops, excavation step lines, pit boundaries) after collinear dash-chain
    bridging and short shoring-wall closure snapping (`<= 0.036` ray snap when an interior wall
    terminates just inside the secant pile line), then executes `unary_union` ->
    `shapely.snap(..., tolerance=1e-4)` -> `polygonize()` in isotropic space.
    """
    if shoring_hull is None or shoring_hull.is_empty or not raw_iso_segments:
        return []

    aspect = max(float(aspect_h_over_w), 1e-6)
    inv_aspect = 1.0 / aspect

    try:
        hull_iso_coords = [(float(cx), float(cy) * aspect) for cx, cy in shoring_hull.exterior.coords]
        hull_iso_poly = _clean_shapely_polygon(ShapelyPolygon(hull_iso_coords))
        if hull_iso_poly is None:
            return []
        hull_iso_ring = LineString(list(hull_iso_poly.exterior.coords))
        hull_iso_buf = hull_iso_poly.buffer(0.025)
    except Exception:  # noqa: BLE001
        return []

    # Retain only filtered structural segments lying inside/touching the shoring interior
    interior_segs: list[tuple[float, float, float, float]] = []
    h_minx, h_miny, h_maxx, h_maxy = hull_iso_buf.bounds
    for x1, y1, x2, y2 in raw_iso_segments:
        if (
            max(x1, x2) < h_minx
            or min(x1, x2) > h_maxx
            or max(y1, y2) < h_miny
            or min(y1, y2) > h_maxy
        ):
            continue
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < MIN_STRUCTURAL_SEG_LEN:
            continue
        try:
            if LineString([(x1, y1), (x2, y2)]).intersects(hull_iso_buf):
                interior_segs.append((x1, y1, x2, y2))
        except Exception:  # noqa: BLE001
            continue

    if not interior_segs:
        return []

    if len(interior_segs) > MAX_POLYGONIZE_SEGMENTS:
        interior_segs.sort(key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)
        interior_segs = interior_segs[:MAX_POLYGONIZE_SEGMENTS]

    chained = _merge_collinear_dashed_segments(interior_segs)

    # Extend interior segments cleanly across corner dash gaps and snap wall-adjacent endpoints
    # onto `hull_iso_ring` so stepped slabs touching the shoring perimeter close edge-to-edge.
    arrangement_lines: list[LineString] = [hull_iso_ring]
    wall_snap_prox = 0.036
    wall_ray_max = 0.048

    for x1, y1, x2, y2 in chained:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < MIN_STRUCTURAL_SEG_LEN:
            continue
        ux, uy = dx / length, dy / length
        base_ext = min(DASH_EXT_RATIO, DASH_EXT_LEN_CAP * length)

        ex1, ey1 = x1 - ux * base_ext, y1 - uy * base_ext
        ex2, ey2 = x2 + ux * base_ext, y2 + uy * base_ext

        try:
            p1_pt = ShapelyPoint(x1, y1)
            if hull_iso_poly.contains(p1_pt) and p1_pt.distance(hull_iso_ring) <= wall_snap_prox:
                ray1 = LineString([(x1, y1), (x1 - ux * wall_ray_max, y1 - uy * wall_ray_max)])
                hit1 = ray1.intersection(hull_iso_ring)
                if not hit1.is_empty:
                    d_hit = p1_pt.distance(hit1)
                    if d_hit > base_ext and d_hit <= wall_ray_max:
                        snap_ext = d_hit + 0.002
                        ex1, ey1 = x1 - ux * snap_ext, y1 - uy * snap_ext

            p2_pt = ShapelyPoint(x2, y2)
            if hull_iso_poly.contains(p2_pt) and p2_pt.distance(hull_iso_ring) <= wall_snap_prox:
                ray2 = LineString([(x2, y2), (x2 + ux * wall_ray_max, y2 + uy * wall_ray_max)])
                hit2 = ray2.intersection(hull_iso_ring)
                if not hit2.is_empty:
                    d_hit = p2_pt.distance(hit2)
                    if d_hit > base_ext and d_hit <= wall_ray_max:
                        snap_ext = d_hit + 0.002
                        ex2, ey2 = x2 + ux * snap_ext, y2 + uy * snap_ext
        except Exception:  # noqa: BLE001
            pass

        arrangement_lines.append(LineString([(ex1, ey1), (ex2, ey2)]))

    if len(arrangement_lines) < 2:
        return []

    try:
        noded = unary_union(arrangement_lines)
        if SNAP_TOLERANCE > 0.0:
            noded = unary_union(shapely_snap(noded, noded, tolerance=SNAP_TOLERANCE))
        raw_faces = list(polygonize(noded))
    except Exception:  # noqa: BLE001
        return []

    faces: list[CandidateCadPolygon] = []
    for idx, iso_face in enumerate(raw_faces, start=1):
        if iso_face.is_empty:
            continue
        coords = list(iso_face.exterior.coords)
        if len(coords) < 4:
            continue
        norm_coords = [(float(x), float(y) * inv_aspect) for x, y in coords]
        norm_holes = [
            [(float(hx), float(hy) * inv_aspect) for hx, hy in ring.coords]
            for ring in iso_face.interiors
            if len(ring.coords) >= 4
        ]
        try:
            norm_poly = _clean_shapely_polygon(ShapelyPolygon(norm_coords, norm_holes))
        except Exception:  # noqa: BLE001
            continue
        if norm_poly is None:
            continue

        # Clip each planar face strictly inside `shoring_hull`
        try:
            inter = norm_poly.intersection(shoring_hull)
        except Exception:  # noqa: BLE001
            continue
        if inter.is_empty:
            continue
        clipped: ShapelyPolygon | None = None
        if isinstance(inter, ShapelyPolygon):
            clipped = inter
        elif isinstance(inter, MultiPolygon):
            clipped = max(inter.geoms, key=lambda g: g.area, default=None)
        elif isinstance(inter, GeometryCollection):
            polys = [g for g in inter.geoms if isinstance(g, ShapelyPolygon)]
            clipped = max(polys, key=lambda g: g.area, default=None)
        if clipped is None:
            continue
        if float(clipped.area) < MIN_CLIP_RETENTION_RATIO * max(float(norm_poly.area), 1e-9):
            continue

        cand = _make_candidate(clipped, f"planar-face-{idx}", source)
        if cand is not None:
            faces.append(cand)

    return faces


def extract_vector_stage_only(
    primary_drawing_path: Path | None,
    crop_box: PlotCropBox | None = None,
) -> VectorPolygonizeResult:
    """Run vector-only extraction (PyMuPDF `get_drawings()` or `ezdxf`) once per document."""
    vector_candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    shoring_pile_hull: ShapelyPolygon | None = None
    outer_candidates: list[ShapelyPolygon] = []
    dxf_dims_m: tuple[Decimal, Decimal] | None = None
    page_w_pt = 842.0
    page_h_pt = 595.0
    drawing_primitives_count = 0
    raw_iso_segments: list[tuple[float, float, float, float]] = []
    pdf_iso_flagged: list[tuple[tuple[float, float, float, float], bool]] = []
    aspect_h_over_w = 1.0
    vector_source: CandidateSource = "VECTOR_DXF"

    if primary_drawing_path is not None and primary_drawing_path.exists():
        ext = primary_drawing_path.suffix.lower()
        if ext == ".pdf":
            vector_source = "VECTOR_PDF"
            (
                vector_candidates,
                outer_perimeter,
                page_w_pt,
                page_h_pt,
                drawing_primitives_count,
                raw_iso_segments,
                aspect_h_over_w,
            ) = _extract_pdf_vector_polygons(primary_drawing_path, crop_box)
            if outer_perimeter is not None:
                outer_candidates.append(outer_perimeter)
        elif ext == ".dxf":
            vector_source = "VECTOR_DXF"
            (
                vector_candidates,
                outer_perimeter,
                shoring_pile_hull,
                outer_candidates,
                dxf_dims_m,
                drawing_primitives_count,
                raw_iso_segments,
                aspect_h_over_w,
            ) = _extract_dxf_vector_polygons(primary_drawing_path, crop_box)
        elif ext == ".dwg":
            vector_source = "VECTOR_DXF"
            conv = convert_dwg_to_working_dxf(primary_drawing_path)
            if conv.success and conv.working_dxf_path is not None:
                (
                    vector_candidates,
                    outer_perimeter,
                    shoring_pile_hull,
                    outer_candidates,
                    dxf_dims_m,
                    drawing_primitives_count,
                    raw_iso_segments,
                    aspect_h_over_w,
                ) = _extract_dxf_vector_polygons(conv.working_dxf_path, crop_box)

    return VectorPolygonizeResult(
        candidates=vector_candidates,
        outer_perimeter=outer_perimeter,
        dxf_dims_m=dxf_dims_m,
        page_w_pt=page_w_pt,
        page_h_pt=page_h_pt,
        drawing_primitives_count=drawing_primitives_count,
        vector_segments_extracted=len(raw_iso_segments),
        vector_polygons_count=len(vector_candidates),
        raster_polygons_count=0,
        shoring_pile_hull=shoring_pile_hull,
        outer_candidates=outer_candidates,
        structural_iso_segments=raw_iso_segments,
        aspect_h_over_w=aspect_h_over_w,
        vector_source=vector_source,
    )


def merge_raster_contours_into_candidates(
    vector_result: VectorPolygonizeResult,
    plot_bgr: np.ndarray | None,
    tag_bboxes: list[tuple[float, float, float, float]] | None = None,
    anchor_points: list[tuple[float, float]] | None = None,
) -> VectorPolygonizeResult:
    """Merge erased-text OpenCV contours, lock shoring hull, partition planar faces, hard-clip & deduplicate."""
    vector_candidates = list(vector_result.candidates)
    outer_candidates = list(vector_result.outer_candidates)
    if vector_result.outer_perimeter is not None and vector_result.outer_perimeter not in outer_candidates:
        outer_candidates.append(vector_result.outer_perimeter)

    raster_candidates, raster_outer = _extract_raster_contour_polygons(
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes or [],
    )
    if raster_outer is not None:
        outer_candidates.append(raster_outer)

    all_raw = [*vector_candidates, *raster_candidates]
    shoring_hull = _extract_shoring_interior_hull(
        shoring_pile_hull=vector_result.shoring_pile_hull,
        outer_candidates=outer_candidates,
        all_candidates=all_raw,
        anchor_points=anchor_points,
    )

    planar_faces: list[CandidateCadPolygon] = []
    # Hard geometric clipping + Planar Face Partitioning strictly inside `shoring_hull`
    if shoring_hull is not None:
        if vector_result.structural_iso_segments:
            planar_faces = _partition_shoring_interior_faces(
                shoring_hull=shoring_hull,
                raw_iso_segments=vector_result.structural_iso_segments,
                aspect_h_over_w=vector_result.aspect_h_over_w,
                source=vector_result.vector_source,
            )

        clipped_vec: list[CandidateCadPolygon] = []
        for c in vector_candidates:
            trimmed = _hard_clip_candidate_to_hull(c, shoring_hull)
            if trimmed is not None:
                clipped_vec.append(trimmed)
        clipped_ras: list[CandidateCadPolygon] = []
        for c in raster_candidates:
            trimmed = _hard_clip_candidate_to_hull(c, shoring_hull)
            if trimmed is not None:
                clipped_ras.append(trimmed)
        vector_candidates = [*planar_faces, *clipped_vec]
        raster_candidates = clipped_ras

    deduped = _deduplicate_candidates([*vector_candidates, *raster_candidates])
    vec_count = sum(1 for c in deduped if c.source in ("VECTOR_PDF", "VECTOR_DXF"))
    ras_count = sum(1 for c in deduped if c.source == "RASTER_CONTOUR")

    return VectorPolygonizeResult(
        candidates=deduped,
        outer_perimeter=shoring_hull,
        dxf_dims_m=vector_result.dxf_dims_m,
        page_w_pt=vector_result.page_w_pt,
        page_h_pt=vector_result.page_h_pt,
        drawing_primitives_count=vector_result.drawing_primitives_count,
        vector_segments_extracted=vector_result.vector_segments_extracted,
        vector_polygons_count=vec_count,
        raster_polygons_count=ras_count,
        shoring_pile_hull=vector_result.shoring_pile_hull,
        outer_candidates=outer_candidates,
        structural_iso_segments=vector_result.structural_iso_segments,
        aspect_h_over_w=vector_result.aspect_h_over_w,
        vector_source=vector_result.vector_source,
        planar_faces_count=len(planar_faces),
    )


def extract_candidate_cad_polygons(
    primary_drawing_path: Path | None,
    plot_bgr: np.ndarray | None,
    crop_box: PlotCropBox | None = None,
    tag_bboxes: list[tuple[float, float, float, float]] | None = None,
    anchor_points: list[tuple[float, float]] | None = None,
) -> VectorPolygonizeResult:
    """Stage B: Universal candidate CAD polygon extractor across Vector PDF, DXF, and Raster."""
    vec_res = extract_vector_stage_only(primary_drawing_path=primary_drawing_path, crop_box=crop_box)
    return merge_raster_contours_into_candidates(
        vector_result=vec_res,
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes,
        anchor_points=anchor_points,
    )

"""Universal CAD Vector Polygonizer (Stage B for Condition 1).

Reconstructs exact closed CAD boundary polygons in normalized `[0, 1] x [0, 1]`
cropped plot coordinates from:
1. Vector PDFs (`PyMuPDF` `page.get_drawings()` `'l'`, `'re'`, `'qu'` primitives)
   with SHX text-stroke filtering (`length < 0.004`), angle-independent collinear
   dash-chain bridging, endpoint extension (`min(0.006, 0.45 * length)`),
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
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from shapely import snap as shapely_snap
from shapely.geometry import (
    LineString,
    MultiPolygon,
    Polygon as ShapelyPolygon,
)
from shapely.ops import polygonize, unary_union

from app.domains.drawing_extraction.base import quantize_m
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.sheet_layout_isolator import map_point_to_crop_frame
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

MIN_CANDIDATE_AREA = 0.0004       # 0.04% minimum valid pit/footing polygon area
MAX_CANDIDATE_AREA = 0.55         # 55% maximum interior candidate polygon area
OUTER_FRAME_AREA_CUTOFF = 0.65    # Giant outer page / title-block frames excluded from candidates
MAX_SLIVER_ASPECT = 18.0          # Reject hairline wall gaps & ground-anchor slivers
MIN_SLIVER_THICKNESS = 0.004      # Minimum minor dimension of a valid excavation zone
DEDUPE_IOU_THRESHOLD = 0.90       # Deduplicate near-identical vector/raster polygons
RASTER_WORK_WIDTH_PX = 1200       # Fast high-precision contour grid width
APPROX_POLY_EPS = 0.004           # Crisp polygon approximation preserving rotated/L-shapes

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
        try:
            np_poly = _clean_shapely_polygon(ShapelyPolygon(norm_coords))
        except Exception:  # noqa: BLE001
            continue
        if np_poly is not None:
            norm_polys.append(np_poly)

    return norm_polys


def _extract_pdf_vector_polygons(
    pdf_path: Path,
    crop_box: PlotCropBox | None,
) -> tuple[list[CandidateCadPolygon], ShapelyPolygon | None, float, float, int, int]:
    """Stage B.1: Extract closed PDF paths + Shapely-polygonized dashed vector segments."""
    candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    outer_area = 0.0
    page_w_pt = 842.0
    page_h_pt = 595.0
    drawing_primitives_count = 0
    raw_iso_segments: list[tuple[float, float, float, float]] = []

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
                return [], None, page_w_pt, page_h_pt, 0, 0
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
                        raw_iso_segments.append((ix1, iy1, ix2, iy2))
                    continue

                verts: list[tuple[float, float]] = []
                for item in items:
                    kind = item[0]
                    if kind == "l":
                        p1, p2 = item[1], item[2]
                        ix1, iy1 = (float(p1.x) - x0c) / cw, (float(p1.y) - y0c) / cw
                        ix2, iy2 = (float(p2.x) - x0c) / cw, (float(p2.y) - y0c) / cw
                        if math.hypot(ix2 - ix1, iy2 - iy1) >= MIN_STRUCTURAL_SEG_LEN:
                            raw_iso_segments.append((ix1, iy1, ix2, iy2))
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
                            raw_iso_segments.extend(
                                [
                                    (ix0, iy0, ix1, iy0),
                                    (ix1, iy0, ix1, iy1),
                                    (ix1, iy1, ix0, iy1),
                                    (ix0, iy1, ix0, iy0),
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
                            raw_iso_segments.append(
                                (
                                    (ax - x0c) / cw,
                                    (ay - y0c) / cw,
                                    (bx - x0c) / cw,
                                    (by - y0c) / cw,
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
        len(raw_iso_segments),
    )


def _extract_dxf_vector_polygons(
    dxf_path: Path,
    crop_box: PlotCropBox | None,
) -> tuple[list[CandidateCadPolygon], ShapelyPolygon | None, tuple[Decimal, Decimal] | None, int, int]:
    """Stage B.2: Extract closed DXF LWPOLYLINE/POLYLINE loops + bridged LINE polygonization."""
    candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    outer_area = 0.0
    dxf_dims_m: tuple[Decimal, Decimal] | None = None
    primitives_count = 0
    raw_iso_segments: list[tuple[float, float, float, float]] = []

    def _track_outer(poly: ShapelyPolygon) -> None:
        nonlocal outer_perimeter, outer_area
        area = float(poly.area)
        hull_area = max(float(poly.convex_hull.area), 1e-9)
        if 0.25 <= area <= 0.95 and (area / hull_area) >= 0.55 and area > outer_area:
            outer_perimeter = poly
            outer_area = area

    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        closed_loops: list[list[tuple[float, float]]] = []
        open_segments_world: list[tuple[float, float, float, float]] = []
        all_pts: list[tuple[float, float]] = []

        for entity in iter_expanded_dxf_entities(msp):
            kind = entity.dxftype()
            primitives_count += 1
            if kind == "LWPOLYLINE":
                pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
                all_pts.extend(pts)
                if len(pts) >= 3 and (
                    entity.closed
                    or math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3
                ):
                    if pts[0] == pts[-1] and len(pts) > 3:
                        pts = pts[:-1]
                    closed_loops.append(pts)
                    for i in range(len(pts)):
                        p1, p2 = pts[i], pts[(i + 1) % len(pts)]
                        open_segments_world.append((p1[0], p1[1], p2[0], p2[1]))
                elif len(pts) >= 2:
                    for i in range(len(pts) - 1):
                        open_segments_world.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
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
                    closed_loops.append(pts)
                    for i in range(len(pts)):
                        p1, p2 = pts[i], pts[(i + 1) % len(pts)]
                        open_segments_world.append((p1[0], p1[1], p2[0], p2[1]))
                elif len(pts) >= 2:
                    for i in range(len(pts) - 1):
                        open_segments_world.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
            elif kind == "LINE":
                x1, y1 = float(entity.dxf.start.x), float(entity.dxf.start.y)
                x2, y2 = float(entity.dxf.end.x), float(entity.dxf.end.y)
                all_pts.append((x1, y1))
                all_pts.append((x2, y2))
                open_segments_world.append((x1, y1, x2, y2))

        if not all_pts:
            return [], None, None, primitives_count, 0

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

        for x1, y1, x2, y2 in open_segments_world:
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
                raw_iso_segments.append((ix1, iy1, ix2, iy2))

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

    return candidates, outer_perimeter, dxf_dims_m, primitives_count, len(raw_iso_segments)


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


def extract_vector_stage_only(
    primary_drawing_path: Path | None,
    crop_box: PlotCropBox | None = None,
) -> VectorPolygonizeResult:
    """Run vector-only extraction (PyMuPDF `get_drawings()` or `ezdxf`) once per document."""
    vector_candidates: list[CandidateCadPolygon] = []
    outer_perimeter: ShapelyPolygon | None = None
    dxf_dims_m: tuple[Decimal, Decimal] | None = None
    page_w_pt = 842.0
    page_h_pt = 595.0
    drawing_primitives_count = 0
    vector_segments_extracted = 0

    if primary_drawing_path is not None and primary_drawing_path.exists():
        ext = primary_drawing_path.suffix.lower()
        if ext == ".pdf":
            (
                vector_candidates,
                outer_perimeter,
                page_w_pt,
                page_h_pt,
                drawing_primitives_count,
                vector_segments_extracted,
            ) = _extract_pdf_vector_polygons(primary_drawing_path, crop_box)
        elif ext == ".dxf":
            (
                vector_candidates,
                outer_perimeter,
                dxf_dims_m,
                drawing_primitives_count,
                vector_segments_extracted,
            ) = _extract_dxf_vector_polygons(primary_drawing_path, crop_box)
        elif ext == ".dwg":
            conv = convert_dwg_to_working_dxf(primary_drawing_path)
            if conv.success and conv.working_dxf_path is not None:
                (
                    vector_candidates,
                    outer_perimeter,
                    dxf_dims_m,
                    drawing_primitives_count,
                    vector_segments_extracted,
                ) = _extract_dxf_vector_polygons(conv.working_dxf_path, crop_box)

    return VectorPolygonizeResult(
        candidates=vector_candidates,
        outer_perimeter=outer_perimeter,
        dxf_dims_m=dxf_dims_m,
        page_w_pt=page_w_pt,
        page_h_pt=page_h_pt,
        drawing_primitives_count=drawing_primitives_count,
        vector_segments_extracted=vector_segments_extracted,
        vector_polygons_count=len(vector_candidates),
        raster_polygons_count=0,
    )


def merge_raster_contours_into_candidates(
    vector_result: VectorPolygonizeResult,
    plot_bgr: np.ndarray | None,
    tag_bboxes: list[tuple[float, float, float, float]] | None = None,
) -> VectorPolygonizeResult:
    """Add erased-text OpenCV contours, exclude exterior anchor slivers, and deduplicate."""
    vector_candidates = list(vector_result.candidates)
    outer_perimeter = vector_result.outer_perimeter

    raster_candidates, raster_outer = _extract_raster_contour_polygons(
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes or [],
    )
    if outer_perimeter is None and raster_outer is not None:
        outer_perimeter = raster_outer

    # Exclude exterior ground-anchor sliver loops outside the outer shoring perimeter ONLY
    # when `outer_perimeter` genuinely encloses the majority (>= 55%) of other structural polygons.
    all_raw = [*vector_candidates, *raster_candidates]
    if outer_perimeter is not None and len(all_raw) >= 2:
        outer_buf = outer_perimeter.buffer(0.015)

        def _is_inside_outer(cand: CandidateCadPolygon) -> bool:
            try:
                inter = cand.shapely_poly.intersection(outer_buf).area
                return (inter / max(cand.normalized_area, 1e-9)) >= 0.50
            except Exception:  # noqa: BLE001
                return True

        smaller_others = [c for c in all_raw if c.normalized_area < float(outer_perimeter.area) * 0.92]
        if smaller_others:
            enclosed_frac = sum(1 for c in smaller_others if _is_inside_outer(c)) / len(smaller_others)
            if enclosed_frac >= 0.55:
                vector_candidates = [c for c in vector_candidates if _is_inside_outer(c)]
                raster_candidates = [c for c in raster_candidates if _is_inside_outer(c)]
            else:
                outer_perimeter = None

    deduped = _deduplicate_candidates([*vector_candidates, *raster_candidates])
    vec_count = sum(1 for c in deduped if c.source in ("VECTOR_PDF", "VECTOR_DXF"))
    ras_count = sum(1 for c in deduped if c.source == "RASTER_CONTOUR")

    return VectorPolygonizeResult(
        candidates=deduped,
        outer_perimeter=outer_perimeter,
        dxf_dims_m=vector_result.dxf_dims_m,
        page_w_pt=vector_result.page_w_pt,
        page_h_pt=vector_result.page_h_pt,
        drawing_primitives_count=vector_result.drawing_primitives_count,
        vector_segments_extracted=vector_result.vector_segments_extracted,
        vector_polygons_count=vec_count,
        raster_polygons_count=ras_count,
    )


def extract_candidate_cad_polygons(
    primary_drawing_path: Path | None,
    plot_bgr: np.ndarray | None,
    crop_box: PlotCropBox | None = None,
    tag_bboxes: list[tuple[float, float, float, float]] | None = None,
) -> VectorPolygonizeResult:
    """Stage B: Universal candidate CAD polygon extractor across Vector PDF, DXF, and Raster."""
    vec_res = extract_vector_stage_only(primary_drawing_path=primary_drawing_path, crop_box=crop_box)
    return merge_raster_contours_into_candidates(
        vector_result=vec_res,
        plot_bgr=plot_bgr,
        tag_bboxes=tag_bboxes,
    )

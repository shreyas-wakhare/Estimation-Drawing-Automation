"""Isolated Condition 2 (Pile Cap / Pile Layout) Dark-Continuous Cap Polygonizer.

Strictly separated from Condition 1 (`vector_polygonizer.py`) so Condition 1.1/1.2
dashed-box shoring logic is never altered or coupled to Condition 2 pile-cap rules.

Core Engineering Principles:
1. Crop-Invariant Isotropic Geometry (`y_iso = y_norm * (crop_h / crop_w)`):
   - All corner healing, snap tolerances, `aspect_ratio`, `compactness`, `solidity`,
     exploded-dash filtering, and binding distances operate in true physical aspect ratio
     (isotropic coordinates), converting back to `[0, 1] x [0, 1]` only at vertex emission.
   - Guarantees identical polygon closure whether the user leaves the full sheet or tightly
     crops a wide horizontal plot strip.
2. Dark Continuous Structural Lines Only (Zero Dotted/Grid/Dimension Bleed):
   - Vector PDF: Adaptive dark-achromatic luminance & stroke-weight separation handling both
     multi-weight CTB plots AND uniform single-weight / faint plot-styled PDFs cleanly.
   - Detects and filters AutoCAD-exploded dotted/dashed segment chains even in dark ink.
   - Native DXF / Converted DWG: Strictly `CONTINUOUS` linetype structural entities only
     (rejecting `DASHED`, `HIDDEN`, `DASHDOT`, `DOT`, `CENTER`, `PHANTOM`, grid, dim,
     rebar, and tie-beam layers).
   - Raster-Only Fallback: Adaptive dark-ink thresholding + minimal anti-alias closing.
3. Conservative Two-Stage Closure + Angle-Independent Chamfer Micro-Snap:
   - Stage 1: Exact `polygonize` of already-closed dark continuous structural outlines.
   - Stage 2a: Mutual-nearest dangling-to-dangling endpoint micro-snap (`<= 0.0014` isotropic)
     for angled/chamfered pile caps (`45° / 60° / 90° / 120° / 135°` hexagonal & triangular caps).
   - Stage 2b: Targeted orthogonal/collinear ray healing (`<= 0.0055` isotropic) on remaining
     open dark edges, gated by strict isotropic solidity, compactness, and aspect checks.
4. Primary Cap-Weight Pass + Guarded Adjacent Sub-Face Reassembly (Anti-Merge Protected):
   - On multi-weight structural PDFs, runs a secondary pass on the primary cap-weight tier so
     heavier shear-wall/raft-drop lines do not slice pile caps in half.
   - On single-weight PDFs/DXFs, conservatively reassembles wall-sliced narrow non-raft sub-faces
     ONLY when all 5 anti-merge guards pass (never merges quarantined Rafts, distinct nearby
     `PC*` caps, corridors, or low-solidity blobs).
5. Air-Tight Raft Quarantine & Transparent Diagnostics:
   - Quarantines `RAFT`-labeled faces and outer enclosing Raft loops before cap classification,
     while permitting smaller localized deeper pile caps embedded/straddling along Raft edges.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from shapely import snap as shapely_snap
from shapely.affinity import scale as shapely_scale
from shapely.geometry import (
    LineString,
    MultiPolygon,
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
)
from shapely.ops import polygonize, unary_union

from app.domains.drawing_extraction.base import RawTextSpan
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.vector_polygonizer import (
    CandidateCadPolygon,
    CandidateSource,
)
from app.domains.drawing_extraction.zone_detector import compute_polygon_centroid
from app.schemas.canonical import NormalizedPoint, PlotCropBox

# Condition 2 strict non-structural DXF layer filter (excludes grids, dims, tie-beams, piles, annotations)
_C2_NON_STRUCTURAL_LAYER_RE = re.compile(
    r"(?:grid|axis|dim|dimension|text|txt|anno|note|label|hatch|patt|fill|"
    r"title|border|frame|sheet|viewport|vport|defpoints|center|\bcl\b|phantom|"
    r"section|\bsec(?![a-z])|detail|north|legend|table|schedule|stamp|logo|"
    r"tag|leader|callout|refer|rebar|steel|bar|mesh|stirrup|"
    r"tie[\-_]?beam|grade[\-_]?beam|\btb\b|\bgb\b|ground[\-_]?beam|"
    r"pile[\-_]?cir|pile[\-_]?sym|bored[\-_]?pile|secant|anchor|strut|waler|"
    r"util|serv|mep|elec|water|drain|sewer|pipe|cable|duct|road|pave|kerb|temp)",
    re.IGNORECASE,
)

# Strictly CONTINUOUS linetypes for Condition 2 DXF/DWG pile cap outlines (rejects ALL dashed/dotted)
_C2_ALLOWED_DXF_LINETYPES: frozenset[str] = frozenset({"CONTINUOUS", "SOLID", ""})

# Text patterns identifying a pure annotation/callout box or schedule table cell (NEVER a pile cap)
_CALLOUT_WRAPPER_TEXT_RE = re.compile(
    r"(?:T\.?O\.?P\.?C\.?|P\.?C\.?O\.?L\.?|C\.?O\.?L\.?|\bT\s*[:=]\s*\d{3,4}\s*mm)",
    re.IGNORECASE,
)
_SCHEDULE_CELL_TEXT_RE = re.compile(
    r"(?:T\d{2}@\d+|PILE\s+TYPE|MAIN\s+BARS|ADDITIONAL|QUANTITY|LENGTH\s*\([XY]\)|SIDE\s+BARS|^\s*TOTAL\s*$)",
    re.IGNORECASE,
)
_RAFT_LABEL_RE = re.compile(r"\bRAFT\b", re.IGNORECASE)

# Structural pile-cap polygon bounds (areas in normalized viewport fraction; lengths/angles in isotropic space)
_CAP_MIN_AREA_NORM = 0.00006
_CAP_MAX_AREA_NORM = 0.25
_RAFT_MAX_AREA_NORM = 0.45
_CAP_MIN_SOLIDITY = 0.52
_CAP_MIN_COMPACTNESS = 0.20
_CAP_MAX_ASPECT = 7.0

# Isotropic corner closure tolerances (X-width units, aspect-independent)
_EXACT_SNAP_ISO = 1.5e-4
_MICRO_SNAP_ISO = 0.0014        # Mutual dangling-to-dangling snap for 45/60/90/120/135° corners
_CORNER_HEAL_MAX_EXT_ISO = 0.0055
_CORNER_HEAL_SNAP_ISO = 6.0e-4

# Guarded adjacent sub-face reassembly constants (isotropic units)
_REASSEMBLE_MIN_SOLIDITY = 0.85
_REASSEMBLE_MIN_COMPACTNESS = 0.35
_REASSEMBLE_MAX_ASPECT = 5.0
_REASSEMBLE_MAX_AREA_NORM = 0.025
_REASSEMBLE_MIN_SHARED_EDGE_ISO = 0.0020
_ANTI_MERGE_TAG_RADIUS_ISO = 0.018


@dataclass
class LeaderCue:
    """Short pointing vector segment (tail -> tip) connecting an outside callout to a cap."""

    tail: NormalizedPoint
    tip: NormalizedPoint
    length: float


@dataclass
class Condition2PolygonizationDiagnostics:
    """Transparent engineering diagnostics for Condition 2 dark-continuous cap extraction."""

    source_kind: str = "NONE"
    viewport_aspect_h_over_w: float = 1.0
    total_raw_primitives: int = 0
    kept_dark_continuous_segments: int = 0
    filtered_dashed_or_exploded_segments: int = 0
    adaptive_dark_lum_threshold: float = 0.25
    adaptive_min_stroke_width: float = 0.0
    stage1_exact_closed_faces: int = 0
    stage2_corner_healed_faces: int = 0
    micro_snapped_corners: int = 0
    primary_tier_faces_added: int = 0
    reassembled_subfaces: int = 0
    rejected_text_wrapper_boxes: int = 0
    rejected_non_structural_faces: int = 0
    quarantined_raft_faces: int = 0
    interior_subfaces_absorbed: int = 0
    final_cap_candidates: int = 0
    leader_cues_extracted: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class Condition2PolygonizationResult:
    """Isolated Condition 2 polygonization bundle separating pile caps from optional rafts."""

    cap_candidates: list[CandidateCadPolygon] = field(default_factory=list)
    raft_candidates: list[CandidateCadPolygon] = field(default_factory=list)
    leader_cues: list[LeaderCue] = field(default_factory=list)
    viewport_aspect_h_over_w: float = 1.0
    diagnostics: Condition2PolygonizationDiagnostics = field(
        default_factory=Condition2PolygonizationDiagnostics
    )


def _clean_poly(poly: ShapelyPolygon | None) -> ShapelyPolygon | None:
    if poly is None or poly.is_empty:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area, default=None)
    if poly is None or poly.is_empty or not isinstance(poly, ShapelyPolygon):
        return None
    return poly


def _iso_poly_to_norm_poly(poly_iso: ShapelyPolygon, aspect_y: float) -> ShapelyPolygon | None:
    """Convert an isotropic-space polygon `(x, y * aspect_y)` back to normalized `[0..1] x [0..1]`."""
    inv_y = 1.0 / max(aspect_y, 1e-6)
    return _clean_poly(shapely_scale(poly_iso, xfact=1.0, yfact=inv_y, origin=(0.0, 0.0)))


def _poly_to_norm_points(poly_norm: ShapelyPolygon) -> list[NormalizedPoint]:
    coords = list(poly_norm.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [
        NormalizedPoint(
            x=round(min(max(float(cx), 0.0), 1.0), 6),
            y=round(min(max(float(cy), 0.0), 1.0), 6),
        )
        for cx, cy in coords
    ]


def _poly_geometry_metrics_iso(
    poly_iso: ShapelyPolygon,
    aspect_y: float,
) -> tuple[float, float, float, float]:
    """Return `(area_norm, solidity, compactness_iso, aspect_ratio_iso)` for an isotropic polygon."""
    area_iso = float(poly_iso.area)
    area_norm = area_iso / max(aspect_y, 1e-6)
    hull_area = max(float(poly_iso.convex_hull.area), 1e-12)
    solidity = area_iso / hull_area
    perim_iso = max(float(poly_iso.length), 1e-12)
    compactness = (4.0 * math.pi * area_iso) / (perim_iso * perim_iso)

    aspect = 1.0
    try:
        mrr = poly_iso.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 4:
            e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            minor = max(min(e1, e2), 1e-9)
            major = max(e1, e2)
            aspect = major / minor
    except Exception:  # noqa: BLE001
        min_x, min_y, max_x, max_y = poly_iso.bounds
        w = max(max_x - min_x, 1e-9)
        h = max(max_y - min_y, 1e-9)
        aspect = max(w / h, h / w)

    return area_norm, solidity, compactness, aspect


def _to_candidate(
    poly_iso: ShapelyPolygon,
    aspect_y: float,
    poly_id: str,
    source: CandidateSource,
) -> CandidateCadPolygon | None:
    cleaned_iso = _clean_poly(poly_iso)
    if cleaned_iso is None:
        return None
    simplified_iso = cleaned_iso.simplify(0.00025, preserve_topology=True)
    if (
        isinstance(simplified_iso, ShapelyPolygon)
        and simplified_iso.is_valid
        and not simplified_iso.is_empty
    ):
        cleaned_iso = simplified_iso
    area_norm, solidity, _, _ = _poly_geometry_metrics_iso(cleaned_iso, aspect_y)
    poly_norm = _iso_poly_to_norm_poly(cleaned_iso, aspect_y)
    if poly_norm is None:
        return None
    pts = _poly_to_norm_points(poly_norm)
    if len(pts) < 3:
        return None
    return CandidateCadPolygon(
        poly_id=poly_id,
        shapely_poly=poly_norm,
        points=pts,
        centroid=compute_polygon_centroid(pts),
        normalized_area=area_norm,
        solidity=solidity,
        bbox=poly_norm.bounds,
        source=source,
    )


def _filter_exploded_dashed_chains(
    segments_iso: list[tuple[float, float, float, float]],
) -> tuple[list[tuple[float, float, float, float]], int]:
    """Reject AutoCAD-exploded dashed/dotted lines exported as short collinear uniform-gap runs.

    Runs in isotropic coordinates so vertical & horizontal dash lengths are measured uniformly.
    """
    if len(segments_iso) < 4:
        return segments_iso, 0

    short_indices: list[int] = []
    seg_meta: dict[int, tuple[float, float, float, float, float]] = {}
    for idx, (x1, y1, x2, y2) in enumerate(segments_iso):
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if 0.0008 <= ln <= 0.0115:
            if dx < -1e-9 or (abs(dx) <= 1e-9 and dy < 0):
                x1, y1, x2, y2 = x2, y2, x1, y1
                dx, dy = -dx, -dy
            ux, uy = dx / ln, dy / ln
            angle = math.degrees(math.atan2(uy, ux)) % 180.0
            offset = -uy * x1 + ux * y1
            t0 = ux * x1 + uy * y1
            t1 = ux * x2 + uy * y2
            short_indices.append(idx)
            seg_meta[idx] = (angle, offset, min(t0, t1), max(t0, t1), ln)

    if len(short_indices) < 4:
        return segments_iso, 0

    buckets: dict[tuple[int, int], list[int]] = {}
    for idx in short_indices:
        ang, off, _, _, _ = seg_meta[idx]
        a_bin = int(round(ang / 2.0)) % 90
        o_bin = int(round(off / 0.0012))
        buckets.setdefault((a_bin, o_bin), []).append(idx)

    discard: set[int] = set()
    for idxs in buckets.values():
        if len(idxs) < 4:
            continue
        ordered = sorted(idxs, key=lambda i: seg_meta[i][2])
        run: list[int] = [ordered[0]]
        for cur in ordered[1:]:
            prev = run[-1]
            gap = seg_meta[cur][2] - seg_meta[prev][3]
            if 0.0008 <= gap <= 0.012:
                run.append(cur)
            else:
                if len(run) >= 4:
                    lens = [seg_meta[r][4] for r in run]
                    if max(lens) <= max(min(lens) * 2.2, 0.004):
                        discard.update(run)
                run = [cur]
        if len(run) >= 4:
            lens = [seg_meta[r][4] for r in run]
            if max(lens) <= max(min(lens) * 2.2, 0.004):
                discard.update(run)

    if not discard:
        return segments_iso, 0
    kept = [seg for idx, seg in enumerate(segments_iso) if idx not in discard]
    return kept, len(discard)


def _compute_adaptive_pdf_stroke_thresholds(
    stroke_samples: list[tuple[float, float, float]],
) -> tuple[float, float]:
    """Compute adaptive `(dark_lum_cutoff, min_structural_width)` from plot stroke statistics."""
    if not stroke_samples:
        return 0.28, 0.0

    achromatic = [(w, lum) for w, lum, sat in stroke_samples if sat <= 0.16]
    if not achromatic:
        return 0.30, 0.0

    lums = sorted(lum for _, lum in achromatic)
    low_lums = [l for l in lums if l <= 0.28]
    high_lums = [l for l in lums if l >= 0.45]

    if low_lums and high_lums:
        dark_med = low_lums[len(low_lums) // 2]
        light_med = high_lums[len(high_lums) // 2]
        dark_lum_cutoff = min(0.32, max(0.20, (dark_med + light_med) * 0.45))
    elif low_lums:
        dark_lum_cutoff = 0.30
    else:
        p20 = lums[int(len(lums) * 0.20)]
        dark_lum_cutoff = min(0.55, p20 + 0.12)

    dark_widths = [w for w, lum in achromatic if lum <= dark_lum_cutoff and w > 0.0]
    if len(dark_widths) < 8:
        return dark_lum_cutoff, 0.0

    width_counts = Counter(round(w, 2) for w in dark_widths)
    distinct_ws = sorted(width_counts.keys())
    if len(distinct_ws) < 2:
        return dark_lum_cutoff, 0.0

    min_w = distinct_ws[0]
    thick_tier_count = sum(cnt for w, cnt in width_counts.items() if w >= min_w * 1.6)
    thin_tier_count = sum(cnt for w, cnt in width_counts.items() if w < min_w * 1.6)
    if thick_tier_count >= 4 and thin_tier_count >= 1 and min_w <= 0.35:
        min_structural_width = min_w * 1.5
    else:
        min_structural_width = 0.0

    return dark_lum_cutoff, min_structural_width


def _detect_primary_cap_weight_tier(
    weighted_segs: list[tuple[tuple[float, float, float, float], float]],
) -> float | None:
    """Identify the primary pile-cap stroke width when >=2 structural dark weight tiers exist.

    Example: on AutoCAD CTB pile-cap layouts, cap outlines are drawn at `w = 0.48pt` while
    heavier shear walls / column outlines / raft drop walls are drawn at `w = 0.96pt`.
    Returns `w_cap` ONLY when both a dominant lighter structural tier (`>= 40` segments) AND
    a significantly heavier wall tier (`>= 1.6 * w_cap`, `>= 15` segments) coexist; returns
    `None` on uniform single-weight PDFs (zero extra pass).
    """
    if len(weighted_segs) < 60:
        return None
    counts = Counter(round(w, 2) for _, w in weighted_segs if w > 0.0)
    tiers = sorted(counts.keys())
    if len(tiers) < 2:
        return None
    primary_w = tiers[0]
    primary_cnt = sum(cnt for w, cnt in counts.items() if abs(w - primary_w) <= primary_w * 0.25)
    heavy_cnt = sum(cnt for w, cnt in counts.items() if w >= primary_w * 1.6)
    if primary_cnt >= 40 and heavy_cnt >= 15:
        return primary_w
    return None


def _micro_snap_dangling_endpoints_iso(
    segs_iso: list[tuple[float, float, float, float]],
    diagnostics: Condition2PolygonizationDiagnostics,
) -> list[tuple[float, float, float, float]]:
    """Snap mutual-nearest degree-1 dangling endpoints within `_MICRO_SNAP_ISO` at ANY angle.

    Cleanly heals `0.0004..0.0014` micro-gaps at `45° / 60° / 90° / 120° / 135°` chamfered
    hexagonal & triangular pile-cap corners without stitching unrelated parallel lines.
    """
    if len(segs_iso) < 3:
        return segs_iso

    def _pt_key(x: float, y: float) -> tuple[int, int]:
        return (round(x * 10000), round(y * 10000))

    deg: Counter[tuple[int, int]] = Counter()
    for x1, y1, x2, y2 in segs_iso:
        deg[_pt_key(x1, y1)] += 1
        deg[_pt_key(x2, y2)] += 1

    # Collect degree-1 endpoints: `(seg_idx, end_idx (0 or 1), x, y)`
    dangling: list[tuple[int, int, float, float]] = []
    for idx, (x1, y1, x2, y2) in enumerate(segs_iso):
        if deg[_pt_key(x1, y1)] == 1:
            dangling.append((idx, 0, x1, y1))
        if deg[_pt_key(x2, y2)] == 1:
            dangling.append((idx, 1, x2, y2))

    if len(dangling) < 2:
        return segs_iso

    # Spatial grid for O(N) nearest dangling neighbor search
    cell = _MICRO_SNAP_ISO * 2.0
    grid: dict[tuple[int, int], list[int]] = {}
    for d_idx, (_, _, x, y) in enumerate(dangling):
        grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append(d_idx)

    nearest_of: dict[int, tuple[int, float]] = {}
    for d_idx, (s_idx, _, x, y) in enumerate(dangling):
        gx, gy = int(math.floor(x / cell)), int(math.floor(y / cell))
        best: tuple[int, float] | None = None
        for nx in (gx - 1, gx, gx + 1):
            for ny in (gy - 1, gy, gy + 1):
                for other_idx in grid.get((nx, ny), ()):
                    if other_idx == d_idx:
                        continue
                    os_idx, _, ox, oy = dangling[other_idx]
                    if os_idx == s_idx:
                        continue
                    dist = math.hypot(ox - x, oy - y)
                    if 1e-6 < dist <= _MICRO_SNAP_ISO and (best is None or dist < best[1]):
                        best = (other_idx, dist)
        if best is not None:
            nearest_of[d_idx] = best

    # Snap mutual nearest dangling pairs to their exact midpoint
    mutated = [list(seg) for seg in segs_iso]
    snapped: set[int] = set()
    snap_pairs = 0
    for d_idx, (o_idx, _dist) in nearest_of.items():
        if d_idx in snapped or o_idx in snapped:
            continue
        rev = nearest_of.get(o_idx)
        if rev is None or rev[0] != d_idx:
            continue
        s1, e1, x1, y1 = dangling[d_idx]
        s2, e2, x2, y2 = dangling[o_idx]
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if e1 == 0:
            mutated[s1][0], mutated[s1][1] = mx, my
        else:
            mutated[s1][2], mutated[s1][3] = mx, my
        if e2 == 0:
            mutated[s2][0], mutated[s2][1] = mx, my
        else:
            mutated[s2][2], mutated[s2][3] = mx, my
        snapped.add(d_idx)
        snapped.add(o_idx)
        snap_pairs += 1

    diagnostics.micro_snapped_corners += snap_pairs
    return [(s[0], s[1], s[2], s[3]) for s in mutated]


def _heal_dangling_dark_corners_iso(
    raw_segs_iso: list[tuple[float, float, float, float]],
    already_closed_union: ShapelyPolygon | MultiPolygon | None,
    diagnostics: Condition2PolygonizationDiagnostics,
) -> list[tuple[float, float, float, float]]:
    """Conservatively heal tiny CAD corner breaks in isotropic coordinates.

    Phase A: Angle-independent mutual dangling-to-dangling micro-snap (`<= 0.0014` isotropic).
    Phase B: Targeted orthogonal/collinear forward-ray intersection (`<= 0.0055` isotropic) on
             remaining degree-1 endpoints to close CAD tick/circle corner cutouts.
    """
    if not raw_segs_iso:
        return []

    # Phase A: Mutual dangling-to-dangling micro-snap (handles 45°/60°/120°/135° chamfer corners)
    working_segs = _micro_snap_dangling_endpoints_iso(raw_segs_iso, diagnostics)

    open_segs: list[tuple[float, float, float, float]] = []
    if already_closed_union is not None and not already_closed_union.is_empty:
        closed_buf = already_closed_union.boundary.buffer(0.0005)
        for seg in working_segs:
            ls = LineString([(seg[0], seg[1]), (seg[2], seg[3])])
            if not closed_buf.contains(ls):
                open_segs.append(seg)
    else:
        open_segs = list(working_segs)

    if len(open_segs) < 3:
        return working_segs

    def _pt_key(x: float, y: float) -> tuple[int, int]:
        return (round(x * 10000), round(y * 10000))

    deg: Counter[tuple[int, int]] = Counter()
    for x1, y1, x2, y2 in working_segs:
        deg[_pt_key(x1, y1)] += 1
        deg[_pt_key(x2, y2)] += 1

    cell_sz = 0.015
    grid: dict[tuple[int, int], list[int]] = {}
    seg_geom: list[tuple[float, float, float, float, float, float, float]] = []
    for idx, (x1, y1, x2, y2) in enumerate(working_segs):
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            seg_geom.append((x1, y1, x2, y2, 0.0, 0.0, 0.0))
            continue
        seg_geom.append((x1, y1, x2, y2, dx / ln, dy / ln, ln))
        gx0 = int(math.floor(min(x1, x2) / cell_sz)) - 1
        gx1 = int(math.floor(max(x1, x2) / cell_sz)) + 1
        gy0 = int(math.floor(min(y1, y2) / cell_sz)) - 1
        gy1 = int(math.floor(max(y1, y2) / cell_sz)) + 1
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                grid.setdefault((gx, gy), []).append(idx)

    def _targeted_ray_hit(
        px: float,
        py: float,
        rx: float,
        ry: float,
        max_ext: float,
        self_seg: tuple[float, float, float, float],
    ) -> tuple[float, float] | None:
        ray = LineString([(px, py), (px + rx * max_ext, py + ry * max_ext)])
        gx, gy = int(math.floor(px / cell_sz)), int(math.floor(py / cell_sz))
        best_hit: tuple[float, float, float] | None = None
        seen: set[int] = set()
        for nx in (gx - 1, gx, gx + 1):
            for ny in (gy - 1, gy, gy + 1):
                for j in grid.get((nx, ny), ()):
                    if j in seen:
                        continue
                    seen.add(j)
                    sx1, sy1, sx2, sy2, sux, suy, sln = seg_geom[j]
                    if sln < 0.001 or (sx1, sy1, sx2, sy2) == self_seg:
                        continue
                    dot = abs(rx * sux + ry * suy)
                    if not (dot <= 0.34 or dot >= 0.996):
                        continue
                    t_ext = min(0.0018, sln * 0.35)
                    tx1 = sx1 - sux * t_ext if deg[_pt_key(sx1, sy1)] == 1 else sx1
                    ty1 = sy1 - suy * t_ext if deg[_pt_key(sx1, sy1)] == 1 else sy1
                    tx2 = sx2 + sux * t_ext if deg[_pt_key(sx2, sy2)] == 1 else sx2
                    ty2 = sy2 + suy * t_ext if deg[_pt_key(sx2, sy2)] == 1 else sy2
                    inter = ray.intersection(LineString([(tx1, ty1), (tx2, ty2)]))
                    if inter.is_empty:
                        continue
                    if isinstance(inter, ShapelyPoint):
                        hx, hy = float(inter.x), float(inter.y)
                    else:
                        c = inter.centroid
                        hx, hy = float(c.x), float(c.y)
                    dist = math.hypot(hx - px, hy - py)
                    if 1e-5 <= dist <= max_ext and (best_hit is None or dist < best_hit[0]):
                        best_hit = (dist, hx, hy)
        if best_hit is None:
            return None
        return (best_hit[1] + rx * 0.0002, best_hit[2] + ry * 0.0002)

    healed: list[tuple[float, float, float, float]] = []
    for seg in working_segs:
        x1, y1, x2, y2 = seg
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            continue
        ux, uy = dx / ln, dy / ln
        max_ext = min(_CORNER_HEAL_MAX_EXT_ISO, ln * 0.65)
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2

        if deg[_pt_key(x1, y1)] == 1:
            hit = _targeted_ray_hit(x1, y1, -ux, -uy, max_ext, seg)
            if hit is not None:
                nx1, ny1 = hit
        if deg[_pt_key(x2, y2)] == 1:
            hit = _targeted_ray_hit(x2, y2, ux, uy, max_ext, seg)
            if hit is not None:
                nx2, ny2 = hit

        healed.append((nx1, ny1, nx2, ny2))
    return healed


def _polygonize_two_stage_iso(
    dark_segs_iso: list[tuple[float, float, float, float]],
    aspect_y: float,
    diagnostics: Condition2PolygonizationDiagnostics,
    record_primary_stats: bool = True,
) -> list[ShapelyPolygon]:
    """Run conservative two-stage polygonization in isotropic space."""
    if len(dark_segs_iso) < 3:
        return []

    min_area_iso = _CAP_MIN_AREA_NORM * 0.5 * aspect_y
    max_area_iso = _RAFT_MAX_AREA_NORM * aspect_y

    # Stage 1: Exact closed faces (micro-snap only, zero endpoint extension)
    lines_s1 = [LineString([(a, b), (c, d)]) for a, b, c, d in dark_segs_iso]
    u1 = unary_union(lines_s1)
    u1 = unary_union(shapely_snap(u1, u1, _EXACT_SNAP_ISO))
    stage1_polys: list[ShapelyPolygon] = []
    for g in polygonize(u1):
        cg = _clean_poly(g)
        if cg is not None and min_area_iso <= cg.area <= max_area_iso:
            stage1_polys.append(cg)
    if record_primary_stats:
        diagnostics.stage1_exact_closed_faces = len(stage1_polys)

    # Stage 2: Chamfer micro-snap + targeted L-corner ray healing for open dark outlines
    s1_union = unary_union(stage1_polys) if stage1_polys else None
    healed_segs = _heal_dangling_dark_corners_iso(dark_segs_iso, s1_union, diagnostics)
    stage2_polys: list[ShapelyPolygon] = []
    if healed_segs:
        lines_s2 = [LineString([(a, b), (c, d)]) for a, b, c, d in healed_segs]
        u2 = unary_union(lines_s2)
        u2 = unary_union(shapely_snap(u2, u2, _CORNER_HEAL_SNAP_ISO))
        for g in polygonize(u2):
            cg = _clean_poly(g)
            if cg is None or not (min_area_iso <= cg.area <= max_area_iso):
                continue
            is_dup = False
            for s1 in stage1_polys:
                if abs(s1.area - cg.area) / max(s1.area, cg.area, 1e-9) <= 0.15:
                    inter = s1.intersection(cg).area
                    if inter / max(s1.union(cg).area, 1e-9) >= 0.80:
                        is_dup = True
                        break
            if not is_dup:
                stage2_polys.append(cg)
    if record_primary_stats:
        diagnostics.stage2_corner_healed_faces = len(stage2_polys)

    return stage1_polys + stage2_polys


def _merge_unique_iso_faces(
    base_faces: list[ShapelyPolygon],
    extra_faces: list[ShapelyPolygon],
) -> tuple[list[ShapelyPolygon], int]:
    """Append `extra_faces` not duplicating `base_faces` (IoU >= 0.82); return `(merged, added_count)`."""
    merged = list(base_faces)
    added = 0
    for ef in extra_faces:
        ex0, ey0, ex1, ey1 = ef.bounds
        is_dup = False
        for bf in merged:
            bx0, by0, bx1, by1 = bf.bounds
            if bx1 < ex0 or bx0 > ex1 or by1 < ey0 or by0 > ey1:
                continue
            if abs(bf.area - ef.area) / max(bf.area, ef.area, 1e-9) <= 0.18:
                inter = bf.intersection(ef).area
                if inter / max(bf.union(ef).area, 1e-9) >= 0.82:
                    is_dup = True
                    break
        if not is_dup:
            merged.append(ef)
            added += 1
    return merged, added


def _extract_pdf_dark_continuous_faces_and_leaders(
    pdf_path: Path,
    crop_box: PlotCropBox | None,
    diagnostics: Condition2PolygonizationDiagnostics,
) -> tuple[list[ShapelyPolygon], list[LeaderCue], float]:
    """Extract strictly dark-continuous structural polygons in isotropic space + pointer leader cues."""
    weighted_segs_iso: list[tuple[tuple[float, float, float, float], float]] = []
    direct_closed_iso: list[ShapelyPolygon] = []
    leader_cues: list[LeaderCue] = []
    aspect_y = 1.0

    try:
        with pymupdf.open(pdf_path) as doc:
            if len(doc) == 0:
                return [], [], 1.0
            page = doc[0]
            pw = max(float(page.rect.width), 1.0)
            ph = max(float(page.rect.height), 1.0)

            x0c = (crop_box.x_min if crop_box else 0.0) * pw
            y0c = (crop_box.y_min if crop_box else 0.0) * ph
            x1c = (crop_box.x_max if crop_box else 1.0) * pw
            y1c = (crop_box.y_max if crop_box else 1.0) * ph
            cw = max(x1c - x0c, 1.0)
            ch = max(y1c - y0c, 1.0)
            aspect_y = ch / cw
            diagnostics.viewport_aspect_h_over_w = round(aspect_y, 4)

            min_area_iso = _CAP_MIN_AREA_NORM * 0.5 * aspect_y
            max_area_iso = _RAFT_MAX_AREA_NORM * aspect_y

            drawings = page.get_drawings()
            diagnostics.total_raw_primitives = len(drawings)

            # Pass 1: Gather stroke statistics inside active crop viewport
            plot_drawings: list[tuple[dict[str, Any], float, float, float, bool]] = []
            stroke_samples: list[tuple[float, float, float]] = []

            for d in drawings:
                rect = d.get("rect")
                col = d.get("color")
                if rect is None or not col or len(col) < 3:
                    continue
                if rect.x1 < x0c or rect.x0 > x1c or rect.y1 < y0c or rect.y0 > y1c:
                    continue
                w = float(d.get("width") or 0.0)
                dashes = str(d.get("dashes") or "").strip()
                is_dashed = bool(dashes and dashes != "[] 0")
                lum = 0.299 * float(col[0]) + 0.587 * float(col[1]) + 0.114 * float(col[2])
                sat = max(float(col[0]), float(col[1]), float(col[2])) - min(
                    float(col[0]), float(col[1]), float(col[2])
                )
                plot_drawings.append((d, w, lum, sat, is_dashed))
                if not is_dashed:
                    stroke_samples.append((w, lum, sat))

            dark_lum_cutoff, min_struct_w = _compute_adaptive_pdf_stroke_thresholds(stroke_samples)
            diagnostics.adaptive_dark_lum_threshold = round(dark_lum_cutoff, 3)
            diagnostics.adaptive_min_stroke_width = round(min_struct_w, 3)

            # Pass 2: Extract ONLY dark achromatic continuous segments in isotropic `(x, y*aspect_y)` space
            for d, w, lum, sat, is_dashed in plot_drawings:
                items = d.get("items") or []
                if is_dashed:
                    diagnostics.filtered_dashed_or_exploded_segments += len(items)
                    continue

                # Capture angled chromatic/maroon leader lines (e.g., callout arrows pointing into caps)
                if sat > 0.16 and w <= 0.60 and len(items) in {1, 2}:
                    pts_norm: list[tuple[float, float]] = []
                    for it in items:
                        if it[0] == "l":
                            p1, p2 = it[1], it[2]
                            ax, ay = (float(p1.x) - x0c) / cw, (float(p1.y) - y0c) / ch
                            bx, by = (float(p2.x) - x0c) / cw, (float(p2.y) - y0c) / ch
                            if not pts_norm:
                                pts_norm.append((ax, ay))
                            pts_norm.append((bx, by))
                    if len(pts_norm) >= 2:
                        lx_iso = pts_norm[-1][0] - pts_norm[0][0]
                        ly_iso = (pts_norm[-1][1] - pts_norm[0][1]) * aspect_y
                        llen = math.hypot(lx_iso, ly_iso)
                        ang = abs(math.degrees(math.atan2(ly_iso, lx_iso))) % 90.0
                        if 0.005 <= llen <= 0.14 and 12.0 <= ang <= 78.0:
                            leader_cues.append(
                                LeaderCue(
                                    tail=NormalizedPoint(
                                        x=min(max(pts_norm[0][0], 0.0), 1.0),
                                        y=min(max(pts_norm[0][1], 0.0), 1.0),
                                    ),
                                    tip=NormalizedPoint(
                                        x=min(max(pts_norm[-1][0], 0.0), 1.0),
                                        y=min(max(pts_norm[-1][1], 0.0), 1.0),
                                    ),
                                    length=llen,
                                )
                            )
                    continue

                if lum > dark_lum_cutoff or sat > 0.16 or w < min_struct_w:
                    continue

                verts_iso: list[tuple[float, float]] = []
                for it in items:
                    kind = it[0]
                    if kind == "l":
                        p1, p2 = it[1], it[2]
                        ax_n, ay_n = (float(p1.x) - x0c) / cw, (float(p1.y) - y0c) / ch
                        bx_n, by_n = (float(p2.x) - x0c) / cw, (float(p2.y) - y0c) / ch
                        if not (-0.02 <= ax_n <= 1.02 and -0.02 <= ay_n <= 1.02):
                            continue
                        if not (-0.02 <= bx_n <= 1.02 and -0.02 <= by_n <= 1.02):
                            continue
                        ax, ay = ax_n, ay_n * aspect_y
                        bx, by = bx_n, by_n * aspect_y
                        if math.hypot(bx - ax, by - ay) >= 0.0010:
                            weighted_segs_iso.append(((ax, ay, bx, by), w))
                            if not verts_iso:
                                verts_iso.append((ax, ay))
                            verts_iso.append((bx, by))
                    elif kind == "re":
                        r = it[1]
                        rx0_n, ry0_n = (float(r.x0) - x0c) / cw, (float(r.y0) - y0c) / ch
                        rx1_n, ry1_n = (float(r.x1) - x0c) / cw, (float(r.y1) - y0c) / ch
                        if abs(rx1_n - rx0_n) > 0.90 and abs(ry1_n - ry0_n) > 0.90:
                            continue
                        rx0, ry0 = rx0_n, ry0_n * aspect_y
                        rx1, ry1 = rx1_n, ry1_n * aspect_y
                        if abs(rx1 - rx0) >= 0.003 and abs(ry1 - ry0) >= 0.003:
                            for seg in (
                                (rx0, ry0, rx1, ry0),
                                (rx1, ry0, rx1, ry1),
                                (rx1, ry1, rx0, ry1),
                                (rx0, ry1, rx0, ry0),
                            ):
                                weighted_segs_iso.append((seg, w))
                            dp = _clean_poly(
                                ShapelyPolygon([(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)])
                            )
                            if dp is not None and min_area_iso <= dp.area <= max_area_iso:
                                direct_closed_iso.append(dp)
                    elif kind == "qu":
                        q = it[1]
                        qpts = [
                            ((float(q.ul.x) - x0c) / cw, ((float(q.ul.y) - y0c) / ch) * aspect_y),
                            ((float(q.ur.x) - x0c) / cw, ((float(q.ur.y) - y0c) / ch) * aspect_y),
                            ((float(q.lr.x) - x0c) / cw, ((float(q.lr.y) - y0c) / ch) * aspect_y),
                            ((float(q.ll.x) - x0c) / cw, ((float(q.ll.y) - y0c) / ch) * aspect_y),
                        ]
                        e1 = math.hypot(qpts[1][0] - qpts[0][0], qpts[1][1] - qpts[0][1])
                        e2 = math.hypot(qpts[2][0] - qpts[1][0], qpts[2][1] - qpts[1][1])
                        if max(e1, e2) >= 0.002:
                            if max(e1, e2) / max(min(e1, e2), 1e-6) >= 4.0:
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
                                weighted_segs_iso.append(((ax, ay, bx, by), w))
                            else:
                                dp = _clean_poly(ShapelyPolygon(qpts))
                                if dp is not None and min_area_iso <= dp.area <= max_area_iso:
                                    direct_closed_iso.append(dp)

                if len(verts_iso) >= 3:
                    is_closed = bool(d.get("closePath")) or (
                        math.hypot(verts_iso[0][0] - verts_iso[-1][0], verts_iso[0][1] - verts_iso[-1][1]) <= 0.002
                    )
                    if is_closed:
                        vclean = verts_iso[:-1] if verts_iso[0] == verts_iso[-1] and len(verts_iso) > 3 else verts_iso
                        if len(vclean) >= 3:
                            dp = _clean_poly(ShapelyPolygon(vclean))
                            if dp is not None and min_area_iso <= dp.area <= max_area_iso:
                                direct_closed_iso.append(dp)

            # Filter out exploded dark dashed chains in isotropic space
            raw_segs_only = [seg for seg, _ in weighted_segs_iso]
            filtered_segs, exploded_cnt = _filter_exploded_dashed_chains(raw_segs_only)
            kept_set = set(filtered_segs)
            filtered_weighted = [(seg, w) for seg, w in weighted_segs_iso if seg in kept_set]

            diagnostics.filtered_dashed_or_exploded_segments += exploded_cnt
            diagnostics.kept_dark_continuous_segments = len(filtered_segs)
            diagnostics.leader_cues_extracted = len(leader_cues)

            # Pass 3a: Combined dark continuous structural segments
            combined_faces = _polygonize_two_stage_iso(
                filtered_segs, aspect_y, diagnostics, record_primary_stats=True
            )
            all_faces, _ = _merge_unique_iso_faces(combined_faces, direct_closed_iso)

            # Pass 3b: Primary cap-weight tier pass (ONLY when distinct cap vs heavy-wall tiers exist)
            # Eliminates interior heavy shear-wall / raft-drop lines slicing pile caps into thin strips!
            primary_w = _detect_primary_cap_weight_tier(filtered_weighted)
            if primary_w is not None:
                primary_tier_segs = [
                    seg for seg, w in filtered_weighted if abs(w - primary_w) <= primary_w * 0.25
                ]
                if len(primary_tier_segs) >= 12:
                    tier_faces = _polygonize_two_stage_iso(
                        primary_tier_segs, aspect_y, diagnostics, record_primary_stats=False
                    )
                    all_faces, added_tier = _merge_unique_iso_faces(all_faces, tier_faces)
                    diagnostics.primary_tier_faces_added = added_tier

            return all_faces, leader_cues, aspect_y
    except Exception as exc:  # noqa: BLE001
        diagnostics.notes.append(f"PDF dark-continuous extractor error: {exc}")
        return [], [], aspect_y


def _is_c2_continuous_dxf_entity(entity: Any, layer_linetypes: dict[str, str]) -> bool:
    """Return True strictly for CONTINUOUS-linetype structural DXF boundary entities."""
    layer_name = str(getattr(entity.dxf, "layer", "0") or "0").strip()
    base_layer = layer_name.split("$")[-1].strip() or layer_name
    if _C2_NON_STRUCTURAL_LAYER_RE.search(base_layer):
        return False

    raw_lt = str(getattr(entity.dxf, "linetype", "BYLAYER") or "BYLAYER").strip().upper()
    if raw_lt in {"BYLAYER", "BYBLOCK", ""}:
        raw_lt = layer_linetypes.get(layer_name.lower(), "CONTINUOUS").upper()
    base_lt = raw_lt.split("$")[-1].strip()
    return base_lt in _C2_ALLOWED_DXF_LINETYPES


def _extract_dxf_continuous_faces_and_leaders(
    drawing_path: Path,
    crop_box: PlotCropBox | None,
    diagnostics: Condition2PolygonizationDiagnostics,
) -> tuple[list[ShapelyPolygon], list[LeaderCue], float]:
    """Extract strictly CONTINUOUS-linetype closed pile cap boundaries in isotropic space + LEADER cues."""
    dxf_path = drawing_path
    if drawing_path.suffix.lower() == ".dwg":
        conv = convert_dwg_to_working_dxf(drawing_path)
        if not conv.success or conv.working_dxf_path is None:
            diagnostics.notes.append("DWG could not be converted to working DXF for Condition 2 cap extraction.")
            return [], [], 1.0
        dxf_path = conv.working_dxf_path

    direct_polys_iso: list[ShapelyPolygon] = []
    open_segs_iso: list[tuple[float, float, float, float]] = []
    leader_cues: list[LeaderCue] = []
    aspect_y = 1.0

    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        bounds = ezdxf_bbox.extents(msp, fast=True)
        if not bounds.has_data:
            return [], [], 1.0

        min_x, max_x = float(bounds.extmin.x), float(bounds.extmax.x)
        min_y, max_y = float(bounds.extmin.y), float(bounds.extmax.y)
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)

        cx0 = crop_box.x_min if crop_box else 0.0
        cy0 = crop_box.y_min if crop_box else 0.0
        cw_norm = max((crop_box.x_max if crop_box else 1.0) - cx0, 1e-6)
        ch_norm = max((crop_box.y_max if crop_box else 1.0) - cy0, 1e-6)
        aspect_y = (span_y * ch_norm) / max(span_x * cw_norm, 1e-6)
        diagnostics.viewport_aspect_h_over_w = round(aspect_y, 4)

        min_area_iso = _CAP_MIN_AREA_NORM * 0.5 * aspect_y
        max_area_iso = _RAFT_MAX_AREA_NORM * aspect_y

        def _map_xy_norm(wx: float, wy: float) -> tuple[float, float]:
            nx = (wx - min_x) / span_x
            ny = 1.0 - (wy - min_y) / span_y
            return ((nx - cx0) / cw_norm, (ny - cy0) / ch_norm)

        def _map_xy_iso(wx: float, wy: float) -> tuple[float, float]:
            nx, ny = _map_xy_norm(wx, wy)
            return (nx, ny * aspect_y)

        layer_linetypes: dict[str, str] = {}
        try:
            for layer in doc.layers:
                layer_linetypes[str(layer.dxf.name).lower()] = str(
                    getattr(layer.dxf, "linetype", "CONTINUOUS") or "CONTINUOUS"
                ).upper()
        except Exception:  # noqa: BLE001
            pass

        for entity in iter_expanded_dxf_entities(msp):
            kind = entity.dxftype()
            diagnostics.total_raw_primitives += 1

            if kind == "LEADER":
                try:
                    verts = list(entity.vertices)
                    if len(verts) >= 2:
                        tip_n = _map_xy_norm(float(verts[0].x), float(verts[0].y))
                        tail_n = _map_xy_norm(float(verts[-1].x), float(verts[-1].y))
                        llen = math.hypot(tip_n[0] - tail_n[0], (tip_n[1] - tail_n[1]) * aspect_y)
                        if 0.003 <= llen <= 0.14:
                            leader_cues.append(
                                LeaderCue(
                                    tail=NormalizedPoint(
                                        x=min(max(tail_n[0], 0.0), 1.0),
                                        y=min(max(tail_n[1], 0.0), 1.0),
                                    ),
                                    tip=NormalizedPoint(
                                        x=min(max(tip_n[0], 0.0), 1.0),
                                        y=min(max(tip_n[1], 0.0), 1.0),
                                    ),
                                    length=llen,
                                )
                            )
                except Exception:  # noqa: BLE001
                    pass
                continue

            if kind not in {"LWPOLYLINE", "POLYLINE", "LINE"}:
                continue

            if not _is_c2_continuous_dxf_entity(entity, layer_linetypes):
                diagnostics.filtered_dashed_or_exploded_segments += 1
                continue

            if kind == "LINE":
                ax_n, ay_n = _map_xy_norm(float(entity.dxf.start.x), float(entity.dxf.start.y))
                bx_n, by_n = _map_xy_norm(float(entity.dxf.end.x), float(entity.dxf.end.y))
                if (
                    -0.02 <= ax_n <= 1.02
                    and -0.02 <= ay_n <= 1.02
                    and -0.02 <= bx_n <= 1.02
                    and -0.02 <= by_n <= 1.02
                ):
                    ax, ay = ax_n, ay_n * aspect_y
                    bx, by = bx_n, by_n * aspect_y
                    if math.hypot(bx - ax, by - ay) >= 0.0010:
                        open_segs_iso.append((ax, ay, bx, by))
            else:
                try:
                    pts_raw = (
                        [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
                        if kind == "LWPOLYLINE"
                        else [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
                    )
                except Exception:  # noqa: BLE001
                    continue
                if len(pts_raw) < 2:
                    continue
                mapped_iso = [_map_xy_iso(x, y) for x, y in pts_raw]
                is_closed = bool(getattr(entity, "closed", False)) or (
                    len(mapped_iso) >= 3
                    and math.hypot(mapped_iso[0][0] - mapped_iso[-1][0], mapped_iso[0][1] - mapped_iso[-1][1]) <= 0.002
                )
                for i in range(len(mapped_iso) - 1):
                    ax, ay = mapped_iso[i]
                    bx, by = mapped_iso[i + 1]
                    if math.hypot(bx - ax, by - ay) >= 0.0010:
                        open_segs_iso.append((ax, ay, bx, by))
                if is_closed and len(mapped_iso) >= 3:
                    open_segs_iso.append(
                        (mapped_iso[-1][0], mapped_iso[-1][1], mapped_iso[0][0], mapped_iso[0][1])
                    )
                    p = _clean_poly(ShapelyPolygon(mapped_iso))
                    if p is not None and min_area_iso <= p.area <= max_area_iso:
                        minx, miny, maxx, maxy = p.bounds
                        if not ((maxx - minx) > 0.90 and (maxy - miny) / max(aspect_y, 1e-6) > 0.90):
                            direct_polys_iso.append(p)

        diagnostics.kept_dark_continuous_segments = len(open_segs_iso)
        diagnostics.leader_cues_extracted = len(leader_cues)
        poly_faces = _polygonize_two_stage_iso(open_segs_iso, aspect_y, diagnostics)
        all_faces, _ = _merge_unique_iso_faces(direct_polys_iso, poly_faces)
        return all_faces, leader_cues, aspect_y
    except Exception as exc:  # noqa: BLE001
        diagnostics.notes.append(f"DXF continuous extractor error: {exc}")
        return [], [], aspect_y


def _extract_raster_dark_continuous_faces(
    plot_bgr: np.ndarray | None,
    diagnostics: Condition2PolygonizationDiagnostics,
) -> tuple[list[ShapelyPolygon], float]:
    """Raster-only fallback for scanned PNG/JPG pile layouts: keep dark continuous contours in isotropic space."""
    if plot_bgr is None or plot_bgr.size == 0:
        return [], 1.0
    h, w = plot_bgr.shape[:2]
    scale = min(1400.0 / max(w, 1), 1.0)
    work = cv2.resize(plot_bgr, (max(int(w * scale), 64), max(int(h * scale), 64))) if scale < 1.0 else plot_bgr
    wh, ww = work.shape[:2]
    aspect_y = float(wh) / max(float(ww), 1.0)
    diagnostics.viewport_aspect_h_over_w = round(aspect_y, 4)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    dark_mask = ((gray < 105) & (hsv[:, :, 1] < 65)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    faces_iso: list[ShapelyPolygon] = []
    img_area = float(ww * wh)
    for cnt in contours:
        c_area_norm = float(cv2.contourArea(cnt)) / max(img_area, 1.0)
        if not (_CAP_MIN_AREA_NORM <= c_area_norm <= _RAFT_MAX_AREA_NORM):
            continue
        eps = 0.008 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 4:
            continue
        # Isotropic coords: divide BOTH x and y by ww (so y_iso = (y/wh) * (wh/ww) = y/ww)
        pts_iso = [(float(p[0][0]) / ww, float(p[0][1]) / ww) for p in approx]
        poly = _clean_poly(ShapelyPolygon(pts_iso))
        if poly is not None:
            faces_iso.append(poly)
    diagnostics.stage1_exact_closed_faces = len(faces_iso)
    return faces_iso, aspect_y


def _reassemble_wall_sliced_subfaces_iso(
    slice_pool_iso: list[ShapelyPolygon],
    raft_polys_iso: list[tuple[ShapelyPolygon, float]],
    plan_tag_pts_iso: list[ShapelyPoint],
    aspect_y: float,
    diagnostics: Condition2PolygonizationDiagnostics,
) -> list[ShapelyPolygon]:
    """Conservatively reassemble adjacent wall-sliced non-raft sub-faces into intact pile caps.

    Enforces ALL 5 mandatory anti-merge guards:
    1. Neither face is a quarantined Raft, and union never encloses a quarantined Raft.
    2. Distinct `PC*` Callout Guard: never merges two touching faces that each have a DIFFERENT
       closest plan `PC*` tag within `_ANTI_MERGE_TAG_RADIUS_ISO` (prevents merging sibling caps!).
    3. Geometry Gain: union achieves high rectangularity/solidity (`>= 0.85`), compactness (`>= 0.35`),
       and clean isotropic aspect (`<= 5.0`), without degrading solidity.
    4. Shared Positive Boundary Edge (`>= 0.0020` isotropic): never jumps across white corridors.
    5. Cap-Compatible Area Bound (`area_norm <= 0.025`).
    """
    if len(slice_pool_iso) < 2:
        return []

    def _closest_distinct_tag_idx(poly: ShapelyPolygon) -> int | None:
        if not plan_tag_pts_iso:
            return None
        best: tuple[float, int] | None = None
        for ti, pt in enumerate(plan_tag_pts_iso):
            d = float(poly.distance(pt))
            if d <= _ANTI_MERGE_TAG_RADIUS_ISO and (best is None or d < best[0]):
                best = (d, ti)
        return best[1] if best is not None else None

    tag_owner = [_closest_distinct_tag_idx(f) for f in slice_pool_iso]
    metrics_cache = [_poly_geometry_metrics_iso(f, aspect_y) for f in slice_pool_iso]
    reassembled: list[ShapelyPolygon] = []

    n = len(slice_pool_iso)
    for i in range(n):
        fa = slice_pool_iso[i]
        area_a, sol_a, comp_a, asp_a = metrics_cache[i]
        # At least one face in the pair must look like a narrow/sliced cap piece
        # (prevents attempting merges between already-complete square caps!)
        is_sliced_a = asp_a >= 2.2 or comp_a < 0.55 or area_a <= 0.0005
        ax0, ay0, ax1, ay1 = fa.bounds

        for j in range(i + 1, n):
            fb = slice_pool_iso[j]
            area_b, sol_b, comp_b, asp_b = metrics_cache[j]
            is_sliced_b = asp_b >= 2.2 or comp_b < 0.55 or area_b <= 0.0005
            if not (is_sliced_a or is_sliced_b):
                continue

            bx0, by0, bx1, by1 = fb.bounds
            if bx1 < ax0 - 0.001 or bx0 > ax1 + 0.001 or by1 < ay0 - 0.001 or by0 > ay1 + 0.001:
                continue

            # Guard 5: Cap-compatible combined area
            if (area_a + area_b) > _REASSEMBLE_MAX_AREA_NORM:
                continue

            # Guard 2: Distinct PC* callout anti-merge guard
            ta, tb = tag_owner[i], tag_owner[j]
            if ta is not None and tb is not None and ta != tb:
                continue

            # Guard 4: Must share a real positive-length straight edge (no corridor jumping!)
            try:
                shared = fa.boundary.intersection(fb.boundary)
                shared_len = float(shared.length) if not shared.is_empty else 0.0
            except Exception:  # noqa: BLE001
                shared_len = 0.0
            if shared_len < _REASSEMBLE_MIN_SHARED_EDGE_ISO:
                continue
            min_perim_side = min(
                max(ax1 - ax0, ay1 - ay0),
                max(bx1 - bx0, by1 - by0),
            )
            if shared_len < min_perim_side * 0.55:
                continue

            # Guard 3: Union must form a clean compact high-solidity cap polygon
            merged_geom = unary_union([fa, fb])
            u_poly = _clean_poly(merged_geom)
            if u_poly is None:
                continue
            u_solid = _clean_poly(ShapelyPolygon(u_poly.exterior.coords))
            if u_solid is None:
                continue
            u_area_norm, u_sol, u_comp, u_asp = _poly_geometry_metrics_iso(u_solid, aspect_y)
            if u_area_norm > _REASSEMBLE_MAX_AREA_NORM:
                continue
            if (
                u_sol < _REASSEMBLE_MIN_SOLIDITY
                or u_comp < _REASSEMBLE_MIN_COMPACTNESS
                or u_asp > _REASSEMBLE_MAX_ASPECT
            ):
                continue
            if u_sol < max(sol_a, sol_b) - 0.05:
                continue
            # Must strictly improve aspect or compactness over at least one sliced piece
            if u_asp >= min(asp_a, asp_b) and u_comp <= max(comp_a, comp_b):
                continue

            # Guard 1: Union must never enclose or swallow a quarantined Raft face
            swallows_raft = False
            for r_poly, r_area_norm in raft_polys_iso:
                inter_r = u_solid.intersection(r_poly).area
                if inter_r <= 0.0:
                    continue
                frac_of_u = inter_r / max(u_solid.area, 1e-12)
                frac_of_r = inter_r / max(r_poly.area, 1e-12)
                if (frac_of_u >= 0.60 and u_area_norm >= r_area_norm * 0.45) or (
                    frac_of_r >= 0.80 and u_area_norm >= r_area_norm * 1.05
                ):
                    swallows_raft = True
                    break
            if swallows_raft:
                continue

            reassembled.append(u_solid)

    diagnostics.reassembled_subfaces = len(reassembled)
    return reassembled


def _classify_and_clean_cap_and_raft_faces_iso(
    raw_faces_iso: list[ShapelyPolygon],
    working_spans: list[RawTextSpan],
    plan_cap_anchors: list[NormalizedPoint] | None,
    aspect_y: float,
    source: CandidateSource,
    diagnostics: Condition2PolygonizationDiagnostics,
) -> tuple[list[CandidateCadPolygon], list[CandidateCadPolygon]]:
    """Classify isotropic faces into clean dark-continuous pile caps vs quarantined optional Rafts."""
    if not raw_faces_iso:
        return [], []

    raft_points_iso = [
        ShapelyPoint(sp.center.x, sp.center.y * aspect_y)
        for sp in working_spans
        if _RAFT_LABEL_RE.search(sp.text or "")
    ]
    callout_text_points_iso = [
        ShapelyPoint(sp.center.x, sp.center.y * aspect_y)
        for sp in working_spans
        if _CALLOUT_WRAPPER_TEXT_RE.search(sp.text or "")
    ]
    schedule_cell_points_iso = [
        ShapelyPoint(sp.center.x, sp.center.y * aspect_y)
        for sp in working_spans
        if _SCHEDULE_CELL_TEXT_RE.search(sp.text or "")
    ]
    plan_tag_pts_iso = [
        ShapelyPoint(pt.x, pt.y * aspect_y) for pt in (plan_cap_anchors or [])
    ]

    sched_y_min_iso = min((pt.y for pt in schedule_cell_points_iso), default=aspect_y)
    sched_x_min_iso = min((pt.x for pt in schedule_cell_points_iso), default=1.0)
    has_schedule_band = len(schedule_cell_points_iso) >= 6

    # Step 1: Deduplicate near-identical polygons (IoU >= 0.88) & drop full outer sheet borders
    deduped_iso: list[ShapelyPolygon] = []
    for f in sorted(raw_faces_iso, key=lambda g: g.area, reverse=True):
        minx, miny, maxx, maxy = f.bounds
        if (maxx - minx) > 0.90 and ((maxy - miny) / max(aspect_y, 1e-6)) > 0.90:
            diagnostics.rejected_non_structural_faces += 1
            continue
        is_dup = False
        for ex in deduped_iso:
            if ex.bounds[2] < minx or ex.bounds[0] > maxx or ex.bounds[3] < miny or ex.bounds[1] > maxy:
                continue
            inter = ex.intersection(f).area
            if inter > 0 and (inter / max(ex.union(f).area, 1e-12)) >= 0.88:
                is_dup = True
                break
        if not is_dup:
            deduped_iso.append(f)

    # Step 2: Quarantine Raft faces FIRST (smallest face enclosing each RAFT text span)
    raft_indices: set[int] = set()
    for rpt in raft_points_iso:
        enclosing = [
            (f.area, idx)
            for idx, f in enumerate(deduped_iso)
            if (f.area / max(aspect_y, 1e-6)) >= 0.0005 and f.contains(rpt)
        ]
        if enclosing:
            enclosing.sort(key=lambda item: item[0])
            raft_indices.add(enclosing[0][1])

    raft_candidates: list[CandidateCadPolygon] = []
    raft_polys_iso: list[tuple[ShapelyPolygon, float]] = []
    non_raft_faces_iso: list[ShapelyPolygon] = []
    for idx, f in enumerate(deduped_iso):
        if idx in raft_indices:
            f_solid = _clean_poly(ShapelyPolygon(f.exterior.coords)) or f
            r_area_norm = f_solid.area / max(aspect_y, 1e-6)
            raft_polys_iso.append((f_solid, r_area_norm))
            cand = _to_candidate(f_solid, aspect_y, f"c2-raft-{len(raft_candidates) + 1}", source)
            if cand is not None:
                raft_candidates.append(cand)
        else:
            non_raft_faces_iso.append(f)
    diagnostics.quarantined_raft_faces = len(raft_candidates)

    # Step 3a: Filter out schedule cells, text-wrapper frames, and Raft-enclosing outer loops;
    #          preserve wall-sliced narrow sub-faces in `slice_pool_iso` for guarded reassembly.
    def _is_schedule_or_text_or_raft_wrapper(
        f_solid: ShapelyPolygon,
        area_norm: float,
    ) -> str | None:
        if area_norm <= 0.005 and (
            any(f_solid.contains(spt) for spt in schedule_cell_points_iso)
            or (
                has_schedule_band
                and f_solid.bounds[1] >= sched_y_min_iso - 0.015 * aspect_y
                and f_solid.bounds[0] >= sched_x_min_iso - 0.06
            )
        ):
            return "schedule"

        contained_callout_cnt = sum(1 for cpt in callout_text_points_iso if f_solid.contains(cpt))
        norm_h = (f_solid.bounds[3] - f_solid.bounds[1]) / max(aspect_y, 1e-6)
        if (area_norm <= 0.0012 and contained_callout_cnt >= 1) or (
            area_norm <= 0.0055 and contained_callout_cnt >= 2 and norm_h <= 0.065
        ):
            return "text_wrapper"

        for r_poly, r_area_norm in raft_polys_iso:
            inter_r = f_solid.intersection(r_poly).area
            if inter_r <= 0.0:
                continue
            frac_of_f = inter_r / max(f_solid.area, 1e-12)
            frac_of_raft = inter_r / max(r_poly.area, 1e-12)
            if (frac_of_f >= 0.60 and area_norm >= r_area_norm * 0.50) or (
                frac_of_raft >= 0.80 and area_norm >= r_area_norm * 1.05
            ):
                return "raft_enclosure"
        return None

    pre_valid_iso: list[ShapelyPolygon] = []
    slice_pool_iso: list[ShapelyPolygon] = []
    for f in non_raft_faces_iso:
        f_solid = _clean_poly(ShapelyPolygon(f.exterior.coords))
        if f_solid is None:
            continue
        area_norm, solidity, compactness, aspect = _poly_geometry_metrics_iso(f_solid, aspect_y)
        if not (_CAP_MIN_AREA_NORM * 0.5 <= area_norm <= _CAP_MAX_AREA_NORM):
            diagnostics.rejected_non_structural_faces += 1
            continue

        reject_reason = _is_schedule_or_text_or_raft_wrapper(f_solid, area_norm)
        if reject_reason == "text_wrapper":
            diagnostics.rejected_text_wrapper_boxes += 1
            continue
        if reject_reason is not None:
            diagnostics.rejected_non_structural_faces += 1
            continue

        # Eligible for guarded sub-face reassembly if compact enough to be a wall-sliced half
        if area_norm <= 0.012 and solidity >= 0.60 and aspect <= 16.0:
            slice_pool_iso.append(f_solid)

        if (
            area_norm >= _CAP_MIN_AREA_NORM
            and solidity >= _CAP_MIN_SOLIDITY
            and compactness >= _CAP_MIN_COMPACTNESS
            and aspect <= _CAP_MAX_ASPECT
        ):
            pre_valid_iso.append(f_solid)
        else:
            diagnostics.rejected_non_structural_faces += 1

    # Step 3b: Guarded adjacent sub-face reassembly (recovers Raft/shear-wall sliced caps safely)
    reassembled_iso = _reassemble_wall_sliced_subfaces_iso(
        slice_pool_iso=slice_pool_iso,
        raft_polys_iso=raft_polys_iso,
        plan_tag_pts_iso=plan_tag_pts_iso,
        aspect_y=aspect_y,
        diagnostics=diagnostics,
    )
    valid_faces_iso, _ = _merge_unique_iso_faces(pre_valid_iso, reassembled_iso)

    # Step 4: Deduplicate identical solid exteriors (e.g., holed combined-pass face vs solid
    #         primary-tier face) AND absorb interior column/wall sub-faces strictly enclosed
    #         inside a larger pile cap.
    valid_faces_iso.sort(key=lambda g: g.area, reverse=True)
    outer_faces_iso: list[ShapelyPolygon] = []
    for f_solid in valid_faces_iso:
        enclosed_or_dup = False
        for parent in outer_faces_iso:
            if parent.area >= f_solid.area * 0.99:
                overlap_ratio = parent.intersection(f_solid).area / max(f_solid.area, 1e-12)
                if overlap_ratio >= 0.85:
                    enclosed_or_dup = True
                    if parent.area > f_solid.area * 1.15:
                        diagnostics.interior_subfaces_absorbed += 1
                    break
        if not enclosed_or_dup:
            outer_faces_iso.append(f_solid)

    cap_candidates: list[CandidateCadPolygon] = []
    for idx, poly_iso in enumerate(outer_faces_iso):
        cand = _to_candidate(poly_iso, aspect_y, f"c2-cap-{idx + 1}", source)
        if cand is not None:
            cap_candidates.append(cand)

    diagnostics.final_cap_candidates = len(cap_candidates)
    return cap_candidates, raft_candidates


def extract_condition2_dark_continuous_caps(
    primary_drawing_path: Path | None,
    plot_bgr: np.ndarray | None,
    working_spans: list[RawTextSpan],
    crop_box: PlotCropBox | None = None,
    text_only_pdf: bool = False,
    plan_cap_anchors: list[NormalizedPoint] | None = None,
) -> Condition2PolygonizationResult:
    """Entry point for Condition 2 isolated isotropic dark-continuous pile-cap polygon extraction."""
    diagnostics = Condition2PolygonizationDiagnostics()
    raw_faces_iso: list[ShapelyPolygon] = []
    leader_cues: list[LeaderCue] = []
    source: CandidateSource = "VECTOR_PDF"
    aspect_y = 1.0

    ext = primary_drawing_path.suffix.lower() if primary_drawing_path is not None else ""
    if primary_drawing_path is not None and primary_drawing_path.exists():
        if ext == ".pdf" and not text_only_pdf:
            diagnostics.source_kind = "VECTOR_PDF"
            source = "VECTOR_PDF"
            raw_faces_iso, leader_cues, aspect_y = _extract_pdf_dark_continuous_faces_and_leaders(
                primary_drawing_path, crop_box, diagnostics
            )
        elif ext in {".dxf", ".dwg"}:
            diagnostics.source_kind = "VECTOR_DXF"
            source = "VECTOR_DXF"
            raw_faces_iso, leader_cues, aspect_y = _extract_dxf_continuous_faces_and_leaders(
                primary_drawing_path, crop_box, diagnostics
            )

    if not raw_faces_iso and not text_only_pdf and plot_bgr is not None:
        diagnostics.source_kind = "RASTER_DARK_CONTINUOUS"
        source = "RASTER_CONTOUR"
        raw_faces_iso, aspect_y = _extract_raster_dark_continuous_faces(plot_bgr, diagnostics)

    cap_candidates, raft_candidates = _classify_and_clean_cap_and_raft_faces_iso(
        raw_faces_iso=raw_faces_iso,
        working_spans=working_spans,
        plan_cap_anchors=plan_cap_anchors,
        aspect_y=aspect_y,
        source=source,
        diagnostics=diagnostics,
    )
    return Condition2PolygonizationResult(
        cap_candidates=cap_candidates,
        raft_candidates=raft_candidates,
        leader_cues=leader_cues,
        viewport_aspect_h_over_w=aspect_y,
        diagnostics=diagnostics,
    )

"""Rule 4: Adaptive Collision-Free Callout Label Layout Solver (1:1 Screen & A3 PDF Parity).

Computes normalized `[0..1]` callout pill center positions `(label_x, label_y)` for any
level count (1 to 25+ levels):
1. When `> 8` unique excavation levels exist, displays **one clean callout pill per unique
   level group** (on the primary/largest zone of that group with `show_callout=True`), while
   all sibling zones in that group remain filled in their shared group color.
2. **Adaptive Inside-Polygon vs Perimeter Placement:** Places the pill directly **inside**
   a large zone when the pill fits comfortably inside that polygon without colliding with
   other pills; otherwise places it cleanly along the **exterior plot perimeter** with a
   crisp black leader line & centroid anchor dot.
3. Strictly clamps every pill bounding box inside `x ∈ [0.05, 0.88]` and `y ∈ [0.05, 0.94]`,
   guaranteeing zero overlap with the right-side 22% `NOTES & LEGEND` strip.
4. Preserves engineer-dragged `(label_x, label_y)` positions untouched unless
   `force_recompute=True`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal

from shapely.geometry import Polygon as ShapelyPolygon, box as shapely_box

from app.schemas.canonical import PlotZone

# Strict legend-safe bounds within the 78% plot viewport
DEFAULT_PILL_HALF_W = 0.072
DEFAULT_PILL_HALF_H = 0.0145
MIN_PAD_X = 0.010
MIN_PAD_Y = 0.010
COMPACT_PAD_X = 0.005
COMPACT_PAD_Y = 0.004
EDGE_X_MIN = 0.05
EDGE_X_MAX = 0.88  # Guarantees zero right-edge overflow into the 22% NOTES & LEGEND strip
EDGE_Y_MIN = 0.05
EDGE_Y_MAX = 0.94
COMPACT_LEVEL_THRESHOLD = 8


@dataclass
class _PillBox:
    zone_id: str
    cx: float
    cy: float
    half_w: float
    half_h: float
    anchor_x: float
    anchor_y: float
    locked: bool = False
    zone_poly: ShapelyPolygon | None = None


def format_dual_elevation_label(
    level_id: str,
    excavation_level_dmd: Decimal | str,
    raw_elevation_m: Decimal | str | None = None,
    *,
    for_legend: bool = False,
) -> str:
    """Format unified dual-datum callout/legend label showing Local & DMD values together.

    - Dual-datum (`raw_elevation_m != excavation_level_dmd` by >= 0.01 m):
      - Pill:   `Level 01 / -5.50 = -0.97m DMD`
      - Legend: `Level 01: -5.50 = -0.97 M DMD`
    - Direct DMD (no distinct local datum offset):
      - Pill:   `Level 01 / -0.97m DMD`
      - Legend: `Level 01: -0.97 M DMD`
    """
    dmd = Decimal(str(excavation_level_dmd))
    has_distinct_local = False
    raw_dec: Decimal | None = None
    if raw_elevation_m is not None:
        try:
            raw_dec = Decimal(str(raw_elevation_m))
            has_distinct_local = abs(dmd - raw_dec) >= Decimal("0.01")
        except Exception:  # noqa: BLE001
            has_distinct_local = False

    if for_legend:
        if has_distinct_local and raw_dec is not None:
            return f"{level_id}: {raw_dec:+.2f} = {dmd:+.2f} M DMD"
        return f"{level_id}: {dmd:+.2f} M DMD"

    if has_distinct_local and raw_dec is not None:
        return f"{level_id} / {raw_dec:+.2f} = {dmd:+.2f}m DMD"
    return f"{level_id} / {dmd:+.2f}m DMD"


def estimate_pill_half_size(zone: PlotZone, compact: bool = False) -> tuple[float, float]:
    """Estimate normalized `(half_w, half_h)` for a zone's callout pill (single or dual-datum)."""
    label_text = format_dual_elevation_label(
        zone.level_id,
        zone.excavation_level_dmd,
        zone.raw_elevation_m,
        for_legend=False,
    )
    if compact:
        full_w = min(max(len(label_text) * 0.0040 + 0.018, 0.095), 0.175)
        full_h = 0.021
    else:
        full_w = min(max(len(label_text) * 0.0050 + 0.026, 0.115), 0.255)
        full_h = 0.028
    return full_w * 0.5, full_h * 0.5


def _clamp_pill(cx: float, cy: float, half_w: float, half_h: float) -> tuple[float, float]:
    """Clamp pill center so its full bounding box stays strictly within x∈[0.05, 0.88], y∈[0.05, 0.94]."""
    min_x = EDGE_X_MIN + half_w
    max_x = EDGE_X_MAX - half_w
    min_y = EDGE_Y_MIN + half_h
    max_y = EDGE_Y_MAX - half_h
    if min_x > max_x:
        min_x = max_x = (EDGE_X_MIN + EDGE_X_MAX) * 0.5
    if min_y > max_y:
        min_y = max_y = (EDGE_Y_MIN + EDGE_Y_MAX) * 0.5
    return min(max(cx, min_x), max_x), min(max(cy, min_y), max_y)


def _boxes_overlap(
    a: _PillBox,
    b: _PillBox,
    pad_x: float = MIN_PAD_X,
    pad_y: float = MIN_PAD_Y,
) -> bool:
    dx = abs(a.cx - b.cx)
    dy = abs(a.cy - b.cy)
    return dx < (a.half_w + b.half_w + pad_x) and dy < (a.half_h + b.half_h + pad_y)


def _overlap_amount(a: _PillBox, b: _PillBox, pad_x: float, pad_y: float) -> tuple[float, float]:
    req_x = a.half_w + b.half_w + pad_x
    req_y = a.half_h + b.half_h + pad_y
    ox = req_x - abs(a.cx - b.cx)
    oy = req_y - abs(a.cy - b.cy)
    return ox, oy


def nearest_pill_edge_point(
    anchor_x: float,
    anchor_y: float,
    pill_cx: float,
    pill_cy: float,
    pill_w: float,
    pill_h: float,
) -> tuple[float, float]:
    """Compute the closest point on a callout pill's perimeter facing `(anchor_x, anchor_y)`."""
    half_w = pill_w * 0.5
    half_h = pill_h * 0.5
    dx = anchor_x - pill_cx
    dy = anchor_y - pill_cy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return pill_cx, pill_cy
    scale_x = half_w / abs(dx) if abs(dx) > 1e-6 else float("inf")
    scale_y = half_h / abs(dy) if abs(dy) > 1e-6 else float("inf")
    t = min(scale_x, scale_y, 1.0)
    return pill_cx + dx * t, pill_cy + dy * t


def _select_callout_zone_ids(zones: list[PlotZone]) -> set[str]:
    """Select visible callout zones: 1 primary (largest) zone per level on dense multi-zone layouts.

    Preserves per-zone callouts on standard <=8-level sheets with <=16 total zones, while
    collapsing dense multi-cap pile layouts (e.g., 76 pile caps across 7 levels) or >8-level
    sheets to one crisp, collision-free callout pill per unique excavation level.
    """
    unique_level_ids = {z.level_id for z in zones}
    collapse_to_one_per_level = (
        len(unique_level_ids) > COMPACT_LEVEL_THRESHOLD
        or len(zones) > max(len(unique_level_ids) * 2, 16)
    )
    if not collapse_to_one_per_level:
        return {z.zone_id for z in zones}

    primary_by_level: dict[str, PlotZone] = {}
    for z in zones:
        cur = primary_by_level.get(z.level_id)
        if cur is None or (z.raw_area_sqm, -z.z_index) > (cur.raw_area_sqm, -cur.z_index):
            primary_by_level[z.level_id] = z
    return {z.zone_id for z in primary_by_level.values()}


def _pill_fits_inside_polygon(
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    zone_poly: ShapelyPolygon | None,
) -> bool:
    """Return True if the callout pill fits comfortably inside a large zone polygon."""
    if zone_poly is None or zone_poly.is_empty:
        return False
    # Require slight breathing room (0.004) inside the polygon edges
    margin = 0.004
    pill_rect = shapely_box(
        cx - half_w - margin,
        cy - half_h - margin,
        cx + half_w + margin,
        cy + half_h + margin,
    )
    try:
        return bool(zone_poly.contains(pill_rect))
    except Exception:  # noqa: BLE001
        return False


def check_callout_overlaps(zones: list[PlotZone]) -> list[tuple[str, str]]:
    """Return list of overlapping visible `(zone_id_a, zone_id_b)` pill pairs for testing."""
    visible = [z for z in zones if z.show_callout]
    compact = len(visible) > COMPACT_LEVEL_THRESHOLD
    boxes: list[_PillBox] = []
    for z in visible:
        hw, hh = estimate_pill_half_size(z, compact=compact)
        cx = z.label_x if z.label_x is not None else z.label_anchor.x
        cy = z.label_y if z.label_y is not None else z.label_anchor.y
        boxes.append(_PillBox(z.zone_id, cx, cy, hw, hh, z.label_anchor.x, z.label_anchor.y))

    overlaps: list[tuple[str, str]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _boxes_overlap(boxes[i], boxes[j], pad_x=0.0, pad_y=0.0):
                overlaps.append((boxes[i].zone_id, boxes[j].zone_id))
    return overlaps


def check_callout_bounds(zones: list[PlotZone], eps: float = 1e-3) -> list[str]:
    """Return any visible zone IDs whose callout pill edges exceed x∈[0.05, 0.88] or y∈[0.05, 0.94]."""
    visible = [z for z in zones if z.show_callout]
    compact = len(visible) > COMPACT_LEVEL_THRESHOLD
    out_of_bounds: list[str] = []
    for z in visible:
        hw, hh = estimate_pill_half_size(z, compact=compact)
        cx = z.label_x if z.label_x is not None else z.label_anchor.x
        cy = z.label_y if z.label_y is not None else z.label_anchor.y
        if (
            (cx - hw) < EDGE_X_MIN - eps
            or (cx + hw) > EDGE_X_MAX + eps
            or (cy - hh) < EDGE_Y_MIN - eps
            or (cy + hh) > EDGE_Y_MAX + eps
        ):
            out_of_bounds.append(z.zone_id)
    return out_of_bounds


def _compute_plot_footprint_bbox(zones: list[PlotZone]) -> tuple[float, float, float, float]:
    """Compute bounding box `(x0, y0, x1, y1)` of all zone vertices to guide perimeter leader rails."""
    xs: list[float] = []
    ys: list[float] = []
    for z in zones:
        for pt in z.points:
            xs.append(pt.x)
            ys.append(pt.y)
    if not xs or not ys:
        return 0.20, 0.20, 0.72, 0.80
    return min(xs), min(ys), max(xs), max(ys)


def _zone_to_shapely(zone: PlotZone) -> ShapelyPolygon | None:
    if len(zone.points) < 3:
        return None
    try:
        p = ShapelyPolygon([(pt.x, pt.y) for pt in zone.points])
        if not p.is_valid:
            p = p.buffer(0)
        return p if isinstance(p, ShapelyPolygon) and not p.is_empty else None
    except Exception:  # noqa: BLE001
        return None


def compute_collision_free_labels(
    zones: list[PlotZone],
    force_recompute: bool = False,
) -> list[PlotZone]:
    """Resolve adaptive inside-polygon or perimeter collision-free `(label_x, label_y)` coordinates.

    Handles any level count (1 to 25+ levels) cleanly within `x ∈ [0.05, 0.88]`, `y ∈ [0.05, 0.94]`.
    """
    if not zones:
        return []

    visible_ids = _select_callout_zone_ids(zones)
    active_zones = [z for z in zones if z.zone_id in visible_ids]
    compact = len(active_zones) > COMPACT_LEVEL_THRESHOLD
    pad_x = COMPACT_PAD_X if compact else MIN_PAD_X
    pad_y = COMPACT_PAD_Y if compact else MIN_PAD_Y

    foot_x0, foot_y0, foot_x1, foot_y1 = _compute_plot_footprint_bbox(zones)

    boxes: list[_PillBox] = []
    for idx, z in enumerate(active_zones):
        hw, hh = estimate_pill_half_size(z, compact=compact)
        ax, ay = z.label_anchor.x, z.label_anchor.y
        zpoly = _zone_to_shapely(z)
        has_custom = (not force_recompute) and (z.label_x is not None and z.label_y is not None)
        if has_custom:
            cx, cy = _clamp_pill(float(z.label_x), float(z.label_y), hw, hh)
            boxes.append(_PillBox(z.zone_id, cx, cy, hw, hh, ax, ay, locked=True, zone_poly=zpoly))
        else:
            angle = idx * 2.399963229728653
            dist = 0.085
            raw_x = ax + math.cos(angle) * dist * 1.4
            raw_y = ay + math.sin(angle) * dist
            cx, cy = _clamp_pill(raw_x, raw_y, hw, hh)
            boxes.append(_PillBox(z.zone_id, cx, cy, hw, hh, ax, ay, locked=False, zone_poly=zpoly))

    # Pass 1: Inside-large-polygon first, then perimeter-ring & radial candidates
    placed: list[_PillBox] = [b for b in boxes if b.locked]
    unlocked = [b for b in boxes if not b.locked]
    unlocked.sort(key=lambda b: (round(b.anchor_y, 3), round(b.anchor_x, 3), b.zone_id))

    radial_angles = [i * (math.pi / 8.0) for i in range(16)]
    radial_radii = [0.05, 0.10, 0.16, 0.23, 0.31, 0.42]

    for box in unlocked:
        best_pos: tuple[float, float] | None = None
        best_cost = float("inf")

        # Stage 1A: Prefer placing pill cleanly INSIDE large polygons (no crossing leader lines)
        in_cx, in_cy = _clamp_pill(box.anchor_x, box.anchor_y, box.half_w, box.half_h)
        if _pill_fits_inside_polygon(in_cx, in_cy, box.half_w, box.half_h, box.zone_poly):
            probe = _PillBox(
                box.zone_id, in_cx, in_cy, box.half_w, box.half_h, box.anchor_x, box.anchor_y
            )
            if not any(_boxes_overlap(probe, other, pad_x=pad_x, pad_y=pad_y) for other in placed):
                best_pos = (in_cx, in_cy)

        # Stage 1B: Exterior plot perimeter rails (left, right <= 0.88, top, bottom) for small pits
        if best_pos is None:
            top_rail_y = max(EDGE_Y_MIN + box.half_h, foot_y0 - box.half_h - 0.022)
            bot_rail_y = min(EDGE_Y_MAX - box.half_h, foot_y1 + box.half_h + 0.022)
            left_rail_x = max(EDGE_X_MIN + box.half_w, foot_x0 - box.half_w - 0.018)
            right_rail_x = min(EDGE_X_MAX - box.half_w, foot_x1 + box.half_w + 0.018)

            perimeter_candidates: list[tuple[float, float]] = []
            for k in range(30):
                ry = EDGE_Y_MIN + box.half_h + k * ((EDGE_Y_MAX - EDGE_Y_MIN - 2 * box.half_h) / 29.0)
                perimeter_candidates.append((left_rail_x, ry))
                perimeter_candidates.append((right_rail_x, ry))
                perimeter_candidates.append((EDGE_X_MIN + box.half_w, ry))
                perimeter_candidates.append((EDGE_X_MAX - box.half_w, ry))
            for k in range(8):
                rx = EDGE_X_MIN + box.half_w + k * ((EDGE_X_MAX - EDGE_X_MIN - 2 * box.half_w) / 7.0)
                perimeter_candidates.append((rx, top_rail_y))
                perimeter_candidates.append((rx, bot_rail_y))
                perimeter_candidates.append((rx, EDGE_Y_MIN + box.half_h))
                perimeter_candidates.append((rx, EDGE_Y_MAX - box.half_h))

            max_leader = 0.58 if compact else 0.38
            for raw_cx, raw_cy in perimeter_candidates:
                cand_x, cand_y = _clamp_pill(raw_cx, raw_cy, box.half_w, box.half_h)
                probe = _PillBox(
                    box.zone_id, cand_x, cand_y, box.half_w, box.half_h, box.anchor_x, box.anchor_y
                )
                if not any(_boxes_overlap(probe, other, pad_x=pad_x, pad_y=pad_y) for other in placed):
                    dist_cost = math.hypot(cand_x - box.anchor_x, cand_y - box.anchor_y)
                    if dist_cost <= max_leader and dist_cost < best_cost:
                        best_cost = dist_cost
                        best_pos = (cand_x, cand_y)

        # Stage 1C: Radial search fallback
        if best_pos is None:
            for radius in radial_radii:
                for angle in radial_angles:
                    cand_x, cand_y = _clamp_pill(
                        box.anchor_x + math.cos(angle) * radius * 1.35,
                        box.anchor_y + math.sin(angle) * radius,
                        box.half_w,
                        box.half_h,
                    )
                    probe = _PillBox(
                        box.zone_id, cand_x, cand_y, box.half_w, box.half_h, box.anchor_x, box.anchor_y
                    )
                    if not any(_boxes_overlap(probe, other, pad_x=pad_x, pad_y=pad_y) for other in placed):
                        dist_cost = math.hypot(cand_x - box.anchor_x, cand_y - box.anchor_y)
                        if dist_cost < best_cost:
                            best_cost = dist_cost
                            best_pos = (cand_x, cand_y)
                if best_pos is not None:
                    break

        if best_pos is not None:
            box.cx, box.cy = best_pos
        placed.append(box)

    # Pass 2: Iterative minimum-translation repulsion
    for _ in range(140):
        moved_any = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if not _boxes_overlap(a, b, pad_x=pad_x, pad_y=pad_y):
                    continue
                ox, oy = _overlap_amount(a, b, pad_x=pad_x, pad_y=pad_y)
                if ox <= 0 or oy <= 0:
                    continue
                moved_any = True
                if oy <= ox:
                    direction = -1.0 if a.cy <= b.cy else 1.0
                    shift = (oy * 0.52) + 0.002
                    if not a.locked and not b.locked:
                        a.cy += direction * shift
                        b.cy -= direction * shift
                    elif not a.locked:
                        a.cy += direction * (oy + 0.004)
                    elif not b.locked:
                        b.cy -= direction * (oy + 0.004)
                else:
                    direction = -1.0 if a.cx <= b.cx else 1.0
                    shift = (ox * 0.52) + 0.002
                    if not a.locked and not b.locked:
                        a.cx += direction * shift
                        b.cx -= direction * shift
                    elif not a.locked:
                        a.cx += direction * (ox + 0.004)
                    elif not b.locked:
                        b.cx -= direction * (ox + 0.004)

                a.cx, a.cy = _clamp_pill(a.cx, a.cy, a.half_w, a.half_h)
                b.cx, b.cy = _clamp_pill(b.cx, b.cy, b.half_w, b.half_h)

        if not moved_any:
            break

    # Pass 3: Dense 6x28 legend-safe grid fallback for up to 25+ simultaneous levels
    for idx, box in enumerate(boxes):
        if box.locked:
            continue
        others = [o for k, o in enumerate(boxes) if k != idx]
        if not any(_boxes_overlap(box, o, pad_x=pad_x, pad_y=pad_y) for o in others):
            continue
        best_slot: tuple[float, float] | None = None
        best_dist = float("inf")
        cols = [0.11, 0.25, 0.39, 0.53, 0.67, 0.81]
        rows = [round(0.062 + r * 0.032, 4) for r in range(28)]
        for gx in cols:
            for gy in rows:
                cx, cy = _clamp_pill(gx, gy, box.half_w, box.half_h)
                probe = _PillBox(
                    box.zone_id, cx, cy, box.half_w, box.half_h, box.anchor_x, box.anchor_y
                )
                if not any(_boxes_overlap(probe, o, pad_x=pad_x, pad_y=pad_y) for o in others):
                    d = math.hypot(cx - box.anchor_x, cy - box.anchor_y)
                    if d < best_dist:
                        best_dist = d
                        best_slot = (cx, cy)
        if best_slot is not None:
            box.cx, box.cy = best_slot

    pos_by_id = {b.zone_id: (round(b.cx, 4), round(b.cy, 4)) for b in boxes}
    result: list[PlotZone] = []
    for z in zones:
        if z.zone_id in pos_by_id:
            result.append(
                z.model_copy(
                    update={
                        "label_x": pos_by_id[z.zone_id][0],
                        "label_y": pos_by_id[z.zone_id][1],
                        "show_callout": True,
                    }
                )
            )
        else:
            result.append(
                z.model_copy(
                    update={
                        "label_x": None,
                        "label_y": None,
                        "show_callout": False,
                    }
                )
            )
    return result

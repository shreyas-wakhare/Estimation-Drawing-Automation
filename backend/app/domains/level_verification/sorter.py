"""Deterministic level deduplication, shallowest-to-deepest sorting, and drawdown arithmetic.

Geotechnical Elevation Convention (DMD):
    Higher numerical DMD values are SHALLOWER (e.g., `-0.97 m DMD` is shallower than `-4.89 m DMD`).
    Therefore sorting unique excavation levels from shallowest to deepest orders elevations
    strictly descending (`Level 01` = shallowest, `Level N` = deepest).

Required Dewatering Drawdown Formula:
    Drawdown (m) = max(0.00, Natural Water Level (DMD) - Excavation Level (DMD))
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from app.domains.drawing_extraction.base import ExtractedCallout
from app.domains.level_verification.color_assigner import assign_level_color
from app.schemas.canonical import ConfidenceLevel, LevelPin, PlotZone, UniqueLevel

TWO_DP = Decimal("0.01")
LEVEL_MERGE_TOLERANCE_M = Decimal("0.01")


def lookup_level_for_elevation(
    elevation_dmd: Decimal,
    level_lookup: dict[Decimal, tuple[str, str]],
    tolerance_m: Decimal = LEVEL_MERGE_TOLERANCE_M,
) -> tuple[str, str] | None:
    """Resolve `(level_id, color_hex)` for an elevation using exact match or `<= 0.01m` tolerance."""
    q_elev = quantize_m(elevation_dmd)
    direct = level_lookup.get(q_elev)
    if direct is not None:
        return direct
    for key, val in level_lookup.items():
        if abs(q_elev - key) <= tolerance_m:
            return val
    return None

_CONFIDENCE_RANK: dict[ConfidenceLevel, int] = {
    ConfidenceLevel.LOW: 0,
    ConfidenceLevel.MEDIUM: 1,
    ConfidenceLevel.HIGH: 2,
}


def quantize_m(value: Decimal) -> Decimal:
    """Round any Decimal meter value to 2 decimal places."""
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def compute_required_drawdown_m(
    natural_water_level_dmd: Decimal | None,
    excavation_level_dmd: Decimal,
) -> Decimal:
    """Calculate required dewatering drawdown relative to GWT in meters.

    If excavation sits above the Groundwater Table (`GWT < Excavation Level`),
    required drawdown clamps to `0.00 m`. If GWT is unknown (`None`), returns
    `0.00 m` (and the level is flagged for Stage 3 engineer review).
    """
    if natural_water_level_dmd is None:
        return Decimal("0.00")
    diff = quantize_m(natural_water_level_dmd - excavation_level_dmd)
    return max(Decimal("0.00"), diff)


def deduplicate_and_sort_levels(
    callouts: list[ExtractedCallout],
    natural_water_level_dmd: Decimal | None,
    tolerance_m: Decimal = LEVEL_MERGE_TOLERANCE_M,
) -> tuple[list[UniqueLevel], dict[Decimal, tuple[str, str]]]:
    """Deduplicate excavation elevations within `0.01m`, sort shallowest-to-deepest, assign colors.

    Identical or near-identical elevations (`abs(a - b) <= tolerance_m`) are merged into a
    single canonical `Level XX` entry so no duplicate legend rows are produced.

    Returns:
        (unique_levels, level_lookup_by_elevation)
    """
    exact_groups: dict[Decimal, list[ExtractedCallout]] = {}
    for callout in callouts:
        if callout.excavation_level_dmd is None:
            continue
        q_elev = quantize_m(callout.excavation_level_dmd)
        exact_groups.setdefault(q_elev, []).append(callout)

    # Sort descending by DMD elevation so shallowest is Level 01 and deepest is Level N
    sorted_exact_keys = sorted(exact_groups.keys(), reverse=True)

    # Merge adjacent elevations within `tolerance_m` (default 0.01m) into canonical clusters
    merged_clusters: list[tuple[Decimal, list[Decimal], list[ExtractedCallout]]] = []
    for key in sorted_exact_keys:
        items = exact_groups[key]
        if merged_clusters and abs(merged_clusters[-1][0] - key) <= tolerance_m:
            rep_elev, member_keys, member_items = merged_clusters[-1]
            member_keys.append(key)
            member_items.extend(items)
            # Keep the elevation with the highest occurrence count (tie-break: shallower)
            best_elev = max(member_keys, key=lambda k: (len(exact_groups[k]), k))
            merged_clusters[-1] = (best_elev, member_keys, member_items)
        else:
            merged_clusters.append((key, [key], list(items)))

    levels: list[UniqueLevel] = []
    lookup: dict[Decimal, tuple[str, str]] = {}
    used_colors: set[str] = set()

    for idx, (elev, member_keys, group) in enumerate(merged_clusters):
        level_id = f"Level {idx + 1:02d}"
        color_hex = assign_level_color(idx, used_colors)
        used_colors.add(color_hex.upper())

        unique_tags: list[str] = []
        for item in group:
            if item.source_tag not in unique_tags:
                unique_tags.append(item.source_tag)

        worst_confidence = min(
            (item.confidence for item in group),
            key=lambda c: _CONFIDENCE_RANK[c],
        )
        needs_review = any(item.needs_review for item in group) or (
            natural_water_level_dmd is None
        )
        formula_audit = next(
            (item.formula_audit for item in group if item.formula_audit),
            None,
        )

        primary_item = group[0]
        raw_elev = (
            quantize_m(primary_item.raw_elevation_m)
            if primary_item.raw_elevation_m is not None
            else elev
        )
        datum_offset = quantize_m(primary_item.datum_offset_m)
        primary_anchor = next((item.anchor for item in group if item.anchor is not None), None)

        drawdown = compute_required_drawdown_m(natural_water_level_dmd, elev)
        levels.append(
            UniqueLevel(
                level_id=level_id,
                excavation_level_dmd=elev,
                raw_elevation_m=raw_elev,
                datum_offset_m=datum_offset,
                source_member_tag=", ".join(unique_tags)[:200],
                required_drawdown_m=drawdown,
                color_hex=color_hex,
                x_ratio=round(primary_anchor.x, 4) if primary_anchor else None,
                y_ratio=round(primary_anchor.y, 4) if primary_anchor else None,
                detection_source=primary_item.detection_source,
                pin_ids=[],
                zone_ids=[],
                zones_count=0,
                net_area_sqm=Decimal("0.00"),
                confidence=worst_confidence,
                needs_review=needs_review,
                formula_audit=formula_audit,
            )
        )
        lookup[elev] = (level_id, color_hex)
        for mk in member_keys:
            lookup[mk] = (level_id, color_hex)
        for item in group:
            if item.excavation_level_dmd is not None:
                lookup[item.excavation_level_dmd] = (level_id, color_hex)

    return levels, lookup


def build_level_pins(
    callouts: list[ExtractedCallout],
    level_lookup: dict[Decimal, tuple[str, str]],
) -> list[LevelPin]:
    """Create numbered LevelPin entries for every spatially positioned excavation callout."""
    pins: list[LevelPin] = []
    for item in callouts:
        if item.excavation_level_dmd is None or item.anchor is None:
            continue
        q_elev = quantize_m(item.excavation_level_dmd)
        level_entry = lookup_level_for_elevation(q_elev, level_lookup)
        if level_entry is None:
            continue
        level_id, _ = level_entry
        pin_id = f"P-{len(pins) + 1:02d}"
        item_raw = (
            quantize_m(item.raw_elevation_m) if item.raw_elevation_m is not None else q_elev
        )
        pins.append(
            LevelPin(
                pin_id=pin_id,
                level_id=level_id,
                raw_elevation_m=item_raw,
                excavation_level_dmd=q_elev,
                raw_text=item.raw_text or item.source_tag,
                x_ratio=round(item.anchor.x, 4),
                y_ratio=round(item.anchor.y, 4),
                detection_source=item.detection_source,
                confidence=item.confidence,
            )
        )
    return pins


def attach_zone_metrics_to_levels(
    levels: list[UniqueLevel],
    zones: list[PlotZone],
) -> list[UniqueLevel]:
    """Attach zone IDs, zone counts, and net non-overlapping areas to each UniqueLevel."""
    zones_by_level: dict[str, list[PlotZone]] = {lvl.level_id: [] for lvl in levels}
    for zone in zones:
        zones_by_level.setdefault(zone.level_id, []).append(zone)

    enriched: list[UniqueLevel] = []
    for lvl in levels:
        matched_zones = zones_by_level.get(lvl.level_id, [])
        net_area = quantize_m(
            sum((z.area_sqm for z in matched_zones), Decimal("0.00"))
        )
        enriched.append(
            lvl.model_copy(
                update={
                    "zone_ids": [z.zone_id for z in matched_zones],
                    "zones_count": len(matched_zones),
                    "net_area_sqm": net_area,
                }
            )
        )
    return enriched

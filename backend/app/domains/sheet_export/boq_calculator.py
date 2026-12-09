"""Deterministic Decimal dewatering system sizing and BOQ cost calculator.

Engineering Classification Rules (DWEX Dubai Standards):
    - `required_drawdown_m <= 0.00 m`:   `No Dewatering` (excavation sits above GWT)
    - `0.00 m < drawdown <= 4.50 m`:     `Wellpoint System` (single-stage vacuum wellpoints)
    - `drawdown > 4.50 m`:               `Deep Well System` (bored submersible deep wells)

All area, perimeter, equipment count, and AED cost calculations use Python `Decimal`
rounded to 2 decimal places (`0.01`) to avoid binary floating-point drift.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

from app.domains.sheet_export.schemas import (
    BoqLevelRow,
    BoqSummaryResponse,
    BoqZoneRow,
    DewateringRateConfig,
)
from app.schemas.canonical import EstimationWorkspace, PlotZone, UniqueLevel

TWO_DP = Decimal("0.01")
WELLPOINT_MAX_DRAWDOWN_M = Decimal("4.50")


def _q2(value: Decimal) -> Decimal:
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def _ceil_div(numerator: Decimal, denominator: Decimal) -> int:
    """Exact Decimal ceiling division returning an integer count."""
    if numerator <= Decimal("0") or denominator <= Decimal("0"):
        return 0
    return int((numerator / denominator).to_integral_value(rounding=ROUND_CEILING))


def classify_dewatering_system(required_drawdown_m: Decimal) -> str:
    """Classify recommended dewatering methodology from required drawdown depth."""
    if required_drawdown_m <= Decimal("0.00"):
        return "No Dewatering"
    if required_drawdown_m <= WELLPOINT_MAX_DRAWDOWN_M:
        return "Wellpoint System"
    return "Deep Well System"


def compute_level_boq_row(
    level: UniqueLevel,
    zones_for_level: list[PlotZone],
    rates: DewateringRateConfig,
) -> BoqLevelRow:
    """Compute net area, perimeter, equipment count, and AED cost for one verified level."""
    net_area = _q2(sum((z.area_sqm for z in zones_for_level), Decimal("0.00")))
    perimeter = _q2(sum((z.perimeter_m for z in zones_for_level), Decimal("0.00")))
    drawdown = _q2(level.required_drawdown_m)
    system = classify_dewatering_system(drawdown)

    if system == "No Dewatering":
        equipment_count = 0
        unit_label = "N/A"
        unit_rate = Decimal("0.00")
        cost = Decimal("0.00")
    elif system == "Wellpoint System":
        sets_by_perim = _ceil_div(perimeter, rates.wellpoint_perimeter_per_set_m)
        equipment_count = max(1, sets_by_perim)
        unit_label = "Wellpoint Set(s)"
        unit_rate = rates.wellpoint_pump_unit_rate_aed
        header_cost = perimeter * rates.wellpoint_header_rate_per_m_aed
        cost = _q2(Decimal(equipment_count) * unit_rate + header_cost)
    else:
        wells_by_area = _ceil_div(net_area, rates.deep_well_area_per_well_sqm)
        wells_by_perim = _ceil_div(perimeter, rates.deep_well_perimeter_per_well_m)
        equipment_count = max(1, wells_by_area, wells_by_perim)
        unit_label = "Deep Well(s)"
        unit_rate = rates.deep_well_rate_per_well_aed
        cost = _q2(Decimal(equipment_count) * unit_rate)

    return BoqLevelRow(
        level_id=level.level_id,
        excavation_level_dmd=level.excavation_level_dmd,
        source_member_tag=level.source_member_tag,
        required_drawdown_m=drawdown,
        color_hex=level.color_hex,
        zone_count=len(zones_for_level),
        net_area_sqm=net_area,
        perimeter_m=perimeter,
        recommended_system=system,
        estimated_equipment_count=equipment_count,
        equipment_unit_label=unit_label,
        unit_rate_aed=unit_rate,
        tentative_cost_aed=cost,
    )


def compute_boq_summary(
    workspace: EstimationWorkspace,
    rates: DewateringRateConfig | None = None,
) -> BoqSummaryResponse:
    """Build the complete deterministic Stage 5 BOQ summary from an approved workspace."""
    active_rates = rates or DewateringRateConfig()

    raw_gwt = (workspace.soil or {}).get("natural_water_level_dmd")
    gwt_dmd = _q2(Decimal(str(raw_gwt))) if raw_gwt is not None else Decimal("0.00")

    zones_by_level: dict[str, list[PlotZone]] = {lvl.level_id: [] for lvl in workspace.levels}
    for zone in workspace.zones:
        zones_by_level.setdefault(zone.level_id, []).append(zone)

    level_rows = [
        compute_level_boq_row(lvl, zones_by_level.get(lvl.level_id, []), active_rates)
        for lvl in workspace.levels
    ]

    drawdown_by_level = {lvl.level_id: lvl.required_drawdown_m for lvl in workspace.levels}
    zone_rows = [
        BoqZoneRow(
            zone_id=z.zone_id,
            level_id=z.level_id,
            source_tag=z.source_tag,
            excavation_level_dmd=z.excavation_level_dmd,
            gross_area_sqm=z.raw_area_sqm,
            net_area_sqm=z.area_sqm,
            perimeter_m=z.perimeter_m,
            required_drawdown_m=drawdown_by_level.get(z.level_id, Decimal("0.00")),
            nesting_depth=z.nesting_depth,
            parent_zone_id=z.parent_zone_id,
        )
        for z in workspace.zones
    ]

    max_drawdown = max(
        (row.required_drawdown_m for row in level_rows),
        default=Decimal("0.00"),
    )
    # Total active dewatering net area sums levels requiring drawdown > 0 (or all net area if none)
    dewatering_area = _q2(
        sum(
            (row.net_area_sqm for row in level_rows if row.required_drawdown_m > Decimal("0.00")),
            Decimal("0.00"),
        )
    )
    total_perimeter = _q2(sum((row.perimeter_m for row in level_rows), Decimal("0.00")))
    total_equipment = sum(row.estimated_equipment_count for row in level_rows)
    total_cost = _q2(sum((row.tentative_cost_aed for row in level_rows), Decimal("0.00")))

    active_systems = {
        row.recommended_system
        for row in level_rows
        if row.recommended_system != "No Dewatering"
    }
    if not active_systems:
        overall_system = "No Dewatering Required"
    elif len(active_systems) > 1:
        overall_system = "Combined Wellpoint & Deep Well System"
    else:
        overall_system = next(iter(active_systems))

    est_id = workspace.estimation.id
    return BoqSummaryResponse(
        estimation_id=est_id,
        estimation_number=workspace.estimation.estimation_number,
        natural_water_level_dmd=gwt_dmd,
        max_drawdown_m=_q2(max_drawdown),
        total_net_area_sqm=dewatering_area,
        total_perimeter_m=total_perimeter,
        overall_recommended_system=overall_system,
        total_equipment_count=total_equipment,
        total_tentative_cost_aed=total_cost,
        levels=level_rows,
        zones=zone_rows,
        pdf_download_url=f"/api/estimations/{est_id}/export/pdf",
        excel_download_url=f"/api/estimations/{est_id}/export/excel",
    )

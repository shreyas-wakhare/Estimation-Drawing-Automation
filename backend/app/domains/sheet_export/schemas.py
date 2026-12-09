"""Pydantic v2 schemas for Stage 4 zone reassignment and Stage 5 BOQ & Export deliverables."""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field

from app.schemas.canonical import MeterDecimal, NormalizedPoint


class DewateringRateConfig(BaseModel):
    """Configurable UAE AED unit rates for tentative DWEX dewatering BOQ estimates."""

    wellpoint_pump_unit_rate_aed: MeterDecimal = Field(
        default=Decimal("14500.00"),
        description="Tentative rate per wellpoint vacuum pump set (AED).",
    )
    wellpoint_header_rate_per_m_aed: MeterDecimal = Field(
        default=Decimal("185.00"),
        description="Tentative header pipe & riser installation rate per linear meter (AED/m).",
    )
    deep_well_rate_per_well_aed: MeterDecimal = Field(
        default=Decimal("22000.00"),
        description="Tentative drilling, casing, submersible pump & discharge rate per deep well (AED).",
    )
    wellpoint_perimeter_per_set_m: MeterDecimal = Field(
        default=Decimal("60.00"),
        description="Effective active excavation perimeter served by one wellpoint pump set (m).",
    )
    deep_well_area_per_well_sqm: MeterDecimal = Field(
        default=Decimal("450.00"),
        description="Effective net excavation area served per deep well (m²).",
    )
    deep_well_perimeter_per_well_m: MeterDecimal = Field(
        default=Decimal("35.00"),
        description="Maximum perimeter spacing per deep well (m).",
    )


class BoqLevelRow(BaseModel):
    """Level-by-level dewatering sizing and commercial BOQ line item."""

    level_id: str
    excavation_level_dmd: MeterDecimal
    source_member_tag: str
    required_drawdown_m: MeterDecimal
    color_hex: str = Field(..., pattern=r"^#[0-9A-Fa-f]{6}$")
    zone_count: int = Field(..., ge=0)
    net_area_sqm: MeterDecimal
    perimeter_m: MeterDecimal
    recommended_system: str
    estimated_equipment_count: int = Field(..., ge=0)
    equipment_unit_label: str
    unit_rate_aed: MeterDecimal
    tentative_cost_aed: MeterDecimal


class BoqZoneRow(BaseModel):
    """Zone-by-zone geometric schedule row preserving Gross vs. Net area transparency."""

    zone_id: str
    level_id: str
    source_tag: str
    excavation_level_dmd: MeterDecimal
    gross_area_sqm: MeterDecimal
    net_area_sqm: MeterDecimal
    perimeter_m: MeterDecimal
    required_drawdown_m: MeterDecimal
    nesting_depth: int = Field(default=0, ge=0)
    parent_zone_id: str | None = None


class BoqSummaryResponse(BaseModel):
    """Complete Stage 5 engineering and commercial summary returned by `GET /summary`."""

    estimation_id: str
    estimation_number: str
    natural_water_level_dmd: MeterDecimal
    max_drawdown_m: MeterDecimal
    total_net_area_sqm: MeterDecimal
    total_perimeter_m: MeterDecimal
    overall_recommended_system: str
    total_equipment_count: int = Field(..., ge=0)
    total_tentative_cost_aed: MeterDecimal
    levels: list[BoqLevelRow] = Field(default_factory=list)
    zones: list[BoqZoneRow] = Field(default_factory=list)
    pdf_download_url: str
    excel_download_url: str


class ZoneCreateRequest(BaseModel):
    """Stage 4 request to paint a new custom zone polygon on the plot canvas."""

    level_id: str = Field(..., min_length=1, max_length=64)
    points: list[NormalizedPoint] = Field(..., min_length=3)
    source_tag: str | None = Field(default=None, max_length=120)


class ZoneReassignRequest(BaseModel):
    """Stage 4 request to reassign level, drag callout pill, or update polygon vertices."""

    target_level_id: str | None = Field(default=None, min_length=1, max_length=64)
    label_x: float | None = Field(default=None, ge=0.0, le=1.0)
    label_y: float | None = Field(default=None, ge=0.0, le=1.0)
    polygon_points: list[NormalizedPoint] | None = Field(default=None, min_length=3)
    reset_label_position: bool = False

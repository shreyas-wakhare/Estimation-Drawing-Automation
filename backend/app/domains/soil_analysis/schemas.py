"""Pydantic v2 schemas for Stage 2 Geotechnical Soil Investigation Report analysis."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.canonical import ConfidenceLevel, DatumType, MeterDecimal, SoilStratum


class SoilData(BaseModel):
    """Normalized geotechnical groundwater and strata summary parsed from a Soil Report."""

    natural_water_level_dmd: MeterDecimal | None = Field(
        default=None,
        description="Verified or extracted Natural Groundwater Table normalized to DMD (m).",
    )
    existing_ground_level_dmd: MeterDecimal | None = Field(
        default=None,
        description="Existing Ground Level (EGL / NGL collar elevation) in DMD (m).",
    )
    raw_gwt_value: MeterDecimal | None = Field(
        default=None,
        description="Original numeric water table reading prior to datum normalization.",
    )
    raw_gwt_datum: DatumType = Field(
        default=DatumType.DMD,
        description="Datum unit detected next to the raw groundwater level reading.",
    )
    datum: DatumType = Field(
        default=DatumType.DMD,
        description="Target normalized vertical datum.",
    )
    soil_strata_summary: str | None = Field(
        default=None,
        description="Concise human-readable geotechnical strata profile summary.",
    )
    strata: list[SoilStratum] = Field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.LOW
    needs_review: bool = True
    extraction_notes: list[str] = Field(default_factory=list)

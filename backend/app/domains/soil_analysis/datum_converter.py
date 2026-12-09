"""Deterministic Decimal datum normalization utilities (NGL <-> DMD).

Geotechnical datum formula:
    When a groundwater level or excavation depth is reported as a positive depth
    below Existing Ground Level (NGL / BGL), and Existing Ground Level (EGL) is
    known relative to Dubai Municipality Datum (DMD):

        Elevation_DMD = EGL_DMD - Depth_Below_NGL
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from app.schemas.canonical import ConfidenceLevel, DatumType

TWO_DP = Decimal("0.01")


def quantize_m(value: Decimal) -> Decimal:
    """Round a meter measurement to two decimal places using standard engineering half-up."""
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def convert_ngl_depth_to_dmd(
    depth_below_ngl_m: Decimal,
    existing_ground_level_dmd: Decimal,
) -> Decimal:
    """Convert a depth below Natural Ground Level (NGL) into DMD elevation.

    Formula:
        DMD = EGL - abs(Depth_NGL)

    Both positive depths (e.g., `1.50 m below NGL`) and negative NGL offsets
    (e.g., `-1.50 m NGL`) represent depths below ground surface and are handled
    consistently by subtracting `abs(depth_below_ngl_m)` from `EGL`.
    """
    depth_magnitude = abs(depth_below_ngl_m)
    return quantize_m(existing_ground_level_dmd - depth_magnitude)


def normalize_water_level_to_dmd(
    raw_value: Decimal,
    source_datum: DatumType,
    existing_ground_level_dmd: Decimal | None,
) -> tuple[Decimal | None, ConfidenceLevel, bool, str]:
    """Normalize an extracted Groundwater Table reading to DMD without fabrication.

    Returns:
        (normalized_dmd, confidence, needs_review, audit_note)
    """
    if source_datum == DatumType.DMD:
        normalized = quantize_m(raw_value)
        return (
            normalized,
            ConfidenceLevel.HIGH,
            False,
            f"GWT extracted directly in DMD datum ({normalized:+.2f} m DMD).",
        )

    # Source datum is NGL (depth below natural ground surface)
    if existing_ground_level_dmd is None:
        return (
            None,
            ConfidenceLevel.LOW,
            True,
            (
                f"GWT reported as {abs(quantize_m(raw_value)):.2f} m below NGL, "
                "but Existing Ground Level (EGL in DMD) was not found in the Soil Report. "
                "Manual Civil Engineer entry required in Stage 3."
            ),
        )

    normalized = convert_ngl_depth_to_dmd(raw_value, existing_ground_level_dmd)
    return (
        normalized,
        ConfidenceLevel.HIGH,
        False,
        (
            f"Converted GWT from NGL to DMD: "
            f"EGL ({existing_ground_level_dmd:+.2f} m DMD) - "
            f"Depth ({abs(quantize_m(raw_value)):.2f} m NGL) = {normalized:+.2f} m DMD."
        ),
    )

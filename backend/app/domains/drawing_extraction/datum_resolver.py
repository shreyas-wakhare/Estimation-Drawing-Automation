"""Deterministic Decimal Datum Offset Resolver for DWEX Structural & Shoring Sheets.

Recognizes Dubai/UAE engineering sheet datum rules such as:
    - `GATE LEVEL ±0.00 = +4.53 DMD`
    - `FFL ±0.00 = +3.20 M DMD`
    - `SSL +/-0.00 = +2.85 DMD`
    - `PROJECT DATUM 0.00 = +4.53 M DMD`

Conversion formula (exact Python `Decimal` rounded to 0.01 m):
    Elevation_DMD = Raw_Local_Elevation + Datum_Offset
    Example: -5.50 (Gate Level) + (+4.53) = -0.97 M DMD
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from app.schemas.canonical import DatumStatus

TWO_DP = Decimal("0.01")

# Patterns matching local zero-reference -> DMD conversion equations in notes/callouts
_DATUM_RULE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "Gate Level",
        re.compile(
            r"(?:gate\s*level|road\s*level|plot\s*gate)\s*"
            r"(?:(?:±|\+/-|\+-)?\s*0+(?:\.0+)?\s*m?)?\s*"
            r"(?:=|is|corresponds\s+to|equals)\s*"
            r"(?P<offset>[+\-]?\d+(?:\.\d{1,3})?)\s*m?\s*d\.?m\.?d\.?",
            re.IGNORECASE,
        ),
    ),
    (
        "FFL / SSL Datum",
        re.compile(
            r"(?:f\.?f\.?l\.?|s\.?s\.?l\.?|ground\s+floor\s+level|finished\s+floor\s+level|"
            r"project\s+datum|site\s+datum|local\s+datum|datum)\s*"
            r"(?:(?:±|\+/-|\+-)?\s*0+(?:\.0+)?\s*m?)?\s*"
            r"(?:=|is|corresponds\s+to|equals)\s*"
            r"(?P<offset>[+\-]?\d+(?:\.\d{1,3})?)\s*m?\s*d\.?m\.?d\.?",
            re.IGNORECASE,
        ),
    ),
    (
        "Zero Reference Datum",
        re.compile(
            r"(?:±|\+/-|\+-)\s*0+(?:\.0+)?\s*m?\s*"
            r"(?:=|is|equals)\s*"
            r"(?P<offset>[+\-]?\d+(?:\.\d{1,3})?)\s*m?\s*d\.?m\.?d\.?",
            re.IGNORECASE,
        ),
    ),
]

_EXPLICIT_DMD_RE = re.compile(r"\bd\.?m\.?d\.?\b", re.IGNORECASE)


def quantize_m(value: Decimal) -> Decimal:
    """Round any metric Decimal value to two decimal places."""
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def apply_datum_offset(raw_elevation_m: Decimal, datum_offset_m: Decimal) -> Decimal:
    """Apply deterministic local-to-DMD datum offset: `raw_elevation + datum_offset`."""
    return quantize_m(raw_elevation_m + datum_offset_m)


def _safe_dec(raw: str) -> Decimal | None:
    try:
        return quantize_m(Decimal(raw.strip()))
    except (InvalidOperation, ValueError):
        return None


@dataclass(frozen=True)
class DatumResolution:
    """Resolved sheet datum status, offset value, and human-readable audit rule."""

    datum_status: DatumStatus
    datum_offset_m: Decimal
    datum_rule_summary: str
    matched_snippet: str | None = None


def resolve_sheet_datum(
    sheet_notes_text: str | None,
    full_drawing_text: str | None = None,
    has_explicit_dmd_callouts: bool = False,
) -> DatumResolution:
    """Determine whether sheet elevations require a local-to-DMD datum offset.

    Search priority:
    1. Right-side `sheet_notes_text` (when present) for explicit `±0.00 = +X.XX DMD` rules.
    2. Full drawing text (general notes anywhere on sheet).
    3. Explicit `DMD` units on callouts -> `DMD_DIRECT` (`+0.00m`).
    4. No datum note and no `DMD` labels -> `UNSPECIFIED_CHECK_OFFSET` (`+0.00m`, flagged for Stage 3).
    """
    search_sources = [
        ("Sheet Notes", sheet_notes_text or ""),
        ("Drawing Notes", full_drawing_text or ""),
    ]

    for source_name, text in search_sources:
        if not text.strip():
            continue
        for label, pattern in _DATUM_RULE_PATTERNS:
            match = pattern.search(text)
            if match:
                offset = _safe_dec(match.group("offset"))
                if offset is not None:
                    snippet = " ".join(match.group(0).split())
                    return DatumResolution(
                        datum_status=DatumStatus.AUTO_OFFSET_DETECTED,
                        datum_offset_m=offset,
                        datum_rule_summary=(
                            f"Auto-Detected ({source_name}): {label} ±0.00 = {offset:+.2f} M DMD"
                        ),
                        matched_snippet=snippet,
                    )

    combined_text = f"{sheet_notes_text or ''}\n{full_drawing_text or ''}"
    if has_explicit_dmd_callouts or _EXPLICIT_DMD_RE.search(combined_text):
        return DatumResolution(
            datum_status=DatumStatus.DMD_DIRECT,
            datum_offset_m=Decimal("0.00"),
            datum_rule_summary="Elevations explicitly referenced to Dubai Municipality Datum (DMD +0.00m).",
        )

    return DatumResolution(
        datum_status=DatumStatus.UNSPECIFIED_CHECK_OFFSET,
        datum_offset_m=Decimal("0.00"),
        datum_rule_summary=(
            "No Datum Note Found on Sheet — verify whether extracted levels are already in DMD "
            "or apply a local Gate/FFL offset."
        ),
    )

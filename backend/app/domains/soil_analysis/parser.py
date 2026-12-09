"""Soil Investigation Report PDF parser using PyMuPDF (`pymupdf` / `fitz`).

Extracts Natural Groundwater Table (GWT), Existing Ground Level (EGL), and
soil strata descriptions while strictly enforcing zero-hallucination guardrails.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pymupdf

from app.domains.soil_analysis.datum_converter import normalize_water_level_to_dmd, quantize_m
from app.domains.soil_analysis.schemas import SoilData
from app.schemas.canonical import ConfidenceLevel, DatumType, SoilStratum

# Patterns for Existing Ground Level (EGL / Borehole Collar Level in DMD)
_EGL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?:existing\s+ground\s+level|ground\s+surface\s+level|collar\s+level|"
        r"borehole\s+elevation|surface\s+elevation|e\.?g\.?l\.?|n\.?g\.?l\.?\s+level)"
        r"[^0-9+\-\n]{0,30}([+\-]?\d+(?:\.\d{1,3})?)\s*m?(?:\s*(?:d\.?m\.?d\.?|above\s+dmd))?",
        re.IGNORECASE,
    ),
]

# Patterns for Groundwater Table (DMD direct reading)
_GWT_DMD_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?:natural\s+ground\s*water\s*(?:table|level)|ground\s*water\s*(?:table|level)|"
        r"natural\s+water\s+level|water\s+table|g\.?w\.?t\.?|g\.?w\.?l\.?)"
        r"[^0-9+\-\n]{0,35}([+\-]?\d+(?:\.\d{1,3})?)\s*m?\s*(?:above\s+)?d\.?m\.?d\.?",
        re.IGNORECASE,
    ),
    re.compile(
        r"([+\-]?\d+(?:\.\d{1,3})?)\s*m\s*d\.?m\.?d\.?[^.\n]{0,30}"
        r"(?:ground\s*water|water\s+table|g\.?w\.?t\.?|g\.?w\.?l\.?)",
        re.IGNORECASE,
    ),
]

# Patterns for Groundwater Table reported as depth below NGL / BGL
_GWT_NGL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?:natural\s+ground\s*water\s*(?:table|level)|ground\s*water\s*(?:table|level)|"
        r"water\s+table|g\.?w\.?t\.?|g\.?w\.?l\.?|depth\s+to\s+(?:ground\s*)?water)"
        r"[^0-9+\-\n]{0,40}([+\-]?\d+(?:\.\d{1,3})?)\s*m?\s*"
        r"(?:below\s+(?:existing\s+)?(?:ground\s+level|n\.?g\.?l\.?|e\.?g\.?l\.?)|b\.?g\.?l\.?|n\.?g\.?l\.?)",
        re.IGNORECASE,
    ),
]

# Generic fallback GWT pattern when datum suffix is omitted on the same line
_GWT_GENERIC_PATTERN = re.compile(
    r"(?:natural\s+ground\s*water\s*(?:table|level)|ground\s*water\s*(?:table|level)|"
    r"natural\s+water\s+level|g\.?w\.?t\.?)\s*[:=\-]?\s*([+\-]?\d+(?:\.\d{1,3})?)\s*m\b",
    re.IGNORECASE,
)

# Soil strata pattern, e.g.: "0.00 - 3.50 m: Loose to medium dense silty sand"
_STRATUM_PATTERN = re.compile(
    r"(\d+(?:\.\d{1,2})?)\s*(?:m)?\s*(?:-|to|–)\s*(\d+(?:\.\d{1,2})?)\s*m?\s*[:\-–]?\s*"
    r"([A-Za-z][A-Za-z0-9,\s/\(\)\-]{4,90})",
    re.IGNORECASE,
)

_SOIL_KEYWORDS: tuple[str, ...] = (
    "sand",
    "silt",
    "clay",
    "gravel",
    "fill",
    "calcarenite",
    "sandstone",
    "siltstone",
    "limestone",
    "gypsum",
    "sabkha",
    "rock",
    "mudstone",
    "conglomerate",
)


def _safe_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.strip())
    except (InvalidOperation, ValueError):
        return None


def _extract_strata(text: str) -> list[SoilStratum]:
    """Extract geotechnical soil strata intervals from borehole log or summary text."""
    strata: list[SoilStratum] = []
    seen_keys: set[tuple[Decimal, Decimal]] = set()

    for match in _STRATUM_PATTERN.finditer(text):
        d_from = _safe_decimal(match.group(1))
        d_to = _safe_decimal(match.group(2))
        desc = " ".join(match.group(3).strip().split())
        if d_from is None or d_to is None or d_to <= d_from:
            continue
        lower_desc = desc.lower()
        if not any(keyword in lower_desc for keyword in _SOIL_KEYWORDS):
            continue

        key = (quantize_m(d_from), quantize_m(d_to))
        if key in seen_keys:
            continue
        seen_keys.add(key)

        permeability_note: str | None = None
        if any(w in lower_desc for w in ("sand", "gravel", "calcarenite")):
            permeability_note = "High/Moderate permeability granular/weak-rock stratum"
        elif any(w in lower_desc for w in ("clay", "siltstone", "mudstone")):
            permeability_note = "Low permeability fine-grained/cohesive stratum"

        strata.append(
            SoilStratum(
                layer_name=desc[:100],
                depth_from_m=key[0],
                depth_to_m=key[1],
                permeability_note=permeability_note,
            )
        )
        if len(strata) >= 12:
            break

    return strata


def parse_soil_text(text: str) -> SoilData:
    """Parse normalized groundwater and soil strata data from extracted Soil Report text."""
    notes: list[str] = []
    cleaned_text = text or ""

    # 1. Extract Existing Ground Level (EGL in DMD) if reported
    egl_dmd: Decimal | None = None
    for pattern in _EGL_PATTERNS:
        match = pattern.search(cleaned_text)
        if match:
            parsed = _safe_decimal(match.group(1))
            if parsed is not None:
                egl_dmd = quantize_m(parsed)
                notes.append(f"Detected Existing Ground Level (EGL): {egl_dmd:+.2f} m DMD.")
                break

    # 2. Extract Groundwater Table (prefer explicit DMD, then NGL with conversion, then generic)
    raw_gwt: Decimal | None = None
    raw_datum = DatumType.DMD
    gwt_dmd: Decimal | None = None
    confidence = ConfidenceLevel.LOW
    needs_review = True

    for pattern in _GWT_DMD_PATTERNS:
        match = pattern.search(cleaned_text)
        if match:
            parsed = _safe_decimal(match.group(1))
            if parsed is not None:
                raw_gwt = quantize_m(parsed)
                raw_datum = DatumType.DMD
                gwt_dmd, confidence, needs_review, audit = normalize_water_level_to_dmd(
                    raw_gwt, DatumType.DMD, egl_dmd
                )
                notes.append(audit)
                break

    if raw_gwt is None:
        for pattern in _GWT_NGL_PATTERNS:
            match = pattern.search(cleaned_text)
            if match:
                parsed = _safe_decimal(match.group(1))
                if parsed is not None:
                    raw_gwt = quantize_m(parsed)
                    raw_datum = DatumType.NGL
                    gwt_dmd, confidence, needs_review, audit = normalize_water_level_to_dmd(
                        raw_gwt, DatumType.NGL, egl_dmd
                    )
                    notes.append(audit)
                    break

    if raw_gwt is None:
        generic_match = _GWT_GENERIC_PATTERN.search(cleaned_text)
        if generic_match:
            parsed = _safe_decimal(generic_match.group(1))
            if parsed is not None:
                raw_gwt = quantize_m(parsed)
                raw_datum = DatumType.DMD
                gwt_dmd = raw_gwt
                confidence = ConfidenceLevel.MEDIUM
                needs_review = True
                notes.append(
                    f"Extracted GWT ({raw_gwt:+.2f} m) without explicit DMD/NGL unit label; "
                    "please confirm datum in Stage 3."
                )

    if raw_gwt is None:
        notes.append(
            "Groundwater Table (GWT) could not be automatically located in the Soil Report. "
            "No value was fabricated — please enter the verified Natural Water Level (M DMD) in Stage 3."
        )

    # 3. Extract soil strata layers
    strata = _extract_strata(cleaned_text)
    strata_summary: str | None = None
    if strata:
        strata_summary = " → ".join(
            f"{layer.depth_from_m}-{layer.depth_to_m}m: {layer.layer_name}"
            for layer in strata[:4]
        )

    return SoilData(
        natural_water_level_dmd=gwt_dmd,
        existing_ground_level_dmd=egl_dmd,
        raw_gwt_value=raw_gwt,
        raw_gwt_datum=raw_datum,
        datum=DatumType.DMD,
        soil_strata_summary=strata_summary,
        strata=strata,
        confidence=confidence,
        needs_review=needs_review,
        extraction_notes=notes,
    )


def parse_soil_report_pdf(pdf_path: Path) -> SoilData:
    """Open a Soil Investigation Report PDF via PyMuPDF and extract normalized SoilData."""
    try:
        with pymupdf.open(pdf_path) as doc:
            pages_text = [page.get_text("text") for page in doc]
            page_count = len(doc)
    except Exception as exc:  # noqa: BLE001
        return SoilData(
            confidence=ConfidenceLevel.LOW,
            needs_review=True,
            extraction_notes=[
                f"Failed to read Soil Report PDF '{pdf_path.name}': {exc}. "
                "Please enter Natural Water Level manually in Stage 3."
            ],
        )

    combined_text = "\n".join(pages_text).strip()
    if not combined_text:
        return SoilData(
            confidence=ConfidenceLevel.LOW,
            needs_review=True,
            extraction_notes=[
                f"Soil Report PDF '{pdf_path.name}' ({page_count} page(s)) contains no selectable text "
                "(likely scanned raster). Please enter verified Natural Water Level (M DMD) in Stage 3."
            ],
        )

    result = parse_soil_text(combined_text)
    return result

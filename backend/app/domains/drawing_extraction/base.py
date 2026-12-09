"""Shared contracts and base strategy interface for the 3-condition drawing extraction engine.

Follows the Open/Closed Principle (OCP): new structural drawing types can be
supported by subclassing `BaseExtractionStrategy` and registering the strategy
with `DrawingExtractionRouter` without modifying existing parsers.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from app.schemas.canonical import (
    ConfidenceLevel,
    DatumStatus,
    DetectionSource,
    DrawingExtractionMode,
    NormalizedPoint,
)

TWO_DP = Decimal("0.01")
DEFAULT_PCC_THICKNESS_M = Decimal("0.10")

_SCALE_RE = re.compile(r"\b1\s*:\s*(\d{2,4})\b")


def quantize_m(value: Decimal) -> Decimal:
    """Round any metric value to 0.01 m using engineering half-up rounding."""
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def safe_decimal(raw: str) -> Decimal | None:
    """Safely parse a numeric string to Decimal without throwing."""
    try:
        return Decimal(raw.strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def parse_thickness_to_meters(raw_value: str, unit_hint: str | None = None) -> Decimal | None:
    """Convert thickness values expressed in meters (e.g. `1.20m`) or millimeters (`1200mm`)."""
    val = safe_decimal(raw_value)
    if val is None or val <= Decimal("0"):
        return None
    unit = (unit_hint or "").strip().lower()
    if unit == "mm" or (not unit and val >= Decimal("20")):
        return quantize_m(val / Decimal("1000"))
    if unit == "cm":
        return quantize_m(val / Decimal("100"))
    return quantize_m(val)


def detect_drawing_scale(full_text: str) -> tuple[int, bool]:
    """Detect CAD scale ratio (e.g., `1:100` -> 100); returns (scale, was_explicit)."""
    match = _SCALE_RE.search(full_text or "")
    if match:
        scale_val = int(match.group(1))
        if 10 <= scale_val <= 2000:
            return scale_val, True
    return 100, False


@dataclass(frozen=True)
class RawTextSpan:
    """Positioned text span extracted from a vector PDF or DXF drawing."""

    text: str
    center: NormalizedPoint
    page_index: int = 0
    source_file: str = ""


@dataclass
class DrawingDocumentContent:
    """Unified text + positioned-span representation of one or more drawing files."""

    full_text: str
    spans: list[RawTextSpan] = field(default_factory=list)
    source_filenames: list[str] = field(default_factory=list)
    drawing_scale: int = 100
    scale_explicit: bool = False
    sheet_notes_text: str | None = None
    default_pile_cap_depth_m: Decimal | None = None
    default_pcc_thickness_m: Decimal = DEFAULT_PCC_THICKNESS_M


@dataclass
class ExtractedCallout:
    """Single deterministic excavation level candidate with optional spatial anchor."""

    source_tag: str
    condition_used: DrawingExtractionMode
    excavation_level_dmd: Decimal | None
    anchor: NormalizedPoint | None = None
    raw_elevation_m: Decimal | None = None
    datum_offset_m: Decimal = Decimal("0.00")
    detection_source: str = DetectionSource.PDF_TEXT.value
    raw_text: str = ""
    explicit_dmd: bool = False
    pile_cutoff_level_dmd: Decimal | None = None
    pile_cap_depth_m: Decimal | None = None
    bof_level_dmd: Decimal | None = None
    pcc_thickness_m: Decimal = DEFAULT_PCC_THICKNESS_M
    confidence: ConfidenceLevel = ConfidenceLevel.LOW
    needs_review: bool = True
    formula_audit: str = ""


@dataclass
class StrategyExtractionOutput:
    """Output returned by a concrete `BaseExtractionStrategy`."""

    mode: DrawingExtractionMode
    formula_summary: str
    callouts: list[ExtractedCallout] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    datum_status: DatumStatus = DatumStatus.DMD_DIRECT
    datum_offset_m: Decimal = Decimal("0.00")
    datum_rule_summary: str | None = None


class BaseExtractionStrategy(ABC):
    """Abstract strategy contract for each drawing extraction condition."""

    mode: DrawingExtractionMode
    formula_summary: str

    @abstractmethod
    def score_document(self, content: DrawingDocumentContent) -> int:
        """Return a non-negative relevance score for `AUTO_DETECT` routing."""

    @abstractmethod
    def extract(self, content: DrawingDocumentContent) -> StrategyExtractionOutput:
        """Parse excavation level callouts using deterministic engineering formulas."""

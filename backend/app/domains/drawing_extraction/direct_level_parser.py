"""Condition 1 Strategy: Plot Diagram with Direct Excavation Levels.

Extracts direct excavation elevation callouts such as `-0.97m DMD`,
`Excavation Level -4.89m`, `FFL -2.50m`, `B2 Level -6.40m`, and `Lift Pit -4.89m`
along with their normalized `(x, y)` coordinates from vector PDF/DXF spans.
"""

from __future__ import annotations

import re
from decimal import Decimal

from app.domains.drawing_extraction.base import (
    BaseExtractionStrategy,
    DrawingDocumentContent,
    ExtractedCallout,
    RawTextSpan,
    StrategyExtractionOutput,
    quantize_m,
    safe_decimal,
)
from app.schemas.canonical import ConfidenceLevel, DrawingExtractionMode

_KEYWORD_SCORE_RE = re.compile(
    r"\b(?:excavation\s+level|exc\.?\s*lvl|formation\s+level|bottom\s+of\s+excavation|"
    r"b[1-5]\s+level|ffl|ssl|dmd)\b",
    re.IGNORECASE,
)

# Labelled elevation pattern on a line/span:
# e.g. "Lift Pit -4.89m DMD", "Excavation Level: -3.20 m", "B2 Level -6.40m DMD"
_LABELLED_LEVEL_RE = re.compile(
    r"(?P<label>(?:lift\s*pit|sump\s*pit|water\s*tank|raft(?:\s+slab)?|podium|basement\s*\d*|"
    r"b[1-5]\s*(?:level|slab)?|excavation\s*(?:level|lvl)|exc\.?\s*lvl|formation\s*level|"
    r"bottom\s+of\s+excavation|ffl|ssl|zone\s*[a-z0-9]+|level\s*\d+))"
    r"\s*(?:[:=@\-–]|\s)+\s*"
    r"(?P<elev>[+\-]\d+(?:\.\d{1,3})?)\s*m?(?:\s*d\.?m\.?d\.?)?",
    re.IGNORECASE,
)

# Direct numeric DMD callout pattern: e.g. "-0.97m DMD", "-4.89 M DMD"
_DIRECT_DMD_RE = re.compile(
    r"(?P<elev>[+\-]\d+(?:\.\d{1,3})?)\s*m\s*d\.?m\.?d\.?",
    re.IGNORECASE,
)

# Exclude ground/water level references so Soil/GWT notes aren't confused with excavation levels
_EXCLUDE_CONTEXT_RE = re.compile(
    r"\b(?:ground\s*water|water\s*table|natural\s+water|g\.?w\.?t\.?|g\.?w\.?l\.?|"
    r"existing\s+ground|e\.?g\.?l\.?|n\.?g\.?l\.?|pile\s+cut[\-\s]?off|c\.?o\.?l\.?|"
    r"b\.?o\.?f\.?|bottom\s+of\s+foundation)\b",
    re.IGNORECASE,
)


def _clean_tag(raw_label: str) -> str:
    cleaned = " ".join(raw_label.strip().split())
    return cleaned[:64] if cleaned else "Direct Excavation Zone"


class DirectExcavationStrategy(BaseExtractionStrategy):
    """Condition 1: Direct excavation elevation extraction from plot diagrams."""

    mode = DrawingExtractionMode.DIRECT_EXCAVATION
    formula_summary = "Condition 1 (Direct): Excavation Level = Direct Plan Callout (M DMD)"

    def score_document(self, content: DrawingDocumentContent) -> int:
        text = content.full_text or ""
        score = len(_KEYWORD_SCORE_RE.findall(text)) * 3
        score += len(_LABELLED_LEVEL_RE.findall(text)) * 5
        score += len(_DIRECT_DMD_RE.findall(text)) * 2
        return score

    def extract(self, content: DrawingDocumentContent) -> StrategyExtractionOutput:
        callouts: list[ExtractedCallout] = []
        warnings: list[str] = []
        seen_anchors: set[tuple[str, Decimal, int, int]] = set()

        # 1. Inspect positioned spans first (preserves exact (x, y) polygon binding)
        for span in content.spans:
            self._extract_from_text_unit(
                text=span.text,
                span=span,
                callouts=callouts,
                seen_anchors=seen_anchors,
            )

        # 2. If spans did not capture line-wrapped callouts, also scan full text line-by-line
        if not callouts and content.full_text:
            for line in content.full_text.splitlines():
                self._extract_from_text_unit(
                    text=line,
                    span=None,
                    callouts=callouts,
                    seen_anchors=seen_anchors,
                )

        if not callouts:
            warnings.append(
                "No direct excavation elevation callouts (e.g., '-0.97m DMD', 'Excavation Level -4.89m') "
                "were detected. Please verify the drawing mode or add levels manually in Stage 3."
            )

        return StrategyExtractionOutput(
            mode=self.mode,
            formula_summary=self.formula_summary,
            callouts=callouts,
            warnings=warnings,
        )

    def _extract_from_text_unit(
        self,
        text: str,
        span: RawTextSpan | None,
        callouts: list[ExtractedCallout],
        seen_anchors: set[tuple[str, Decimal, int, int]],
    ) -> None:
        if not text or _EXCLUDE_CONTEXT_RE.search(text):
            return

        anchor = span.center if span is not None else None
        ax = int((anchor.x if anchor else 0.5) * 100)
        ay = int((anchor.y if anchor else 0.5) * 100)

        matched_any = False
        for match in _LABELLED_LEVEL_RE.finditer(text):
            elev = safe_decimal(match.group("elev"))
            if elev is None:
                continue
            q_elev = quantize_m(elev)
            tag = _clean_tag(match.group("label"))
            dedupe_key = (tag.lower(), q_elev, ax, ay)
            if dedupe_key in seen_anchors:
                continue
            seen_anchors.add(dedupe_key)
            matched_any = True
            callouts.append(
                ExtractedCallout(
                    source_tag=tag,
                    condition_used=self.mode,
                    excavation_level_dmd=q_elev,
                    raw_elevation_m=q_elev,
                    explicit_dmd=("dmd" in text.lower() or "d.m.d" in text.lower()),
                    raw_text=text[:120],
                    anchor=anchor,
                    confidence=ConfidenceLevel.HIGH,
                    needs_review=False,
                    formula_audit=f"Direct callout '{tag}' = {q_elev:+.2f} m DMD",
                )
            )

        if matched_any:
            return

        for match in _DIRECT_DMD_RE.finditer(text):
            elev = safe_decimal(match.group("elev"))
            if elev is None:
                continue
            q_elev = quantize_m(elev)
            dedupe_key = ("direct callout", q_elev, ax, ay)
            if dedupe_key in seen_anchors:
                continue
            seen_anchors.add(dedupe_key)
            callouts.append(
                ExtractedCallout(
                    source_tag="Direct Excavation Callout",
                    condition_used=self.mode,
                    excavation_level_dmd=q_elev,
                    raw_elevation_m=q_elev,
                    explicit_dmd=True,
                    raw_text=text[:120],
                    anchor=anchor,
                    confidence=ConfidenceLevel.MEDIUM,
                    needs_review=False,
                    formula_audit=f"Direct DMD elevation = {q_elev:+.2f} m DMD",
                )
            )

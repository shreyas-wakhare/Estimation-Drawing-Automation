"""Condition 3 Strategy: Foundation Layout & Footing/Raft Schedule.

Deterministic geotechnical formula:
    Excavation Level (DMD) = Bottom of Foundation (BOF) - PCC

Matches plan tags (`F1`, `F2`, `PC-1`, `Raft`, `Lift Pit`, `Sump Pit`) against
the Foundation Schedule table and applies PCC blinding subtraction (default `0.10 m`).
"""

from __future__ import annotations

import re
from decimal import Decimal

from app.domains.drawing_extraction.base import (
    BaseExtractionStrategy,
    DEFAULT_PCC_THICKNESS_M,
    DrawingDocumentContent,
    ExtractedCallout,
    StrategyExtractionOutput,
    parse_thickness_to_meters,
    quantize_m,
    safe_decimal,
)
from app.schemas.canonical import ConfidenceLevel, DrawingExtractionMode, NormalizedPoint

_FOUNDATION_SCORE_RE = re.compile(
    r"\b(?:foundation\s+schedule|footing\s+schedule|foundation\s+layout|"
    r"bottom\s+of\s+foundation|b\.?o\.?f\.?|raft\s+foundation|isolated\s+footing|"
    r"lift\s+pit|f[1-9]\d?)\b",
    re.IGNORECASE,
)

# Schedule row pattern:
# "F1 | BOF: -2.40 m DMD | PCC: 0.10m"
# "Lift Pit   Bottom of Foundation = -4.79 m DMD   Blinding 100mm"
_FOUNDATION_ROW_RE = re.compile(
    r"(?P<tag>\b(?:F[\-\s]?\d+|PC[\-\s]?\d+|RF[\-\s]?\d+|RAFT(?:\s+SLAB)?|"
    r"LIFT\s*PIT|SUMP\s*PIT|MAT\s*FOUNDATION|STRIP\s*FOOTING)\b)"
    r"[^\n]{0,75}?"
    r"(?:b\.?o\.?f\.?|bottom\s+of\s+(?:foundation|footing|raft|pit))\s*[:=]?\s*"
    r"(?P<bof>[+\-]?\d+(?:\.\d{1,3})?)\s*m?(?:\s*d\.?m\.?d\.?)?"
    r"(?:[^\n]{0,60}?(?:p\.?c\.?c\.?|blinding(?:\s*(?:thk|thickness))?)\s*[:=\-]?\s*"
    r"(?P<pcc>\d+(?:\.\d{1,3})?)\s*(?P<pcc_unit>mm|cm|m)?)?",
    re.IGNORECASE,
)

# Plan-only member tags (to detect unmatched tags needing engineer review)
_PLAN_TAG_RE = re.compile(
    r"\b(?:F\d{1,2}|PC-?\d{1,2}|LIFT\s*PIT|RAFT)\b",
    re.IGNORECASE,
)

_GLOBAL_PCC_RE = re.compile(
    r"(?:p\.?c\.?c\.?|blinding(?:\s+concrete)?(?:\s+(?:thk|thickness))?)"
    r"\s*[:=\-]?\s*(?P<pcc>\d+(?:\.\d{1,3})?)\s*(?P<unit>mm|cm|m)?",
    re.IGNORECASE,
)


def calculate_foundation_excavation_level(
    bof_level_dmd: Decimal,
    pcc_thickness_m: Decimal = DEFAULT_PCC_THICKNESS_M,
) -> Decimal:
    """Compute excavation level from Bottom of Foundation (BOF) and PCC blinding.

    Formula:
        Excavation Level = BOF - PCC
    """
    return quantize_m(bof_level_dmd - abs(pcc_thickness_m))


def _canonical_tag(raw: str) -> str:
    return " ".join(raw.strip().upper().split())


def _find_plan_anchors(content: DrawingDocumentContent, tag: str) -> list[NormalizedPoint]:
    """Find short plan callout spans matching a schedule tag."""
    compact = re.sub(r"[\s\-]+", "", tag.upper())
    anchors: list[NormalizedPoint] = []
    for span in content.spans:
        span_text = span.text.strip()
        if len(span_text) > 28:
            continue
        span_compact = re.sub(r"[\s\-]+", "", span_text.upper())
        if span_compact == compact or re.search(rf"\b{re.escape(tag)}\b", span_text, re.IGNORECASE):
            anchors.append(span.center)
    return anchors


class FoundationLayoutStrategy(BaseExtractionStrategy):
    """Condition 3: Foundation Layout & Footing/Raft Schedule parser."""

    mode = DrawingExtractionMode.FOUNDATION_LAYOUT
    formula_summary = "Condition 3 (Foundation Schedule): Excavation Level = BOF - PCC"

    def score_document(self, content: DrawingDocumentContent) -> int:
        text = content.full_text or ""
        score = len(_FOUNDATION_SCORE_RE.findall(text)) * 5
        score += len(_FOUNDATION_ROW_RE.findall(text)) * 14
        return score

    def extract(self, content: DrawingDocumentContent) -> StrategyExtractionOutput:
        text = content.full_text or ""
        callouts: list[ExtractedCallout] = []
        warnings: list[str] = []

        # Detect document-wide PCC blinding thickness (honors Stage 1A default_pcc_thickness_m)
        global_pcc = quantize_m(content.default_pcc_thickness_m)
        pcc_match = _GLOBAL_PCC_RE.search(text)
        if pcc_match:
            parsed_pcc = parse_thickness_to_meters(pcc_match.group("pcc"), pcc_match.group("unit"))
            if parsed_pcc is not None and parsed_pcc <= Decimal("1.00"):
                global_pcc = parsed_pcc

        matched_schedule_tags: set[str] = set()
        for match in _FOUNDATION_ROW_RE.finditer(text):
            tag = _canonical_tag(match.group("tag"))
            bof = safe_decimal(match.group("bof"))
            if bof is None:
                continue

            row_pcc = (
                parse_thickness_to_meters(match.group("pcc"), match.group("pcc_unit"))
                if match.group("pcc")
                else None
            )
            pcc = row_pcc if row_pcc is not None else global_pcc
            q_bof = quantize_m(bof)
            q_pcc = quantize_m(pcc)
            excavation_level = calculate_foundation_excavation_level(q_bof, q_pcc)
            audit = f"{tag}: BOF ({q_bof:+.2f}) - PCC ({q_pcc:.2f}) = {excavation_level:+.2f} m DMD"

            matched_schedule_tags.add(re.sub(r"[\s\-]+", "", tag))
            anchors = _find_plan_anchors(content, tag)
            if anchors:
                for anchor in anchors:
                    callouts.append(
                        ExtractedCallout(
                            source_tag=tag,
                            condition_used=self.mode,
                            excavation_level_dmd=excavation_level,
                            anchor=anchor,
                            bof_level_dmd=q_bof,
                            pcc_thickness_m=q_pcc,
                            confidence=ConfidenceLevel.HIGH,
                            needs_review=False,
                            formula_audit=audit,
                        )
                    )
            else:
                callouts.append(
                    ExtractedCallout(
                        source_tag=tag,
                        condition_used=self.mode,
                        excavation_level_dmd=excavation_level,
                        anchor=None,
                        bof_level_dmd=q_bof,
                        pcc_thickness_m=q_pcc,
                        confidence=ConfidenceLevel.HIGH,
                        needs_review=False,
                        formula_audit=audit,
                    )
                )

        # Flag plan tags that did not appear in the Foundation Schedule (zero hallucination)
        unmatched_tags: set[str] = set()
        for span in content.spans:
            if len(span.text.strip()) <= 20:
                for tag_match in _PLAN_TAG_RE.finditer(span.text):
                    tag_clean = _canonical_tag(tag_match.group(0))
                    tag_key = re.sub(r"[\s\-]+", "", tag_clean)
                    if tag_key not in matched_schedule_tags:
                        unmatched_tags.add(tag_clean)

        if unmatched_tags:
            warnings.append(
                f"Plan foundation tag(s) {', '.join(sorted(unmatched_tags))} had no matching BOF "
                "entry in the Foundation Schedule. Please verify or add them in Stage 3."
            )

        if not callouts:
            warnings.append(
                "No Foundation Schedule BOF entries were detected in the uploaded drawings. "
                "No depths were fabricated — please verify the drawing mode or add levels in Stage 3."
            )

        return StrategyExtractionOutput(
            mode=self.mode,
            formula_summary=self.formula_summary,
            callouts=callouts,
            warnings=warnings,
        )

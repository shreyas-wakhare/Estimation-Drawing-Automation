"""Condition 2 Strategy: Pile Layout & Piling Schedule.

Deterministic geotechnical formula:
    Excavation Level (DMD) = Pile Cut-Off Level (COL) - Pile Cap Depth - PCC

Where PCC (Plain Cement Concrete / Blinding) defaults to `0.10 m` unless
explicitly stated in the piling schedule or general notes.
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

_PILE_SCORE_RE = re.compile(
    r"\b(?:pile\s+cut[\-\s]?off|piling\s+schedule|pile\s+schedule|pile\s+layout|"
    r"pile\s+cap|cut[\-\s]?off\s+level|c\.?o\.?l\.?)\b",
    re.IGNORECASE,
)

# Schedule row format, e.g.:
# "PC1 | COL: -1.20m | Cap Depth: 1.50m | PCC: 0.10m"
# "PC-2  COL -2.10  CAP 1800mm  PCC 100mm"
_PILE_SCHEDULE_ROW_RE = re.compile(
    r"(?P<tag>\b(?:PC[\-\s]?\d+|P[\-\s]?\d+|PILE\s*CAP\s*\d+|LIFT\s*PIT\s*PC|CORE\s*PC)\b)"
    r"[^\n]{0,80}?"
    r"(?:c\.?o\.?l\.?|cut[\-\s]?off(?:\s+level)?)\s*[:=]?\s*(?P<col>[+\-]?\d+(?:\.\d{1,3})?)\s*m?"
    r"[^\n]{0,80}?"
    r"(?:pile\s*cap(?:\s*(?:depth|thickness|thk))?|cap(?:\s*(?:depth|thickness|thk))?)\s*[:=\-]?\s*"
    r"(?P<cap>\d+(?:\.\d{1,3})?)\s*(?P<cap_unit>mm|cm|m)?"
    r"(?:[^\n]{0,60}?(?:p\.?c\.?c\.?|blinding(?:\s*(?:thk|thickness))?)\s*[:=\-]?\s*"
    r"(?P<pcc>\d+(?:\.\d{1,3})?)\s*(?P<pcc_unit>mm|cm|m)?)?",
    re.IGNORECASE,
)

# Per-pile COL-only row (when Pile Cap Depth is supplied via Stage 1A pre-upload config)
_PILE_COL_ONLY_ROW_RE = re.compile(
    r"(?P<tag>\b(?:PC[\-\s]?\d+|P[\-\s]?\d+|PILE\s*CAP\s*\d+|LIFT\s*PIT\s*PC|CORE\s*PC)\b)"
    r"[^\n]{0,60}?"
    r"(?:c\.?o\.?l\.?|cut[\-\s]?off(?:\s+level)?)\s*[:=]?\s*(?P<col>[+\-]?\d+(?:\.\d{1,3})?)\s*m?",
    re.IGNORECASE,
)

# General-notes style fallback values
_GLOBAL_COL_RE = re.compile(
    r"(?:pile\s+cut[\-\s]?off\s+level|cut[\-\s]?off\s+level|c\.?o\.?l\.?)"
    r"\s*[:=]?\s*(?P<col>[+\-]?\d+(?:\.\d{1,3})?)\s*m?(?:\s*d\.?m\.?d\.?)?",
    re.IGNORECASE,
)
_GLOBAL_CAP_RE = re.compile(
    r"(?:pile\s+cap\s+(?:depth|thickness|thk)|cap\s+thickness)"
    r"\s*[:=\-]?\s*(?P<cap>\d+(?:\.\d{1,3})?)\s*(?P<unit>mm|cm|m)?",
    re.IGNORECASE,
)
_GLOBAL_PCC_RE = re.compile(
    r"(?:p\.?c\.?c\.?|blinding(?:\s+concrete)?(?:\s+(?:thk|thickness))?)"
    r"\s*[:=\-]?\s*(?P<pcc>\d+(?:\.\d{1,3})?)\s*(?P<unit>mm|cm|m)?",
    re.IGNORECASE,
)


def calculate_pile_excavation_level(
    pile_cutoff_level_dmd: Decimal,
    pile_cap_depth_m: Decimal,
    pcc_thickness_m: Decimal = DEFAULT_PCC_THICKNESS_M,
) -> Decimal:
    """Compute excavation level from Pile Cut-Off Level, Pile Cap Depth, and PCC blinding.

    Formula:
        Excavation Level = Pile Cut-Off Level - Pile Cap Depth - PCC
    """
    return quantize_m(pile_cutoff_level_dmd - abs(pile_cap_depth_m) - abs(pcc_thickness_m))


def _find_tag_anchors(content: DrawingDocumentContent, tag: str) -> list[NormalizedPoint]:
    """Locate all plan span anchors matching a pile cap tag (e.g., PC1 / PC-1)."""
    normalized = re.sub(r"[\s\-]+", "", tag.upper())
    anchors: list[NormalizedPoint] = []
    for span in content.spans:
        span_norm = re.sub(r"[\s\-]+", "", span.text.upper())
        # Avoid matching long schedule lines as plan callout anchors
        if len(span.text.strip()) <= 24 and normalized in span_norm:
            anchors.append(span.center)
    return anchors


class PileLayoutStrategy(BaseExtractionStrategy):
    """Condition 2: Pile Layout & Piling Schedule parser."""

    mode = DrawingExtractionMode.PILE_LAYOUT
    formula_summary = "Condition 2 (Pile Layout): Excavation Level = Pile Cut-Off Level (COL) - Pile Cap Depth - PCC"

    def score_document(self, content: DrawingDocumentContent) -> int:
        text = content.full_text or ""
        score = len(_PILE_SCORE_RE.findall(text)) * 6
        score += len(_PILE_SCHEDULE_ROW_RE.findall(text)) * 12
        if _GLOBAL_COL_RE.search(text):
            score += 10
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

        # 1. Extract explicit per-pile-cap schedule rows
        seen_tags: set[str] = set()
        for match in _PILE_SCHEDULE_ROW_RE.finditer(text):
            tag = " ".join(match.group("tag").strip().upper().split())
            col = safe_decimal(match.group("col"))
            cap = parse_thickness_to_meters(match.group("cap"), match.group("cap_unit"))
            row_pcc = (
                parse_thickness_to_meters(match.group("pcc"), match.group("pcc_unit"))
                if match.group("pcc")
                else None
            )
            pcc = row_pcc if row_pcc is not None else global_pcc

            if col is None or cap is None:
                continue

            q_col = quantize_m(col)
            q_cap = quantize_m(cap)
            q_pcc = quantize_m(pcc)
            excavation_level = calculate_pile_excavation_level(q_col, q_cap, q_pcc)
            audit = (
                f"{tag}: COL ({q_col:+.2f}) - Pile Cap ({q_cap:.2f}) - PCC ({q_pcc:.2f}) "
                f"= {excavation_level:+.2f} m DMD"
            )

            seen_tags.add(tag)
            anchors = _find_tag_anchors(content, tag)
            if anchors:
                for anchor in anchors:
                    callouts.append(
                        ExtractedCallout(
                            source_tag=tag,
                            condition_used=self.mode,
                            excavation_level_dmd=excavation_level,
                            raw_elevation_m=excavation_level,
                            explicit_dmd=("dmd" in match.group(0).lower()),
                            anchor=anchor,
                            pile_cutoff_level_dmd=q_col,
                            pile_cap_depth_m=q_cap,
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
                        raw_elevation_m=excavation_level,
                        explicit_dmd=("dmd" in match.group(0).lower()),
                        anchor=None,
                        pile_cutoff_level_dmd=q_col,
                        pile_cap_depth_m=q_cap,
                        pcc_thickness_m=q_pcc,
                        confidence=ConfidenceLevel.HIGH,
                        needs_review=False,
                        formula_audit=audit,
                    )
                )

        # 1b. Per-pile COL-only rows using Stage 1A default_pile_cap_depth_m
        if not callouts and content.default_pile_cap_depth_m is not None:
            q_cap = quantize_m(content.default_pile_cap_depth_m)
            for match in _PILE_COL_ONLY_ROW_RE.finditer(text):
                tag = " ".join(match.group("tag").strip().upper().split())
                col = safe_decimal(match.group("col"))
                if col is None:
                    continue
                q_col = quantize_m(col)
                excavation_level = calculate_pile_excavation_level(q_col, q_cap, global_pcc)
                audit = (
                    f"{tag}: COL ({q_col:+.2f}) - Default Cap ({q_cap:.2f}) - PCC ({global_pcc:.2f}) "
                    f"= {excavation_level:+.2f} m"
                )
                anchors = _find_tag_anchors(content, tag)
                anchor_list = anchors if anchors else [None]
                for anchor in anchor_list:
                    callouts.append(
                        ExtractedCallout(
                            source_tag=tag,
                            condition_used=self.mode,
                            excavation_level_dmd=excavation_level,
                            raw_elevation_m=excavation_level,
                            explicit_dmd=("dmd" in match.group(0).lower()),
                            anchor=anchor,
                            pile_cutoff_level_dmd=q_col,
                            pile_cap_depth_m=q_cap,
                            pcc_thickness_m=global_pcc,
                            confidence=ConfidenceLevel.HIGH,
                            needs_review=False,
                            formula_audit=audit,
                        )
                    )

        # 2. Fallback: General Notes COL + Pile Cap Depth (or Stage 1A default_pile_cap_depth_m)
        if not callouts:
            col_match = _GLOBAL_COL_RE.search(text)
            cap_match = _GLOBAL_CAP_RE.search(text)
            col_val = safe_decimal(col_match.group("col")) if col_match else None
            cap_val = (
                parse_thickness_to_meters(cap_match.group("cap"), cap_match.group("unit"))
                if cap_match
                else content.default_pile_cap_depth_m
            )

            if col_val is not None and cap_val is not None:
                q_col = quantize_m(col_val)
                q_cap = quantize_m(cap_val)
                excavation_level = calculate_pile_excavation_level(q_col, q_cap, global_pcc)
                callouts.append(
                    ExtractedCallout(
                        source_tag="General Pile Cap",
                        condition_used=self.mode,
                        excavation_level_dmd=excavation_level,
                        raw_elevation_m=excavation_level,
                        explicit_dmd=("dmd" in (col_match.group(0).lower() if col_match else "")),
                        pile_cutoff_level_dmd=q_col,
                        pile_cap_depth_m=q_cap,
                        pcc_thickness_m=global_pcc,
                        confidence=ConfidenceLevel.HIGH if content.default_pile_cap_depth_m is not None else ConfidenceLevel.MEDIUM,
                        needs_review=(content.default_pile_cap_depth_m is None),
                        formula_audit=(
                            f"General Notes: COL ({q_col:+.2f}) - Pile Cap ({q_cap:.2f}) "
                            f"- PCC ({global_pcc:.2f}) = {excavation_level:+.2f} m"
                        ),
                    )
                )
            elif col_val is not None or cap_val is not None:
                missing = "Pile Cap Depth" if cap_val is None else "Pile Cut-Off Level (COL)"
                warnings.append(
                    f"Incomplete piling parameters detected: {missing} is missing from the drawing. "
                    "No excavation level was fabricated — please verify and add in Stage 3."
                )
            else:
                warnings.append(
                    "No Pile Cut-Off Level (COL) or Piling Schedule entries were detected in the "
                    "uploaded drawings. Please check the drawing mode or enter levels in Stage 3."
                )

        return StrategyExtractionOutput(
            mode=self.mode,
            formula_summary=self.formula_summary,
            callouts=callouts,
            warnings=warnings,
        )

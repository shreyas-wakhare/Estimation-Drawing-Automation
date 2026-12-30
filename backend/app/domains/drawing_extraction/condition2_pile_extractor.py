"""Condition 2 (Pile Cap / Pile Layout) End-to-End Polygon + Pile Extraction Engine.

Deterministic, 100% offline engineering extractor supporting PDF, DXF, DWG (via lossless
working DXF), and raster PNG/JPG pile-cap & raft layouts:
1. Parses inline piling schedules (`pile_level_parser.py`), tabular multi-column
   `PILE CAP SCHEDULE` rows (`PC1 | X | Y | DEPTH`), and raft callouts (`400mm THK. RAFT`, `TOF`).
2. Detects positioned pile-cap tags (`PC1..PC99`, `PC-F1..PC-F9`, `P1..P99`, `RAFT`) and
   individual pile circle centers (CAD `CIRCLE` / vector PDF circles) inside the active crop frame.
3. Extracts closed structural pile-cap / raft polygons via `vector_polygonizer.py` (reusing
   PDF vector, DXF polyline/line, and OpenCV raster contour pipelines) and binds each pile tag
   to its enclosing or tightly adjacent polygon(s).
4. Computes exact `Decimal` (`0.01 m`, `ROUND_HALF_UP`) excavation levels:
       Excavation Level (DMD) = Top Level - |Thickness| - |PCC| - |Roadbase| (+ Datum Offset)
   with Condition 2 default `PCC = 0.15 m (150 mm)` and `Roadbase = 0.00 m`.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from shapely.affinity import scale as shapely_scale
from shapely.geometry import Point as ShapelyPoint

from app.domains.drawing_extraction.base import (
    DrawingDocumentContent,
    ExtractedCallout,
    RawTextSpan,
    parse_thickness_to_meters,
    quantize_m,
    safe_decimal,
)
from app.domains.drawing_extraction.callout_layout import compute_collision_free_labels
from app.domains.drawing_extraction.condition2_cap_polygonizer import (
    LeaderCue,
    extract_condition2_dark_continuous_caps,
)
from app.domains.drawing_extraction.datum_resolver import apply_datum_offset, resolve_sheet_datum
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.pile_level_parser import PileLayoutStrategy
from app.domains.drawing_extraction.sheet_layout_isolator import map_point_to_crop_frame
from app.domains.drawing_extraction.vector_polygonizer import CandidateCadPolygon
from app.domains.drawing_extraction.zone_detector import (
    PDF_POINT_TO_METERS,
    compute_polygon_area_and_perimeter_m,
    compute_polygon_centroid,
    resolve_polygon_nesting_and_net_areas,
)
from app.domains.level_verification.color_assigner import assign_level_color
from app.domains.level_verification.sorter import (
    attach_zone_metrics_to_levels,
    compute_required_drawdown_m,
    deduplicate_and_sort_levels,
)
from app.schemas.canonical import (
    CONDITION_2_DEFAULT_PCC_M,
    CONDITION_2_DEFAULT_ROADBASE_M,
    Condition2DefaultsConfig,
    ConfidenceLevel,
    DatumStatus,
    DetectionSource,
    DrawingExtractionMode,
    LevelPin,
    NormalizedPoint,
    PileCapItem,
    PileVerificationStatus,
    PixelPoint,
    PlotCropBox,
    PlotZone,
    SiteDatumMode,
    SiteParametersConfig,
    UniqueLevel,
)

logger = logging.getLogger(__name__)

# Matches canonical pile-cap & pile plan callout tags (e.g. PC1, PC-2, PC-F1, P1, PILE CAP 3)
_PLAN_PILE_TAG_RE = re.compile(
    r"\b(?P<tag>PC[\-\s]?F\d+|PC[\-\s]?\d+|PILE\s*CAP[\-\s]?\d+|P[\-\s]?\d{1,3})\b",
    re.IGNORECASE,
)

# Matches raft slab thickness callouts (e.g. "400mm THK. RAFT", "800 mm THK RAFT")
_RAFT_THK_RE = re.compile(
    r"(?P<thk>\d{2,4}(?:\.\d{1,2})?)\s*(?P<unit>mm|cm|m)?\s*THK\.?\s*RAFT\b",
    re.IGNORECASE,
)

# Priority 1: Explicit Top of Pile Cap / Top of Foundation / Top of Concrete / Top of Slab
# Must NEVER match PCOL or COL (handled strictly as Priority 2 fallback below).
_TOPC_LEVEL_RE = re.compile(
    r"\b(?P<kind>T\.?O\.?P\.?C\.?|TOP\s+OF\s+(?:PILE\s+)?CAP|T\.?O\.?F\.?|TOP\s+OF\s+FOUNDATION|"
    r"T\.?O\.?C\.?|TOP\s+OF\s+CONCRETE|T\.?O\.?S\.?|T\.?O\.?P\.?|TOP\s*(?:LVL|LEVEL))\b"
    r"\s*[:=]?\s*(?P<val>[+\-]?\d{1,2}(?:\.\d{1,3})?)\s*(?:m\b)?(?P<dmd>\s*d\.?m\.?d\.?)?",
    re.IGNORECASE,
)

# Priority 2 (Fallback ONLY when no TOPC/TOF/TOC exists near the pile cap tag):
# Pile Cut-Off Level (PCOL / COL)
_PCOL_LEVEL_RE = re.compile(
    r"\b(?P<kind>P\.?C\.?O\.?L\.?|C\.?O\.?L\.?|PILE\s+CUT[\-\s]?OFF(?:\s+LEVEL)?|CUT[\-\s]?OFF(?:\s+LEVEL)?)\b"
    r"\s*[:=]?\s*(?P<val>[+\-]?\d{1,2}(?:\.\d{1,3})?)\s*(?:m\b)?(?P<dmd>\s*d\.?m\.?d\.?)?",
    re.IGNORECASE,
)

# Local cap thickness callout printed beneath/beside a pile tag (e.g., "T = 3100 mm", "THK = 1900mm")
_LOCAL_CAP_THK_RE = re.compile(
    r"\b(?:T|THK\.?|THICKNESS)\s*[:=]\s*(?P<thk>\d{2,4}(?:\.\d{1,2})?)\s*(?P<unit>mm|cm|m)\b",
    re.IGNORECASE,
)

# Matches single-line tabular PILE CAP SCHEDULE rows: e.g. "PC1  1200  1200  1900  9" or "PC-F2  11350(L)  12850(L)  3100  1"
# Uses horizontal whitespace `[ \t]+` so unrelated multi-line plan dimensions below a tag never bleed in.
_SCHEDULE_TABLE_ROW_RE = re.compile(
    r"^[ \t]*(?P<tag>PC[\-\s]?F\d+|PC[\-\s]?\d+|P[\-\s]?\d{1,3})\b"
    r"(?:[ \t]+(?:AS[ \t]+PER[ \t]+PLAN|\d{3,5}(?:[ \t]*\([A-Z]\))?)){1,2}"
    r"[ \t]+(?P<depth>\d{3,4}(?:\.\d{1,2})?)\b",
    re.IGNORECASE | re.MULTILINE,
)

_GLOBAL_PCC_RE = re.compile(
    r"(?:p\.?c\.?c\.?|blinding(?:\s+concrete)?(?:\s+(?:thk|thickness))?)"
    r"\s*[:=\-]?\s*(?P<pcc>\d+(?:\.\d{1,3})?)\s*(?P<unit>mm|cm|m)?",
    re.IGNORECASE,
)

# Exclude rebar / spacing / detail false positives like "P100" or "T32@100"
_NON_TAG_CONTEXT_RE = re.compile(r"(?:@\d+|T\d{2}|DIA|TYP|SHEET|PLOT|GRID|REV)", re.IGNORECASE)

# Identify spans sitting on a PILE CAP SCHEDULE table row so schedule entries are never mistaken
# for plan pile-cap callouts (schedule rows feed `schedule_depths` only).
_SCHEDULE_ROW_MARKER_RE = re.compile(
    r"(?:T\d{2}@\d+|AS\s+PER\s+PLAN|MAIN\s+BARS|PILE\s+CAP\s+SCHEDULE|PILE\s+TYPE|QUANTITY)",
    re.IGNORECASE,
)

# Tight 1-to-1 binding thresholds (in normalized [0..1] cropped viewport units)
_CAP_BIND_MAX_DIST = 0.036
_LEADER_TAIL_MAX_DIST = 0.045
_LEADER_TIP_MAX_DIST = 0.012
_AMBIGUOUS_DIST_MARGIN = 0.0020


def _identify_schedule_row_span_indices(spans: list[RawTextSpan]) -> set[int]:
    """Return indices of spans located on tabular PILE CAP SCHEDULE rows (excluded from plan tags)."""
    schedule_y_bands: list[float] = []
    excluded: set[int] = set()
    for idx, sp in enumerate(spans):
        txt = sp.text.strip()
        if not txt:
            continue
        if _SCHEDULE_ROW_MARKER_RE.search(txt) or _SCHEDULE_TABLE_ROW_RE.match(txt):
            schedule_y_bands.append(sp.center.y)
            excluded.add(idx)

    if not schedule_y_bands:
        return excluded

    for idx, sp in enumerate(spans):
        if idx in excluded:
            continue
        if any(abs(sp.center.y - sy) <= 0.0045 for sy in schedule_y_bands):
            excluded.add(idx)
    return excluded


def _extract_schedule_footprint_areas_m2(
    content: DrawingDocumentContent,
    full_sheet_text: str = "",
    full_sheet_spans: list[RawTextSpan] | None = None,
) -> dict[str, float]:
    """Parse optional `(X * Y)` plan footprint area in m² from PILE CAP SCHEDULE rows for tie-breaking."""
    areas: dict[str, float] = {}
    spans_to_scan = full_sheet_spans if full_sheet_spans else content.spans
    row_buckets: list[tuple[float, list[RawTextSpan]]] = []
    for sp in spans_to_scan:
        placed = False
        for row_y, bucket in row_buckets:
            if abs(sp.center.y - row_y) <= 0.005:
                bucket.append(sp)
                placed = True
                break
        if not placed:
            row_buckets.append((sp.center.y, [sp]))

    for _row_y, row_spans in row_buckets:
        ordered = sorted(row_spans, key=lambda s: s.center.x)
        if len(ordered) < 4:
            continue
        tag_m = _PLAN_PILE_TAG_RE.fullmatch(ordered[0].text.strip())
        if not tag_m:
            continue
        tag = _normalize_pile_tag(tag_m.group("tag"))
        dims: list[float] = []
        for cell in ordered[1:4]:
            txt = cell.text.strip()
            if "@" in txt or txt.upper().startswith("T") or "AS PER" in txt.upper():
                break
            num_m = re.match(r"^(\d{3,5}(?:\.\d{1,2})?)", txt)
            if num_m:
                val = float(num_m.group(1))
                dims.append(val / 1000.0 if val >= 20.0 else val)
        if len(dims) >= 2 and dims[0] > 0.2 and dims[1] > 0.2:
            areas[tag] = dims[0] * dims[1]
    return areas


@dataclass
class _PlanCapInstance:
    """Single spatial occurrence of a pile-cap callout on the plan with its own local T & TOPC."""

    instance_id: int
    norm_tag: str
    anchor: NormalizedPoint
    top_level_m: Decimal | None
    top_level_source: str
    thickness_m: Decimal | None
    pcc_m: Decimal
    roadbase_m: Decimal
    explicit_dmd: bool
    detection_source: str
    confidence: ConfidenceLevel
    raw_text: str
    is_raft: bool = False


@dataclass
class _InstanceBindingOutcome:
    """Result of 1-to-1 binding for a single plan instance (matched cap OR explicit diagnostic)."""

    matched_candidate: CandidateCadPolygon | None = None
    via_leader: bool = False
    status: str = "UNCLOSED"  # "MATCHED" | "UNCLOSED" | "AMBIGUOUS"
    detail: str = ""


def _bind_plan_instances_to_caps_one_to_one(
    instances: list[_PlanCapInstance],
    cap_candidates: list[CandidateCadPolygon],
    leader_cues: list[LeaderCue],
    schedule_areas_m2: dict[str, float],
    viewport_aspect_h_over_w: float = 1.0,
) -> dict[int, _InstanceBindingOutcome]:
    """Globally bind plan pile-cap instances 1-to-1 to dark continuous cap polygons in isotropic space.

    Rules:
    - All distances, leader spans, and ambiguity margins are measured in true physical aspect
      ratio (`y_iso = y_norm * viewport_aspect_h_over_w`) so tight wide manual crops never bias
      vertical vs. horizontal cap matching.
    - Leader-arrow cues connecting a tag cluster to an unassigned cap get highest priority.
    - Strict ambiguity guard: if two distinct unassigned caps are nearly equidistant
      (`|d2 - d1| <= 0.0020` isotropic) with no leader cue and no schedule-area tie-breaker,
      refuse to silently guess and mark the instance `AMBIGUOUS` for engineer review.
    - Any instance with no dark continuous cap within tight isotropic margin is marked `UNCLOSED`
      (never fabricated or silently snapped to a dotted/grid/far-away polygon).
    """
    outcomes: dict[int, _InstanceBindingOutcome] = {
        inst.instance_id: _InstanceBindingOutcome(status="UNCLOSED", detail="No closed dark cap nearby")
        for inst in instances
    }
    if not instances or not cap_candidates:
        return outcomes

    aspect_y = max(float(viewport_aspect_h_over_w), 0.1)
    caps_iso = [
        shapely_scale(cand.shapely_poly, xfact=1.0, yfact=aspect_y, origin=(0.0, 0.0))
        for cand in cap_candidates
    ]

    leader_pairs: list[tuple[float, int, int]] = []
    proximity_by_inst: dict[int, list[tuple[float, int]]] = {}

    for inst in instances:
        pt_iso = ShapelyPoint(inst.anchor.x, inst.anchor.y * aspect_y)
        # 1. Leader-cue check in isotropic units
        for cue in leader_cues:
            d_tail = math.hypot(cue.tail.x - inst.anchor.x, (cue.tail.y - inst.anchor.y) * aspect_y)
            d_tip = math.hypot(cue.tip.x - inst.anchor.x, (cue.tip.y - inst.anchor.y) * aspect_y)
            if d_tail <= _LEADER_TAIL_MAX_DIST:
                target_pt_iso = ShapelyPoint(cue.tip.x, cue.tip.y * aspect_y)
                anchor_dist = d_tail
            elif d_tip <= _LEADER_TAIL_MAX_DIST:
                target_pt_iso = ShapelyPoint(cue.tail.x, cue.tail.y * aspect_y)
                anchor_dist = d_tip
            else:
                continue
            for ci, cap_iso in enumerate(caps_iso):
                if cap_iso.distance(target_pt_iso) <= _LEADER_TIP_MAX_DIST:
                    leader_pairs.append((anchor_dist, inst.instance_id, ci))

        # 2. Scale- & crop-invariant isotropic point-to-boundary proximity
        nearby: list[tuple[float, int]] = []
        for ci, cap_iso in enumerate(caps_iso):
            d = float(cap_iso.distance(pt_iso))
            effective_max_d = max(
                _CAP_BIND_MAX_DIST,
                min(0.075, math.sqrt(max(float(cap_iso.area), 1e-6)) * 0.45),
            )
            if d <= effective_max_d:
                nearby.append((d, ci))
        nearby.sort(key=lambda item: (item[0], cap_candidates[item[1]].normalized_area))
        proximity_by_inst[inst.instance_id] = nearby

    used_insts: set[int] = set()
    used_caps: set[int] = set()

    # Pass 1: Bind explicit leader-pointed pairs first (1-to-1)
    leader_pairs.sort(key=lambda item: item[0])
    for _dist, inst_id, ci in leader_pairs:
        if inst_id in used_insts or ci in used_caps:
            continue
        used_insts.add(inst_id)
        used_caps.add(ci)
        outcomes[inst_id] = _InstanceBindingOutcome(
            matched_candidate=cap_candidates[ci],
            via_leader=True,
            status="MATCHED",
            detail="Matched via CAD leader cue",
        )

    # Estimate median area scale (norm_area / m²) from unambiguous nearest pairs for area tie-breaking
    scale_samples: list[float] = []
    for inst in instances:
        sched_a = schedule_areas_m2.get(inst.norm_tag)
        if not sched_a or sched_a <= 0.0:
            continue
        near = proximity_by_inst.get(inst.instance_id, [])
        if near and near[0][0] <= 0.015:
            scale_samples.append(cap_candidates[near[0][1]].normalized_area / sched_a)
    median_norm_per_m2: float | None = (
        sorted(scale_samples)[len(scale_samples) // 2] if len(scale_samples) >= 3 else None
    )

    def _area_mismatch_penalty(inst: _PlanCapInstance, ci: int) -> float:
        if median_norm_per_m2 is None:
            return 0.0
        sched_a = schedule_areas_m2.get(inst.norm_tag)
        if not sched_a or sched_a <= 0.0:
            return 0.0
        expected_norm = sched_a * median_norm_per_m2
        actual_norm = cap_candidates[ci].normalized_area
        ratio = max(actual_norm / max(expected_norm, 1e-9), expected_norm / max(actual_norm, 1e-9))
        return 0.0 if ratio <= 2.2 else min((ratio - 2.2) * 0.005, 0.020)

    # Pass 2: Global greedy 1-to-1 binding by (distance + area_mismatch_penalty) with ambiguity check
    inst_by_id = {inst.instance_id: inst for inst in instances}
    scored_edges: list[tuple[float, float, int, int]] = []
    for inst in instances:
        if inst.instance_id in used_insts:
            continue
        for d, ci in proximity_by_inst.get(inst.instance_id, []):
            if ci in used_caps:
                continue
            score = d + _area_mismatch_penalty(inst, ci)
            scored_edges.append((score, d, inst.instance_id, ci))
    scored_edges.sort(key=lambda item: (item[0], item[1]))

    ambiguous_insts: set[int] = set()
    for score, d, inst_id, ci in scored_edges:
        if inst_id in used_insts or inst_id in ambiguous_insts or ci in used_caps:
            continue
        inst = inst_by_id[inst_id]
        # Ambiguity check: look for a second still-free cap nearly tied on score & distance
        if d > 0.002:
            runner_up = None
            for d2, ci2 in proximity_by_inst.get(inst_id, []):
                if ci2 == ci or ci2 in used_caps:
                    continue
                s2 = d2 + _area_mismatch_penalty(inst, ci2)
                if abs(s2 - score) <= _AMBIGUOUS_DIST_MARGIN and abs(d2 - d) <= _AMBIGUOUS_DIST_MARGIN:
                    a1 = cap_candidates[ci].normalized_area
                    a2 = cap_candidates[ci2].normalized_area
                    # Must be two genuinely DISTINCT non-overlapping caps (never duplicate/overlapping shells)
                    inter_c = caps_iso[ci].intersection(caps_iso[ci2]).area
                    min_c = max(min(caps_iso[ci].area, caps_iso[ci2].area), 1e-12)
                    if (inter_c / min_c) >= 0.35:
                        continue
                    # Tied in both distance and size -> genuinely ambiguous, do NOT silently guess
                    if max(a1 / max(a2, 1e-9), a2 / max(a1, 1e-9)) <= 1.6:
                        runner_up = ci2
                        break
            if runner_up is not None:
                ambiguous_insts.add(inst_id)
                outcomes[inst_id] = _InstanceBindingOutcome(
                    matched_candidate=None,
                    status="AMBIGUOUS",
                    detail=(
                        f"Equidistant between {cap_candidates[ci].poly_id} and "
                        f"{cap_candidates[runner_up].poly_id} (d={d:.4f}); verify in Stage 4."
                    ),
                )
                continue

        used_insts.add(inst_id)
        used_caps.add(ci)
        outcomes[inst_id] = _InstanceBindingOutcome(
            matched_candidate=cap_candidates[ci],
            via_leader=False,
            status="MATCHED",
            detail=f"Bound 1-to-1 to {cap_candidates[ci].poly_id} (d={d:.4f})",
        )

    return outcomes


def _classify_topc_kind(raw_kind: str) -> str:
    """Normalize a Priority-1 top elevation keyword into concise audit tag (`TOPC`, `TOF`, `TOC`, `TOP`)."""
    cleaned = re.sub(r"[^A-Z]", "", raw_kind.upper())
    if "TOPC" in cleaned or "CAP" in cleaned:
        return "TOPC"
    if "TOF" in cleaned or "FOUNDATION" in cleaned:
        return "TOF"
    if "TOC" in cleaned or "CONCRETE" in cleaned:
        return "TOC"
    return "TOP"


def compute_condition2_excavation_level(
    top_level_m: Decimal | None,
    thickness_m: Decimal | None,
    pcc_thickness_m: Decimal = CONDITION_2_DEFAULT_PCC_M,
    roadbase_thickness_m: Decimal = CONDITION_2_DEFAULT_ROADBASE_M,
    datum_offset_m: Decimal = Decimal("0.00"),
    explicit_dmd: bool = False,
    tag_label: str = "Pile",
    top_level_source: str = "",
) -> tuple[Decimal | None, Decimal | None, str]:
    """Compute exact Decimal Condition 2 excavation level and human-readable audit string.

    Formula:
        Raw Excavation = Top Level - |Thickness| - |PCC| - |Roadbase|
        Excavation (DMD) = Raw Excavation (+ Datum Offset when not already explicit DMD)

    Returns:
        (raw_excavation_m, excavation_level_dmd, formula_audit)
    """
    q_pcc = quantize_m(abs(pcc_thickness_m))
    q_rb = quantize_m(abs(roadbase_thickness_m))
    q_offset = quantize_m(datum_offset_m)

    if top_level_m is None or thickness_m is None:
        missing: list[str] = []
        if top_level_m is None:
            missing.append("Top Level")
        if thickness_m is None:
            missing.append("Thickness")
        return (
            None,
            None,
            f"{tag_label}: Awaiting {' & '.join(missing)} in Stage 3 "
            f"(PCC {q_pcc:.2f}m, RB {q_rb:.2f}m).",
        )

    q_top = quantize_m(top_level_m)
    q_thk = quantize_m(abs(thickness_m))
    raw_exc = quantize_m(q_top - q_thk - q_pcc - q_rb)
    dmd_exc = raw_exc if explicit_dmd else apply_datum_offset(raw_exc, q_offset)

    offset_part = (
        f" + Offset ({q_offset:+.2f})"
        if (not explicit_dmd and q_offset != Decimal("0.00"))
        else ""
    )
    rb_part = f" - RB ({q_rb:.2f})" if q_rb > Decimal("0.00") else ""
    src_upper = top_level_source.strip().upper()
    if src_upper == "PCOL":
        top_label = "PCOL fallback"
    elif src_upper in {"TOPC", "TOF", "TOC", "TOP"}:
        top_label = src_upper
    else:
        top_label = "Top"
    audit = (
        f"{tag_label}: {top_label} ({q_top:+.2f}) - Thk ({q_thk:.2f}) - PCC ({q_pcc:.2f})"
        f"{rb_part}{offset_part} = {dmd_exc:+.2f} m DMD"
    )
    return raw_exc, dmd_exc, audit


def _normalize_pile_tag(raw_tag: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_tag.strip().upper())
    cleaned = re.sub(r"^PILE\s*CAP[\-\s]*", "PC", cleaned)
    cleaned = re.sub(r"^PC\s+", "PC", cleaned)
    cleaned = re.sub(r"^PC\s*-\s*F", "PC-F", cleaned)
    cleaned = re.sub(r"^PC\s*F", "PC-F", cleaned)
    cleaned = re.sub(r"^P\s*-\s*", "P", cleaned)
    return cleaned


def _natural_tag_sort_key(tag: str) -> tuple[str, int, str]:
    m = re.search(r"(\d+)", tag)
    prefix = re.sub(r"\d+.*$", "", tag)
    num = int(m.group(1)) if m else 9999
    return (prefix, num, tag)


def sort_pile_items_shallowest_first(items: list[PileCapItem]) -> list[PileCapItem]:
    """Order pile items shallowest -> deepest (descending DMD); pending/uncomputed rows last."""

    def _key(item: PileCapItem) -> tuple[int, int, Decimal, tuple[str, int, str]]:
        excl_rank = 1 if item.is_excluded else 0
        if item.computed_excavation_level_dmd is not None:
            return (excl_rank, 0, -item.computed_excavation_level_dmd, _natural_tag_sort_key(item.pile_tag))
        return (excl_rank, 1, Decimal("0"), _natural_tag_sort_key(item.pile_tag))

    return sorted(items, key=_key)


def _extract_uncropped_sheet_text_and_spans(
    primary_drawing_path: Path | None,
) -> tuple[str, list[RawTextSpan]]:
    """Read full-sheet text & spans (uncropped) so bottom/side PILE CAP SCHEDULE tables are never clipped."""
    if primary_drawing_path is None or not primary_drawing_path.exists():
        return "", []
    ext = primary_drawing_path.suffix.lower()
    if ext == ".pdf":
        texts: list[str] = []
        spans: list[RawTextSpan] = []
        try:
            with pymupdf.open(primary_drawing_path) as doc:
                for page_idx, page in enumerate(doc):
                    pw = max(float(page.rect.width), 1.0)
                    ph = max(float(page.rect.height), 1.0)
                    texts.append(page.get_text("text"))
                    for block in page.get_text("dict").get("blocks", []):
                        if block.get("type") != 0:
                            continue
                        for line in block.get("lines", []):
                            line_txt = " ".join(
                                str(s.get("text", "")).strip()
                                for s in line.get("spans", [])
                                if str(s.get("text", "")).strip()
                            ).strip()
                            bbox = line.get("bbox")
                            if line_txt and bbox and len(bbox) == 4:
                                spans.append(
                                    RawTextSpan(
                                        text=line_txt,
                                        center=NormalizedPoint(
                                            x=min(max(((bbox[0] + bbox[2]) * 0.5) / pw, 0.0), 1.0),
                                            y=min(max(((bbox[1] + bbox[3]) * 0.5) / ph, 0.0), 1.0),
                                        ),
                                        page_index=page_idx,
                                        source_file=primary_drawing_path.name,
                                    )
                                )
        except Exception:  # noqa: BLE001
            return "", []
        return "\n".join(texts), spans

    if ext in {".dxf", ".dwg"}:
        dxf_path = primary_drawing_path
        if ext == ".dwg":
            conv = convert_dwg_to_working_dxf(primary_drawing_path)
            if not conv.success or conv.working_dxf_path is None:
                return "", []
            dxf_path = conv.working_dxf_path
        try:
            doc = ezdxf.readfile(str(dxf_path))
            msp = doc.modelspace()
            bounds = ezdxf_bbox.extents(msp, fast=True)
            min_x = float(bounds.extmin.x) if bounds.has_data else 0.0
            max_x = float(bounds.extmax.x) if bounds.has_data else 1.0
            min_y = float(bounds.extmin.y) if bounds.has_data else 0.0
            max_y = float(bounds.extmax.y) if bounds.has_data else 1.0
            span_x = max(max_x - min_x, 1e-6)
            span_y = max(max_y - min_y, 1e-6)
            texts = []
            spans = []
            for entity in iter_expanded_dxf_entities(msp):
                kind = entity.dxftype()
                if kind in {"TEXT", "ATTRIB"}:
                    txt = str(entity.dxf.text or "").strip()
                    ins = entity.dxf.insert
                elif kind == "MTEXT":
                    txt = entity.plain_text().replace("\n", " ").strip()
                    ins = entity.dxf.insert
                else:
                    continue
                if txt:
                    texts.append(txt)
                    spans.append(
                        RawTextSpan(
                            text=txt,
                            center=NormalizedPoint(
                                x=min(max((float(ins.x) - min_x) / span_x, 0.0), 1.0),
                                y=min(max(1.0 - (float(ins.y) - min_y) / span_y, 0.0), 1.0),
                            ),
                            page_index=0,
                            source_file=dxf_path.name,
                        )
                    )
            return "\n".join(texts), spans
        except Exception:  # noqa: BLE001
            return "", []
    return "", []


def _is_text_only_pdf_without_geometry(primary_drawing_path: Path | None) -> bool:
    """Return True if a PDF page has zero vector paths and zero embedded raster images."""
    if primary_drawing_path is None or primary_drawing_path.suffix.lower() != ".pdf":
        return False
    if not primary_drawing_path.exists():
        return False
    try:
        with pymupdf.open(primary_drawing_path) as doc:
            if len(doc) == 0:
                return True
            page = doc[0]
            return len(page.get_drawings()) == 0 and len(page.get_images()) == 0
    except Exception:  # noqa: BLE001
        return False


def _extract_schedule_depth_map(
    content: DrawingDocumentContent,
    full_sheet_text: str = "",
    full_sheet_spans: list[RawTextSpan] | None = None,
) -> dict[str, Decimal]:
    """Parse tabular PILE CAP SCHEDULE rows into `{normalized_tag: thickness_m}`."""
    depths: dict[str, Decimal] = {}
    combined_text = "\n".join(part for part in [content.full_text or "", full_sheet_text] if part)

    # 1. Line-based tabular regex (handles PDF/DXF schedule rows like "PC1 1200 1200 1900 9")
    for match in _SCHEDULE_TABLE_ROW_RE.finditer(combined_text):
        tag = _normalize_pile_tag(match.group("tag"))
        raw_depth = match.group("depth")
        val = safe_decimal(raw_depth)
        if val is None:
            continue
        # Schedule depths in Dubai structural drawings are typically 400..5000 mm or 0.40..5.00 m
        thk_m = parse_thickness_to_meters(raw_depth, "mm" if val >= Decimal("20") else "m")
        if thk_m is not None and Decimal("0.20") <= thk_m <= Decimal("10.00"):
            depths.setdefault(tag, thk_m)

    # 2. Spatial Y-row grouping for PDF/DXF spans where table cells are separate text entities
    spans_to_scan = full_sheet_spans if full_sheet_spans else content.spans
    row_buckets: list[tuple[float, list[RawTextSpan]]] = []
    for sp in spans_to_scan:
        placed = False
        for idx, (row_y, bucket) in enumerate(row_buckets):
            if abs(sp.center.y - row_y) <= 0.005:
                bucket.append(sp)
                placed = True
                break
        if not placed:
            row_buckets.append((sp.center.y, [sp]))

    for _row_y, row_spans in row_buckets:
        ordered = sorted(row_spans, key=lambda s: s.center.x)
        if len(ordered) < 2:
            continue
        first_txt = ordered[0].text.strip()
        tag_m = _PLAN_PILE_TAG_RE.fullmatch(first_txt)
        if not tag_m:
            continue
        tag = _normalize_pile_tag(tag_m.group("tag"))
        if tag in depths:
            continue
        # Collect numeric dimension cells to the right of the tag before rebar strings (`T32@100`)
        dim_nums: list[Decimal] = []
        for cell in ordered[1:6]:
            txt = cell.text.strip()
            if "@" in txt or txt.upper().startswith("T"):
                break
            num_m = re.match(r"^(\d{3,5}(?:\.\d{1,2})?)", txt)
            if num_m:
                v = safe_decimal(num_m.group(1))
                if v is not None:
                    dim_nums.append(v)
        # In `X | Y | DEPTH` schedules, DEPTH is the 3rd dimension (or 2nd when `AS PER PLAN`)
        candidate_depth: Decimal | None = None
        if len(dim_nums) >= 3:
            candidate_depth = dim_nums[2]
        elif len(dim_nums) == 2 and dim_nums[0] >= Decimal("300") and dim_nums[0] <= Decimal("6000"):
            candidate_depth = dim_nums[0]
        elif len(dim_nums) == 1 and Decimal("300") <= dim_nums[0] <= Decimal("6000"):
            candidate_depth = dim_nums[0]

        if candidate_depth is not None:
            thk_m = parse_thickness_to_meters(
                str(candidate_depth),
                "mm" if candidate_depth >= Decimal("20") else "m",
            )
            if thk_m is not None and Decimal("0.20") <= thk_m <= Decimal("10.00"):
                depths[tag] = thk_m

    return depths


def _extract_individual_pile_circles(
    primary_drawing_path: Path | None,
    crop_box: PlotCropBox | None,
) -> list[NormalizedPoint]:
    """Detect individual circular pile symbols from DXF `CIRCLE` entities or small PDF circles."""
    if primary_drawing_path is None or not primary_drawing_path.exists():
        return []
    ext = primary_drawing_path.suffix.lower()
    points: list[NormalizedPoint] = []

    if ext in {".dxf", ".dwg"}:
        dxf_path = primary_drawing_path
        if ext == ".dwg":
            conv = convert_dwg_to_working_dxf(primary_drawing_path)
            if not conv.success or conv.working_dxf_path is None:
                return []
            dxf_path = conv.working_dxf_path
        try:
            doc = ezdxf.readfile(str(dxf_path))
            msp = doc.modelspace()
            bounds = ezdxf_bbox.extents(msp, fast=True)
            if not bounds.has_data:
                return []
            min_x, max_x = float(bounds.extmin.x), float(bounds.extmax.x)
            min_y, max_y = float(bounds.extmin.y), float(bounds.extmax.y)
            span_x = max(max_x - min_x, 1e-6)
            span_y = max(max_y - min_y, 1e-6)
            max_span = max(span_x, span_y)

            for entity in iter_expanded_dxf_entities(msp):
                if entity.dxftype() != "CIRCLE":
                    continue
                radius = float(entity.dxf.radius or 0.0)
                rel_r = radius / max_span
                # Typical pile diameter sits between 0.15% and 2.5% of sheet span
                if not (0.0015 <= rel_r <= 0.025):
                    continue
                cx = (float(entity.dxf.center.x) - min_x) / span_x
                cy = 1.0 - (float(entity.dxf.center.y) - min_y) / span_y
                pt = NormalizedPoint(x=min(max(cx, 0.0), 1.0), y=min(max(cy, 0.0), 1.0))
                mapped = map_point_to_crop_frame(pt, crop_box) if crop_box else pt
                if mapped is not None:
                    points.append(mapped)
        except Exception:  # noqa: BLE001
            return []
    elif ext == ".pdf":
        try:
            with pymupdf.open(primary_drawing_path) as doc:
                if len(doc) == 0:
                    return []
                page = doc[0]
                pw = max(float(page.rect.width), 1.0)
                ph = max(float(page.rect.height), 1.0)
                for drawing in page.get_drawings():
                    rect = drawing.get("rect")
                    if rect is None:
                        continue
                    rw = float(rect.width) / pw
                    rh = float(rect.height) / ph
                    if not (0.003 <= rw <= 0.035 and 0.003 <= rh <= 0.035):
                        continue
                    if max(rw / max(rh, 1e-6), rh / max(rw, 1e-6)) > 1.35:
                        continue
                    # Must contain curve primitives ('c' or 'qu') indicating circular pile outline
                    items = drawing.get("items") or []
                    if not any(it and it[0] == "c" for it in items):
                        continue
                    pt = NormalizedPoint(
                        x=min(max(((rect.x0 + rect.x1) * 0.5) / pw, 0.0), 1.0),
                        y=min(max(((rect.y0 + rect.y1) * 0.5) / ph, 0.0), 1.0),
                    )
                    mapped = map_point_to_crop_frame(pt, crop_box) if crop_box else pt
                    if mapped is not None:
                        points.append(mapped)
        except Exception:  # noqa: BLE001
            return []

    # Spatial deduplication of pile centers (within 0.6% distance)
    deduped: list[NormalizedPoint] = []
    for pt in points:
        if not any(math.hypot(pt.x - ex.x, pt.y - ex.y) <= 0.006 for ex in deduped):
            deduped.append(pt)
    return deduped[:250]


def _ocr_raster_plan_spans(plot_image_path: Path | None) -> list[RawTextSpan]:
    """Lightweight offline RapidOCR fallback for raster PNG/JPG or scanned pile layouts."""
    if plot_image_path is None or not plot_image_path.exists():
        return []
    img = cv2.imread(str(plot_image_path))
    if img is None or img.size == 0:
        return []
    h, w = img.shape[:2]
    try:
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR()
        result, _ = ocr(img)
    except Exception:  # noqa: BLE001
        return []
    if not result:
        return []

    spans: list[RawTextSpan] = []
    for item in result:
        if not item or len(item) < 2:
            continue
        box, txt = item[0], str(item[1]).strip()
        if not txt or not box or len(box) < 4:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        cx = min(max((sum(xs) / len(xs)) / max(w, 1), 0.0), 1.0)
        cy = min(max((sum(ys) / len(ys)) / max(h, 1), 0.0), 1.0)
        spans.append(
            RawTextSpan(
                text=txt,
                center=NormalizedPoint(x=cx, y=cy),
                page_index=0,
                source_file=plot_image_path.name,
            )
        )
    return spans


def _estimate_page_dimensions_m(
    primary_drawing_path: Path | None,
    plot_width_px: int,
    plot_height_px: int,
    drawing_scale: int,
    target_plot_area_sqm: Decimal | None,
    candidates: list[CandidateCadPolygon],
) -> tuple[Decimal, Decimal]:
    """Compute real-world width & height (m) of the cropped plot viewport."""
    aspect = Decimal(str(max(plot_height_px, 1) / max(plot_width_px, 1)))
    if target_plot_area_sqm is not None and target_plot_area_sqm > Decimal("0"):
        total_norm_area = max(
            (c.normalized_area for c in candidates),
            default=0.72,
        )
        # Calibrate page bounds so detected footprint area aligns cleanly with configured plot_area_sqm
        denom = max(float(aspect) * max(total_norm_area, 0.15), 1e-4)
        w_m = Decimal(str(math.sqrt(float(target_plot_area_sqm) / denom)))
        h_m = w_m * aspect
        return quantize_m(w_m), quantize_m(h_m)

    if primary_drawing_path and primary_drawing_path.suffix.lower() == ".pdf" and primary_drawing_path.exists():
        try:
            with pymupdf.open(primary_drawing_path) as doc:
                if len(doc) > 0:
                    rect = doc[0].rect
                    scale_dec = Decimal(str(max(drawing_scale, 10)))
                    w_m = Decimal(str(rect.width)) * PDF_POINT_TO_METERS * scale_dec
                    h_m = Decimal(str(rect.height)) * PDF_POINT_TO_METERS * scale_dec
                    return quantize_m(max(w_m, Decimal("10.00"))), quantize_m(max(h_m, Decimal("10.00")))
        except Exception:  # noqa: BLE001
            pass

    w_m = Decimal("60.00")
    h_m = quantize_m(w_m * aspect)
    return w_m, h_m


def _match_anchor_to_candidate(
    anchor: NormalizedPoint,
    candidates: list[CandidateCadPolygon],
    used_poly_ids: set[str],
) -> CandidateCadPolygon | None:
    """Bind a pile/cap anchor to its smallest enclosing closed polygon (or tight nearest cap)."""
    pt = ShapelyPoint(anchor.x, anchor.y)
    enclosing: list[CandidateCadPolygon] = []
    for cand in candidates:
        if cand.normalized_area < 0.0005 or cand.normalized_area > 0.65:
            continue
        if cand.shapely_poly.buffer(0.003).contains(pt):
            enclosing.append(cand)
    if enclosing:
        enclosing.sort(key=lambda c: c.normalized_area)
        for cand in enclosing:
            if cand.poly_id not in used_poly_ids:
                return cand
        return enclosing[0]

    # Pile cap labels (e.g. "PC1") frequently sit right above/beside small cap rectangles
    best_near: tuple[float, CandidateCadPolygon] | None = None
    for cand in candidates:
        if cand.poly_id in used_poly_ids:
            continue
        if cand.normalized_area < 0.0005 or cand.normalized_area > 0.18:
            continue
        dist = float(cand.shapely_poly.distance(pt))
        if dist <= 0.055 and (best_near is None or dist < best_near[0]):
            best_near = (dist, cand)
    return best_near[1] if best_near is not None else None


@dataclass
class Condition2ExtractionResult:
    """Complete Condition 2 extraction bundle returned to `level_verification.service`."""

    pile_items: list[PileCapItem] = field(default_factory=list)
    pile_defaults: Condition2DefaultsConfig = field(default_factory=Condition2DefaultsConfig)
    levels: list[UniqueLevel] = field(default_factory=list)
    pins: list[LevelPin] = field(default_factory=list)
    zones: list[PlotZone] = field(default_factory=list)
    datum_status: DatumStatus = DatumStatus.DMD_DIRECT
    datum_offset_m: Decimal = Decimal("0.00")
    datum_rule_summary: str | None = None
    formula_summary: str = (
        "Condition 2 (Pile Cap / Pile Layout): Excavation Level = Top Level - Thickness - PCC - Roadbase"
    )
    warnings: list[str] = field(default_factory=list)


def _build_zone_from_candidate(
    zone_id: str,
    level_id: str,
    source_tag: str,
    excavation_level_dmd: Decimal,
    raw_elevation_m: Decimal,
    datum_offset_m: Decimal,
    color_hex: str,
    detection_source: str,
    candidate: CandidateCadPolygon,
    page_w_m: Decimal,
    page_h_m: Decimal,
    plot_width_px: int,
    plot_height_px: int,
) -> PlotZone:
    area_m2, perim_m = compute_polygon_area_and_perimeter_m(candidate.points, page_w_m, page_h_m)
    centroid = compute_polygon_centroid(candidate.points)
    pixel_pts = [
        PixelPoint(
            x=round(pt.x * max(plot_width_px, 1), 2),
            y=round(pt.y * max(plot_height_px, 1), 2),
        )
        for pt in candidate.points
    ]
    return PlotZone(
        zone_id=zone_id,
        level_id=level_id,
        source_tag=source_tag,
        excavation_level_dmd=quantize_m(excavation_level_dmd),
        raw_elevation_m=quantize_m(raw_elevation_m),
        datum_offset_m=quantize_m(datum_offset_m),
        detection_source=detection_source,
        x_ratio=round(centroid.x, 4),
        y_ratio=round(centroid.y, 4),
        color_hex=color_hex,
        points=candidate.points,
        pixel_points=pixel_pts,
        label_anchor=centroid,
        raw_area_sqm=area_m2,
        area_sqm=area_m2,
        perimeter_m=perim_m,
        nesting_depth=0,
        z_index=0,
    )


def run_condition2_pile_extraction(
    primary_drawing_path: Path | None,
    plot_image_path: Path | None,
    content: DrawingDocumentContent,
    plot_width_px: int,
    plot_height_px: int,
    natural_water_level_dmd: Decimal | None,
    crop_box: PlotCropBox | None = None,
    sheet_notes_text: str | None = None,
    site_parameters: SiteParametersConfig | None = None,
    skip_ocr: bool = False,
) -> Condition2ExtractionResult:
    """Execute the complete Condition 2 (Pile Cap / Pile Layout) polygon + pile extraction pipeline."""
    warnings: list[str] = []
    primary_is_cad = (
        primary_drawing_path is not None
        and primary_drawing_path.suffix.lower() in {".dxf", ".dwg"}
    )
    default_source = (
        DetectionSource.CAD_ENTITY.value if primary_is_cad else DetectionSource.PDF_TEXT.value
    )

    # 1. Resolve Condition 2 default PCC (`0.15m` for direct flow; honor explicit Stage 1A value if set)
    default_pcc = CONDITION_2_DEFAULT_PCC_M
    if site_parameters is not None:
        default_pcc = quantize_m(site_parameters.default_pcc_thickness_m)
    else:
        pcc_m = _GLOBAL_PCC_RE.search(content.full_text or "")
        if pcc_m:
            parsed_pcc = parse_thickness_to_meters(pcc_m.group("pcc"), pcc_m.group("unit"))
            if parsed_pcc is not None and parsed_pcc <= Decimal("1.00"):
                default_pcc = parsed_pcc

    default_roadbase = CONDITION_2_DEFAULT_ROADBASE_M
    content.default_pcc_thickness_m = default_pcc
    if site_parameters is not None:
        content.default_pile_cap_depth_m = site_parameters.default_pile_cap_depth_m

    # 2. Extract spans (supplement with RapidOCR on raster PNG/JPG or scanned layouts)
    working_spans = list(content.spans)
    used_ocr = False
    if len(working_spans) < 2 and not skip_ocr and plot_image_path is not None:
        ocr_spans = _ocr_raster_plan_spans(plot_image_path)
        if ocr_spans:
            working_spans.extend(ocr_spans)
            used_ocr = True
            if not content.full_text.strip():
                content.full_text = "\n".join(s.text for s in ocr_spans)
            default_source = DetectionSource.OCR_TILE.value

    # 3. Parse inline pile schedule via existing PileLayoutStrategy + full-sheet schedule depths
    full_sheet_text, full_sheet_spans = _extract_uncropped_sheet_text_and_spans(primary_drawing_path)
    strategy_out = PileLayoutStrategy().extract(content)
    schedule_depths = _extract_schedule_depth_map(
        content,
        full_sheet_text=full_sheet_text,
        full_sheet_spans=full_sheet_spans,
    )

    # 4. Resolve Datum Offset (Stage 1A explicit config OR automatic sheet-note detection)
    has_explicit_dmd = any(c.explicit_dmd for c in strategy_out.callouts)
    if site_parameters is not None:
        if site_parameters.datum_mode == SiteDatumMode.LOCAL_OFFSET:
            datum_status = DatumStatus.MANUAL_OFFSET_APPLIED
            datum_offset = quantize_m(site_parameters.datum_offset_m)
            datum_label = site_parameters.datum_label or "Gate Level"
            datum_rule_summary = f"Pre-Configured Local Datum ({datum_label}): ±0.00 = {datum_offset:+.2f} M DMD"
        else:
            datum_status = DatumStatus.DMD_DIRECT
            datum_offset = Decimal("0.00")
            datum_label = None
            datum_rule_summary = "Pre-Configured Reference Datum: Already in DMD (±0.00 m)."
    else:
        datum_res = resolve_sheet_datum(
            sheet_notes_text=sheet_notes_text,
            full_drawing_text=content.full_text,
            has_explicit_dmd_callouts=has_explicit_dmd,
        )
        datum_status = datum_res.datum_status
        datum_offset = quantize_m(datum_res.datum_offset_m)
        datum_label = "Gate Level" if datum_offset != Decimal("0.00") else None
        datum_rule_summary = datum_res.datum_rule_summary

    pile_defaults = Condition2DefaultsConfig(
        datum_mode=(
            SiteDatumMode.LOCAL_OFFSET if datum_offset != Decimal("0.00") else SiteDatumMode.DMD_DIRECT
        ),
        datum_offset_m=datum_offset,
        datum_label=datum_label,
        gwt_dmd=quantize_m(natural_water_level_dmd) if natural_water_level_dmd is not None else None,
        egl_dmd=(
            quantize_m(site_parameters.egl_dmd)
            if site_parameters is not None and site_parameters.egl_dmd is not None
            else None
        ),
        default_pcc_thickness_m=default_pcc,
        default_roadbase_thickness_m=default_roadbase,
        plot_length_m=site_parameters.plot_length_m if site_parameters else None,
        plot_width_m=site_parameters.plot_width_m if site_parameters else None,
        plot_area_sqm=site_parameters.plot_area_sqm if site_parameters else None,
    )

    # 5. Collect per-instance Plan Pile-Cap & Optional-Raft callouts (preserving per-instance TOPC & T)
    schedule_areas_m2 = _extract_schedule_footprint_areas_m2(
        content,
        full_sheet_text=full_sheet_text,
        full_sheet_spans=full_sheet_spans,
    )
    schedule_row_span_idxs = _identify_schedule_row_span_indices(working_spans)

    # 5a. Build strategy seed map from PileLayoutStrategy inline callouts (e.g., `PC1 | COL: -2.00 | Cap: 1.50m`)
    #     Marked as `PCOL` fallback so explicit plan `TOPC` callouts always take precedence in Step 5b.
    strategy_seeds: dict[str, ExtractedCallout] = {}
    for callout in strategy_out.callouts:
        norm_tag = _normalize_pile_tag(callout.source_tag)
        strategy_seeds.setdefault(norm_tag, callout)

    # 5b. Separate Priority-1 TOPC/TOF/TOC spans, Priority-2 PCOL/COL fallback spans, and local `T = <mm>` spans
    topc_spans: list[tuple[NormalizedPoint, Decimal, bool, str, str]] = []
    pcol_spans: list[tuple[NormalizedPoint, Decimal, bool, str]] = []
    local_thk_spans: list[tuple[NormalizedPoint, Decimal]] = []

    for sp_idx, sp in enumerate(working_spans):
        if sp_idx in schedule_row_span_idxs:
            continue
        sp_txt = sp.text.strip()
        if not sp_txt:
            continue
        topc_m = _TOPC_LEVEL_RE.search(sp_txt)
        if topc_m:
            v = safe_decimal(topc_m.group("val"))
            if v is not None and Decimal("-40.00") <= v <= Decimal("30.00"):
                kind_label = _classify_topc_kind(topc_m.group("kind"))
                topc_spans.append(
                    (sp.center, quantize_m(v), bool(topc_m.group("dmd")), kind_label, sp_txt)
                )
        pcol_m = _PCOL_LEVEL_RE.search(sp_txt)
        if pcol_m:
            v = safe_decimal(pcol_m.group("val"))
            if v is not None and Decimal("-40.00") <= v <= Decimal("30.00"):
                pcol_spans.append(
                    (sp.center, quantize_m(v), bool(pcol_m.group("dmd")), sp_txt)
                )
        thk_m = _LOCAL_CAP_THK_RE.search(sp_txt)
        if thk_m:
            thk_val = parse_thickness_to_meters(thk_m.group("thk"), thk_m.group("unit"))
            if thk_val is not None and Decimal("0.20") <= thk_val <= Decimal("10.00"):
                local_thk_spans.append((sp.center, thk_val))

    # Pre-scan all plan PC* tag coordinates so elevation/thickness ownership never steals from a closer sibling tag
    all_plan_tag_anchors: list[NormalizedPoint] = []
    for sp_idx, sp in enumerate(working_spans):
        if sp_idx in schedule_row_span_idxs:
            continue
        txt_scan = sp.text.strip()
        if not txt_scan or len(txt_scan) > 64 or _NON_TAG_CONTEXT_RE.search(txt_scan):
            continue
        if _RAFT_THK_RE.search(txt_scan) or "|" in txt_scan or re.search(r"cap\s*depth", txt_scan, re.IGNORECASE):
            continue
        if _PLAN_PILE_TAG_RE.search(txt_scan):
            all_plan_tag_anchors.append(sp.center)

    def _is_owned_by_anchor(span_pt: NormalizedPoint, anchor: NormalizedPoint, d_self: float) -> bool:
        """Return True if no OTHER plan pile tag is significantly closer to `span_pt` than `anchor`."""
        for other in all_plan_tag_anchors:
            if math.hypot(other.x - anchor.x, other.y - anchor.y) <= 0.005:
                continue
            d_other = math.hypot(span_pt.x - other.x, span_pt.y - other.y)
            if d_other + 0.004 < d_self:
                return False
        return True

    def _resolve_best_elevation_near(
        anchor: NormalizedPoint,
        same_span_text: str,
        max_radius: float,
        enforce_nearest_tag_ownership: bool = False,
    ) -> tuple[Decimal, bool, str] | None:
        """Resolve `(value_m, explicit_dmd, source_kind)` strictly preferring TOPC/TOF/TOC over PCOL/COL."""
        inline_topc = _TOPC_LEVEL_RE.search(same_span_text)
        if inline_topc:
            v = safe_decimal(inline_topc.group("val"))
            if v is not None and Decimal("-40.00") <= v <= Decimal("30.00"):
                return (
                    quantize_m(v),
                    bool(inline_topc.group("dmd")),
                    _classify_topc_kind(inline_topc.group("kind")),
                )

        nearest_topc: tuple[float, Decimal, bool, str] | None = None
        for t_pt, t_val, t_dmd, t_kind, _t_txt in topc_spans:
            d = math.hypot(t_pt.x - anchor.x, t_pt.y - anchor.y)
            if d <= max_radius:
                if enforce_nearest_tag_ownership and not _is_owned_by_anchor(t_pt, anchor, d):
                    continue
                if nearest_topc is None or d < nearest_topc[0]:
                    nearest_topc = (d, t_val, t_dmd, t_kind)
        if nearest_topc is not None:
            return (nearest_topc[1], nearest_topc[2], nearest_topc[3])

        inline_pcol = _PCOL_LEVEL_RE.search(same_span_text)
        if inline_pcol:
            v = safe_decimal(inline_pcol.group("val"))
            if v is not None and Decimal("-40.00") <= v <= Decimal("30.00"):
                return (quantize_m(v), bool(inline_pcol.group("dmd")), "PCOL")

        nearest_pcol: tuple[float, Decimal, bool] | None = None
        for p_pt, p_val, p_dmd, _p_txt in pcol_spans:
            d = math.hypot(p_pt.x - anchor.x, p_pt.y - anchor.y)
            if d <= max_radius:
                if enforce_nearest_tag_ownership and not _is_owned_by_anchor(p_pt, anchor, d):
                    continue
                if nearest_pcol is None or d < nearest_pcol[0]:
                    nearest_pcol = (d, p_val, p_dmd)
        if nearest_pcol is not None:
            return (nearest_pcol[1], nearest_pcol[2], "PCOL")

        return None

    cap_instances: list[_PlanCapInstance] = []
    raft_instances: list[_PlanCapInstance] = []
    next_inst_id = 1
    seen_plan_norm_tags: set[str] = set()

    for sp_idx, sp in enumerate(working_spans):
        if sp_idx in schedule_row_span_idxs:
            continue
        txt = sp.text.strip()
        if not txt or len(txt) > 64:
            continue

        # Optional Raft callouts (quarantined separately from pile caps so rafts stay optional/uncolored)
        raft_m = _RAFT_THK_RE.search(txt)
        if raft_m:
            thk_val = parse_thickness_to_meters(raft_m.group("thk"), raft_m.group("unit") or "mm")
            if thk_val is not None:
                raft_tag = f"RAFT {int(thk_val * Decimal('1000'))}MM"
                resolved = _resolve_best_elevation_near(sp.center, txt, max_radius=0.08)
                raft_instances.append(
                    _PlanCapInstance(
                        instance_id=next_inst_id,
                        norm_tag=raft_tag,
                        anchor=sp.center,
                        top_level_m=resolved[0] if resolved else None,
                        top_level_source=resolved[2] if resolved else "",
                        thickness_m=thk_val,
                        pcc_m=default_pcc,
                        roadbase_m=default_roadbase,
                        explicit_dmd=resolved[1] if resolved else False,
                        detection_source=default_source,
                        confidence=ConfidenceLevel.HIGH,
                        raw_text=txt,
                        is_raft=True,
                    )
                )
                next_inst_id += 1
            continue

        if _NON_TAG_CONTEXT_RE.search(txt):
            continue
        # Skip inline schedule/note sentences (e.g. `PC1 | COL: -2.00 | Cap Depth: 1.50m`) when a
        # dedicated plan tag exists; strategy_seeds already captured their values.
        is_inline_schedule_spec = bool(
            "|" in txt or re.search(r"cap\s*depth", txt, re.IGNORECASE)
        )
        if is_inline_schedule_spec:
            continue

        for tag_m in _PLAN_PILE_TAG_RE.finditer(txt):
            norm_tag = _normalize_pile_tag(tag_m.group("tag"))
            if norm_tag.startswith("P") and not norm_tag.startswith("PC"):
                num_part = re.sub(r"\D", "", norm_tag)
                if num_part and int(num_part) > 99 and norm_tag not in schedule_depths:
                    continue

            # Deduplicate identical overlapping tag detections within 1.0% distance
            if any(
                ex.norm_tag == norm_tag
                and math.hypot(ex.anchor.x - sp.center.x, ex.anchor.y - sp.center.y) <= 0.010
                for ex in cap_instances
            ):
                continue

            # Resolve THIS instance's own local `T = <mm>` -> schedule depth -> strategy seed -> site default
            nearest_thk: tuple[float, Decimal] | None = None
            for thk_pt, thk_val in local_thk_spans:
                d = math.hypot(thk_pt.x - sp.center.x, thk_pt.y - sp.center.y)
                if d <= 0.055 and _is_owned_by_anchor(thk_pt, sp.center, d):
                    if nearest_thk is None or d < nearest_thk[0]:
                        nearest_thk = (d, thk_val)

            seed = strategy_seeds.get(norm_tag)
            inst_thk: Decimal | None = (
                nearest_thk[1]
                if nearest_thk is not None
                else schedule_depths.get(norm_tag)
                or (seed.pile_cap_depth_m if seed is not None else None)
                or (
                    quantize_m(site_parameters.default_pile_cap_depth_m)
                    if site_parameters and site_parameters.default_pile_cap_depth_m is not None
                    else None
                )
            )

            # Resolve THIS instance's own Priority-1 TOPC/TOF/TOC (or Priority-2 PCOL fallback):
            # Nearest-tag ownership guarantees dense 76-cap sheets never steal a neighbor's TOPC
            # while zoomed-in 2-6 cap layouts with wider text spacing (up to 0.078) still resolve cleanly!
            resolved_elev = _resolve_best_elevation_near(
                sp.center,
                txt,
                max_radius=0.078,
                enforce_nearest_tag_ownership=True,
            )
            if resolved_elev is not None:
                inst_top, inst_dmd, inst_src = resolved_elev
            elif seed is not None and seed.pile_cutoff_level_dmd is not None:
                inst_top = seed.pile_cutoff_level_dmd
                inst_dmd = seed.explicit_dmd
                inst_src = "PCOL"
            else:
                inst_top, inst_dmd, inst_src = None, False, ""

            inst_pcc = quantize_m(seed.pcc_thickness_m) if seed is not None else default_pcc
            seen_plan_norm_tags.add(norm_tag)
            cap_instances.append(
                _PlanCapInstance(
                    instance_id=next_inst_id,
                    norm_tag=norm_tag,
                    anchor=sp.center,
                    top_level_m=inst_top,
                    top_level_source=inst_src,
                    thickness_m=inst_thk,
                    pcc_m=inst_pcc,
                    roadbase_m=default_roadbase,
                    explicit_dmd=inst_dmd,
                    detection_source=default_source,
                    confidence=ConfidenceLevel.HIGH if inst_thk is not None else ConfidenceLevel.MEDIUM,
                    raw_text=txt,
                    is_raft=False,
                )
            )
            next_inst_id += 1

    # 5c. Add any unplaced strategy-seeded or schedule-only pile types not seen in cropped plan text
    fallback_tags: list[tuple[str, Decimal | None, str, Decimal | None, Decimal, bool, NormalizedPoint | None, str]] = []
    for s_tag, callout in strategy_seeds.items():
        if s_tag in seen_plan_norm_tags:
            continue
        if cap_instances and s_tag == "GENERAL PILE CAP":
            continue
        fallback_tags.append(
            (
                s_tag,
                callout.pile_cutoff_level_dmd,
                "PCOL" if callout.pile_cutoff_level_dmd is not None else "",
                callout.pile_cap_depth_m or schedule_depths.get(s_tag),
                quantize_m(callout.pcc_thickness_m),
                callout.explicit_dmd,
                callout.anchor,
                callout.raw_text or s_tag,
            )
        )
    for sched_tag, sched_thk in schedule_depths.items():
        if sched_tag in seen_plan_norm_tags or any(ft[0] == sched_tag for ft in fallback_tags):
            continue
        fallback_tags.append(
            (
                sched_tag,
                None,
                "",
                sched_thk,
                default_pcc,
                False,
                None,
                f"{sched_tag} (Schedule Depth {sched_thk:.2f}m)",
            )
        )

    # 6. Extract strictly dark-continuous closed pile-cap polygons (isolated from Condition 1!)
    text_only_pdf = _is_text_only_pdf_without_geometry(primary_drawing_path)
    plot_bgr = (
        None
        if text_only_pdf
        else (
            cv2.imread(str(plot_image_path))
            if plot_image_path and plot_image_path.exists()
            else None
        )
    )
    cap_poly_res = extract_condition2_dark_continuous_caps(
        primary_drawing_path=primary_drawing_path,
        plot_bgr=plot_bgr,
        working_spans=working_spans,
        crop_box=crop_box,
        text_only_pdf=text_only_pdf,
        plan_cap_anchors=[inst.anchor for inst in cap_instances],
    )
    cap_candidates = cap_poly_res.cap_candidates
    raft_candidates = cap_poly_res.raft_candidates
    all_struct_candidates = cap_candidates + raft_candidates

    page_w_m, page_h_m = _estimate_page_dimensions_m(
        primary_drawing_path=primary_drawing_path,
        plot_width_px=plot_width_px,
        plot_height_px=plot_height_px,
        drawing_scale=content.drawing_scale,
        target_plot_area_sqm=pile_defaults.plot_area_sqm,
        candidates=all_struct_candidates,
    )

    # 6b. Bind plan pile-cap instances 1-to-1 to dark continuous cap polygons in isotropic space
    cap_bindings = _bind_plan_instances_to_caps_one_to_one(
        instances=cap_instances,
        cap_candidates=cap_candidates,
        leader_cues=cap_poly_res.leader_cues,
        schedule_areas_m2=schedule_areas_m2,
        viewport_aspect_h_over_w=cap_poly_res.viewport_aspect_h_over_w,
    )

    # Bind optional Raft instances ONLY against quarantined raft_candidates (never pile-cap candidates)
    raft_bindings: dict[int, _InstanceBindingOutcome] = {}
    used_raft_ids: set[str] = set()
    for r_inst in raft_instances:
        rpt = ShapelyPoint(r_inst.anchor.x, r_inst.anchor.y)
        matched_raft: CandidateCadPolygon | None = None
        enclosing = [
            rc for rc in raft_candidates
            if rc.poly_id not in used_raft_ids and rc.shapely_poly.buffer(0.002).contains(rpt)
        ]
        if enclosing:
            enclosing.sort(key=lambda c: c.normalized_area)
            matched_raft = enclosing[0]
        else:
            near_rafts = sorted(
                (
                    (float(rc.shapely_poly.distance(rpt)), rc)
                    for rc in raft_candidates
                    if rc.poly_id not in used_raft_ids
                ),
                key=lambda item: item[0],
            )
            if near_rafts and near_rafts[0][0] <= 0.055:
                matched_raft = near_rafts[0][1]
        if matched_raft is not None:
            used_raft_ids.add(matched_raft.poly_id)
            raft_bindings[r_inst.instance_id] = _InstanceBindingOutcome(
                matched_candidate=matched_raft,
                status="MATCHED",
                detail=f"Optional Raft face {matched_raft.poly_id}",
            )
        else:
            raft_bindings[r_inst.instance_id] = _InstanceBindingOutcome(
                matched_candidate=None,
                status="UNCLOSED",
                detail="Optional Raft outline not closed",
            )

    # 7. Group plan instances by `(norm_tag, top_level_m, thickness_m, explicit_dmd)` so identical
    #    pile types with different TOPC levels (e.g., PC2 @ +3.15 vs PC2 @ +3.95) remain distinct rows!
    @dataclass
    class _GroupedPileEntry:
        display_tag: str
        base_tag: str
        top_level_m: Decimal | None
        top_level_source: str
        thickness_m: Decimal | None
        pcc_m: Decimal
        roadbase_m: Decimal
        explicit_dmd: bool
        detection_source: str
        confidence: ConfidenceLevel
        raw_text: str
        is_raft: bool = False
        instances: list[_PlanCapInstance] = field(default_factory=list)
        fallback_anchor: NormalizedPoint | None = None

    # Count distinct (top_level_m, thickness_m) variants per base norm_tag for clean disambiguation
    variants_per_cap_tag: dict[str, set[tuple[Decimal | None, Decimal | None]]] = {}
    for inst in cap_instances:
        variants_per_cap_tag.setdefault(inst.norm_tag, set()).add(
            (inst.top_level_m, inst.thickness_m)
        )

    variants_per_raft_tag: dict[str, set[tuple[Decimal | None, Decimal | None]]] = {}
    for r_inst in raft_instances:
        variants_per_raft_tag.setdefault(r_inst.norm_tag, set()).add(
            (r_inst.top_level_m, r_inst.thickness_m)
        )

    def _format_disambiguated_tag(
        base_tag: str,
        top_val: Decimal | None,
        top_src: str,
        thk_val: Decimal | None,
        variant_set: set[tuple[Decimal | None, Decimal | None]],
    ) -> str:
        if len(variant_set) <= 1:
            return base_tag
        distinct_tops = {v[0] for v in variant_set}
        if len(distinct_tops) > 1 and top_val is not None:
            lbl = top_src if top_src in {"TOPC", "TOF", "TOC", "PCOL"} else "TOPC"
            return f"{base_tag} ({lbl} {top_val:+.2f})"
        if thk_val is not None:
            return f"{base_tag} (T={thk_val:.2f}m)"
        return base_tag

    grouped_map: dict[tuple[bool, str, Decimal | None, Decimal | None, bool], _GroupedPileEntry] = {}

    for inst in cap_instances:
        gkey = (False, inst.norm_tag, inst.top_level_m, inst.thickness_m, inst.explicit_dmd)
        entry = grouped_map.get(gkey)
        if entry is None:
            disp_tag = _format_disambiguated_tag(
                inst.norm_tag,
                inst.top_level_m,
                inst.top_level_source,
                inst.thickness_m,
                variants_per_cap_tag.get(inst.norm_tag, set()),
            )
            entry = _GroupedPileEntry(
                display_tag=disp_tag,
                base_tag=inst.norm_tag,
                top_level_m=inst.top_level_m,
                top_level_source=inst.top_level_source,
                thickness_m=inst.thickness_m,
                pcc_m=inst.pcc_m,
                roadbase_m=inst.roadbase_m,
                explicit_dmd=inst.explicit_dmd,
                detection_source=inst.detection_source,
                confidence=inst.confidence,
                raw_text=inst.raw_text,
                is_raft=False,
            )
            grouped_map[gkey] = entry
        entry.instances.append(inst)

    for r_inst in raft_instances:
        gkey = (True, r_inst.norm_tag, r_inst.top_level_m, r_inst.thickness_m, r_inst.explicit_dmd)
        entry = grouped_map.get(gkey)
        if entry is None:
            disp_tag = _format_disambiguated_tag(
                r_inst.norm_tag,
                r_inst.top_level_m,
                r_inst.top_level_source,
                r_inst.thickness_m,
                variants_per_raft_tag.get(r_inst.norm_tag, set()),
            )
            entry = _GroupedPileEntry(
                display_tag=disp_tag,
                base_tag=r_inst.norm_tag,
                top_level_m=r_inst.top_level_m,
                top_level_source=r_inst.top_level_source,
                thickness_m=r_inst.thickness_m,
                pcc_m=r_inst.pcc_m,
                roadbase_m=r_inst.roadbase_m,
                explicit_dmd=r_inst.explicit_dmd,
                detection_source=r_inst.detection_source,
                confidence=r_inst.confidence,
                raw_text=r_inst.raw_text,
                is_raft=True,
            )
            grouped_map[gkey] = entry
        entry.instances.append(r_inst)

    for f_tag, f_top, f_src, f_thk, f_pcc, f_dmd, f_anchor, f_raw in fallback_tags:
        gkey = (False, f_tag, f_top, f_thk, f_dmd)
        if gkey not in grouped_map:
            grouped_map[gkey] = _GroupedPileEntry(
                display_tag=f_tag,
                base_tag=f_tag,
                top_level_m=f_top,
                top_level_source=f_src,
                thickness_m=f_thk,
                pcc_m=f_pcc,
                roadbase_m=default_roadbase,
                explicit_dmd=f_dmd,
                detection_source=default_source,
                confidence=ConfidenceLevel.MEDIUM,
                raw_text=f_raw,
                is_raft=False,
                fallback_anchor=f_anchor,
            )

    # 8. Detect individual pile circles (DXF CIRCLE / PDF curves)
    individual_pile_centers = _extract_individual_pile_circles(primary_drawing_path, crop_box)

    # 9. Build PileCapItem[], PlotZone[], and LevelPin[] with exact Decimal math & honest diagnostics
    raw_pile_items: list[PileCapItem] = []
    zones: list[PlotZone] = []
    pins: list[LevelPin] = []
    used_colors: set[str] = set()
    unclosed_diag_tags: list[str] = []
    ambiguous_diag_tags: list[str] = []
    raft_pile_ids: set[str] = set()

    ordered_groups = sorted(
        grouped_map.values(),
        key=lambda g: (1 if g.is_raft else 0, _natural_tag_sort_key(g.display_tag)),
    )

    for idx, grp in enumerate(ordered_groups):
        pile_id = f"PILE-{idx + 1:02d}"
        if grp.is_raft:
            raft_pile_ids.add(pile_id)
            color_hex = "#64748B"  # Neutral slate for optional unverified Raft rows
        else:
            color_hex = assign_level_color(idx, used_colors)
            used_colors.add(color_hex.upper())

        raw_exc, dmd_exc, audit = compute_condition2_excavation_level(
            top_level_m=grp.top_level_m,
            thickness_m=grp.thickness_m,
            pcc_thickness_m=grp.pcc_m,
            roadbase_thickness_m=grp.roadbase_m,
            datum_offset_m=datum_offset,
            explicit_dmd=grp.explicit_dmd,
            tag_label=grp.display_tag,
            top_level_source=grp.top_level_source,
        )
        drawdown = (
            compute_required_drawdown_m(natural_water_level_dmd, dmd_exc)
            if dmd_exc is not None
            else Decimal("0.00")
        )

        linked_zone_ids: list[str] = []
        linked_pin_ids: list[str] = []
        unclosed_cnt = 0
        ambiguous_cnt = 0
        bindings_source = raft_bindings if grp.is_raft else cap_bindings

        for inst in grp.instances:
            outcome = bindings_source.get(inst.instance_id)
            matched_cand = outcome.matched_candidate if outcome is not None else None
            zone_id_for_pin: str | None = None

            if matched_cand is not None:
                zone_id = f"Z-{len(zones) + 1:02d}"
                zone_id_for_pin = zone_id
                linked_zone_ids.append(zone_id)
                zones.append(
                    _build_zone_from_candidate(
                        zone_id=zone_id,
                        level_id=pile_id,
                        source_tag=grp.display_tag,
                        excavation_level_dmd=dmd_exc if dmd_exc is not None else Decimal("0.00"),
                        raw_elevation_m=raw_exc if raw_exc is not None else Decimal("0.00"),
                        datum_offset_m=datum_offset,
                        color_hex=color_hex,
                        detection_source=grp.detection_source,
                        candidate=matched_cand,
                        page_w_m=page_w_m,
                        page_h_m=page_h_m,
                        plot_width_px=plot_width_px,
                        plot_height_px=plot_height_px,
                    )
                )
            elif outcome is not None and not grp.is_raft:
                if outcome.status == "AMBIGUOUS":
                    ambiguous_cnt += 1
                    ambiguous_diag_tags.append(grp.display_tag)
                else:
                    unclosed_cnt += 1
                    unclosed_diag_tags.append(grp.display_tag)

            pin_id = f"P-{len(pins) + 1:02d}"
            linked_pin_ids.append(pin_id)
            pins.append(
                LevelPin(
                    pin_id=pin_id,
                    level_id=pile_id,
                    raw_elevation_m=raw_exc if raw_exc is not None else Decimal("0.00"),
                    excavation_level_dmd=dmd_exc if dmd_exc is not None else Decimal("0.00"),
                    raw_text=grp.display_tag,
                    x_ratio=round(inst.anchor.x, 4),
                    y_ratio=round(inst.anchor.y, 4),
                    detection_source=grp.detection_source,
                    confidence=(
                        ConfidenceLevel.LOW
                        if (matched_cand is None and not grp.is_raft)
                        else grp.confidence
                    ),
                    zone_id=zone_id_for_pin,
                )
            )

        # Fallback unanchored/single-pin schedule-only entry
        if not grp.instances and grp.fallback_anchor is not None:
            pin_id = f"P-{len(pins) + 1:02d}"
            linked_pin_ids.append(pin_id)
            pins.append(
                LevelPin(
                    pin_id=pin_id,
                    level_id=pile_id,
                    raw_elevation_m=raw_exc if raw_exc is not None else Decimal("0.00"),
                    excavation_level_dmd=dmd_exc if dmd_exc is not None else Decimal("0.00"),
                    raw_text=grp.display_tag,
                    x_ratio=round(grp.fallback_anchor.x, 4),
                    y_ratio=round(grp.fallback_anchor.y, 4),
                    detection_source=grp.detection_source,
                    confidence=grp.confidence,
                    zone_id=None,
                )
            )

        # Append honest audit flags for optional rafts or unclosed/ambiguous caps (never silent wrong fills)
        row_confidence = grp.confidence
        diag_suffixes: list[str] = []
        if grp.is_raft:
            diag_suffixes.append("Optional Raft — uncolored unless verified ✓")
        else:
            total_inst = len(grp.instances)
            if unclosed_cnt > 0:
                diag_suffixes.append(
                    f"{unclosed_cnt}/{total_inst} cap outline(s) unclosed — verify or draw in Stage 4"
                )
                row_confidence = (
                    ConfidenceLevel.LOW if unclosed_cnt == total_inst else ConfidenceLevel.MEDIUM
                )
            if ambiguous_cnt > 0:
                diag_suffixes.append(
                    f"{ambiguous_cnt}/{total_inst} cap binding(s) ambiguous — skipped to prevent wrong fill"
                )
                row_confidence = ConfidenceLevel.LOW
        if diag_suffixes:
            audit = f"{audit} [{' ; '.join(diag_suffixes)}]"

        primary_anchor = (
            grp.instances[0].anchor if grp.instances else grp.fallback_anchor
        )
        raw_pile_items.append(
            PileCapItem(
                pile_id=pile_id,
                pile_tag=grp.display_tag,
                top_level_m=grp.top_level_m,
                thickness_m=grp.thickness_m,
                pcc_thickness_m=grp.pcc_m,
                roadbase_thickness_m=grp.roadbase_m,
                datum_offset_m=datum_offset,
                explicit_dmd=grp.explicit_dmd,
                computed_excavation_level_dmd=dmd_exc,
                required_drawdown_m=drawdown,
                verification_status=PileVerificationStatus.PENDING,
                is_verified=False,
                is_excluded=False,
                color_hex=color_hex,
                x_ratio=round(primary_anchor.x, 4) if primary_anchor else None,
                y_ratio=round(primary_anchor.y, 4) if primary_anchor else None,
                pin_ids=linked_pin_ids,
                zone_ids=linked_zone_ids,
                zones_count=len(linked_zone_ids),
                net_area_sqm=Decimal("0.00"),
                detection_source=grp.detection_source,
                confidence=row_confidence,
                formula_audit=audit,
                raw_text=grp.raw_text,
            )
        )

    # 9b. Attach individual detected pile circles as pins linked to enclosing non-raft cap zone
    for circle_pt in individual_pile_centers:
        shapely_pt = ShapelyPoint(circle_pt.x, circle_pt.y)
        matched_zone: PlotZone | None = None
        for z in zones:
            if z.level_id in raft_pile_ids:
                continue
            from shapely.geometry import Polygon as ShapelyPolygon

            if len(z.points) >= 3:
                poly = ShapelyPolygon([(p.x, p.y) for p in z.points])
                if poly.buffer(0.002).contains(shapely_pt):
                    matched_zone = z
                    break
        if matched_zone is not None:
            if any(math.hypot(p.x_ratio - circle_pt.x, p.y_ratio - circle_pt.y) <= 0.008 for p in pins):
                continue
            pin_id = f"P-{len(pins) + 1:02d}"
            pins.append(
                LevelPin(
                    pin_id=pin_id,
                    level_id=matched_zone.level_id,
                    raw_elevation_m=matched_zone.raw_elevation_m or Decimal("0.00"),
                    excavation_level_dmd=matched_zone.excavation_level_dmd,
                    raw_text=f"{matched_zone.source_tag} Pile",
                    x_ratio=round(circle_pt.x, 4),
                    y_ratio=round(circle_pt.y, 4),
                    detection_source=DetectionSource.PILE_CAP.value,
                    confidence=ConfidenceLevel.HIGH,
                    zone_id=matched_zone.zone_id,
                )
            )
            for item in raw_pile_items:
                if item.pile_id == matched_zone.level_id:
                    item.pin_ids.append(pin_id)
                    break

    # 9c. If 0 pile tags were read but closed dark continuous cap polygons exist, emit clickable caps
    if not raw_pile_items and cap_candidates:
        ranked_cands = sorted(cap_candidates, key=lambda c: c.normalized_area, reverse=True)[:16]
        for idx, cand in enumerate(ranked_cands):
            pile_id = f"PILE-{idx + 1:02d}"
            tag = f"CAP-{idx + 1:02d}"
            color_hex = assign_level_color(idx, used_colors)
            used_colors.add(color_hex.upper())
            zone_id = f"Z-{len(zones) + 1:02d}"
            zones.append(
                _build_zone_from_candidate(
                    zone_id=zone_id,
                    level_id=pile_id,
                    source_tag=tag,
                    excavation_level_dmd=Decimal("0.00"),
                    raw_elevation_m=Decimal("0.00"),
                    datum_offset_m=datum_offset,
                    color_hex=color_hex,
                    detection_source=DetectionSource.PILE_CAP.value,
                    candidate=cand,
                    page_w_m=page_w_m,
                    page_h_m=page_h_m,
                    plot_width_px=plot_width_px,
                    plot_height_px=plot_height_px,
                )
            )
            pin_id = f"P-{len(pins) + 1:02d}"
            pins.append(
                LevelPin(
                    pin_id=pin_id,
                    level_id=pile_id,
                    raw_elevation_m=Decimal("0.00"),
                    excavation_level_dmd=Decimal("0.00"),
                    raw_text=tag,
                    x_ratio=round(cand.centroid.x, 4),
                    y_ratio=round(cand.centroid.y, 4),
                    detection_source=DetectionSource.PILE_CAP.value,
                    confidence=ConfidenceLevel.LOW,
                    zone_id=zone_id,
                )
            )
            raw_pile_items.append(
                PileCapItem(
                    pile_id=pile_id,
                    pile_tag=tag,
                    top_level_m=None,
                    thickness_m=None,
                    pcc_thickness_m=default_pcc,
                    roadbase_thickness_m=default_roadbase,
                    datum_offset_m=datum_offset,
                    computed_excavation_level_dmd=None,
                    required_drawdown_m=Decimal("0.00"),
                    verification_status=PileVerificationStatus.PENDING,
                    is_verified=False,
                    is_excluded=False,
                    color_hex=color_hex,
                    x_ratio=round(cand.centroid.x, 4),
                    y_ratio=round(cand.centroid.y, 4),
                    pin_ids=[pin_id],
                    zone_ids=[zone_id],
                    zones_count=1,
                    net_area_sqm=Decimal("0.00"),
                    detection_source=DetectionSource.PILE_CAP.value,
                    confidence=ConfidenceLevel.LOW,
                    formula_audit=f"{tag}: Dark continuous cap polygon detected; enter Top Level & Thickness in Stage 3.",
                    raw_text=tag,
                )
            )
        warnings.append(
            f"No pile tags were readable in text, but {len(raw_pile_items)} closed dark-continuous "
            "cap polygon(s) were detected. Click any row or polygon in Stage 3 to enter Top Level & Thickness."
        )

    # 10. Resolve polygon nesting / net areas and attach net areas back to PileCapItems
    zones = resolve_polygon_nesting_and_net_areas(zones)
    zone_area_by_id = {z.zone_id: z.area_sqm for z in zones}

    enriched_piles: list[PileCapItem] = []
    for item in raw_pile_items:
        net_area = quantize_m(
            sum((zone_area_by_id.get(zid, Decimal("0.00")) for zid in item.zone_ids), Decimal("0.00"))
        )
        enriched_piles.append(
            item.model_copy(
                update={
                    "zones_count": len(item.zone_ids),
                    "net_area_sqm": net_area,
                }
            )
        )

    sorted_piles = sort_pile_items_shallowest_first(enriched_piles)

    # 11. Build canonical UniqueLevel[] from active pile-cap rows (keeping optional PENDING rafts
    #     isolated from primary pile-cap level colors unless no non-raft pile caps have levels yet)
    has_non_raft_computed = any(
        (p.pile_id not in raft_pile_ids) and (p.computed_excavation_level_dmd is not None)
        for p in sorted_piles
    )
    computed_callouts: list[ExtractedCallout] = []
    for item in sorted_piles:
        if item.computed_excavation_level_dmd is None:
            continue
        if has_non_raft_computed and item.pile_id in raft_pile_ids:
            continue
        raw_exc = (
            quantize_m(
                item.top_level_m - abs(item.thickness_m) - abs(item.pcc_thickness_m) - abs(item.roadbase_thickness_m)
            )
            if item.top_level_m is not None and item.thickness_m is not None
            else item.computed_excavation_level_dmd
        )
        computed_callouts.append(
            ExtractedCallout(
                source_tag=item.pile_tag,
                condition_used=DrawingExtractionMode.PILE_LAYOUT,
                excavation_level_dmd=item.computed_excavation_level_dmd,
                raw_elevation_m=raw_exc,
                datum_offset_m=item.datum_offset_m,
                explicit_dmd=item.explicit_dmd,
                detection_source=item.detection_source,
                raw_text=item.raw_text or item.pile_tag,
                anchor=(
                    NormalizedPoint(x=item.x_ratio, y=item.y_ratio)
                    if item.x_ratio is not None and item.y_ratio is not None
                    else None
                ),
                pile_cutoff_level_dmd=item.top_level_m,
                pile_cap_depth_m=item.thickness_m,
                pcc_thickness_m=item.pcc_thickness_m,
                confidence=item.confidence,
                needs_review=True,
                formula_audit=item.formula_audit or "",
            )
        )

    unique_levels, _lookup = deduplicate_and_sort_levels(
        callouts=computed_callouts,
        natural_water_level_dmd=natural_water_level_dmd,
    )

    # Synchronize ONE unified color per unique excavation level (±0.01 m DMD) across pile rows & zones
    elev_to_level: dict[Decimal, UniqueLevel] = {
        lvl.excavation_level_dmd: lvl for lvl in unique_levels
    }
    pile_id_to_level: dict[str, UniqueLevel] = {}
    synced_piles: list[PileCapItem] = []
    for item in sorted_piles:
        if has_non_raft_computed and item.pile_id in raft_pile_ids:
            synced_piles.append(item)
            continue
        matched_lvl: UniqueLevel | None = None
        if item.computed_excavation_level_dmd is not None:
            for k_elev, lvl in elev_to_level.items():
                if abs(k_elev - item.computed_excavation_level_dmd) <= Decimal("0.01"):
                    matched_lvl = lvl
                    break
        if matched_lvl is not None:
            pile_id_to_level[item.pile_id] = matched_lvl
            synced_piles.append(item.model_copy(update={"color_hex": matched_lvl.color_hex}))
        else:
            synced_piles.append(item)

    synced_zones: list[PlotZone] = []
    for z in zones:
        lvl = pile_id_to_level.get(z.level_id)
        if lvl is not None:
            synced_zones.append(
                z.model_copy(
                    update={
                        "level_id": lvl.level_id,
                        "excavation_level_dmd": lvl.excavation_level_dmd,
                        "color_hex": lvl.color_hex,
                    }
                )
            )
        else:
            synced_zones.append(z)

    synced_zones = compute_collision_free_labels(synced_zones, force_recompute=True)
    unique_levels = attach_zone_metrics_to_levels(unique_levels, synced_zones)

    # 12. Transparent engineering advisories & diagnostics (NEVER silent wrong fills)
    if not synced_piles:
        warnings.append(
            "0 pile caps or pile tags were automatically detected in this drawing. "
            "Use '+ Add Manual Pile / Cap' or 'Drop Pin on Plot' in Stage 3 to enter pile data."
        )
    else:
        pending_missing = sum(
            1
            for p in synced_piles
            if p.computed_excavation_level_dmd is None and p.pile_id not in raft_pile_ids
        )
        if pending_missing > 0:
            warnings.append(
                f"{pending_missing} of {len(synced_piles)} detected pile/cap row(s) are missing "
                "Top Level or Thickness — click each row in Stage 3 to fill all 4 fields and tick ✓."
            )
    if unclosed_diag_tags:
        unique_unclosed = sorted(set(unclosed_diag_tags))
        warnings.append(
            f"Diagnostic: {len(unclosed_diag_tags)} pile cap instance(s) ({', '.join(unique_unclosed[:6])}) "
            "had no closed dark-continuous polygon within margin — left uncolored (no guessed fill); "
            "inspect pins or draw the cap outline in Stage 4."
        )
    if ambiguous_diag_tags:
        unique_ambig = sorted(set(ambiguous_diag_tags))
        warnings.append(
            f"Diagnostic: {len(ambiguous_diag_tags)} pile cap instance(s) ({', '.join(unique_ambig[:6])}) "
            "were equidistant between multiple caps without a leader cue — skipped to avoid swapping caps."
        )
    if raft_pile_ids:
        warnings.append(
            f"{len(raft_pile_ids)} optional Raft row(s) detected and kept uncolored by default — "
            "tick ✓ on a Raft row in Stage 3 only if you want it included in Stage 4/5 color fills."
        )
    if not synced_zones:
        warnings.append(
            "0 closed dark-continuous pile-cap polygons were automatically isolated — verify pile pins "
            "in Stage 3 and use '+ Draw Zone Polygon' in Stage 4 if custom cap outlines are needed."
        )
    if used_ocr:
        warnings.append("Raster OCR fallback was used to scan pile tags from the uploaded image.")

    return Condition2ExtractionResult(
        pile_items=synced_piles,
        pile_defaults=pile_defaults,
        levels=unique_levels,
        pins=pins,
        zones=synced_zones,
        datum_status=datum_status,
        datum_offset_m=datum_offset,
        datum_rule_summary=datum_rule_summary,
        formula_summary=(
            "Condition 2 (Pile Cap / Pile Layout): Excavation Level = "
            f"Top Level - Thickness - PCC ({default_pcc:.2f}m default) - Roadbase"
        ),
        warnings=warnings,
    )

"""Condition 1.2 Pipeline: Embedded Swatch + Level Table Pattern-to-Polygon Matcher.

Reuses all existing Condition 1 infrastructure (polygon extraction, nesting subtraction,
Decimal ±0.01 m grouping, real-world area calibration, callout layout, Stage 3/4/5 contracts)
and replaces ONLY the level-recognition mechanism:
1. Extract `(swatch pattern signature -> excavation level(s))` entries & `legend_bbox` from
   the embedded legend table (`legend_table_extractor.extract_legend_table`).
2. Extract candidate plot polygons (excluding `legend_bbox`) by fusing:
   - Existing `vector_polygonizer` candidates (Vector PDF / DXF / OpenCV contours),
   - Non-white filled vector PDF paths & DXF `HATCH` boundary polygons,
   - Solid-color Lab-segmented raster polygons (catches borderless or touching colored zones).
3. Sample each candidate polygon's interior fill/hatch signature (eroding borders & punching
   out nested child pits so outer slabs aren't polluted by inner pits), match against the
   legend swatches via `pattern_descriptor.compute_pattern_similarity`, resolve hierarchy &
   overlaps, and hand off directly to `materialize_condition1_result`.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Point as ShapelyPoint,
    Polygon as ShapelyPolygon,
    box as shapely_box,
)
from shapely.ops import unary_union

from app.domains.drawing_extraction.base import DrawingDocumentContent, quantize_m
from app.domains.drawing_extraction.condition1_box_grouper import (
    BoxLevelReading,
    Condition1BoxGroupingResult,
    DetectedInteriorBox,
    _merge_adjacent_same_level_readings,
    materialize_condition1_result,
)
from app.domains.drawing_extraction.dwg_converter import (
    DWG_CONVERTER_MISSING_WARNING,
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.legend_table_extractor import (
    DxfHatchFingerprint,
    LegendSwatchEntry,
    compute_dxf_hatch_fingerprint,
    extract_dxf_hatch_path_points,
    extract_legend_table,
)
from app.domains.drawing_extraction.pattern_descriptor import (
    FillPatternSignature,
    _empty_signature,
    _lab_delta_e,
    compute_pattern_similarity,
    extract_fill_signature_from_masked_region,
    grade_match_confidence,
)
from app.domains.drawing_extraction.vector_polygonizer import (
    CandidateCadPolygon,
    VectorPolygonizeResult,
    _clean_shapely_polygon,
    _deduplicate_candidates,
    _make_candidate,
    _shapely_to_norm_points,
    extract_vector_stage_only,
    merge_raster_contours_into_candidates,
)
from app.domains.drawing_extraction.zone_detector import compute_polygon_centroid
from app.domains.level_verification.sorter import LEVEL_MERGE_TOLERANCE_M
from app.schemas.canonical import (
    ConfidenceLevel,
    DatumStatus,
    DetectionSource,
    NormalizedPoint,
    PlotCropBox,
    SiteParametersConfig,
)

logger = logging.getLogger(__name__)

MIN_PLOT_ZONE_AREA_NORM = 0.0005
MAX_PLOT_ZONE_AREA_NORM = 0.72
SOLID_SEGMENTATION_DELTA_E = 22.0


@dataclass
class _MatchedPolygonRecord:
    candidate: CandidateCadPolygon
    entry: LegendSwatchEntry
    score: float
    second_score: float
    confidence: ConfidenceLevel
    signature: FillPatternSignature


@dataclass
class _DxfHatchPolygon:
    """Explicit DXF `HATCH` polygon preserving curved arcs, interior holes, and CAD pattern fingerprint."""

    candidate: CandidateCadPolygon
    net_poly: ShapelyPolygon
    fingerprint: DxfHatchFingerprint


_NON_ZONE_LABEL_LAYER_RE = re.compile(
    r"(?:grid|axis|dim|title|border|frame|note|sheet|stamp|viewport|defpoints)",
    re.IGNORECASE,
)


def _normalize_schedule_code(raw: str) -> str:
    """Normalize short schedule codes (e.g., `' 01. '` -> `'01'`, `'z-2'` -> `'Z2'`)."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", (raw or "").strip()).upper()
    return cleaned


def _make_explicit_cad_hatch_candidate(
    ext_poly: ShapelyPolygon,
    net_poly: ShapelyPolygon,
    poly_id: str,
) -> CandidateCadPolygon | None:
    """Build a `CandidateCadPolygon` for an explicit authored CAD `HATCH` entity.

    Unlike noisy `polygonize()` faces, authored CAD hatches include valid concave quarter-rings
    and C-shaped podium slabs whose convex-hull solidity may fall below `0.35`, so we validate
    only cleanliness, non-empty area bounds, and interior representative point placement.
    """
    cleaned = _clean_shapely_polygon(ext_poly)
    if cleaned is None:
        return None
    simplified = cleaned.simplify(0.0003, preserve_topology=True)
    if isinstance(simplified, ShapelyPolygon) and simplified.is_valid and not simplified.is_empty:
        cleaned = simplified

    area = float(cleaned.area)
    if not (0.00005 <= area <= 0.78):
        return None
    pts = _shapely_to_norm_points(cleaned)
    if len(pts) < 3:
        return None

    centroid = compute_polygon_centroid(pts)
    if not net_poly.contains(ShapelyPoint(centroid.x, centroid.y)):
        rp = net_poly.representative_point()
        centroid = NormalizedPoint(
            x=round(min(max(float(rp.x), 0.0), 1.0), 6),
            y=round(min(max(float(rp.y), 0.0), 1.0), 6),
        )
    hull_area = max(float(cleaned.convex_hull.area), 1e-9)
    return CandidateCadPolygon(
        poly_id=poly_id,
        shapely_poly=cleaned,
        points=pts,
        centroid=centroid,
        normalized_area=area,
        solidity=area / hull_area,
        bbox=cleaned.bounds,
        source="VECTOR_DXF",
    )


def _map_sheet_bbox_to_crop(
    bbox: tuple[float, float, float, float] | None,
    crop: PlotCropBox | None,
) -> tuple[float, float, float, float] | None:
    """Transform a full-sheet normalized bbox into `crop` normalized space (or None if disjoint)."""
    if bbox is None:
        return None
    c = crop or PlotCropBox()
    sx = max(c.x_max - c.x_min, 1e-6)
    sy = max(c.y_max - c.y_min, 1e-6)
    x0 = (bbox[0] - c.x_min) / sx
    y0 = (bbox[1] - c.y_min) / sy
    x1 = (bbox[2] - c.x_min) / sx
    y1 = (bbox[3] - c.y_min) / sy
    cx0, cy0 = max(0.0, x0), max(0.0, y0)
    cx1, cy1 = min(1.0, x1), min(1.0, y1)
    if cx1 - cx0 < 0.005 or cy1 - cy0 < 0.005:
        return None
    return (cx0, cy0, cx1, cy1)


def _extract_pdf_filled_vector_polygons(
    pdf_path: Path,
    crop_box: PlotCropBox | None,
) -> list[CandidateCadPolygon]:
    """Extract non-white filled closed vector paths from a color-coded/hatched PDF page.

    AutoCAD-to-PDF exports often triangulate a single filled excavation polygon into multiple
    touching sub-polygons sharing the exact same fill RGB. Grouping & unioning same-RGB filled
    primitives reconstructs each complete excavation zone cleanly (including small deep pits).
    """
    polys_by_fill: dict[tuple[int, int, int], list[ShapelyPolygon]] = {}
    crop = crop_box or PlotCropBox()
    try:
        with pymupdf.open(pdf_path) as doc:
            if len(doc) == 0:
                return []
            page = doc[0]
            pw = max(float(page.rect.width), 1.0)
            ph = max(float(page.rect.height), 1.0)
            x0c, y0c = crop.x_min * pw, crop.y_min * ph
            x1c, y1c = crop.x_max * pw, crop.y_max * ph
            cw = max(x1c - x0c, 1e-6)
            ch = max(y1c - y0c, 1e-6)

            for drawing in page.get_drawings():
                fill = drawing.get("fill")
                if fill is None:
                    continue
                if isinstance(fill, (tuple, list)) and len(fill) >= 3:
                    rf, gf, bf = float(fill[0]), float(fill[1]), float(fill[2])
                    if rf > 0.96 and gf > 0.96 and bf > 0.96:
                        continue
                    fill_key = (int(round(rf * 50)), int(round(gf * 50)), int(round(bf * 50)))
                elif isinstance(fill, (tuple, list)) and len(fill) == 1:
                    vf = float(fill[0])
                    if vf > 0.96:
                        continue
                    v_bin = int(round(vf * 50))
                    fill_key = (v_bin, v_bin, v_bin)
                else:
                    continue

                rect = drawing.get("rect")
                if rect is not None and (
                    rect.x1 < x0c or rect.x0 > x1c or rect.y1 < y0c or rect.y0 > y1c
                ):
                    continue

                items = drawing.get("items") or []
                verts: list[tuple[float, float]] = []
                extracted_here: list[ShapelyPolygon] = []
                for it in items:
                    kind = it[0]
                    if kind == "re":
                        r = it[1]
                        poly = _clean_shapely_polygon(
                            ShapelyPolygon(
                                [
                                    ((float(r.x0) - x0c) / cw, (float(r.y0) - y0c) / ch),
                                    ((float(r.x1) - x0c) / cw, (float(r.y0) - y0c) / ch),
                                    ((float(r.x1) - x0c) / cw, (float(r.y1) - y0c) / ch),
                                    ((float(r.x0) - x0c) / cw, (float(r.y1) - y0c) / ch),
                                ]
                            )
                        )
                        if poly is not None:
                            extracted_here.append(poly)
                    elif kind == "l":
                        p1, p2 = it[1], it[2]
                        if not verts:
                            verts.append((float(p1.x), float(p1.y)))
                        verts.append((float(p2.x), float(p2.y)))
                    elif kind == "qu":
                        q = it[1]
                        qpts = [
                            ((float(p.x) - x0c) / cw, (float(p.y) - y0c) / ch)
                            for p in (q.ul, q.ur, q.lr, q.ll)
                        ]
                        poly = _clean_shapely_polygon(ShapelyPolygon(qpts))
                        if poly is not None:
                            extracted_here.append(poly)

                if len(verts) >= 3:
                    norm_v = [((vx - x0c) / cw, (vy - y0c) / ch) for vx, vy in verts]
                    poly = _clean_shapely_polygon(ShapelyPolygon(norm_v))
                    if poly is not None:
                        extracted_here.append(poly)

                for poly in extracted_here:
                    if 1e-5 <= float(poly.area) <= 0.72:
                        polys_by_fill.setdefault(fill_key, []).append(poly)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Filled PDF vector path scan skipped: %s", exc)
        return []

    candidates: list[CandidateCadPolygon] = []
    for _fkey, raw_polys in polys_by_fill.items():
        if not raw_polys:
            continue
        try:
            # Tiny 0.0005 buffer closes hairline triangulation seams before dissolving back
            merged = unary_union([p.buffer(0.0004) for p in raw_polys]).buffer(-0.0004).buffer(0)
        except Exception:  # noqa: BLE001
            merged = None

        parts: list[ShapelyPolygon] = []
        if isinstance(merged, ShapelyPolygon) and not merged.is_empty:
            parts = [merged]
        elif isinstance(merged, MultiPolygon):
            parts = [g for g in merged.geoms if isinstance(g, ShapelyPolygon) and not g.is_empty]
        elif isinstance(merged, GeometryCollection):
            parts = [g for g in merged.geoms if isinstance(g, ShapelyPolygon) and not g.is_empty]
        else:
            parts = raw_polys

        for part in parts:
            cand = _make_candidate(part, f"c12-pdf-fill-{len(candidates) + 1}", "VECTOR_PDF")
            if cand is not None:
                candidates.append(cand)
    return candidates


def _extract_dxf_hatch_polygons_rich(
    dxf_path: Path,
    crop_box: PlotCropBox | None,
) -> list[_DxfHatchPolygon]:
    """Extract closed boundary polygons directly from DXF `HATCH` entities with arc tessellation,
    even-odd interior hole handling, and exact CAD pattern+color fingerprints."""
    rich_hatches: list[_DxfHatchPolygon] = []
    crop = crop_box or PlotCropBox()
    c_span_x = max(crop.x_max - crop.x_min, 1e-6)
    c_span_y = max(crop.y_max - crop.y_min, 1e-6)
    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        ext = ezdxf_bbox.extents(msp, fast=True)
        if not ext.has_data:
            return []
        min_x, max_x = float(ext.extmin.x), float(ext.extmax.x)
        min_y, max_y = float(ext.extmin.y), float(ext.extmax.y)
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)

        layer_colors: dict[str, int] = {}
        try:
            for lay in doc.layers:
                layer_colors[lay.dxf.name.lower()] = int(getattr(lay.dxf, "color", 7) or 7)
        except Exception:  # noqa: BLE001
            pass

        for entity in iter_expanded_dxf_entities(msp):
            if entity.dxftype() != "HATCH":
                continue
            fp = compute_dxf_hatch_fingerprint(entity, layer_colors)
            path_polys: list[ShapelyPolygon] = []
            for path in entity.paths:
                pts_w = extract_dxf_hatch_path_points(path, arc_steps=16)
                if len(pts_w) < 3:
                    continue
                norm_pts = [
                    (
                        (((wx - min_x) / span_x) - crop.x_min) / c_span_x,
                        ((1.0 - (wy - min_y) / span_y) - crop.y_min) / c_span_y,
                    )
                    for wx, wy in pts_w
                ]
                poly = _clean_shapely_polygon(ShapelyPolygon(norm_pts))
                if poly is not None and float(poly.area) >= 1e-6:
                    path_polys.append(poly)

            if not path_polys:
                continue

            # AutoCAD HATCH Normal island parity rule (even-odd symmetric difference, largest-first)
            path_polys.sort(key=lambda g: float(g.area), reverse=True)
            net_geom: Any = path_polys[0]
            for sub in path_polys[1:]:
                try:
                    net_geom = net_geom.symmetric_difference(sub).buffer(0)
                except Exception:  # noqa: BLE001
                    continue

            parts: list[ShapelyPolygon] = []
            if isinstance(net_geom, ShapelyPolygon) and not net_geom.is_empty:
                parts = [net_geom]
            elif isinstance(net_geom, (MultiPolygon, GeometryCollection)):
                parts = [
                    g for g in net_geom.geoms if isinstance(g, ShapelyPolygon) and not g.is_empty
                ]
            else:
                parts = [path_polys[0]]

            for part in parts:
                rp = part.representative_point()
                if not (-0.02 <= float(rp.x) <= 1.02 and -0.02 <= float(rp.y) <= 1.02):
                    continue
                ext_only = _clean_shapely_polygon(ShapelyPolygon(part.exterior.coords))
                if ext_only is None:
                    continue
                cand = _make_explicit_cad_hatch_candidate(
                    ext_poly=ext_only,
                    net_poly=part,
                    poly_id=f"c12-dxf-hatch-{len(rich_hatches) + 1}",
                )
                if cand is not None:
                    rich_hatches.append(
                        _DxfHatchPolygon(candidate=cand, net_poly=part, fingerprint=fp)
                    )
    except Exception as exc:  # noqa: BLE001
        logger.debug("DXF HATCH boundary scan skipped: %s", exc)
    return rich_hatches


def _extract_dxf_hatch_polygons(
    dxf_path: Path,
    crop_box: PlotCropBox | None,
) -> list[CandidateCadPolygon]:
    """Extract closed boundary polygons directly from DXF `HATCH` entities."""
    return [h.candidate for h in _extract_dxf_hatch_polygons_rich(dxf_path, crop_box)]


def _match_dxf_hatches_cad_native(
    dxf_path: Path,
    crop_box: PlotCropBox | None,
    dxf_hatches: list[_DxfHatchPolygon],
    legend_entries: list[LegendSwatchEntry],
    legend_bbox_crop: tuple[float, float, float, float] | None,
) -> tuple[list[_MatchedPolygonRecord], int]:
    """Match DXF/DWG Modelspace `HATCH` polygons to structured Paperspace/Modelspace legend
    entries via exact CAD hatch fingerprints and/or schedule-code pattern-group propagation.

    Handles both:
    1. Inline `HATCH` legend swatches (`entry.dxf_hatch_fingerprint` exact match), and
    2. Tabular schedules (`NO. | LEGEND | LOCAL | DMD`) with un-embedded external Revit swatch
       images (`has_visual_swatch=False`) by binding schedule codes inside Modelspace hatches and
       propagating the level across every polygon sharing the exact same `DxfHatchFingerprint`.
    """
    if not dxf_hatches or not legend_entries:
        return [], 0

    legend_poly = shapely_box(*legend_bbox_crop) if legend_bbox_crop is not None else None
    plot_hatches = [h for h in dxf_hatches if not _is_inside_legend(h.candidate, legend_poly)]
    if not plot_hatches:
        return [], 0

    entry_by_id: dict[str, LegendSwatchEntry] = {e.entry_id: e for e in legend_entries}
    assigned: dict[int, tuple[LegendSwatchEntry, float, ConfidenceLevel]] = {}

    # Channel 1: Direct CAD hatch-pattern fingerprint match (when legend carries inline HATCH swatches)
    fp_to_entry: dict[DxfHatchFingerprint, LegendSwatchEntry] = {}
    for entry in legend_entries:
        if entry.dxf_hatch_fingerprint is not None and entry.dxf_hatch_fingerprint not in fp_to_entry:
            fp_to_entry[entry.dxf_hatch_fingerprint] = entry

    if fp_to_entry:
        for h_idx, h in enumerate(plot_hatches):
            matched_entry = fp_to_entry.get(h.fingerprint)
            if matched_entry is not None:
                assigned[h_idx] = (matched_entry, 1.0, ConfidenceLevel.HIGH)

    # Channel 2: Schedule-code voting + CAD hatch-fingerprint group propagation
    code_lookup: dict[str, LegendSwatchEntry] = {}
    for entry in legend_entries:
        if not entry.schedule_code:
            continue
        norm = _normalize_schedule_code(entry.schedule_code)
        if not norm:
            continue
        code_lookup.setdefault(norm, entry)
        if norm.isdigit():
            stripped = str(int(norm))
            code_lookup.setdefault(stripped, entry)
            code_lookup.setdefault(stripped.zfill(2), entry)

    if code_lookup and len(assigned) < len(plot_hatches):
        crop = crop_box or PlotCropBox()
        c_span_x = max(crop.x_max - crop.x_min, 1e-6)
        c_span_y = max(crop.y_max - crop.y_min, 1e-6)
        hatch_votes: dict[int, Counter[str]] = {}
        fp_votes: dict[DxfHatchFingerprint, Counter[str]] = {}

        try:
            doc = ezdxf.readfile(str(dxf_path))
            msp = doc.modelspace()
            ext = ezdxf_bbox.extents(msp, fast=True)
            if ext.has_data:
                min_x, max_x = float(ext.extmin.x), float(ext.extmax.x)
                min_y, max_y = float(ext.extmin.y), float(ext.extmax.y)
                span_x = max(max_x - min_x, 1e-6)
                span_y = max(max_y - min_y, 1e-6)

                for entity in iter_expanded_dxf_entities(msp):
                    kind = entity.dxftype()
                    if kind not in {"MTEXT", "TEXT", "ATTRIB"}:
                        continue
                    lay = str(getattr(entity.dxf, "layer", "0") or "0")
                    base_lay = lay.split("$")[-1]
                    if _NON_ZONE_LABEL_LAYER_RE.search(base_lay):
                        continue
                    raw_txt = (
                        entity.plain_text().replace("\n", " ").strip()
                        if kind == "MTEXT"
                        else str(entity.dxf.text or "").strip()
                    )
                    if not raw_txt or len(raw_txt) > 12:
                        continue
                    norm_txt = _normalize_schedule_code(raw_txt)
                    entry = code_lookup.get(norm_txt)
                    if entry is None:
                        continue
                    try:
                        ins = entity.dxf.insert
                        nx = (((float(ins.x) - min_x) / span_x) - crop.x_min) / c_span_x
                        ny = ((1.0 - (float(ins.y) - min_y) / span_y) - crop.y_min) / c_span_y
                    except Exception:  # noqa: BLE001
                        continue
                    if not (-0.02 <= nx <= 1.02 and -0.02 <= ny <= 1.02):
                        continue
                    pt = ShapelyPoint(nx, ny)
                    if legend_poly is not None and legend_poly.contains(pt):
                        continue

                    # Bind to smallest enclosing hole-aware HATCH polygon
                    enclosing: list[tuple[float, int]] = []
                    for h_idx, h in enumerate(plot_hatches):
                        b0, b1, b2, b3 = h.candidate.bbox
                        if nx < b0 - 0.01 or nx > b2 + 0.01 or ny < b1 - 0.01 or ny > b3 + 0.01:
                            continue
                        if h.net_poly.buffer(0.008).contains(pt):
                            enclosing.append((float(h.net_poly.area), h_idx))
                    if enclosing:
                        enclosing.sort(key=lambda item: item[0])
                        best_h_idx = enclosing[0][1]
                        hatch_votes.setdefault(best_h_idx, Counter())[entry.entry_id] += 1
                        fp_votes.setdefault(plot_hatches[best_h_idx].fingerprint, Counter())[
                            entry.entry_id
                        ] += 1
        except Exception as exc:  # noqa: BLE001
            logger.debug("DXF schedule-code propagation skipped: %s", exc)

        # Group plot hatches by exact CAD pattern+color fingerprint and assign deterministically
        for h_idx, h in enumerate(plot_hatches):
            if h_idx in assigned:
                continue
            group_counter = fp_votes.get(h.fingerprint)
            if not group_counter:
                continue
            unique_elevs_in_group = {
                entry_by_id[eid].excavation_level_dmd for eid in group_counter if eid in entry_by_id
            }
            if len(unique_elevs_in_group) == 1:
                # Unanimous 1-to-1 pattern-to-level match: propagate to ALL polygons in this CAD pattern group
                win_id, _cnt = group_counter.most_common(1)[0]
                assigned[h_idx] = (entry_by_id[win_id], 1.0, ConfidenceLevel.HIGH)
            else:
                # Reused CAD pattern across multiple codes: prefer per-hatch label, fallback to majority
                local_counter = hatch_votes.get(h_idx)
                if local_counter:
                    win_id, _cnt = local_counter.most_common(1)[0]
                    assigned[h_idx] = (entry_by_id[win_id], 0.92, ConfidenceLevel.HIGH)
                else:
                    win_id, _cnt = group_counter.most_common(1)[0]
                    assigned[h_idx] = (entry_by_id[win_id], 0.72, ConfidenceLevel.MEDIUM)

    # Convert assigned hatches to matched records and suppress same-elevation interior hole-fillers
    # (e.g., Revit column-base hatches filling holes inside a parent slab of the exact same level)
    raw_records: list[_MatchedPolygonRecord] = []
    for h_idx, (entry, score, conf) in assigned.items():
        h = plot_hatches[h_idx]
        sig = entry.pattern_signature if entry.has_visual_swatch else _empty_signature(0)
        raw_records.append(
            _MatchedPolygonRecord(
                candidate=h.candidate,
                entry=entry,
                score=score,
                second_score=0.0,
                confidence=conf,
                signature=sig,
            )
        )

    raw_records.sort(key=lambda r: (-r.candidate.normalized_area, -r.score))
    kept: list[_MatchedPolygonRecord] = []
    for rec in raw_records:
        poly = rec.candidate.shapely_poly
        is_redundant_same_level_inner = False
        for existing in kept:
            if (
                abs(rec.entry.excavation_level_dmd - existing.entry.excavation_level_dmd)
                > LEVEL_MERGE_TOLERANCE_M
            ):
                continue
            b1, b2 = rec.candidate.bbox, existing.candidate.bbox
            if b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]:
                continue
            try:
                inter = float(poly.intersection(existing.candidate.shapely_poly).area)
            except Exception:  # noqa: BLE001
                continue
            if (inter / max(rec.candidate.normalized_area, 1e-9)) >= 0.85:
                is_redundant_same_level_inner = True
                break
        if not is_redundant_same_level_inner:
            kept.append(rec)

    unmatched_count = max(0, len(plot_hatches) - len(assigned))
    return kept, unmatched_count


def _extract_solid_swatch_segmented_polygons(
    plot_bgr: np.ndarray,
    solid_entries: list[LegendSwatchEntry],
    legend_bbox_crop: tuple[float, float, float, float] | None,
    work_width_px: int = 1200,
) -> list[CandidateCadPolygon]:
    """Segment solid-colored plot zones directly via per-pixel Lab distance to solid legend swatches.

    Handles borderless solid fills AND touching differently-colored slabs cleanly even on pure
    PNG/JPG raster drawings with zero vector paths.
    """
    if plot_bgr is None or plot_bgr.size == 0 or not solid_entries:
        return []

    orig_h, orig_w = plot_bgr.shape[:2]
    scale = min(1.0, float(work_width_px) / float(max(orig_w, 1)))
    work_w = max(120, int(round(orig_w * scale)))
    work_h = max(120, int(round(orig_h * scale)))
    work_bgr = cv2.resize(plot_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]
    chroma = np.hypot(a_ch - 128.0, b_ch - 128.0)

    # Mask out pure white paper background AND legend table region
    valid_fg = (l_ch < 242.0) | (chroma > 10.0)
    if legend_bbox_crop is not None:
        lx0 = max(0, int(math.floor(legend_bbox_crop[0] * work_w)))
        ly0 = max(0, int(math.floor(legend_bbox_crop[1] * work_h)))
        lx1 = min(work_w, int(math.ceil(legend_bbox_crop[2] * work_w)))
        ly1 = min(work_h, int(math.ceil(legend_bbox_crop[3] * work_h)))
        valid_fg[ly0:ly1, lx0:lx1] = False

    # Compute Delta-E map to every solid legend swatch and assign each pixel to its nearest swatch
    n_solid = len(solid_entries)
    de_stack = np.empty((n_solid, work_h, work_w), dtype=np.float32)
    for k, entry in enumerate(solid_entries):
        sl, sa, sb = entry.pattern_signature.dominant_lab
        dl = (l_ch - sl) / 2.55
        da = a_ch - sa
        db = b_ch - sb
        de_stack[k] = np.sqrt(dl * dl + da * da + db * db)

    best_k = np.argmin(de_stack, axis=0)
    min_de = np.min(de_stack, axis=0)

    total_px = float(max(work_w * work_h, 1))
    candidates: list[CandidateCadPolygon] = []
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for k in range(n_solid):
        mask = ((best_k == k) & (min_de <= SOLID_SEGMENTATION_DELTA_E) & valid_fg).astype(np.uint8) * 255
        if int(np.count_nonzero(mask)) < int(total_px * MIN_PLOT_ZONE_AREA_NORM):
            continue
        # Bridge thin crossing CAD gridlines/text inside solid regions, then strip 1px stray speckles
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_k)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            rel_area = cv2.contourArea(cnt) / total_px
            if not (MIN_PLOT_ZONE_AREA_NORM <= rel_area <= MAX_PLOT_ZONE_AREA_NORM):
                continue
            peri = cv2.arcLength(cnt, True)
            if peri < 12.0:
                continue
            approx = cv2.approxPolyDP(cnt, 0.005 * peri, True)
            if len(approx) < 3:
                continue
            coords = [
                (
                    min(max(float(pt[0][0]) / work_w, 0.0), 1.0),
                    min(max(float(pt[0][1]) / work_h, 0.0), 1.0),
                )
                for pt in approx
            ]
            poly = _clean_shapely_polygon(ShapelyPolygon(coords))
            if poly is not None:
                cand = _make_candidate(poly, f"c12-color-{k + 1}-{len(candidates) + 1}", "RASTER_CONTOUR")
                if cand is not None:
                    candidates.append(cand)

    return candidates


def _extract_pattern_swatch_segmented_polygons(
    plot_bgr: np.ndarray,
    legend_entries: list[LegendSwatchEntry],
    legend_bbox_crop: tuple[float, float, float, float] | None,
    work_width_px: int = 900,
) -> list[CandidateCadPolygon]:
    """Segment hatched, striped, cross-hatched, dotted, and tinted-hatch plot zones via dense
    local integral-image orientation, Lab color, ink-density, and dot-compactness maps.

    Cleanly separates touching differently-hatched zones (e.g., `+45°` adjacent to `-45°` across
    a shared wall) and nested hatched/dotted pits inside hatched outer slabs even on pure raster
    PNG/JPG drawings with zero vector paths.
    """
    if plot_bgr is None or plot_bgr.size == 0 or not legend_entries:
        return []
    if not any(not e.pattern_signature.is_solid for e in legend_entries):
        return []

    orig_h, orig_w = plot_bgr.shape[:2]
    scale = min(1.0, float(work_width_px) / float(max(orig_w, 1)))
    work_w = max(160, int(round(orig_w * scale)))
    work_h = max(120, int(round(orig_h * scale)))
    work_bgr = (
        cv2.resize(plot_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if scale < 0.99
        else plot_bgr
    )

    win = max(21, min(35, int(round(min(work_w, work_h) * 0.045)) | 1))

    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.hypot(a_ch - 128.0, b_ch - 128.0)

    non_white_bool = (l_ch < 242.0) | (chroma > 10.0)
    non_white = non_white_bool.astype(np.float32)
    chromatic = (non_white_bool & (chroma > 12.0)).astype(np.float32)

    local_ink = cv2.boxFilter(non_white, cv2.CV_32F, (win, win), normalize=True)
    local_chroma_frac = cv2.boxFilter(chromatic, cv2.CV_32F, (win, win), normalize=True)

    nw_sum = np.maximum(cv2.boxFilter(non_white, cv2.CV_32F, (win, win), normalize=False), 1e-4)
    ch_sum = np.maximum(cv2.boxFilter(chromatic, cv2.CV_32F, (win, win), normalize=False), 1e-4)
    use_ch = local_chroma_frac >= np.maximum(0.03, local_ink * 0.25)

    dom_l = np.where(
        use_ch,
        cv2.boxFilter(l_ch * chromatic, cv2.CV_32F, (win, win), normalize=False) / ch_sum,
        cv2.boxFilter(l_ch * non_white, cv2.CV_32F, (win, win), normalize=False) / nw_sum,
    )
    dom_a = np.where(
        use_ch,
        cv2.boxFilter(a_ch * chromatic, cv2.CV_32F, (win, win), normalize=False) / ch_sum,
        cv2.boxFilter(a_ch * non_white, cv2.CV_32F, (win, win), normalize=False) / nw_sum,
    )
    dom_b = np.where(
        use_ch,
        cv2.boxFilter(b_ch * chromatic, cv2.CV_32F, (win, win), normalize=False) / ch_sum,
        cv2.boxFilter(b_ch * non_white, cv2.CV_32F, (win, win), normalize=False) / nw_sum,
    )
    dom_chroma = np.hypot(dom_a - 128.0, dom_b - 128.0)
    local_is_chromatic = use_ch & (dom_chroma >= 10.0)

    # Dense 12-bin Sobel orientation histogram via fast box-filtering
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    gang = (np.degrees(np.arctan2(gy, gx)) % 180.0).astype(np.float32)
    strong_bool = gmag > 24.0
    local_edge_density = cv2.boxFilter(
        strong_bool.astype(np.float32), cv2.CV_32F, (win, win), normalize=True
    )
    ori_bins = np.clip((gang / 15.0).astype(np.int32), 0, 11)
    ori_stack = np.empty((12, work_h, work_w), dtype=np.float32)
    for b_idx in range(12):
        w_map = np.where(strong_bool & (ori_bins == b_idx), gmag, 0.0).astype(np.float32)
        ori_stack[b_idx] = cv2.boxFilter(w_map, cv2.CV_32F, (win, win), normalize=False)
    ori_norm = np.sqrt(np.sum(ori_stack * ori_stack, axis=0, keepdims=True))
    ori_unit = ori_stack / np.maximum(ori_norm, 1e-6)

    # Dense compact dot/stipple score map via single connected-component pass
    ink_u8 = non_white_bool.astype(np.uint8) * 255
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ink_u8, connectivity=8)
    is_dot_lbl = np.zeros(n_lbl, dtype=np.bool_)
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if 2 <= area <= 120:
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect <= 1.85 and (area / max(float(bw * bh), 1.0)) >= 0.45:
                is_dot_lbl[lbl] = True
    dot_mask = is_dot_lbl[labels].astype(np.float32)
    local_dot = np.clip(
        cv2.boxFilter(dot_mask, cv2.CV_32F, (win, win), normalize=False) / nw_sum,
        0.0,
        1.0,
    )

    valid_fg = local_ink >= 0.045
    if legend_bbox_crop is not None:
        lx0 = max(0, int(math.floor(legend_bbox_crop[0] * work_w)))
        ly0 = max(0, int(math.floor(legend_bbox_crop[1] * work_h)))
        lx1 = min(work_w, int(math.ceil(legend_bbox_crop[2] * work_w)))
        ly1 = min(work_h, int(math.ceil(legend_bbox_crop[3] * work_h)))
        valid_fg[ly0:ly1, lx0:lx1] = False

    n_sw = len(legend_entries)
    sim_stack = np.zeros((n_sw, work_h, work_w), dtype=np.float32)
    for k, entry in enumerate(legend_entries):
        sw = entry.pattern_signature
        sl, sa, sb = sw.dominant_lab
        de = np.sqrt(((dom_l - sl) / 2.55) ** 2 + (dom_a - sa) ** 2 + (dom_b - sb) ** 2)
        color_sim = np.exp(-np.power(de / 24.0, 1.65)).astype(np.float32)
        chroma_mismatch = (local_is_chromatic != sw.is_chromatic) & (
            np.abs(dom_chroma - sw.ink_chroma) > 14.0
        )
        color_sim = np.where(chroma_mismatch, color_sim * 0.45, color_sim)

        sw_ori = np.asarray(sw.ori_hist, dtype=np.float32)
        sw_ori_norm = float(np.linalg.norm(sw_ori))
        if sw_ori_norm > 1e-6:
            sw_ori_unit = sw_ori / sw_ori_norm
            ori_sim = np.clip(np.tensordot(sw_ori_unit, ori_unit, axes=([0], [0])), 0.0, 1.0)
        else:
            ori_sim = np.zeros((work_h, work_w), dtype=np.float32)

        ink_sim = np.clip(1.0 - np.abs(local_ink - sw.ink_ratio) * 2.0, 0.0, 1.0)
        dot_sim = np.clip(1.0 - np.abs(local_dot - sw.dot_score) * 1.5, 0.0, 1.0)

        if sw.is_solid:
            local_solid = (local_ink >= 0.65) & (local_edge_density < 0.16)
            sc = np.where(local_solid, 0.85 * color_sim + 0.15 * ink_sim, 0.35 * color_sim)
        else:
            if sw.is_chromatic:
                sc = 0.36 * color_sim + 0.42 * ori_sim + 0.12 * ink_sim + 0.10 * dot_sim
                sc = np.where(de > 32.0, sc * 0.55, sc)
            else:
                sc = 0.56 * ori_sim + 0.24 * dot_sim + 0.20 * ink_sim
            # Guard against solid regions matching patterned swatches and dot/line confusion
            sc = np.where((local_ink >= 0.78) & (local_edge_density < 0.09), sc * 0.40, sc)
            sc = np.where(np.abs(local_dot - sw.dot_score) >= 0.40, sc * 0.58, sc)

        sim_stack[k] = sc

    best_k = np.argmax(sim_stack, axis=0)
    best_sim = np.max(sim_stack, axis=0)
    total_px = float(max(work_w * work_h, 1))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    candidates: list[CandidateCadPolygon] = []
    for k, entry in enumerate(legend_entries):
        if entry.pattern_signature.is_solid:
            continue
        cls_mask = ((best_k == k) & (best_sim >= 0.50) & valid_fg).astype(np.uint8) * 255
        if int(np.count_nonzero(cls_mask)) < int(total_px * MIN_PLOT_ZONE_AREA_NORM):
            continue
        cleaned = cv2.morphologyEx(cls_mask, cv2.MORPH_OPEN, open_k)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            rel_area = cv2.contourArea(cnt) / total_px
            if not (MIN_PLOT_ZONE_AREA_NORM <= rel_area <= MAX_PLOT_ZONE_AREA_NORM):
                continue
            peri = cv2.arcLength(cnt, True)
            if peri < 16.0:
                continue
            approx = cv2.approxPolyDP(cnt, 0.012 * peri, True)
            if len(approx) < 3:
                continue
            coords = [
                (
                    min(max(float(pt[0][0]) / work_w, 0.0), 1.0),
                    min(max(float(pt[0][1]) / work_h, 0.0), 1.0),
                )
                for pt in approx
            ]
            poly = _clean_shapely_polygon(ShapelyPolygon(coords))
            if poly is not None:
                cand = _make_candidate(poly, f"c12-pat-{k + 1}-{len(candidates) + 1}", "RASTER_CONTOUR")
                if cand is not None:
                    candidates.append(cand)

    return candidates


def _rasterize_eroded_polygon_mask(
    poly: ShapelyPolygon,
    img_w: int,
    img_h: int,
    child_polys: list[ShapelyPolygon],
) -> np.ndarray:
    """Render polygon interior mask in `[0..img_h, 0..img_w]` with border erosion & child holes punched out."""
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    ext_px = np.array(
        [[int(round(cx * (img_w - 1))), int(round(cy * (img_h - 1)))] for cx, cy in poly.exterior.coords],
        dtype=np.int32,
    )
    if len(ext_px) < 3:
        return mask
    cv2.fillPoly(mask, [ext_px], 255)

    # Punch out any explicit Shapely interior holes
    for hole in poly.interiors:
        h_px = np.array(
            [[int(round(cx * (img_w - 1))), int(round(cy * (img_h - 1)))] for cx, cy in hole.coords],
            dtype=np.int32,
        )
        if len(h_px) >= 3:
            cv2.fillPoly(mask, [h_px], 0)

    # Erode outer boundary slightly so dark black perimeter strokes don't pollute fill signature
    # (keep erosion minimal on small deep pits so their interior sample stays intact)
    bx0, by0, bx1, by1 = poly.bounds
    minor_px = min((bx1 - bx0) * img_w, (by1 - by0) * img_h)
    erode_r = 1 if minor_px < 28 else max(2, min(7, int(round(minor_px * 0.06))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
    eroded = cv2.erode(mask, k, iterations=1)
    if int(np.count_nonzero(eroded)) >= 24:
        mask = eroded

    # Punch out strictly enclosed smaller child polygons (+ 3px margin) so nested pits don't taint parent
    if child_polys:
        child_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        for cp in child_polys:
            c_px = np.array(
                [[int(round(cx * (img_w - 1))), int(round(cy * (img_h - 1)))] for cx, cy in cp.exterior.coords],
                dtype=np.int32,
            )
            if len(c_px) >= 3:
                cv2.fillPoly(child_mask, [c_px], 255)
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        child_mask = cv2.dilate(child_mask, dil_k, iterations=1)
        punched = cv2.bitwise_and(mask, cv2.bitwise_not(child_mask))
        if int(np.count_nonzero(punched)) >= 24:
            mask = punched

    return mask


def _is_inside_legend(
    cand: CandidateCadPolygon,
    legend_poly: ShapelyPolygon | None,
) -> bool:
    if legend_poly is None:
        return False
    try:
        inter = float(cand.shapely_poly.intersection(legend_poly).area)
        return (inter / max(cand.normalized_area, 1e-9)) >= 0.25
    except Exception:  # noqa: BLE001
        return False


def _filter_and_match_plot_polygons(
    candidates: list[CandidateCadPolygon],
    legend_entries: list[LegendSwatchEntry],
    plot_bgr: np.ndarray,
    legend_bbox_crop: tuple[float, float, float, float] | None,
) -> tuple[list[_MatchedPolygonRecord], int]:
    """Sample each candidate plot polygon (smallest-first with child subtraction) & match to legend swatches."""
    if not candidates or not legend_entries or plot_bgr is None or plot_bgr.size == 0:
        return [], 0

    img_h, img_w = plot_bgr.shape[:2]
    legend_poly = (
        shapely_box(*legend_bbox_crop)
        if legend_bbox_crop is not None
        else None
    )

    # Filter out legend table regions, tiny dust, and full-frame outer sheet borders
    eligible: list[CandidateCadPolygon] = []
    for cand in candidates:
        if not (MIN_PLOT_ZONE_AREA_NORM <= cand.normalized_area <= MAX_PLOT_ZONE_AREA_NORM):
            continue
        if _is_inside_legend(cand, legend_poly):
            continue
        eligible.append(cand)

    if not eligible:
        return [], 0

    # Order smallest -> largest so nested child pits are evaluated before their enclosing outer slabs
    eligible.sort(key=lambda c: c.normalized_area)

    matched_records: list[_MatchedPolygonRecord] = []
    matched_child_polys: list[tuple[CandidateCadPolygon, Decimal]] = []
    unmatched_candidates: list[CandidateCadPolygon] = []

    for cand in eligible:
        # Collect strictly enclosed already-matched smaller children to punch out before sampling
        enclosed_children: list[ShapelyPolygon] = []
        for child_c, _child_elev in matched_child_polys:
            if child_c.normalized_area >= cand.normalized_area * 0.78:
                continue
            b1, b2 = cand.bbox, child_c.bbox
            if b2[2] < b1[0] or b2[0] > b1[2] or b2[3] < b1[1] or b2[1] > b1[3]:
                continue
            try:
                ov = float(cand.shapely_poly.buffer(1e-4).intersection(child_c.shapely_poly).area) / max(
                    child_c.normalized_area, 1e-9
                )
                if ov >= 0.82:
                    enclosed_children.append(child_c.shapely_poly)
            except Exception:  # noqa: BLE001
                continue

        # Skip outer frames that are >= 82% already covered by smaller matched zones (e.g., merged
        # touching raster contour enveloping two separately matched adjacent zones)
        if enclosed_children:
            try:
                covered_area = float(unary_union(enclosed_children).area)
            except Exception:  # noqa: BLE001
                covered_area = sum(float(p.area) for p in enclosed_children)
            if covered_area >= cand.normalized_area * 0.82:
                continue

        mask = _rasterize_eroded_polygon_mask(cand.shapely_poly, img_w, img_h, enclosed_children)
        sig = extract_fill_signature_from_masked_region(plot_bgr, mask)
        if sig.is_blank_white:
            continue

        # Score against every legend swatch entry
        scored: list[tuple[float, LegendSwatchEntry]] = []
        for entry in legend_entries:
            sim, _breakdown = compute_pattern_similarity(sig, entry.pattern_signature)
            scored.append((sim, entry))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_score, best_entry = scored[0]
        # Second-best score from a DIFFERENT elevation (don't penalize margin if two swatches share same level)
        second_score = 0.0
        for sc, ent in scored[1:]:
            if abs(ent.excavation_level_dmd - best_entry.excavation_level_dmd) > LEVEL_MERGE_TOLERANCE_M:
                second_score = sc
                break

        conf = grade_match_confidence(best_score, second_score)
        if conf is None:
            # Track substantive unmatched plot zones (skip tiny icon/symbol artifacts)
            if cand.normalized_area >= 0.004:
                unmatched_candidates.append(cand)
            continue

        matched_records.append(
            _MatchedPolygonRecord(
                candidate=cand,
                entry=best_entry,
                score=best_score,
                second_score=second_score,
                confidence=conf,
                signature=sig,
            )
        )
        matched_child_polys.append((cand, best_entry.excavation_level_dmd))

    # Resolve overlapping & redundant same-level nested matches cleanly:
    # Prefer higher match score, then vector CAD source, then tighter non-redundant boundaries
    source_rank = {"VECTOR_DXF": 0, "VECTOR_PDF": 1, "RASTER_CONTOUR": 2}
    matched_records.sort(
        key=lambda m: (
            -round(m.score, 2),
            source_rank.get(m.candidate.source, 3),
            -m.candidate.normalized_area,
        )
    )

    kept: list[_MatchedPolygonRecord] = []
    for rec in matched_records:
        poly = rec.candidate.shapely_poly
        drop_rec = False
        for existing in kept:
            ex_poly = existing.candidate.shapely_poly
            b1, b2 = rec.candidate.bbox, existing.candidate.bbox
            if b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]:
                continue
            try:
                inter = float(poly.intersection(ex_poly).area)
                union = float(poly.union(ex_poly).area)
            except Exception:  # noqa: BLE001
                continue
            iou = inter / max(union, 1e-9)
            if iou >= 0.65:
                drop_rec = True
                break
            same_elev = (
                abs(rec.entry.excavation_level_dmd - existing.entry.excavation_level_dmd)
                <= LEVEL_MERGE_TOLERANCE_M
            )
            ov_self = inter / max(rec.candidate.normalized_area, 1e-9)
            ov_other = inter / max(existing.candidate.normalized_area, 1e-9)
            # Drop inner duplicate sub-contour of an already-kept same-elevation parent polygon
            if same_elev and (ov_self >= 0.85 or ov_other >= 0.85):
                drop_rec = True
                break
        if not drop_rec:
            kept.append(rec)

    # Prune polygonize inter-hatch slivers (sub-strips created between parallel vector hatch lines
    # inside a tinted-background hatched parent that falsely match a solid swatch of that same color)
    pruned: list[_MatchedPolygonRecord] = []
    for rec in kept:
        is_polygonize_subface = rec.candidate.poly_id.startswith(
            ("vec-pdf-poly-", "vec-dxf-poly-", "planar-face-")
        )
        drop_sliver = False
        if is_polygonize_subface and rec.entry.pattern_signature.is_solid:
            for parent in kept:
                if parent is rec or parent.entry.pattern_signature.is_solid:
                    continue
                if parent.candidate.normalized_area <= rec.candidate.normalized_area * 1.35:
                    continue
                b1, b2 = rec.candidate.bbox, parent.candidate.bbox
                if b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]:
                    continue
                try:
                    ov = float(
                        rec.candidate.shapely_poly.intersection(parent.candidate.shapely_poly).area
                    ) / max(rec.candidate.normalized_area, 1e-9)
                except Exception:  # noqa: BLE001
                    continue
                if ov >= 0.85:
                    de = _lab_delta_e(
                        rec.signature.dominant_lab, parent.signature.dominant_lab
                    )
                    if de <= 24.0:
                        drop_sliver = True
                        break
        if not drop_sliver:
            pruned.append(rec)
    kept = pruned

    # Count only truly uncovered unmatched non-white regions (deduplicated) so already-matched
    # zones never emit spurious unmatched warnings due to secondary/outer candidate contours.
    unmatched_non_white = 0
    if unmatched_candidates:
        kept_union = (
            unary_union([r.candidate.shapely_poly for r in kept]) if kept else None
        )
        counted_unmatched: list[ShapelyPolygon] = []
        for ucand in unmatched_candidates:
            if kept_union is not None:
                try:
                    cov = float(ucand.shapely_poly.intersection(kept_union).area) / max(
                        ucand.normalized_area, 1e-9
                    )
                    if cov >= 0.50:
                        continue
                except Exception:  # noqa: BLE001
                    pass
            if any(
                float(ucand.shapely_poly.intersection(prev).area)
                / max(float(ucand.shapely_poly.union(prev).area), 1e-9)
                >= 0.50
                for prev in counted_unmatched
            ):
                continue
            counted_unmatched.append(ucand.shapely_poly)
            unmatched_non_white += 1

    return kept, unmatched_non_white


def run_condition1_legend_swatch_pipeline(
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
) -> Condition1BoxGroupingResult:
    """Execute Condition 1.2 (Embedded Swatch + Level Table) end-to-end.

    Reuses `vector_polygonizer` + `materialize_condition1_result` so grouping, area calibration,
    nested area subtraction, collision-free callout layout, and Stage 3/4/5 contracts match
    Condition 1.1 identically.
    """
    active_drawing_path = primary_drawing_path
    dwg_bridge_warnings: list[str] = []
    is_raw_dwg = False
    if primary_drawing_path is not None and primary_drawing_path.suffix.lower() == ".dwg":
        conv = convert_dwg_to_working_dxf(primary_drawing_path)
        if conv.success and conv.working_dxf_path is not None:
            active_drawing_path = conv.working_dxf_path
        else:
            is_raw_dwg = True
            dwg_bridge_warnings.append(conv.warning_message or DWG_CONVERTER_MISSING_WARNING)

    # Stage 1.2-A: Extract embedded legend table (swatches + excavation levels) from full sheet
    legend_source = active_drawing_path if (active_drawing_path and active_drawing_path.exists() and not is_raw_dwg) else plot_image_path
    if legend_source is None or not legend_source.exists():
        return Condition1BoxGroupingResult(
            buckets=[],
            levels=[],
            zones=[],
            pins=[],
            callouts=[],
            datum_status=DatumStatus.UNSPECIFIED_CHECK_OFFSET,
            datum_offset_m=Decimal("0.00"),
            datum_rule_summary="No drawing file available for Condition 1.2 extraction.",
            formula_summary="Condition 1.2 (Legend Swatch Matcher): No source drawing found.",
            warnings=[*dwg_bridge_warnings, "No source drawing available for Condition 1.2."],
            total_interior_boxes_detected=0,
            unnumbered_boxes_discarded=0,
        )

    # Stage 1.2-A: Extract embedded legend table (swatches + excavation levels) from full sheet.
    # Pass `plot_width_px=None` so legend swatches and the un-darkened `full_sheet_bgr` plot crop
    # below share exact 1:1 native pixel scale and original RGB/gray tones (avoiding CAD contrast
    # darkening from shifting light/medium gray fills on PDFs).
    legend_res = extract_legend_table(
        source_path=legend_source,
        sheet_notes_text=sheet_notes_text,
        site_parameters=site_parameters,
        plot_crop_box=PlotCropBox(),
        plot_width_px=None,
        skip_ocr=skip_ocr,
    )
    warnings: list[str] = [*dwg_bridge_warnings, *legend_res.warnings]

    # Sample `plot_bgr` directly from the clean, un-darkened `legend_res.full_sheet_bgr` cropped to
    # `crop_box` so legend swatches and plot polygons share exact 1:1 color & hatch pixel scale
    # across PDF, DXF/DWG, and PNG/JPG; fall back to `plot_image_path` only if unavailable.
    plot_bgr: np.ndarray | None = None
    if legend_res.full_sheet_bgr is not None and legend_res.full_sheet_bgr.size > 0:
        full_bgr = legend_res.full_sheet_bgr
        fh, fw = full_bgr.shape[:2]
        c = crop_box or PlotCropBox()
        px0 = max(0, int(round(c.x_min * fw)))
        py0 = max(0, int(round(c.y_min * fh)))
        px1 = min(fw, int(round(c.x_max * fw)))
        py1 = min(fh, int(round(c.y_max * fh)))
        if px1 > px0 and py1 > py0:
            plot_bgr = full_bgr[py0:py1, px0:px1].copy()
    if (plot_bgr is None or plot_bgr.size == 0) and plot_image_path is not None and plot_image_path.exists():
        plot_bgr = cv2.imread(str(plot_image_path), cv2.IMREAD_COLOR)

    # Stage 1.2-B: Reconstruct candidate plot polygons (reusing vector_polygonizer + filled/color channels)
    vector_stage = extract_vector_stage_only(
        primary_drawing_path=active_drawing_path if not is_raw_dwg else None,
        crop_box=crop_box,
    )
    legend_bbox_crop = _map_sheet_bbox_to_crop(legend_res.legend_bbox_norm, crop_box)

    # Mask legend region out of the raster copy fed to OpenCV contour tracing
    contour_bgr = plot_bgr
    if contour_bgr is not None and legend_bbox_crop is not None:
        contour_bgr = contour_bgr.copy()
        ch, cw = contour_bgr.shape[:2]
        lx0 = max(0, int(math.floor(legend_bbox_crop[0] * cw)))
        ly0 = max(0, int(math.floor(legend_bbox_crop[1] * ch)))
        lx1 = min(cw, int(math.ceil(legend_bbox_crop[2] * cw)))
        ly1 = min(ch, int(math.ceil(legend_bbox_crop[3] * ch)))
        contour_bgr[ly0:ly1, lx0:lx1] = 255

    poly_result = merge_raster_contours_into_candidates(
        vector_result=vector_stage,
        plot_bgr=contour_bgr,
        tag_bboxes=[],
        anchor_points=[],
    )

    extra_candidates: list[CandidateCadPolygon] = []
    dxf_hatches_rich: list[_DxfHatchPolygon] = []
    if active_drawing_path is not None and active_drawing_path.exists() and not is_raw_dwg:
        ext = active_drawing_path.suffix.lower()
        if ext == ".pdf":
            extra_candidates.extend(_extract_pdf_filled_vector_polygons(active_drawing_path, crop_box))
        elif ext == ".dxf":
            dxf_hatches_rich = _extract_dxf_hatch_polygons_rich(active_drawing_path, crop_box)
            extra_candidates.extend(h.candidate for h in dxf_hatches_rich)

    visual_entries = [e for e in legend_res.entries if e.has_visual_swatch]
    solid_entries = [e for e in visual_entries if e.pattern_signature.is_solid]
    if plot_bgr is not None and solid_entries:
        extra_candidates.extend(
            _extract_solid_swatch_segmented_polygons(
                plot_bgr=plot_bgr,
                solid_entries=solid_entries,
                legend_bbox_crop=legend_bbox_crop,
            )
        )
    if plot_bgr is not None and any(not e.pattern_signature.is_solid for e in visual_entries):
        extra_candidates.extend(
            _extract_pattern_swatch_segmented_polygons(
                plot_bgr=plot_bgr,
                legend_entries=visual_entries,
                legend_bbox_crop=legend_bbox_crop,
            )
        )

    combined_candidates = _deduplicate_candidates(
        [*extra_candidates, *poly_result.candidates],
        iou_threshold=0.85,
    )
    poly_result = VectorPolygonizeResult(
        candidates=combined_candidates,
        outer_perimeter=poly_result.outer_perimeter,
        dxf_dims_m=poly_result.dxf_dims_m,
        page_w_pt=poly_result.page_w_pt,
        page_h_pt=poly_result.page_h_pt,
        drawing_primitives_count=poly_result.drawing_primitives_count,
        vector_segments_extracted=poly_result.vector_segments_extracted,
        vector_polygons_count=sum(
            1 for c in combined_candidates if c.source in ("VECTOR_PDF", "VECTOR_DXF")
        ),
        raster_polygons_count=sum(1 for c in combined_candidates if c.source == "RASTER_CONTOUR"),
        shoring_pile_hull=poly_result.shoring_pile_hull,
        outer_candidates=poly_result.outer_candidates,
        structural_iso_segments=poly_result.structural_iso_segments,
        aspect_h_over_w=poly_result.aspect_h_over_w,
        vector_source=poly_result.vector_source,
        planar_faces_count=poly_result.planar_faces_count,
    )

    if not legend_res.entries:
        return materialize_condition1_result(
            readings=[],
            poly_result=poly_result,
            content=content,
            plot_width_px=plot_width_px,
            plot_height_px=plot_height_px,
            natural_water_level_dmd=natural_water_level_dmd,
            crop_box=crop_box,
            site_parameters=site_parameters,
            datum_status=legend_res.datum_status,
            datum_offset=legend_res.datum_offset_m,
            datum_rule_summary=legend_res.datum_rule_summary,
            warnings=warnings,
            unnumbered_discarded=len(combined_candidates),
            formula_summary=(
                "Condition 1.2 (Embedded Swatch + Level Table): 0 legend swatches detected."
            ),
        )

    # Stage 1.2-C: Match candidate plot polygons against extracted legend swatches
    use_cad_native_matcher = (
        bool(dxf_hatches_rich)
        and active_drawing_path is not None
        and active_drawing_path.suffix.lower() == ".dxf"
        and (
            any(not e.has_visual_swatch for e in legend_res.entries)
            or any(e.dxf_hatch_fingerprint is not None for e in legend_res.entries)
        )
    )
    if use_cad_native_matcher:
        assert active_drawing_path is not None
        matched_records, unmatched_colored = _match_dxf_hatches_cad_native(
            dxf_path=active_drawing_path,
            crop_box=crop_box,
            dxf_hatches=dxf_hatches_rich,
            legend_entries=legend_res.entries,
            legend_bbox_crop=legend_bbox_crop,
        )
    else:
        matched_records, unmatched_colored = (
            _filter_and_match_plot_polygons(
                candidates=combined_candidates,
                legend_entries=visual_entries or legend_res.entries,
                plot_bgr=plot_bgr,
                legend_bbox_crop=legend_bbox_crop,
            )
            if plot_bgr is not None
            else ([], 0)
        )

    if unmatched_colored > 0:
        warnings.append(
            f"Condition 1.2 left {unmatched_colored} colored/patterned plot region(s) unmatched "
            "below confidence threshold; please review in Stage 3."
        )
    if not matched_records:
        warnings.append(
            f"Extracted {len(legend_res.entries)} legend swatch(es), but no plot polygons matched "
            "their fill/pattern above confidence threshold. Verify plot crop bounds or inspect in Stage 3."
        )

    # Convert matched records into canonical BoxLevelReading objects for the shared Condition 1 output flow
    readings: list[BoxLevelReading] = []
    for seq, rec in enumerate(matched_records, start=1):
        cand = rec.candidate
        entry = rec.entry
        centroid = cand.centroid
        if not cand.shapely_poly.contains(ShapelyPoint(centroid.x, centroid.y)):
            rp = cand.shapely_poly.representative_point()
            centroid = NormalizedPoint(
                x=round(min(max(float(rp.x), 0.0), 1.0), 6),
                y=round(min(max(float(rp.y), 0.0), 1.0), 6),
            )

        extra_note = (
            f" [Also: {', '.join(f'{v:+.2f}' for v in entry.additional_elevations_dmd)}]"
            if entry.additional_elevations_dmd
            else ""
        )
        raw_audit = (
            f"{entry.raw_text}{extra_note} (Swatch {entry.entry_id}, match {rec.score:.2f})"
        )
        readings.append(
            BoxLevelReading(
                box=DetectedInteriorBox(
                    box_id=f"c12-zone-{seq:02d}",
                    points=cand.points,
                    centroid=centroid,
                    normalized_area=cand.normalized_area,
                    solidity=cand.solidity,
                    bbox=cand.bbox,
                ),
                raw_elevation_m=entry.raw_elevation_m,
                excavation_level_dmd=entry.excavation_level_dmd,
                datum_offset_m=entry.datum_offset_m,
                raw_text=raw_audit[:160],
                source_tag=f"{entry.label_text} ({entry.entry_id})"[:120],
                detection_source=DetectionSource.LEGEND_SWATCH.value,
                confidence=rec.confidence,
                explicit_dmd=entry.explicit_dmd,
                anchor=centroid,
            )
        )

    # Reuse Step 1B adjacent same-level slab merging so split CAD/PDF sub-polygons consolidate cleanly
    if len(readings) >= 2:
        readings = _merge_adjacent_same_level_readings(
            readings=readings,
            all_anchors=[],
            shoring_hull=poly_result.outer_perimeter,
        )

    formula_summary = (
        f"Condition 1.2 (Embedded Legend Swatch Matcher): Extracted {len(legend_res.entries)} "
        f"legend swatch(es), matched {len(readings)} plot polygon(s) by color/hatch pattern, "
        f"and grouped into canonical excavation levels."
    )

    return materialize_condition1_result(
        readings=readings,
        poly_result=poly_result,
        content=content,
        plot_width_px=plot_width_px,
        plot_height_px=plot_height_px,
        natural_water_level_dmd=natural_water_level_dmd,
        crop_box=crop_box,
        site_parameters=site_parameters,
        datum_status=legend_res.datum_status,
        datum_offset=legend_res.datum_offset_m,
        datum_rule_summary=legend_res.datum_rule_summary,
        warnings=warnings,
        unnumbered_discarded=max(0, len(combined_candidates) - len(readings)),
        formula_summary=formula_summary,
        preserve_lowest_confidence=True,
    )

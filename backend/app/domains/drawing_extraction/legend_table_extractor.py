"""Embedded Legend Table & Swatch-to-Level Extractor (Condition 1.2).

Locates an embedded legend table anywhere on a PDF, raster image (PNG/JPG), or DXF/DWG
drawing—supporting right-side panels, left/bottom/top strips, inset boxes, multi-column
tables, 2-column (`[Swatch] [Level]`, `[Level] [Swatch]`), 3-column
(`[Label] [Swatch] [Level]`), and horizontal legend rows—and extracts deterministic
`(swatch pattern signature -> excavation level(s))` entries along with the exact
normalized `legend_bbox` to exclude from plot polygon detection.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from app.domains.drawing_extraction.base import quantize_m
from app.domains.drawing_extraction.datum_resolver import (
    apply_datum_offset,
    resolve_sheet_datum,
)
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.hybrid_level_extractor import (
    _get_rapid_ocr,
    parse_elevation_detections_from_string,
)
from app.domains.drawing_extraction.pattern_descriptor import (
    FillPatternSignature,
    _empty_signature,
    extract_swatch_signature,
)
from app.schemas.canonical import (
    DatumStatus,
    DetectionSource,
    PlotCropBox,
    SiteDatumMode,
    SiteParametersConfig,
)

logger = logging.getLogger(__name__)

TARGET_SHEET_RENDER_WIDTH_PX = 2400

_LEGEND_HEADER_RE = re.compile(
    r"\b(?:excavation\s+levels?|exc\.?\s*levels?|legend|notes\s*&\s*legend|"
    r"key\s+plan|color\s*cod(?:e|ing)|hatch\s*legend|depth\s*legend|"
    r"formation\s+levels?|level\s+key|elevation\s+legend|excavation\s+key)\b",
    re.IGNORECASE,
)

_ROW_LABEL_CLEAN_RE = re.compile(
    r"(?:[+\-]?\d{1,2}\.\d{1,3}\s*(?:m\.?\s*)?(?:=\s*[+\-]?\d{1,2}\.\d{1,3}\s*(?:m\.?\s*)?)?"
    r"(?:d\.?m\.?d\.?)?|\bm\.?\s*d\.?m\.?d\.?\b)",
    re.IGNORECASE,
)

_NON_ELEVATION_ROW_RE = re.compile(
    r"\b(?:natural\s+water|ground\s*water|water\s*table|g\.?w\.?t\.?|"
    r"deep\s*well\s+depth|deepwell\s+coord|scale\s*:|rev\.?\s*date|"
    r"p\.?o\.?\s*box|tel\s*[:+]|fax\s*[:+]|east(?:ing)?|north(?:ing)?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _SheetTextBox:
    """Positioned text span in full-sheet normalized [0..1] coordinates."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    source: str

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def w(self) -> float:
        return max(self.x1 - self.x0, 1e-6)

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1e-6)


@dataclass(frozen=True)
class _RawSwatchBox:
    """Candidate rectangular swatch box in full-sheet normalized [0..1] coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    source: str  # "VECTOR" | "COLOR_BLOB" | "EDGE_CONTOUR"

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def w(self) -> float:
        return max(self.x1 - self.x0, 1e-6)

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1e-6)

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class LegendSwatchEntry:
    """Single extracted `(swatch -> excavation level(s))` entry from an embedded legend table."""

    entry_id: str
    label_text: str
    raw_text: str
    raw_elevation_m: Decimal
    excavation_level_dmd: Decimal
    datum_offset_m: Decimal
    explicit_dmd: bool
    swatch_bbox_norm: tuple[float, float, float, float]
    pattern_signature: FillPatternSignature
    additional_elevations_dmd: list[Decimal] = field(default_factory=list)
    dxf_hatch_pattern: str | None = None
    dxf_hatch_color_aci: int | None = None
    dxf_hatch_fingerprint: DxfHatchFingerprint | None = None
    schedule_code: str | None = None
    has_visual_swatch: bool = True


@dataclass
class LegendExtractionResult:
    """Complete embedded legend table extraction output in full-sheet normalized [0..1] space."""

    entries: list[LegendSwatchEntry]
    legend_bbox_norm: tuple[float, float, float, float] | None
    full_sheet_bgr: np.ndarray | None
    full_sheet_text: str
    datum_status: DatumStatus
    datum_offset_m: Decimal
    datum_rule_summary: str
    warnings: list[str] = field(default_factory=list)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    union = area_a + area_b - inter
    return inter / max(union, 1e-9)


def _aci_to_rgb(aci: int) -> tuple[int, int, int]:
    """Convert standard AutoCAD Color Index (ACI 1..255) to RGB tuple using `ezdxf.colors`."""
    try:
        from ezdxf.colors import aci2rgb

        if 1 <= aci <= 255:
            rgb = aci2rgb(aci)
            return int(rgb[0]), int(rgb[1]), int(rgb[2])
    except Exception:  # noqa: BLE001
        pass
    return (30, 41, 59)


def extract_dxf_hatch_path_points(path: Any, arc_steps: int = 16) -> list[tuple[float, float]]:
    """Extract ordered WCS `(x, y)` boundary vertices from a DXF `HATCH` PolylinePath or EdgePath.

    Properly tessellates `ArcEdge`, `EllipseEdge`, and `SplineEdge` segments so curved podiums,
    circular rings, and irregular Revit excavation slabs preserve exact geometry.
    """
    pts: list[tuple[float, float]] = []
    if hasattr(path, "vertices"):
        pts = [(float(v[0]), float(v[1])) for v in path.vertices]
    elif hasattr(path, "edges"):
        for edge in path.edges:
            if hasattr(edge, "start") and hasattr(edge, "end"):
                s = (float(edge.start[0]), float(edge.start[1]))
                e = (float(edge.end[0]), float(edge.end[1]))
                if not pts or math.hypot(pts[-1][0] - s[0], pts[-1][1] - s[1]) > 1e-4:
                    pts.append(s)
                pts.append(e)
            elif hasattr(edge, "center") and hasattr(edge, "radius"):
                cx, cy, r = float(edge.center[0]), float(edge.center[1]), float(edge.radius)
                a0 = math.radians(float(edge.start_angle))
                a1 = math.radians(float(edge.end_angle))
                ccw = bool(getattr(edge, "ccw", True))
                if not ccw:
                    a0, a1 = a1, a0
                if a1 <= a0:
                    a1 += 2.0 * math.pi
                arc_pts = [
                    (cx + r * math.cos(a0 + (a1 - a0) * k / arc_steps), cy + r * math.sin(a0 + (a1 - a0) * k / arc_steps))
                    for k in range(arc_steps + 1)
                ]
                if not ccw:
                    arc_pts.reverse()
                if pts and math.hypot(pts[-1][0] - arc_pts[0][0], pts[-1][1] - arc_pts[0][1]) <= 1e-3:
                    pts.extend(arc_pts[1:])
                else:
                    pts.extend(arc_pts)
            elif hasattr(edge, "control_points"):
                for cp in edge.control_points:
                    pts.append((float(cp[0]), float(cp[1])))
    return pts


def resolve_dxf_entity_rgb(ent: Any, layer_colors: dict[str, int] | None = None) -> tuple[int, int, int]:
    """Resolve effective `(R, G, B)` for a DXF entity (true_color -> ACI -> BYLAYER -> charcoal)."""
    true_col = getattr(ent.dxf, "true_color", None)
    if true_col is not None:
        return (int(true_col) >> 16) & 0xFF, (int(true_col) >> 8) & 0xFF, int(true_col) & 0xFF
    aci = int(getattr(ent.dxf, "color", 256) or 256)
    if aci == 256 and layer_colors:
        lay = str(getattr(ent.dxf, "layer", "0") or "0").lower()
        aci = layer_colors.get(lay, 7)
    if aci in (0, 7, 256):
        return (17, 24, 39)
    return _aci_to_rgb(aci)


DxfHatchFingerprint = tuple[
    tuple[int, int, int],
    bool,
    tuple[tuple[float, float, tuple[float, ...]], ...],
]


def compute_dxf_hatch_fingerprint(
    entity: Any,
    layer_colors: dict[str, int] | None = None,
) -> DxfHatchFingerprint:
    """Compute a canonical CAD pattern+color fingerprint for a DXF `HATCH` entity.

    Groups identical Revit/AutoCAD hatch fills (e.g., `FP_1`, `FP_2`, `FP_11`, `FP_15`, `FP_16`
    all sharing identical ACI color and hatch line angles/offsets/dashes) into one deterministic key.
    """
    rgb = resolve_dxf_entity_rgb(entity, layer_colors)
    pname = str(getattr(entity.dxf, "pattern_name", "") or "").upper()
    is_solid = bool(getattr(entity.dxf, "solid_fill", 0)) or pname == "SOLID"
    if is_solid:
        return (rgb, True, ())

    line_sigs: set[tuple[float, float, tuple[float, ...]]] = set()
    pattern_obj = getattr(entity, "pattern", None)
    if pattern_obj is not None and getattr(pattern_obj, "lines", None):
        for ln in pattern_obj.lines:
            ang = round(float(getattr(ln, "angle", 0.0)) % 180.0, 1)
            off = getattr(ln, "offset", (0.0, 0.0))
            pitch = round(math.hypot(float(off[0]), float(off[1])), 1)
            dashes = tuple(round(float(d), 1) for d in (getattr(ln, "dash_length_items", None) or ()))
            line_sigs.add((ang, pitch, dashes))
    else:
        pang = round(float(getattr(entity.dxf, "pattern_angle", 0.0) or 0.0) % 180.0, 1)
        pscale = round(float(getattr(entity.dxf, "pattern_scale", 1.0) or 1.0), 2)
        line_sigs.add((pang, pscale, ()))

    return (rgb, False, tuple(sorted(line_sigs)))


_SCHED_CODE_HDR_RE = re.compile(r"^(?:no\.?|code|id|key|mark|tag|ref\.?|zone|sr\.?\s*no\.?)$", re.IGNORECASE)
_SCHED_LEGEND_HDR_RE = re.compile(r"^(?:legend|swatch|hatch|pattern|symbol|color|colour|fill|key)$", re.IGNORECASE)
_SCHED_LOCAL_HDR_RE = re.compile(r"\b(?:local|ffl|ssl|gate|arch|site)\b", re.IGNORECASE)
_SCHED_DMD_HDR_RE = re.compile(r"\b(?:d\.?m\.?d\.?|elevation|elev\.?|excavation\s*level|level|depth|bot)\b", re.IGNORECASE)
_SCHED_NUM_RE = re.compile(r"([+\-]?\d{1,2}\.\d{1,3})")


def _extract_dxf_paperspace_schedule_legend(
    dxf_path: Path,
    site_parameters: SiteParametersConfig | None,
    sheet_notes_text: str | None,
    full_text: str,
) -> tuple[list[LegendSwatchEntry], DatumStatus, Decimal, str, list[str]]:
    """Extract structured tabular excavation schedules/legends from DXF Paperspace (or Modelspace).

    Handles Revit-to-AutoCAD `.dwg`/`.dxf` exports where the plot lives in Modelspace while the
    `EXCAVATION SCHEDULE` legend table (`NO. | LEGEND | LOCAL | DMD`) lives in `Layout1`
    (with external `IMAGE` swatch xrefs or inline `HATCH` swatches).
    """
    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception:  # noqa: BLE001
        return [], DatumStatus.UNSPECIFIED_CHECK_OFFSET, Decimal("0.00"), "", []

    # Prioritize Paperspace layouts (Layout1, etc.) first, then Modelspace
    ordered_layouts = [lay for lay in doc.layouts if lay.name.lower() != "model"]
    ordered_layouts.append(doc.modelspace())

    layer_colors: dict[str, int] = {}
    try:
        for lay_def in doc.layers:
            layer_colors[lay_def.dxf.name.lower()] = int(getattr(lay_def.dxf, "color", 7) or 7)
    except Exception:  # noqa: BLE001
        pass

    for layout in ordered_layouts:
        if len(layout) == 0:
            continue
        texts: list[tuple[float, float, str]] = []
        images: list[tuple[float, float, float, float, str | None]] = []
        inline_hatches: list[tuple[float, float, float, float, DxfHatchFingerprint]] = []

        for ent in layout:
            k = ent.dxftype()
            if k == "MTEXT":
                txt = ent.plain_text().replace("\n", " ").strip()
                if txt:
                    texts.append((float(ent.dxf.insert.x), float(ent.dxf.insert.y), txt))
            elif k in {"TEXT", "ATTRIB"}:
                txt = str(ent.dxf.text or "").strip()
                if txt:
                    texts.append((float(ent.dxf.insert.x), float(ent.dxf.insert.y), txt))
            elif k == "HATCH":
                try:
                    h_pts: list[tuple[float, float]] = []
                    for path in ent.paths:
                        h_pts.extend(extract_dxf_hatch_path_points(path, arc_steps=8))
                    if len(h_pts) >= 3:
                        xs = [p[0] for p in h_pts]
                        ys = [p[1] for p in h_pts]
                        inline_hatches.append(
                            (
                                (min(xs) + max(xs)) * 0.5,
                                (min(ys) + max(ys)) * 0.5,
                                max(xs) - min(xs),
                                max(ys) - min(ys),
                                compute_dxf_hatch_fingerprint(ent, layer_colors),
                            )
                        )
                except Exception:  # noqa: BLE001
                    continue
            elif k == "IMAGE":
                try:
                    ins = ent.dxf.insert
                    sz = ent.dxf.image_size
                    uv = ent.dxf.u_pixel
                    vv = ent.dxf.v_pixel
                    iw = abs(float(sz.x) * math.hypot(float(uv.x), float(uv.y)))
                    ih = abs(float(sz.y) * math.hypot(float(vv.x), float(vv.y)))
                    idef = doc.entitydb.get(ent.dxf.image_def_handle)
                    fname = str(getattr(idef.dxf, "filename", "") or "") if idef else None
                    images.append((float(ins.x), float(ins.y), iw, ih, fname))
                except Exception:  # noqa: BLE001
                    continue

        if len(texts) < 4:
            continue

        # Locate horizontally aligned table header rows containing elevation column + code/legend column
        # Group texts by y-band (adaptive tolerance based on layout vertical extent)
        all_ys = [t[1] for t in texts]
        y_span = max(max(all_ys) - min(all_ys), 1.0)
        hdr_y_tol = max(2.0, y_span * 0.008)

        header_candidates: list[dict[str, Any]] = []
        for idx, (hx, hy, htxt) in enumerate(texts):
            clean_h = htxt.strip()
            if not (_SCHED_DMD_HDR_RE.search(clean_h) or _SCHED_LOCAL_HDR_RE.search(clean_h)):
                continue
            same_row = [t for t in texts if abs(t[1] - hy) <= hdr_y_tol]
            code_x: float | None = None
            legend_x: float | None = None
            local_x: float | None = None
            dmd_x: float | None = None
            for rx, _ry, rtxt in same_row:
                rt = rtxt.strip()
                if len(rt) > 28:
                    continue
                if _SCHED_CODE_HDR_RE.match(rt) and code_x is None:
                    code_x = rx
                elif _SCHED_LEGEND_HDR_RE.match(rt) and legend_x is None:
                    legend_x = rx
                elif _SCHED_LOCAL_HDR_RE.search(rt) and "DMD" not in rt.upper() and local_x is None:
                    local_x = rx
                elif _SCHED_DMD_HDR_RE.search(rt) and dmd_x is None:
                    dmd_x = rx
            if (dmd_x is not None or local_x is not None) and (code_x is not None or legend_x is not None):
                col_xs = [c for c in (code_x, legend_x, local_x, dmd_x) if c is not None]
                table_x_min = min(col_xs) - max(18.0, (max(col_xs) - min(col_xs)) * 0.35)
                table_x_max = max(col_xs) + max(24.0, (max(col_xs) - min(col_xs)) * 0.45)
                header_candidates.append(
                    {
                        "y": hy,
                        "code_x": code_x,
                        "legend_x": legend_x,
                        "local_x": local_x,
                        "dmd_x": dmd_x,
                        "x_min": table_x_min,
                        "x_max": table_x_max,
                        "col_count": len(col_xs),
                    }
                )

        if not header_candidates:
            continue

        # Deduplicate header candidates by y and pick richest header
        header_candidates.sort(key=lambda h: (-h["col_count"], -h["y"]))
        hdr = header_candidates[0]
        hdr_y = float(hdr["y"])
        x_min, x_max = float(hdr["x_min"]), float(hdr["x_max"])

        # Collect all text cells strictly below the header row inside [x_min, x_max]
        below = [
            (tx, ty, ttxt)
            for tx, ty, ttxt in texts
            if ty < hdr_y - hdr_y_tol * 0.6 and x_min <= tx <= x_max
        ]
        if not below:
            continue
        below.sort(key=lambda t: (-t[1], t[0]))  # Top-to-bottom in AutoCAD Y

        # Cluster into horizontal rows
        rows: list[list[tuple[float, float, str]]] = []
        row_y_tol = max(2.2, hdr_y_tol * 1.1)
        for item in below:
            if not rows or abs(rows[-1][0][1] - item[1]) > row_y_tol:
                rows.append([item])
            else:
                rows[-1].append(item)

        # Measure vertical pitch across consecutive numeric rows so we stop cleanly at table end
        parsed_rows: list[dict[str, Any]] = []
        prev_y = hdr_y
        row_pitches: list[float] = []
        for row_items in rows:
            ry = float(np.mean([it[1] for it in row_items]))
            gap = prev_y - ry
            if row_pitches and gap > max(float(np.median(row_pitches)) * 2.6, 25.0):
                break

            code_val: str | None = None
            local_val: Decimal | None = None
            dmd_val: Decimal | None = None
            row_raw_parts: list[str] = []

            col_defs = [
                (name, cx)
                for name, cx in (
                    ("code", hdr["code_x"]),
                    ("legend", hdr["legend_x"]),
                    ("local", hdr["local_x"]),
                    ("dmd", hdr["dmd_x"]),
                )
                if cx is not None
            ]
            for tx, _ty, ttxt in sorted(row_items, key=lambda it: it[0]):
                row_raw_parts.append(ttxt)
                nearest_col = min(col_defs, key=lambda cd: abs(tx - float(cd[1])))[0]
                if nearest_col == "code" and code_val is None:
                    code_val = ttxt.strip()
                elif nearest_col == "local" and local_val is None:
                    m = _SCHED_NUM_RE.search(ttxt)
                    if m:
                        local_val = quantize_m(Decimal(m.group(1)))
                elif nearest_col == "dmd" and dmd_val is None:
                    m = _SCHED_NUM_RE.search(ttxt)
                    if m:
                        dmd_val = quantize_m(Decimal(m.group(1)))

            if local_val is None and dmd_val is None:
                if parsed_rows:
                    break
                continue

            if parsed_rows:
                row_pitches.append(gap)
            prev_y = ry

            # Check for resolvable external IMAGE swatch or inline HATCH swatch aligned with this row
            swatch_sig: FillPatternSignature = _empty_signature(0)
            has_visual = False
            row_fp: DxfHatchFingerprint | None = None
            for hcx, hcy, _hw, hh, hfp in inline_hatches:
                if x_min <= hcx <= x_max and abs(hcy - ry) <= max(row_y_tol * 2.5, hh * 0.9):
                    row_fp = hfp
                    break
            for ix, iy, _iw, ih, fname in images:
                icy = iy + ih * 0.5
                if abs(icy - ry) <= max(row_y_tol * 2.5, ih * 0.9) and fname:
                    cand_paths = [Path(fname), dxf_path.parent / Path(fname).name]
                    for cp in cand_paths:
                        if cp.is_file():
                            sw_bgr = cv2.imread(str(cp), cv2.IMREAD_COLOR)
                            if sw_bgr is not None and sw_bgr.size > 0:
                                sig = extract_swatch_signature(sw_bgr)
                                if not sig.is_blank_white:
                                    swatch_sig = sig
                                    has_visual = True
                                    break

            parsed_rows.append(
                {
                    "code": code_val,
                    "local": local_val,
                    "dmd": dmd_val,
                    "raw_text": " | ".join(row_raw_parts),
                    "swatch_sig": swatch_sig,
                    "has_visual": has_visual,
                    "hatch_fp": row_fp,
                }
            )

        if not parsed_rows:
            continue

        # Resolve datum offset from schedule's own (LOCAL, DMD) columns, Stage 1A params, or sheet notes
        pair_offsets = [
            quantize_m(r["dmd"] - r["local"])
            for r in parsed_rows
            if r["dmd"] is not None and r["local"] is not None
        ]
        if pair_offsets:
            # Consensus offset from explicit schedule columns
            consensus_off = sorted(pair_offsets)[len(pair_offsets) // 2]
            datum_status = (
                DatumStatus.MANUAL_OFFSET_APPLIED
                if site_parameters is not None
                and site_parameters.datum_mode == SiteDatumMode.LOCAL_OFFSET
                and abs(site_parameters.datum_offset_m - consensus_off) <= Decimal("0.05")
                else DatumStatus.AUTO_OFFSET_DETECTED
                if consensus_off != Decimal("0.00")
                else DatumStatus.DMD_DIRECT
            )
            datum_offset = consensus_off
            datum_rule = (
                f"Excavation Schedule ({layout.name}): Local ±0.00 = {consensus_off:+.2f} M DMD"
                if consensus_off != Decimal("0.00")
                else f"Excavation Schedule ({layout.name}): Direct DMD (±0.00 m)"
            )
        elif site_parameters is not None and site_parameters.datum_mode == SiteDatumMode.LOCAL_OFFSET:
            datum_status = DatumStatus.MANUAL_OFFSET_APPLIED
            datum_offset = quantize_m(site_parameters.datum_offset_m)
            datum_rule = f"Pre-Configured Site Datum: ±0.00 = {datum_offset:+.2f} M DMD"
        else:
            d_res = resolve_sheet_datum(
                sheet_notes_text=sheet_notes_text,
                full_drawing_text=full_text,
                has_explicit_dmd_callouts=any(r["dmd"] is not None for r in parsed_rows),
            )
            datum_status = d_res.datum_status
            datum_offset = d_res.datum_offset_m
            datum_rule = d_res.datum_rule_summary

        entries: list[LegendSwatchEntry] = []
        for idx, r in enumerate(parsed_rows, start=1):
            raw_code = r["code"] or f"{idx:02d}"
            if r["dmd"] is not None and r["local"] is not None:
                dmd_v = r["dmd"]
                raw_v = r["local"]
                off_v = quantize_m(dmd_v - raw_v)
                exp_dmd = True
            elif r["dmd"] is not None:
                dmd_v = r["dmd"]
                raw_v = quantize_m(dmd_v - datum_offset) if abs(datum_offset) >= Decimal("0.01") else dmd_v
                off_v = datum_offset
                exp_dmd = True
            else:
                raw_v = r["local"]
                dmd_v = apply_datum_offset(raw_v, datum_offset)
                off_v = datum_offset
                exp_dmd = False

            entries.append(
                LegendSwatchEntry(
                    entry_id=f"SW-{idx:02d}",
                    label_text=f"Zone {raw_code}",
                    raw_text=r["raw_text"][:160],
                    raw_elevation_m=raw_v,
                    excavation_level_dmd=dmd_v,
                    datum_offset_m=off_v,
                    explicit_dmd=exp_dmd,
                    swatch_bbox_norm=(0.0, 0.0, 0.0, 0.0),
                    pattern_signature=r["swatch_sig"],
                    dxf_hatch_fingerprint=r["hatch_fp"],
                    schedule_code=raw_code,
                    has_visual_swatch=bool(r["has_visual"]),
                )
            )

        logger.info(
            "Condition 1.2 extracted %d structured schedule legend entries from DXF layout '%s' (%s)",
            len(entries),
            layout.name,
            datum_rule,
        )
        return entries, datum_status, datum_offset, datum_rule, []

    return [], DatumStatus.UNSPECIFIED_CHECK_OFFSET, Decimal("0.00"), "", []


def _render_dxf_full_sheet_with_hatches(
    dxf_path: Path,
    target_width_px: int = TARGET_SHEET_RENDER_WIDTH_PX,
) -> tuple[np.ndarray | None, list[_SheetTextBox], list[_RawSwatchBox], dict[tuple[int, int], tuple[str, int]]]:
    """Render full DXF modelspace (including HATCH fills/patterns) to BGR + collect text & swatch boxes."""
    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        ext = ezdxf_bbox.extents(msp, fast=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to open DXF '%s' for Condition 1.2 legend scan: %s", dxf_path.name, exc)
        return None, [], [], {}

    if not ext.has_data:
        return None, [], [], {}

    min_x, max_x = float(ext.extmin.x), float(ext.extmax.x)
    min_y, max_y = float(ext.extmin.y), float(ext.extmax.y)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)

    width = target_width_px
    height = max(600, min(int(round(width * (span_y / span_x))), 3600))
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    def _w2n(wx: float, wy: float) -> tuple[float, float]:
        return (
            min(max((wx - min_x) / span_x, 0.0), 1.0),
            min(max(1.0 - (wy - min_y) / span_y, 0.0), 1.0),
        )

    def _w2px(wx: float, wy: float) -> tuple[float, float]:
        nx, ny = _w2n(wx, wy)
        return nx * (width - 1), ny * (height - 1)

    layer_colors: dict[str, int] = {}
    try:
        for lay in doc.layers:
            layer_colors[lay.dxf.name.lower()] = int(getattr(lay.dxf, "color", 7) or 7)
    except Exception:  # noqa: BLE001
        pass

    def _entity_rgb(ent: Any) -> tuple[int, int, int]:
        return resolve_dxf_entity_rgb(ent, layer_colors)

    def _draw_hatch_pattern(
        poly_px: list[tuple[float, float]],
        rgb: tuple[int, int, int],
        pattern_name: str,
        angle_deg: float,
    ) -> None:
        if len(poly_px) < 3:
            return
        pname = (pattern_name or "SOLID").upper()
        if pname == "SOLID":
            draw.polygon(poly_px, fill=rgb, outline=(17, 24, 39))
            return

        # Rasterize pattern cleanly inside polygon mask using OpenCV
        xs = [p[0] for p in poly_px]
        ys = [p[1] for p in poly_px]
        x0, x1 = max(0, int(math.floor(min(xs)))), min(width, int(math.ceil(max(xs))) + 1)
        y0, y1 = max(0, int(math.floor(min(ys)))), min(height, int(math.ceil(max(ys))) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        tile = np.full((y1 - y0, x1 - x0, 3), 255, dtype=np.uint8)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        rel_pts = np.array([[int(round(px - x0)), int(round(py - y0))] for px, py in poly_px], dtype=np.int32)
        cv2.fillPoly(mask, [rel_pts], 255)
        th, tw = tile.shape[:2]
        diag = int(math.hypot(tw, th)) + 20
        cx, cy = tw // 2, th // 2

        if "DOT" in pname or "AR-SAND" in pname or "AR-CONC" in pname:
            step = 10
            for py in range(4, th, step):
                for px in range(4, tw, step):
                    cv2.circle(tile, (px, py), 2, rgb, -1)
        else:
            angles: list[float] = []
            if "CROSS" in pname or "NET" in pname or "GRID" in pname or "ANSI37" in pname:
                base = 0.0 if ("NET" in pname or "GRID" in pname) else 45.0
                angles = [base + angle_deg, base + angle_deg + 90.0]
            elif "HORIZ" in pname or "LINE" in pname:
                angles = [angle_deg]
            elif "VERT" in pname:
                angles = [90.0 + angle_deg]
            else:
                angles = [45.0 + angle_deg]
            spacing = 9
            for ang in angles:
                rad = math.radians(ang)
                ux, uy = math.cos(rad), math.sin(rad)
                nx, ny = -uy, ux
                for off in range(-diag, diag + 1, spacing):
                    ox, oy = cx + off * nx, cy + off * ny
                    p1 = (int(round(ox - diag * ux)), int(round(oy - diag * uy)))
                    p2 = (int(round(ox + diag * ux)), int(round(oy + diag * uy)))
                    cv2.line(tile, p1, p2, rgb, 2)

        patch_pil = Image.fromarray(tile, mode="RGB")
        mask_pil = Image.fromarray(mask, mode="L")
        canvas.paste(patch_pil, (x0, y0), mask_pil)
        draw.line([*poly_px, poly_px[0]], fill=(17, 24, 39), width=2)

    text_boxes: list[_SheetTextBox] = []
    vector_swatches: list[_RawSwatchBox] = []
    hatch_meta: dict[tuple[int, int], tuple[str, int]] = {}

    for entity in iter_expanded_dxf_entities(msp):
        kind = entity.dxftype()
        if kind == "HATCH":
            rgb = _entity_rgb(entity)
            aci = int(getattr(entity.dxf, "color", 7) or 7)
            pname = str(getattr(entity.dxf, "pattern_name", "SOLID") or "SOLID")
            pangle = float(getattr(entity.dxf, "pattern_angle", 0.0) or 0.0)
            try:
                for path in entity.paths:
                    pts_w = extract_dxf_hatch_path_points(path, arc_steps=16)
                    if len(pts_w) >= 3:
                        px_pts = [_w2px(wx, wy) for wx, wy in pts_w]
                        _draw_hatch_pattern(px_pts, rgb, pname, pangle)
                        n_pts = [_w2n(wx, wy) for wx, wy in pts_w]
                        xs = [p[0] for p in n_pts]
                        ys = [p[1] for p in n_pts]
                        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                        bw, bh = x1 - x0, y1 - y0
                        hatch_meta[(int(round(((x0 + x1) * 0.5) * 1000)), int(round(((y0 + y1) * 0.5) * 1000)))] = (
                            f"{pname}@{int(round(pangle)) % 180}",
                            aci,
                        )
                        if 0.008 <= bw <= 0.14 and 0.006 <= bh <= 0.08:
                            vector_swatches.append(_RawSwatchBox(x0, y0, x1, y1, "VECTOR"))
            except Exception:  # noqa: BLE001
                continue
        elif kind == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            if len(pts) >= 2:
                px_pts = [_w2px(x, y) for x, y in pts]
                if entity.closed and px_pts[0] != px_pts[-1]:
                    px_pts.append(px_pts[0])
                draw.line(px_pts, fill=(17, 24, 39), width=2)
                if entity.closed and len(pts) in (4, 5):
                    n_pts = [_w2n(x, y) for x, y in pts]
                    xs, ys = [p[0] for p in n_pts], [p[1] for p in n_pts]
                    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                    if 0.008 <= bw <= 0.14 and 0.006 <= bh <= 0.08:
                        vector_swatches.append(_RawSwatchBox(min(xs), min(ys), max(xs), max(ys), "VECTOR"))
        elif kind == "LINE":
            s, e = entity.dxf.start, entity.dxf.end
            draw.line([_w2px(float(s.x), float(s.y)), _w2px(float(e.x), float(e.y))], fill=(17, 24, 39), width=2)
        elif kind in {"TEXT", "MTEXT", "ATTRIB"}:
            txt = (
                entity.plain_text().replace("\n", " ").strip()
                if kind == "MTEXT"
                else str(entity.dxf.text or "").strip()
            )
            if txt:
                ins = entity.dxf.insert
                nx, ny = _w2n(float(ins.x), float(ins.y))
                est_w = min(max(len(txt) * 0.0045, 0.018), 0.22)
                est_h = 0.016
                text_boxes.append(
                    _SheetTextBox(
                        text=txt,
                        x0=max(0.0, nx - 0.002),
                        y0=max(0.0, ny - est_h * 0.5),
                        x1=min(1.0, nx + est_w),
                        y1=min(1.0, ny + est_h * 0.5),
                        source=DetectionSource.CAD_ENTITY.value,
                    )
                )

    bgr = cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    return bgr, text_boxes, vector_swatches, hatch_meta


def _load_full_sheet_assets(
    source_path: Path,
    target_width_px: int = TARGET_SHEET_RENDER_WIDTH_PX,
) -> tuple[np.ndarray | None, list[_SheetTextBox], list[_RawSwatchBox], str]:
    """Load/render full uncropped sheet BGR image, native text boxes, vector swatches & full text."""
    ext = source_path.suffix.lower()

    if ext == ".dwg":
        conv = convert_dwg_to_working_dxf(source_path)
        if conv.success and conv.working_dxf_path is not None:
            source_path = conv.working_dxf_path
            ext = ".dxf"
        else:
            return None, [], [], ""

    if ext == ".pdf":
        text_boxes: list[_SheetTextBox] = []
        vector_swatches: list[_RawSwatchBox] = []
        full_text = ""
        try:
            with pymupdf.open(source_path) as doc:
                if len(doc) == 0:
                    return None, [], [], ""
                page = doc[0]
                pw = max(float(page.rect.width), 1.0)
                ph = max(float(page.rect.height), 1.0)
                full_text = page.get_text("text") or ""

                zoom = float(target_width_px) / pw
                if ph * zoom > 4000.0:
                    zoom = 4000.0 / ph
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 4:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR)
                elif pix.n == 3:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                else:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)

                # Extract selectable text line & span boxes
                tdict = page.get_text("dict")
                for block in tdict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        line_txt = " ".join(
                            str(s.get("text", "")).strip()
                            for s in spans
                            if str(s.get("text", "")).strip()
                        ).strip()
                        bbox = line.get("bbox")
                        if line_txt and bbox and len(bbox) == 4:
                            text_boxes.append(
                                _SheetTextBox(
                                    text=line_txt,
                                    x0=min(max(float(bbox[0]) / pw, 0.0), 1.0),
                                    y0=min(max(float(bbox[1]) / ph, 0.0), 1.0),
                                    x1=min(max(float(bbox[2]) / pw, 0.0), 1.0),
                                    y1=min(max(float(bbox[3]) / ph, 0.0), 1.0),
                                    source=DetectionSource.PDF_TEXT.value,
                                )
                            )

                # Extract vector rectangular swatch candidates from PDF drawing primitives
                for drawing in page.get_drawings():
                    rect = drawing.get("rect")
                    if rect is None:
                        continue
                    x0 = min(max(float(rect.x0) / pw, 0.0), 1.0)
                    y0 = min(max(float(rect.y0) / ph, 0.0), 1.0)
                    x1 = min(max(float(rect.x1) / pw, 0.0), 1.0)
                    y1 = min(max(float(rect.y1) / ph, 0.0), 1.0)
                    bw, bh = x1 - x0, y1 - y0
                    if not (0.008 <= bw <= 0.14 and 0.006 <= bh <= 0.08):
                        continue
                    aspect = bw / max(bh, 1e-6)
                    if not (0.35 <= aspect <= 5.5):
                        continue
                    items = drawing.get("items") or []
                    is_rect_like = (
                        any(it[0] in ("re", "qu") for it in items)
                        or bool(drawing.get("closePath"))
                        or (drawing.get("fill") is not None)
                    )
                    if is_rect_like:
                        vector_swatches.append(_RawSwatchBox(x0, y0, x1, y1, "VECTOR"))

                return bgr, text_boxes, vector_swatches, full_text
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load PDF '%s' for Condition 1.2: %s", source_path.name, exc)
            return None, [], [], ""

    if ext in {".png", ".jpg", ".jpeg"}:
        bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None, [], [], ""
        ih, iw = bgr.shape[:2]
        if iw < 1400 and iw > 0:
            scale = min(2.0, 1600.0 / float(iw))
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        elif iw > 3000:
            scale = float(target_width_px) / float(iw)
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return bgr, [], [], ""

    if ext == ".dxf":
        bgr, text_boxes, vector_swatches, _meta = _render_dxf_full_sheet_with_hatches(
            source_path, target_width_px=target_width_px
        )
        full_text = "\n".join(tb.text for tb in text_boxes)
        return bgr, text_boxes, vector_swatches, full_text

    return None, [], [], ""


def _run_ocr_on_region(
    sheet_bgr: np.ndarray,
    region_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    max_side_px: int = 1800,
) -> list[_SheetTextBox]:
    """Run offline RapidOCR on a normalized sub-region of `sheet_bgr` returning full-sheet text boxes."""
    ocr = _get_rapid_ocr()
    if ocr is None or sheet_bgr is None or sheet_bgr.size == 0:
        return []

    img_h, img_w = sheet_bgr.shape[:2]
    rx0, ry0, rx1, ry1 = region_norm
    px0 = max(0, int(math.floor(rx0 * img_w)))
    py0 = max(0, int(math.floor(ry0 * img_h)))
    px1 = min(img_w, int(math.ceil(rx1 * img_w)))
    py1 = min(img_h, int(math.ceil(ry1 * img_h)))
    crop = sheet_bgr[py0:py1, px0:px1]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return []

    ch, cw = crop.shape[:2]
    longest = max(ch, cw, 1)
    # Gently upscale narrow legend strips for crisp small-font OCR; cap huge full-sheet images
    if longest < 900:
        scale = min(2.0, 1100.0 / float(longest))
        work = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif longest > max_side_px:
        scale = float(max_side_px) / float(longest)
        work = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        work = crop

    wh, ww = work.shape[:2]
    try:
        ocr_res, _ = ocr(work)
    except Exception:  # noqa: BLE001
        return []
    if not ocr_res:
        return []

    boxes: list[_SheetTextBox] = []
    for entry in ocr_res:
        if not entry or len(entry) < 3:
            continue
        pts, text_str, score_raw = entry[0], str(entry[1] or "").strip(), entry[2]
        if not text_str or not pts:
            continue
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.75
        if score < 0.45:
            continue
        xs = [min(max(float(p[0]) / max(float(ww), 1.0), 0.0), 1.0) for p in pts]
        ys = [min(max(float(p[1]) / max(float(wh), 1.0), 0.0), 1.0) for p in pts]
        gx0 = rx0 + min(xs) * (rx1 - rx0)
        gx1 = rx0 + max(xs) * (rx1 - rx0)
        gy0 = ry0 + min(ys) * (ry1 - ry0)
        gy1 = ry0 + max(ys) * (ry1 - ry0)
        boxes.append(
            _SheetTextBox(
                text=text_str,
                x0=min(max(gx0, 0.0), 1.0),
                y0=min(max(gy0, 0.0), 1.0),
                x1=min(max(gx1, 0.0), 1.0),
                y1=min(max(gy1, 0.0), 1.0),
                source=DetectionSource.OCR_TILE.value,
            )
        )
    return boxes


def _detect_candidate_swatch_boxes(
    sheet_bgr: np.ndarray,
    vector_swatches: list[_RawSwatchBox],
    text_boxes: list[_SheetTextBox],
) -> list[tuple[_RawSwatchBox, FillPatternSignature]]:
    """Detect all compact non-white rectangular swatch candidates across vector, color, and edge channels."""
    img_h, img_w = sheet_bgr.shape[:2]
    raw_boxes: list[_RawSwatchBox] = list(vector_swatches)

    # Channel 2: Borderless & bordered solid/shaded non-white rectangular blobs
    lab = cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    chroma = np.hypot(lab[:, :, 1].astype(np.float32) - 128.0, lab[:, :, 2].astype(np.float32) - 128.0)
    color_mask = ((l_ch < 240.0) | (chroma > 12.0)).astype(np.uint8) * 255
    # Slight opening removes thin 1px CAD lines connecting adjacent swatches while keeping solid boxes
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_color = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, k_open)
    c_cnts, _ = cv2.findContours(clean_color, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in c_cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        nw, nh = w / float(img_w), h / float(img_h)
        if not (0.008 <= nw <= 0.14 and 0.006 <= nh <= 0.08):
            continue
        aspect = nw / max(nh, 1e-6)
        if not (0.35 <= aspect <= 5.5):
            continue
        area = cv2.contourArea(cnt)
        if area / max(float(w * h), 1.0) < 0.74:
            continue
        raw_boxes.append(
            _RawSwatchBox(x / float(img_w), y / float(img_h), (x + w) / float(img_w), (y + h) / float(img_h), "COLOR_BLOB")
        )

    # Channel 3: Black-framed rectangular swatch boxes (catches monochrome white-backed hatch swatches!)
    gray = cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    e_cnts, _ = cv2.findContours(closed_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in e_cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        nw, nh = w / float(img_w), h / float(img_h)
        if not (0.008 <= nw <= 0.14 and 0.006 <= nh <= 0.08):
            continue
        aspect = nw / max(nh, 1e-6)
        if not (0.35 <= aspect <= 5.5):
            continue
        area = cv2.contourArea(cnt)
        if area / max(float(w * h), 1.0) < 0.74:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if 4 <= len(approx) <= 8:
            raw_boxes.append(
                _RawSwatchBox(
                    x / float(img_w), y / float(img_h), (x + w) / float(img_w), (y + h) / float(img_h), "EDGE_CONTOUR"
                )
            )

    # Deduplicate overlapping swatch boxes (prefer VECTOR > COLOR_BLOB > EDGE_CONTOUR)
    rank_map = {"VECTOR": 0, "COLOR_BLOB": 1, "EDGE_CONTOUR": 2}
    raw_boxes.sort(key=lambda b: (rank_map.get(b.source, 3), -b.area))
    deduped: list[_RawSwatchBox] = []
    for box in raw_boxes:
        b_tup = (box.x0, box.y0, box.x1, box.y1)
        if any(_box_iou(b_tup, (e.x0, e.y0, e.x1, e.y1)) >= 0.55 for e in deduped):
            continue
        deduped.append(box)

    # Keep only boxes with genuine fill content that are NOT framed text boxes
    valid: list[tuple[_RawSwatchBox, FillPatternSignature]] = []
    for box in deduped:
        # Reject if a text span directly sits inside & dominates the box interior
        is_text_frame = False
        for tb in text_boxes:
            ix0, iy0 = max(box.x0, tb.x0), max(box.y0, tb.y0)
            ix1, iy1 = min(box.x1, tb.x1), min(box.y1, tb.y1)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter / max(box.area, 1e-9) >= 0.32 or inter / max(tb.area if hasattr(tb, "area") else tb.w * tb.h, 1e-9) >= 0.65:
                    is_text_frame = True
                    break
        if is_text_frame:
            continue

        px0 = max(0, int(math.floor(box.x0 * img_w)))
        py0 = max(0, int(math.floor(box.y0 * img_h)))
        px1 = min(img_w, int(math.ceil(box.x1 * img_w)))
        py1 = min(img_h, int(math.ceil(box.y1 * img_h)))
        if px1 - px0 < 8 or py1 - py0 < 6:
            continue
        crop = sheet_bgr[py0:py1, px0:px1]
        sig = extract_swatch_signature(crop)
        if sig.is_blank_white:
            continue
        valid.append((box, sig))

    return valid


def _build_aligned_swatch_groups(
    swatches: list[tuple[_RawSwatchBox, FillPatternSignature]],
) -> list[tuple[str, list[tuple[_RawSwatchBox, FillPatternSignature]]]]:
    """Cluster similarly-sized candidate swatches into vertical columns, multi-column grids, and horizontal rows."""
    if not swatches:
        return []

    groups: list[tuple[str, list[tuple[_RawSwatchBox, FillPatternSignature]]]] = []

    # 1. Vertical columns (shared x_center within max(0.030, 1.0*w) & consistent size within ±45%)
    v_visited: set[int] = set()
    v_cols: list[list[tuple[_RawSwatchBox, FillPatternSignature]]] = []
    ordered_v = sorted(range(len(swatches)), key=lambda i: (round(swatches[i][0].cx, 2), swatches[i][0].cy))
    for i in ordered_v:
        if i in v_visited:
            continue
        bi = swatches[i][0]
        col = [i]
        v_visited.add(i)
        for j in ordered_v:
            if j in v_visited:
                continue
            bj = swatches[j][0]
            if abs(bj.cx - bi.cx) > max(0.025, min(bi.w, bj.w) * 0.90):
                continue
            if not (0.55 <= bj.w / max(bi.w, 1e-6) <= 1.80 and 0.55 <= bj.h / max(bi.h, 1e-6) <= 1.80):
                continue
            col.append(j)
            v_visited.add(j)

        col_items = sorted([swatches[k] for k in col], key=lambda item: item[0].cy)
        # Split into vertically contiguous runs (max vertical gap <= max(5.5 * med_h, 0.095))
        med_h = float(np.median([it[0].h for it in col_items]))
        max_v_gap = max(5.5 * med_h, 0.095)
        run = [col_items[0]]
        for item in col_items[1:]:
            gap = item[0].y0 - run[-1][0].y1
            if gap <= max_v_gap:
                run.append(item)
            else:
                if len(run) >= 2:
                    v_cols.append(run)
                run = [item]
        if len(run) >= 2:
            v_cols.append(run)

    for col in v_cols:
        groups.append(("VERTICAL", col))

    # Merge side-by-side multi-column legend tables (same y-band & consistent swatch dimensions)
    if len(v_cols) >= 2:
        merged_cols_used: set[int] = set()
        for a in range(len(v_cols)):
            if a in merged_cols_used:
                continue
            ca = v_cols[a]
            ya0, ya1 = min(x[0].y0 for x in ca), max(x[0].y1 for x in ca)
            xa0, xa1 = min(x[0].x0 for x in ca), max(x[0].x1 for x in ca)
            wa = float(np.median([x[0].w for x in ca]))
            ha = float(np.median([x[0].h for x in ca]))
            combined = list(ca)
            partner_found = False
            for b in range(a + 1, len(v_cols)):
                if b in merged_cols_used:
                    continue
                cb = v_cols[b]
                yb0, yb1 = min(x[0].y0 for x in cb), max(x[0].y1 for x in cb)
                xb0, xb1 = min(x[0].x0 for x in cb), max(x[0].x1 for x in cb)
                wb = float(np.median([x[0].w for x in cb]))
                hb = float(np.median([x[0].h for x in cb]))
                # Sibling columns in a multi-column legend table sit adjacent (x_gap <= 0.28),
                # never on opposite sides of the sheet across the main plot diagram!
                x_gap = max(xa0, xb0) - min(xa1, xb1)
                if x_gap > 0.28:
                    continue
                y_ov = max(0.0, min(ya1, yb1) - max(ya0, yb0))
                min_span = max(min(ya1 - ya0, yb1 - yb0), 1e-6)
                if y_ov / min_span >= 0.45 and 0.65 <= wb / max(wa, 1e-6) <= 1.55 and 0.65 <= hb / max(ha, 1e-6) <= 1.55:
                    combined.extend(cb)
                    xa0, xa1 = min(xa0, xb0), max(xa1, xb1)
                    merged_cols_used.add(b)
                    partner_found = True
            if partner_found:
                merged_cols_used.add(a)
                groups.append(("MULTI_COL", combined))

    # 2. Horizontal rows (shared y_center within max(0.020, 0.90*h) & consistent size within ±45%)
    h_visited: set[int] = set()
    ordered_h = sorted(range(len(swatches)), key=lambda i: (round(swatches[i][0].cy, 2), swatches[i][0].cx))
    for i in ordered_h:
        if i in h_visited:
            continue
        bi = swatches[i][0]
        row = [i]
        h_visited.add(i)
        for j in ordered_h:
            if j in h_visited:
                continue
            bj = swatches[j][0]
            if abs(bj.cy - bi.cy) > max(0.020, min(bi.h, bj.h) * 0.90):
                continue
            if not (0.55 <= bj.w / max(bi.w, 1e-6) <= 1.80 and 0.55 <= bj.h / max(bi.h, 1e-6) <= 1.80):
                continue
            row.append(j)
            h_visited.add(j)

        if len(row) >= 2:
            row_items = sorted([swatches[k] for k in row], key=lambda item: item[0].cx)
            groups.append(("HORIZONTAL", row_items))

    # Fallback: single isolated swatch (e.g., 1-level drawing legend) if no multi-swatch group exists
    if not groups and swatches:
        for sw in swatches:
            groups.append(("SINGLE", [sw]))

    return groups


def _pair_group_with_text(
    layout_kind: str,
    group: list[tuple[_RawSwatchBox, FillPatternSignature]],
    text_boxes: list[_SheetTextBox],
) -> tuple[list[tuple[_RawSwatchBox, FillPatternSignature, str, str, list[Any], list[_SheetTextBox]]], bool]:
    """Associate each swatch in a candidate legend group with its row/adjacent elevation text."""
    # Precompute sibling column bounds for multi-column/horizontal tables so text never leaks across columns
    all_boxes = [item[0] for item in group]
    paired: list[tuple[_RawSwatchBox, FillPatternSignature, str, str, list[Any], list[_SheetTextBox]]] = []

    # Compute tight vertical row pitch for vertical/multi-column legends so adjacent rows NEVER bleed
    row_pitch: float | None = None
    if layout_kind in {"VERTICAL", "MULTI_COL"} and len(all_boxes) >= 2:
        # Sort by y within same x-column to measure genuine vertical row spacing
        ys_sorted = sorted(b.cy for b in all_boxes)
        diffs = [ys_sorted[i + 1] - ys_sorted[i] for i in range(len(ys_sorted) - 1) if (ys_sorted[i + 1] - ys_sorted[i]) > 0.003]
        if diffs:
            row_pitch = float(np.median(diffs))

    for box, sig in group:
        base_tol_y = max(box.h * 0.85, 0.010)
        row_tol_y = min(base_tol_y, row_pitch * 0.46) if row_pitch is not None else base_tol_y

        # Determine horizontal search bounds (stop before any neighboring swatch in the same y-band)
        next_right_x = 1.0
        prev_left_x = 0.0
        for other in all_boxes:
            if other is box:
                continue
            if abs(other.cy - box.cy) <= row_tol_y * 1.4:
                if other.x0 > box.x1 + 0.005:
                    next_right_x = min(next_right_x, other.x0 - 0.004)
                elif other.x1 < box.x0 - 0.005:
                    prev_left_x = max(prev_left_x, other.x1 + 0.004)

        right_limit = min(next_right_x, box.x1 + 0.32)
        # Keep left reach compact when swatch sits in a right-side legend panel so plot text isn't pulled in
        max_left_reach = 0.11 if box.x0 >= 0.72 else 0.22
        left_limit = max(prev_left_x, box.x0 - max_left_reach)

        # Gather same-row text spans on right and left of swatch
        raw_right = sorted(
            [
                tb
                for tb in text_boxes
                if abs(tb.cy - box.cy) <= row_tol_y
                and tb.x0 >= box.x1 - 0.006
                and tb.x0 <= right_limit
            ],
            key=lambda t: t.x0,
        )
        # Stop chaining right spans across a wide blank gap (> 0.08) so distant plot text is ignored
        right_spans: list[_SheetTextBox] = []
        cursor_x = box.x1
        for tb in raw_right:
            if tb.x0 - cursor_x > 0.085 and right_spans:
                break
            right_spans.append(tb)
            cursor_x = max(cursor_x, tb.x1)

        raw_left = sorted(
            [
                tb
                for tb in text_boxes
                if abs(tb.cy - box.cy) <= row_tol_y
                and tb.x1 <= box.x0 + 0.006
                and tb.x1 >= left_limit
            ],
            key=lambda t: t.x1,
            reverse=True,
        )
        # Walk leftward from swatch and stop at any wide gap (> 0.045) separating legend labels from plot text
        left_spans_rev: list[_SheetTextBox] = []
        cursor_lx = box.x0
        for tb in raw_left:
            if cursor_lx - tb.x1 > 0.045:
                break
            left_spans_rev.append(tb)
            cursor_lx = min(cursor_lx, tb.x0)
        left_spans = list(reversed(left_spans_rev))

        # For horizontal legends, also inspect text directly below or directly above the swatch
        below_spans: list[_SheetTextBox] = []
        if layout_kind == "HORIZONTAL" and not right_spans:
            below_spans = sorted(
                [
                    tb
                    for tb in text_boxes
                    if 0.0 <= tb.y0 - box.y1 <= max(box.h * 2.5, 0.065)
                    and abs(tb.cx - box.cx) <= max(box.w * 1.8, 0.075)
                ],
                key=lambda t: (t.y0, t.x0),
            )

        # Evaluate candidate text assemblies in priority order:
        # 1. Right of swatch (handles `[Swatch] [Level]` AND `[Label] [Swatch] [Level]`)
        # 2. Left of swatch (handles `[Level] [Swatch]`)
        # 3. Below swatch (handles horizontal legend strip)
        chosen_spans: list[_SheetTextBox] = []
        chosen_dets: list[Any] = []
        label_prefix = ""

        def _parse_spans(spans: list[_SheetTextBox]) -> list[Any]:
            joined = " ".join(s.text for s in spans).strip()
            if not joined or _NON_ELEVATION_ROW_RE.search(joined):
                return []
            return parse_elevation_detections_from_string(
                text=joined,
                x_ratio=box.cx,
                y_ratio=box.cy,
                detection_source=DetectionSource.LEGEND_SWATCH.value,
            )

        r_dets = _parse_spans(right_spans)
        if r_dets:
            chosen_spans = [*left_spans, *right_spans]
            chosen_dets = r_dets
            label_prefix = " ".join(s.text for s in left_spans).strip()
        else:
            l_dets = _parse_spans(left_spans)
            if l_dets:
                chosen_spans = [*left_spans, *right_spans]
                chosen_dets = l_dets
                label_prefix = " ".join(s.text for s in right_spans).strip()
            elif below_spans:
                b_dets = _parse_spans(below_spans)
                if b_dets:
                    chosen_spans = below_spans
                    chosen_dets = b_dets

        if not chosen_dets:
            continue

        raw_row_text = " ".join(s.text for s in chosen_spans).strip()
        # Derive clean human-readable label (e.g., "Level 01", "Raft Slab", "Lift Pit")
        if label_prefix and not _NON_ELEVATION_ROW_RE.search(label_prefix):
            clean_label = label_prefix
        else:
            stripped = _ROW_LABEL_CLEAN_RE.sub("", raw_row_text)
            stripped = re.sub(r"[:=\-–/|]+$", "", stripped).strip(" :;-/|")
            clean_label = " ".join(stripped.split()) or f"Legend Level"

        paired.append((box, sig, clean_label[:80], raw_row_text[:160], chosen_dets, chosen_spans))

    # Check if a LEGEND / EXCAVATION LEVELS header sits directly above or inside the group envelope
    has_header = False
    if paired:
        gx0 = min(min(it[0].x0, *(s.x0 for s in it[5])) for it in paired)
        gy0 = min(min(it[0].y0, *(s.y0 for s in it[5])) for it in paired)
        gx1 = max(max(it[0].x1, *(s.x1 for s in it[5])) for it in paired)
        for tb in text_boxes:
            if not _LEGEND_HEADER_RE.search(tb.text):
                continue
            if (gx0 - 0.08) <= tb.cx <= (gx1 + 0.08) and (gy0 - 0.14) <= tb.cy <= (gy0 + 0.04):
                has_header = True
                break

    return paired, has_header


def _score_legend_candidate(
    layout_kind: str,
    paired: list[tuple[_RawSwatchBox, FillPatternSignature, str, str, list[Any], list[_SheetTextBox]]],
    has_header: bool,
) -> float:
    if not paired:
        return -1.0

    k = len(paired)
    swatches = [it[0] for it in paired]
    ws = [b.w for b in swatches]
    hs = [b.h for b in swatches]
    cv_w = float(np.std(ws) / max(float(np.mean(ws)), 1e-6)) if k >= 2 else 0.0
    cv_h = float(np.std(hs) / max(float(np.mean(hs)), 1e-6)) if k >= 2 else 0.0
    uniformity_bonus = max(0.0, 1.0 - (cv_w + cv_h)) * 12.0

    # Unique elevation count inside the legend (a real legend defines distinct levels!)
    unique_vals = {quantize_m(it[4][0].raw_elevation_m) for it in paired}
    distinct_bonus = len(unique_vals) * 6.0

    # Margin / side-strip bonus (legends typically live along right, bottom, left, or top strip)
    avg_cx = float(np.mean([b.cx for b in swatches]))
    avg_cy = float(np.mean([b.cy for b in swatches]))
    in_margin = avg_cx >= 0.66 or avg_cx <= 0.30 or avg_cy >= 0.72 or avg_cy <= 0.24
    margin_bonus = 14.0 if in_margin else 0.0

    header_bonus = 28.0 if has_header else 0.0
    multi_col_bonus = 4.0 if layout_kind == "MULTI_COL" and k >= 4 else 0.0

    # Penalize overly bloated bounding boxes that span > 45% of the sheet area (likely plot boxes)
    gx0 = min(min(it[0].x0, *(s.x0 for s in it[5])) for it in paired)
    gy0 = min(min(it[0].y0, *(s.y0 for s in it[5])) for it in paired)
    gx1 = max(max(it[0].x1, *(s.x1 for s in it[5])) for it in paired)
    gy1 = max(max(it[0].y1, *(s.y1 for s in it[5])) for it in paired)
    table_area = (gx1 - gx0) * (gy1 - gy0)
    area_penalty = 35.0 if table_area > 0.45 else 0.0

    return k * 10.0 + distinct_bonus + uniformity_bonus + margin_bonus + header_bonus + multi_col_bonus - area_penalty


def extract_legend_table(
    source_path: Path,
    sheet_notes_text: str | None = None,
    site_parameters: SiteParametersConfig | None = None,
    plot_crop_box: PlotCropBox | None = None,
    plot_width_px: int | None = None,
    skip_ocr: bool = False,
) -> LegendExtractionResult:
    """Locate and parse the embedded `(swatch -> excavation level(s))` legend table on a drawing."""
    warnings: list[str] = []
    sheet_bgr, text_boxes, vector_swatches, full_text = _load_full_sheet_assets(source_path)

    if sheet_bgr is None or sheet_bgr.size == 0:
        return LegendExtractionResult(
            entries=[],
            legend_bbox_norm=None,
            full_sheet_bgr=None,
            full_sheet_text="",
            datum_status=DatumStatus.UNSPECIFIED_CHECK_OFFSET,
            datum_offset_m=Decimal("0.00"),
            datum_rule_summary="Unable to render drawing image for Condition 1.2 legend extraction.",
            warnings=["Condition 1.2 could not render the uploaded drawing to inspect the legend table."],
        )

    img_h, img_w = sheet_bgr.shape[:2]

    # Step 1: Detect all non-white rectangular swatch candidates across vector, color, and edge channels
    candidates = _detect_candidate_swatch_boxes(sheet_bgr, vector_swatches, text_boxes)
    groups = _build_aligned_swatch_groups(candidates)

    # Step 2: Check if native PDF/DXF text already yields elevation hits; otherwise run targeted RapidOCR
    native_elev_hits = sum(
        1
        for tb in text_boxes
        if parse_elevation_detections_from_string(
            tb.text, tb.cx, tb.cy, DetectionSource.LEGEND_SWATCH.value
        )
    )
    if native_elev_hits < 2 and not skip_ocr:
        ocr_boxes: list[_SheetTextBox] = []
        # Targeted high-DPI OCR around the top candidate swatch clusters (fast & crisp on small fonts!)
        scanned_regions: list[tuple[float, float, float, float]] = []
        for _lkind, grp in sorted(groups, key=lambda g: len(g[1]), reverse=True)[:4]:
            gx0 = max(0.0, min(b[0].x0 for b in grp) - 0.16)
            gy0 = max(0.0, min(b[0].y0 for b in grp) - 0.10)
            gx1 = min(1.0, max(b[0].x1 for b in grp) + 0.34)
            gy1 = min(1.0, max(b[0].y1 for b in grp) + 0.08)
            reg = (gx0, gy0, gx1, gy1)
            if any(_box_iou(reg, prev) >= 0.70 for prev in scanned_regions):
                continue
            scanned_regions.append(reg)
            ocr_boxes.extend(_run_ocr_on_region(sheet_bgr, reg))

        if not ocr_boxes:
            ocr_boxes = _run_ocr_on_region(sheet_bgr, (0.0, 0.0, 1.0, 1.0))

        if ocr_boxes:
            text_boxes = [*text_boxes, *ocr_boxes]
            ocr_text = "\n".join(tb.text for tb in ocr_boxes)
            full_text = f"{full_text}\n{ocr_text}".strip()
            # Re-filter candidate swatches against newly discovered OCR text boxes (drops framed text!)
            candidates = _detect_candidate_swatch_boxes(sheet_bgr, vector_swatches, text_boxes)
            groups = _build_aligned_swatch_groups(candidates)

    # Step 3: Pair each candidate swatch group with adjacent elevation text & pick highest-scoring legend
    best_score = -1.0
    best_paired: list[tuple[_RawSwatchBox, FillPatternSignature, str, str, list[Any], list[_SheetTextBox]]] = []
    best_has_header = False

    for layout_kind, grp in groups:
        paired, has_header = _pair_group_with_text(layout_kind, grp, text_boxes)
        if not paired:
            continue
        score = _score_legend_candidate(layout_kind, paired, has_header)
        if score > best_score:
            best_score = score
            best_paired = paired
            best_has_header = has_header

    if not best_paired:
        # For DXF / converted DWG sheets, also inspect Paperspace layouts (`Layout1`, etc.) and
        # Modelspace for structured tabular Excavation Schedules (`NO. | LEGEND | LOCAL | DMD`)
        # whose swatch cells may reference external Revit PNGs or map via CAD HATCH patterns.
        resolved_dxf_path: Path | None = None
        if source_path.suffix.lower() == ".dxf":
            resolved_dxf_path = source_path
        elif source_path.suffix.lower() == ".dwg":
            conv_sched = convert_dwg_to_working_dxf(source_path)
            if conv_sched.success and conv_sched.working_dxf_path is not None:
                resolved_dxf_path = conv_sched.working_dxf_path

        if resolved_dxf_path is not None and resolved_dxf_path.exists():
            sched_entries, s_status, s_offset, s_rule, s_warns = (
                _extract_dxf_paperspace_schedule_legend(
                    dxf_path=resolved_dxf_path,
                    site_parameters=site_parameters,
                    sheet_notes_text=sheet_notes_text,
                    full_text=full_text,
                )
            )
            if sched_entries:
                return LegendExtractionResult(
                    entries=sched_entries,
                    legend_bbox_norm=None,
                    full_sheet_bgr=sheet_bgr,
                    full_sheet_text=full_text,
                    datum_status=s_status,
                    datum_offset_m=s_offset,
                    datum_rule_summary=s_rule,
                    warnings=[*warnings, *s_warns],
                )

        warnings.append(
            "Condition 1.2 could not locate an embedded legend table with swatch boxes and excavation levels. "
            "Verify the drawing contains a visible legend table or switch to Condition 1.1 (Direct Labels)."
        )
        return LegendExtractionResult(
            entries=[],
            legend_bbox_norm=None,
            full_sheet_bgr=sheet_bgr,
            full_sheet_text=full_text,
            datum_status=DatumStatus.UNSPECIFIED_CHECK_OFFSET,
            datum_offset_m=Decimal("0.00"),
            datum_rule_summary="No legend table swatches detected on sheet.",
            warnings=warnings,
        )

    # Step 4: Compute exact pixel scale ratio between `full_sheet_bgr` and `plot_base.png`
    # so hatch pattern frequencies extracted from legend swatches match plot polygons 1:1 in pixels!
    crop = plot_crop_box or PlotCropBox()
    crop_span_x = max(crop.x_max - crop.x_min, 0.05)
    eff_plot_w = float(plot_width_px or img_w)
    scale_to_plot = (eff_plot_w / crop_span_x) / max(float(img_w), 1.0)

    # Step 5: Resolve datum offset (honoring Stage 1A SiteParameters -> explicit DMD -> sheet notes)
    has_explicit_dmd = any(det.explicit_dmd for it in best_paired for det in it[4])
    if site_parameters is not None:
        if site_parameters.datum_mode == SiteDatumMode.LOCAL_OFFSET:
            datum_status = DatumStatus.MANUAL_OFFSET_APPLIED
            datum_offset = quantize_m(site_parameters.datum_offset_m)
            lbl = site_parameters.datum_label or "Local Datum"
            datum_rule = f"Pre-Configured Site Datum ({lbl}): ±0.00 = {datum_offset:+.2f} M DMD"
        else:
            datum_status = DatumStatus.DMD_DIRECT
            datum_offset = Decimal("0.00")
            datum_rule = "Pre-Configured Site Datum: Already in DMD (±0.00 m)"
    else:
        d_res = resolve_sheet_datum(
            sheet_notes_text=sheet_notes_text,
            full_drawing_text=full_text,
            has_explicit_dmd_callouts=has_explicit_dmd,
        )
        datum_status = d_res.datum_status
        datum_offset = d_res.datum_offset_m
        datum_rule = d_res.datum_rule_summary
        if datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET:
            warnings.append(datum_rule)

    # Step 6: Materialize LegendSwatchEntry objects & tight legend table bounding box
    entries: list[LegendSwatchEntry] = []
    all_x0: list[float] = []
    all_y0: list[float] = []
    all_x1: list[float] = []
    all_y1: list[float] = []

    for idx, (box, _base_sig, clean_label, raw_row_text, dets, row_spans) in enumerate(best_paired, start=1):
        # Re-extract signature at plot-matched pixel scale if cropped plot has higher pixel density
        px0 = max(0, int(math.floor(box.x0 * img_w)))
        py0 = max(0, int(math.floor(box.y0 * img_h)))
        px1 = min(img_w, int(math.ceil(box.x1 * img_w)))
        py1 = min(img_h, int(math.ceil(box.y1 * img_h)))
        crop_swatch = sheet_bgr[py0:py1, px0:px1]
        scaled_sig = extract_swatch_signature(crop_swatch, scale_to_plot_factor=scale_to_plot)
        if scaled_sig.is_blank_white:
            scaled_sig = _base_sig

        # Resolve all elevations listed on this legend row (supports dual-datum & multi-level rows)
        resolved_dmds: list[Decimal] = []
        raw_vals: list[Decimal] = []
        row_offsets: list[Decimal] = []
        row_explicit = False
        for det in dets:
            row_explicit = row_explicit or bool(det.explicit_dmd)
            if det.explicit_dmd and det.local_reference_m is not None:
                dmd_v = quantize_m(det.raw_elevation_m)
                raw_v = quantize_m(det.local_reference_m)
                off_v = quantize_m(dmd_v - raw_v)
            elif det.explicit_dmd:
                dmd_v = quantize_m(det.raw_elevation_m)
                raw_v = quantize_m(dmd_v - datum_offset) if abs(datum_offset) >= Decimal("0.01") else dmd_v
                off_v = datum_offset
            else:
                raw_v = quantize_m(det.raw_elevation_m)
                dmd_v = apply_datum_offset(raw_v, datum_offset)
                off_v = datum_offset
            resolved_dmds.append(dmd_v)
            raw_vals.append(raw_v)
            row_offsets.append(off_v)

        # Conservative engineering rule for multi-level legend rows (e.g. "-2.50m / -3.00m"):
        # deepest elevation drives required drawdown; preserve additional levels for auditability.
        primary_idx = min(range(len(resolved_dmds)), key=lambda i: resolved_dmds[i])
        primary_dmd = resolved_dmds[primary_idx]
        primary_raw = raw_vals[primary_idx]
        primary_off = row_offsets[primary_idx]
        extras = [
            v
            for i, v in enumerate(resolved_dmds)
            if i != primary_idx and abs(v - primary_dmd) > Decimal("0.01")
        ]

        entries.append(
            LegendSwatchEntry(
                entry_id=f"SW-{idx:02d}",
                label_text=clean_label or f"Legend {idx:02d}",
                raw_text=raw_row_text,
                raw_elevation_m=primary_raw,
                excavation_level_dmd=primary_dmd,
                datum_offset_m=primary_off,
                explicit_dmd=row_explicit,
                swatch_bbox_norm=(box.x0, box.y0, box.x1, box.y1),
                pattern_signature=scaled_sig,
                additional_elevations_dmd=extras,
            )
        )

        all_x0.append(box.x0)
        all_y0.append(box.y0)
        all_x1.append(box.x1)
        all_y1.append(box.y1)
        for sp in row_spans:
            all_x0.append(sp.x0)
            all_y0.append(sp.y0)
            all_x1.append(sp.x1)
            all_y1.append(sp.y1)

    # Expand legend_bbox cleanly to include any legend header text directly above + 1.2% margin
    lx0, ly0, lx1, ly1 = min(all_x0), min(all_y0), max(all_x1), max(all_y1)
    if best_has_header:
        for tb in text_boxes:
            if _LEGEND_HEADER_RE.search(tb.text) and (lx0 - 0.08) <= tb.cx <= (lx1 + 0.08) and (ly0 - 0.14) <= tb.cy <= (ly0 + 0.04):
                lx0 = min(lx0, tb.x0)
                ly0 = min(ly0, tb.y0)
                lx1 = max(lx1, tb.x1)

    pad = 0.012
    legend_bbox = (
        max(0.0, lx0 - pad),
        max(0.0, ly0 - pad),
        min(1.0, lx1 + pad),
        min(1.0, ly1 + pad),
    )

    logger.info(
        "Condition 1.2 extracted %d legend swatch entries (bbox=%s, datum=%s %+.2fm)",
        len(entries),
        tuple(round(v, 3) for v in legend_bbox),
        datum_status.value,
        float(datum_offset),
    )

    return LegendExtractionResult(
        entries=entries,
        legend_bbox_norm=legend_bbox,
        full_sheet_bgr=sheet_bgr,
        full_sheet_text=full_text,
        datum_status=datum_status,
        datum_offset_m=datum_offset,
        datum_rule_summary=datum_rule,
        warnings=warnings,
    )

"""Adaptive Sheet Layout Isolation, Section-Cut Filtering & 2400px High-DPI CAD Renderer.

Handles both:
1. Full Multi-Detail Engineering Sheets (Main Plot Plan + detached bottom/side Section Cuts
   + Right-Side Notes/Title Block strip at `x > 0.72`), isolating the Main Plot Plan cluster
   with an 8% Decimal safety margin and extracting `sheet_notes_text` separately.
2. Clean Plot-Only Cutouts (no right-side notes/title block), preserving 100% of the plot
   viewport cleanly with zero errors.

Never modifies original files in `documents/originals/`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import cv2
import ezdxf
from ezdxf import bbox as ezdxf_bbox
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from app.core.storage import _load_font, get_estimation_dir
from app.domains.drawing_extraction.dwg_converter import iter_expanded_dxf_entities
from app.schemas.canonical import NormalizedPoint, PlotCropBox

TARGET_PLOT_WIDTH_PX = 2400
CROP_MARGIN_RATIO = Decimal("0.08")  # 8% safety margin around isolated main plot cluster
RIGHT_STRIP_X_THRESHOLD = Decimal("0.72")
CAD_CHARCOAL_RGB = (17, 24, 39)  # #111827 high-contrast dark charcoal CAD stroke
FOUR_DP = Decimal("0.0001")

_RIGHT_NOTES_KEYWORD_RE = re.compile(
    r"\b(?:general\s+notes|notes\s*&?\s*legend|notes:|legend|title\s+block|"
    r"gate\s+level|client|consultant|contractor|project\s+title|drawing\s+no|"
    r"rev\.?\s*no|scale\s*:|issued\s+for|approved\s+by|checked\s+by)\b",
    re.IGNORECASE,
)

_SECTION_LABEL_RE = re.compile(
    r"\b(?:section\s+[a-z0-9]+(?:\s*[-–/]\s*[a-z0-9]+)?|"
    r"sec\.?\s*[a-z0-9]+(?:\s*[-–/]\s*[a-z0-9]+)?|"
    r"typical\s+section|detail\s*[-–]?\s*[a-z0-9]+|enlarged\s+detail)\b",
    re.IGNORECASE,
)


def _q4(value: Decimal) -> Decimal:
    return value.quantize(FOUR_DP, rounding=ROUND_HALF_UP)


def _clamp01(value: Decimal) -> Decimal:
    if value < Decimal("0"):
        return Decimal("0.0000")
    if value > Decimal("1"):
        return Decimal("1.0000")
    return _q4(value)


@dataclass(frozen=True)
class _NormBBox:
    x0: Decimal
    y0: Decimal
    x1: Decimal
    y1: Decimal
    is_closed_shape: bool = False

    @property
    def width(self) -> Decimal:
        return max(self.x1 - self.x0, Decimal("0"))

    @property
    def height(self) -> Decimal:
        return max(self.y1 - self.y0, Decimal("0"))

    @property
    def area(self) -> Decimal:
        return self.width * self.height


@dataclass(frozen=True)
class _NormTextItem:
    text: str
    x0: Decimal
    y0: Decimal
    x1: Decimal
    y1: Decimal

    @property
    def cx(self) -> Decimal:
        return (self.x0 + self.x1) * Decimal("0.5")

    @property
    def cy(self) -> Decimal:
        return (self.y0 + self.y1) * Decimal("0.5")


@dataclass
class SheetLayoutAnalysis:
    """Detected sheet structure, right-side notes text, and primary plot crop viewport."""

    has_right_side_notes: bool
    sheet_notes_text: str | None
    plot_crop_box: PlotCropBox
    right_strip_x_min: Decimal | None = None
    cluster_count: int = 1


def map_point_to_crop_frame(
    point: NormalizedPoint,
    crop: PlotCropBox,
) -> NormalizedPoint | None:
    """Remap a full-sheet normalized [0..1] point into cropped `plot_base.png` [0..1] space.

    Returns `None` if the point lies strictly outside the active `plot_crop_box`.
    """
    x_min = Decimal(str(crop.x_min))
    y_min = Decimal(str(crop.y_min))
    x_max = Decimal(str(crop.x_max))
    y_max = Decimal(str(crop.y_max))
    px = Decimal(str(point.x))
    py = Decimal(str(point.y))

    if px < x_min or px > x_max or py < y_min or py > y_max:
        return None

    span_x = max(x_max - x_min, Decimal("0.0001"))
    span_y = max(y_max - y_min, Decimal("0.0001"))
    nx = _clamp01((px - x_min) / span_x)
    ny = _clamp01((py - y_min) / span_y)
    return NormalizedPoint(x=float(nx), y=float(ny))


def remap_point_between_crops(
    point: NormalizedPoint,
    old_crop: PlotCropBox,
    new_crop: PlotCropBox,
) -> NormalizedPoint:
    """Transform a point from `old_crop` normalized space into `new_crop` normalized space."""
    ox0, oy0 = Decimal(str(old_crop.x_min)), Decimal(str(old_crop.y_min))
    ox1, oy1 = Decimal(str(old_crop.x_max)), Decimal(str(old_crop.y_max))
    full_x = ox0 + Decimal(str(point.x)) * (ox1 - ox0)
    full_y = oy0 + Decimal(str(point.y)) * (oy1 - oy0)

    nx0, ny0 = Decimal(str(new_crop.x_min)), Decimal(str(new_crop.y_min))
    nx1, ny1 = Decimal(str(new_crop.x_max)), Decimal(str(new_crop.y_max))
    span_x = max(nx1 - nx0, Decimal("0.0001"))
    span_y = max(ny1 - ny0, Decimal("0.0001"))
    return NormalizedPoint(
        x=float(_clamp01((full_x - nx0) / span_x)),
        y=float(_clamp01((full_y - ny0) / span_y)),
    )


def _extract_pdf_layout_primitives(
    pdf_path: Path,
) -> tuple[
    list[_NormBBox],
    list[_NormTextItem],
    list[tuple[Decimal, Decimal, Decimal]],
    tuple[Decimal, Decimal, Decimal, Decimal] | None,
]:
    """Collect normalized geometry bboxes, text items, vertical divider segments `(x, y0, y1)`, and content bounds."""
    geom_boxes: list[_NormBBox] = []
    text_items: list[_NormTextItem] = []
    vertical_dividers: list[tuple[Decimal, Decimal, Decimal]] = []

    min_cx, min_cy = 1.0, 1.0
    max_cx, max_cy = 0.0, 0.0
    has_content = False

    with pymupdf.open(pdf_path) as doc:
        if len(doc) == 0:
            return [], [], [], None
        page = doc[0]
        w_f = max(float(page.rect.width), 1.0)
        h_f = max(float(page.rect.height), 1.0)
        w = Decimal(str(w_f))
        h = Decimal(str(h_f))

        # 1. Text lines
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                line_text = " ".join(
                    str(s.get("text", "")).strip() for s in spans if str(s.get("text", "")).strip()
                ).strip()
                bbox = line.get("bbox")
                if line_text and bbox and len(bbox) == 4:
                    tx0 = min(max(bbox[0] / w_f, 0.0), 1.0)
                    ty0 = min(max(bbox[1] / h_f, 0.0), 1.0)
                    tx1 = min(max(bbox[2] / w_f, 0.0), 1.0)
                    ty1 = min(max(bbox[3] / h_f, 0.0), 1.0)
                    has_content = True
                    min_cx = min(min_cx, tx0)
                    min_cy = min(min_cy, ty0)
                    max_cx = max(max_cx, tx1)
                    max_cy = max(max_cy, ty1)
                    text_items.append(
                        _NormTextItem(
                            text=line_text,
                            x0=_clamp01(Decimal(str(bbox[0])) / w),
                            y0=_clamp01(Decimal(str(bbox[1])) / h),
                            x1=_clamp01(Decimal(str(bbox[2])) / w),
                            y1=_clamp01(Decimal(str(bbox[3])) / h),
                        )
                    )

        # 2. Vector drawings (handles both small CAD sheets and 100k+ SHX AutoCAD sheets fast)
        for drawing in page.get_drawings():
            rect = drawing.get("rect")
            if rect is None:
                continue
            rx0 = min(max(float(rect.x0) / w_f, 0.0), 1.0)
            ry0 = min(max(float(rect.y0) / h_f, 0.0), 1.0)
            rx1 = min(max(float(rect.x1) / w_f, 0.0), 1.0)
            ry1 = min(max(float(rect.y1) / h_f, 0.0), 1.0)
            bw_f = rx1 - rx0
            bh_f = ry1 - ry0
            area_f = bw_f * bh_f

            # Update overall active content bounds (ignore tiny dust and full-page white backdrop fills)
            if area_f < 0.98 and (bw_f >= 0.002 or bh_f >= 0.002):
                has_content = True
                min_cx = min(min_cx, rx0)
                min_cy = min(min_cy, ry0)
                max_cx = max(max_cx, rx1)
                max_cy = max(max_cy, ry1)

            items = drawing.get("items") or []
            # Detect tall vertical divider lines from standalone rules, line items, or tall frame boxes
            if bw_f <= 0.015 and bh_f >= 0.30:
                vertical_dividers.append(
                    (_clamp01(Decimal(str(rx0))), _clamp01(Decimal(str(ry0))), _clamp01(Decimal(str(ry1))))
                )
                continue
            if bh_f >= 0.30:
                for it in items:
                    kind = it[0]
                    if kind == "l":
                        p1, p2 = it[1], it[2]
                        if abs(float(p1.x) - float(p2.x)) / w_f <= 0.006:
                            seg_y0 = min(float(p1.y), float(p2.y)) / h_f
                            seg_y1 = max(float(p1.y), float(p2.y)) / h_f
                            if seg_y1 - seg_y0 >= 0.30:
                                vx = min(max(float(p1.x) / w_f, 0.0), 1.0)
                                vertical_dividers.append(
                                    (_clamp01(Decimal(str(vx))), _clamp01(Decimal(str(seg_y0))), _clamp01(Decimal(str(seg_y1))))
                                )
                    elif kind in {"re", "qu"}:
                        r_obj = it[1].rect if kind == "qu" and hasattr(it[1], "rect") else (it[1] if kind == "re" else rect)
                        rh_f = abs(float(r_obj.y1) - float(r_obj.y0)) / h_f
                        if rh_f >= 0.30:
                            sy0 = min(max(float(r_obj.y0) / h_f, 0.0), 1.0)
                            sy1 = min(max(float(r_obj.y1) / h_f, 0.0), 1.0)
                            for edge_x in (float(r_obj.x0) / w_f, float(r_obj.x1) / w_f):
                                vertical_dividers.append(
                                    (
                                        _clamp01(Decimal(str(min(max(edge_x, 0.0), 1.0)))),
                                        _clamp01(Decimal(str(sy0))),
                                        _clamp01(Decimal(str(sy1))),
                                    )
                                )

            # Exclude full-sheet outer frame borders (>86% page area) and microscopic SHX text ticks
            if area_f > 0.86 or (bw_f < 0.004 and bh_f < 0.004):
                continue

            is_closed = bool(drawing.get("closePath")) or any(it[0] == "re" for it in items)
            geom_boxes.append(
                _NormBBox(
                    x0=_clamp01(Decimal(str(rx0))),
                    y0=_clamp01(Decimal(str(ry0))),
                    x1=_clamp01(Decimal(str(rx1))),
                    y1=_clamp01(Decimal(str(ry1))),
                    is_closed_shape=is_closed,
                )
            )

    content_bounds = (
        (
            _clamp01(Decimal(str(min_cx))),
            _clamp01(Decimal(str(min_cy))),
            _clamp01(Decimal(str(max_cx))),
            _clamp01(Decimal(str(max_cy))),
        )
        if has_content and max_cx > min_cx and max_cy > min_cy
        else None
    )
    return geom_boxes, text_items, vertical_dividers, content_bounds


def _extract_dxf_layout_primitives(
    dxf_path: Path,
    *,
    include_hatches: bool = False,
) -> tuple[list[_NormBBox], list[_NormTextItem], list[Decimal]]:
    """Collect normalized 1:1 WCS geometry bboxes, text items, and vertical dividers via `ezdxf`."""
    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception:  # noqa: BLE001
        return [], [], []

    msp = doc.modelspace()
    ext = ezdxf_bbox.extents(msp, fast=True)
    if not ext.has_data:
        return [], [], []

    min_x = Decimal(str(ext.extmin.x))
    max_x = Decimal(str(ext.extmax.x))
    min_y = Decimal(str(ext.extmin.y))
    max_y = Decimal(str(ext.extmax.y))
    span_x = max(max_x - min_x, Decimal("0.0001"))
    span_y = max(max_y - min_y, Decimal("0.0001"))

    def _nx(x_val: float) -> Decimal:
        return _clamp01((Decimal(str(x_val)) - min_x) / span_x)

    def _ny(y_val: float) -> Decimal:
        return _clamp01(Decimal("1") - (Decimal(str(y_val)) - min_y) / span_y)

    geom_boxes: list[_NormBBox] = []
    text_items: list[_NormTextItem] = []
    vertical_dividers_x: list[Decimal] = []

    for entity in iter_expanded_dxf_entities(msp):
        kind = entity.dxftype()
        if kind in {"TEXT", "MTEXT", "ATTRIB"}:
            txt = (
                entity.plain_text().replace("\n", " ").strip()
                if kind == "MTEXT"
                else str(entity.dxf.text or "").strip()
            )
            if txt:
                ins = entity.dxf.insert
                cx = _nx(float(ins.x))
                cy = _ny(float(ins.y))
                text_items.append(
                    _NormTextItem(
                        text=txt,
                        x0=cx,
                        y0=cy,
                        x1=_clamp01(cx + Decimal("0.04")),
                        y1=_clamp01(cy + Decimal("0.015")),
                    )
                )
            continue

        pts: list[tuple[float, float]] = []
        is_closed = False
        if kind == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            is_closed = bool(entity.closed)
        elif kind == "POLYLINE":
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
            is_closed = bool(entity.is_closed)
        elif kind == "LINE":
            pts = [
                (float(entity.dxf.start.x), float(entity.dxf.start.y)),
                (float(entity.dxf.end.x), float(entity.dxf.end.y)),
            ]
        elif kind == "CIRCLE":
            cx_f, cy_f, r_f = float(entity.dxf.center.x), float(entity.dxf.center.y), float(entity.dxf.radius)
            pts = [(cx_f - r_f, cy_f - r_f), (cx_f + r_f, cy_f + r_f)]
            is_closed = True
        elif kind == "HATCH" and include_hatches:
            try:
                for path in entity.paths:
                    if hasattr(path, "vertices"):
                        pts.extend([(float(v[0]), float(v[1])) for v in path.vertices])
                    elif hasattr(path, "edges"):
                        for ed in path.edges:
                            if hasattr(ed, "start") and hasattr(ed, "end"):
                                pts.append((float(ed.start[0]), float(ed.start[1])))
                                pts.append((float(ed.end[0]), float(ed.end[1])))
                            elif hasattr(ed, "center") and hasattr(ed, "radius"):
                                cx_f, cy_f, r_f = float(ed.center[0]), float(ed.center[1]), float(ed.radius)
                                pts.extend([(cx_f - r_f, cy_f - r_f), (cx_f + r_f, cy_f + r_f)])
                is_closed = True
            except Exception:  # noqa: BLE001
                pts = []

        if len(pts) < 2:
            continue

        xs = [_nx(p[0]) for p in pts]
        ys = [_ny(p[1]) for p in pts]
        nx0, nx1 = min(xs), max(xs)
        ny0, ny1 = min(ys), max(ys)
        bw = nx1 - nx0
        bh = ny1 - ny0
        area = bw * bh

        lay_name = str(getattr(entity.dxf, "layer", "0") or "0").lower()
        is_grid_or_dim = any(tok in lay_name for tok in ("grid", "axis", "dim", "center", "anchor"))
        if (
            not is_grid_or_dim
            and bw <= Decimal("0.015")
            and bh >= Decimal("0.55")
            and nx0 >= Decimal("0.68")
        ):
            vertical_dividers_x.append(nx0)
            continue
        if area > Decimal("0.92"):
            # Keep if it's a plot-only boundary when few entities exist; skip giant sheet frames
            if len(msp) > 15:
                continue
        if bw < Decimal("0.002") and bh < Decimal("0.002"):
            continue
        geom_boxes.append(_NormBBox(x0=nx0, y0=ny0, x1=nx1, y1=ny1, is_closed_shape=is_closed))

    return geom_boxes, text_items, vertical_dividers_x


def _detect_right_side_strip(
    text_items: list[_NormTextItem],
    vertical_dividers: list[tuple[Decimal, Decimal, Decimal]],
    geom_boxes: list[_NormBBox],
    content_bounds: tuple[Decimal, Decimal, Decimal, Decimal] | None = None,
    *,
    anchor_substantial_notes: bool = False,
) -> tuple[bool, Decimal | None, str | None]:
    """Detect right-side Notes & Title Block strip on BOTH selectable-text and SHX vector sheets."""
    if content_bounds is not None:
        sx0, sy0, sx1, sy1 = content_bounds
    else:
        sx0, sy0, sx1, sy1 = Decimal("0.0"), Decimal("0.0"), Decimal("1.0"), Decimal("1.0")
    sheet_w = max(sx1 - sx0, Decimal("0.01"))
    sheet_h = max(sy1 - sy0, Decimal("0.01"))

    # Find full-height vertical dividers relative to the active sheet frame (`x_rel ∈ [0.64, 0.92]`)
    rel_dividers: list[Decimal] = []
    for dx, dy0, dy1 in vertical_dividers:
        dx_rel = (dx - sx0) / sheet_w
        dy_ratio = (dy1 - dy0) / sheet_h
        if Decimal("0.64") <= dx_rel <= Decimal("0.92") and dy_ratio >= Decimal("0.68"):
            rel_dividers.append(dx)

    right_x_abs = sx0 + RIGHT_STRIP_X_THRESHOLD * sheet_w
    right_texts = [t for t in text_items if t.x0 >= right_x_abs]

    # Case 1: Selectable-text engineering sheet with right-side notes/title block
    if right_texts:
        right_keyword_hits = sum(1 for t in right_texts if _RIGHT_NOTES_KEYWORD_RE.search(t.text))
        y_span = (max(t.y1 for t in right_texts) - min(t.y0 for t in right_texts)) / sheet_h
        has_divider = len(rel_dividers) > 0
        is_full_sheet_strip = (
            (len(right_texts) >= 4 and (right_keyword_hits >= 1 or has_divider))
            or (len(right_texts) >= 6 and y_span >= Decimal("0.22"))
            or (has_divider and len(right_texts) >= 2)
        )
        if is_full_sheet_strip:
            if rel_dividers:
                strip_x_min = min(rel_dividers)
            elif anchor_substantial_notes:
                # Condition 1.2 wide-plot guard: anchor the right-side strip at actual note/title-block
                # lines rather than stray 1-2 char plot grid/zone labels extending slightly past x = 0.72.
                substantial_notes = [
                    t
                    for t in right_texts
                    if len(t.text.strip()) >= 8 or _RIGHT_NOTES_KEYWORD_RE.search(t.text)
                ]
                anchor_texts = substantial_notes if len(substantial_notes) >= 2 else right_texts
                strip_x_min = max(right_x_abs, min(t.x0 for t in anchor_texts) - Decimal("0.01"))
            else:
                strip_x_min = max(right_x_abs, min(t.x0 for t in right_texts) - Decimal("0.01"))
            ordered_notes = sorted(
                [t for t in text_items if t.x0 >= strip_x_min - Decimal("0.005")],
                key=lambda item: (item.y0, item.x0),
            )
            notes_text = "\n".join(item.text for item in ordered_notes).strip() or None
            return True, _clamp01(strip_x_min), notes_text

    # Case 2: SHX AutoCAD vector PDF (0 selectable text items!) with a full-height vertical
    # divider separating the Main Plot Plan from the right-side Notes/Title Block strip
    if rel_dividers:
        strip_x_min = min(rel_dividers)
        right_geoms = sum(1 for g in geom_boxes if g.x0 >= strip_x_min - Decimal("0.005"))
        # Confirm there is genuine title-block / notes vector ink to the right of the divider
        if right_geoms >= 8 and (sx1 - strip_x_min) >= sheet_w * Decimal("0.10"):
            return True, _clamp01(strip_x_min), None

    return False, None, None


def _cluster_plot_geometry(
    geom_boxes: list[_NormBBox],
    text_items: list[_NormTextItem],
    plot_x_limit: Decimal,
) -> list[tuple[_NormBBox, int, Decimal, int]]:
    """Group geometric entities within `[0, plot_x_limit]` into spatial clusters via Union-Find.

    Returns list of `(cluster_bbox, entity_count, max_closed_area, section_label_hits)`.
    """
    candidates = [
        b
        for b in geom_boxes
        if b.x1 <= plot_x_limit + Decimal("0.01") and b.x0 < plot_x_limit
    ]
    if not candidates:
        return []

    n = len(candidates)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Fast float Union-Find (avoids O(N^2) Decimal overhead on dense 3000+ primitive CAD sheets)
    if n > 800:
        # On dense single-plot SHX sheets, aggregate directly by bounding envelope inside plot_x_limit
        cx0 = min(b.x0 for b in candidates)
        cy0 = min(b.y0 for b in candidates)
        cx1 = max(b.x1 for b in candidates)
        cy1 = max(b.y1 for b in candidates)
        cbox = _NormBBox(x0=cx0, y0=cy0, x1=cx1, y1=cy1, is_closed_shape=True)
        return [(cbox, n, cbox.area, 0)]

    gap_f = 0.032
    f_boxes = [(float(b.x0), float(b.y0), float(b.x1), float(b.y1)) for b in candidates]
    for i in range(n):
        ix0, iy0, ix1, iy1 = f_boxes[i]
        for j in range(i + 1, n):
            jx0, jy0, jx1, jy1 = f_boxes[j]
            if (ix0 - gap_f) <= jx1 and (jx0 - gap_f) <= ix1 and (iy0 - gap_f) <= jy1 and (jy0 - gap_f) <= iy1:
                union(i, j)

    groups: dict[int, list[_NormBBox]] = {}
    for idx, box in enumerate(candidates):
        groups.setdefault(find(idx), []).append(box)

    results: list[tuple[_NormBBox, int, Decimal, int]] = []
    for boxes in groups.values():
        cx0 = min(b.x0 for b in boxes)
        cy0 = min(b.y0 for b in boxes)
        cx1 = max(b.x1 for b in boxes)
        cy1 = max(b.y1 for b in boxes)
        cluster_box = _NormBBox(x0=cx0, y0=cy0, x1=cx1, y1=cy1, is_closed_shape=True)
        if cluster_box.area < Decimal("0.0015"):
            continue
        max_closed = max(
            (b.area for b in boxes if b.is_closed_shape),
            default=cluster_box.area,
        )
        # Count section-cut / detail labels overlapping or immediately below this cluster
        sec_hits = sum(
            1
            for t in text_items
            if _SECTION_LABEL_RE.search(t.text)
            and (cx0 - Decimal("0.03")) <= t.cx <= (cx1 + Decimal("0.03"))
            and (cy0 - Decimal("0.03")) <= t.cy <= (cy1 + Decimal("0.06"))
        )
        results.append((cluster_box, len(boxes), max_closed, sec_hits))

    return results


def analyze_sheet_layout(
    source_path: Path,
    *,
    legend_swatch_mode: bool = False,
) -> SheetLayoutAnalysis:
    """Analyze a PDF or DXF drawing to isolate the Main Plot Plan and extract right-side notes.

    When `legend_swatch_mode=False` (default, Condition 1.1 baseline & Conditions 2/3), runs the
    exact `06719ad` layout isolation without DXF HATCH cluster inclusion or multi-cluster union.
    When `legend_swatch_mode=True` (Condition 1.2 only), includes DXF HATCH footprints, anchors
    wide-plot right strips on substantial notes, and frames multi-zone plots cleanly.
    """
    ext = source_path.suffix.lower()
    content_bounds: tuple[Decimal, Decimal, Decimal, Decimal] | None = None
    if ext == ".pdf":
        geom_boxes, text_items, dividers, content_bounds = _extract_pdf_layout_primitives(source_path)
    elif ext == ".dxf":
        geom_boxes, text_items, dxf_dividers_x = _extract_dxf_layout_primitives(
            source_path,
            include_hatches=legend_swatch_mode,
        )
        dividers = [(dx, Decimal("0.0"), Decimal("1.0")) for dx in dxf_dividers_x]
    else:
        return SheetLayoutAnalysis(
            has_right_side_notes=False,
            sheet_notes_text=None,
            plot_crop_box=PlotCropBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0),
            cluster_count=1,
        )

    has_right_notes, strip_x_min, notes_text = _detect_right_side_strip(
        text_items=text_items,
        vertical_dividers=dividers,
        geom_boxes=geom_boxes,
        content_bounds=content_bounds,
        anchor_substantial_notes=legend_swatch_mode,
    )
    plot_x_limit = (strip_x_min - Decimal("0.003")) if (has_right_notes and strip_x_min) else Decimal("1.0")

    clusters = _cluster_plot_geometry(geom_boxes, text_items, plot_x_limit=plot_x_limit)

    # Case B: Plot-Only Diagram with no right-side notes and no detached section/detail clusters
    has_section_clusters = any(sec_hits > 0 for _, _, _, sec_hits in clusters)
    if not has_right_notes and (len(clusters) <= 1 or not has_section_clusters):
        return SheetLayoutAnalysis(
            has_right_side_notes=False,
            sheet_notes_text=None,
            plot_crop_box=PlotCropBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0),
            right_strip_x_min=None,
            cluster_count=max(len(clusters), 1),
        )

    # Full sheet with right-side notes, or multiple detached section-cut clusters:
    if not clusters:
        sx0 = content_bounds[0] if content_bounds else Decimal("0.0")
        sy0 = content_bounds[1] if content_bounds else Decimal("0.0")
        sy1 = content_bounds[3] if content_bounds else Decimal("1.0")
        crop = PlotCropBox(
            x_min=float(_clamp01(sx0)),
            y_min=float(_clamp01(sy0)),
            x_max=float(_clamp01(plot_x_limit)),
            y_max=float(_clamp01(sy1)),
        )
        return SheetLayoutAnalysis(
            has_right_side_notes=has_right_notes,
            sheet_notes_text=notes_text,
            plot_crop_box=crop,
            right_strip_x_min=strip_x_min,
            cluster_count=0,
        )

    # Condition 1.2 multi-zone framing: when a legend-swatch sheet has a right-side legend/notes
    # strip and ZERO detached section/detail cuts, frame the union of all plot blocks inside
    # [0, plot_x_limit] so disconnected hatched zones aren't over-cropped down to a single block.
    if legend_swatch_mode and has_right_notes and not has_section_clusters and len(clusters) > 1:
        best_cluster = _NormBBox(
            x0=min(c[0].x0 for c in clusters),
            y0=min(c[0].y0 for c in clusters),
            x1=max(c[0].x1 for c in clusters),
            y1=max(c[0].y1 for c in clusters),
            is_closed_shape=True,
        )
    else:
        # Score clusters to pick Primary Plot Plan (favors largest closed site footprint,
        # penalizes detached section detail strips labeled "SECTION A-A", "DETAIL 1", etc.)
        def _cluster_score(item: tuple[_NormBBox, int, Decimal, int]) -> Decimal:
            cbox, count, max_closed, sec_hits = item
            base = max_closed * Decimal("4.5") + cbox.area * Decimal("1.8")
            entity_bonus = Decimal(min(count, 250)) * Decimal("0.0006")
            section_penalty = Decimal(sec_hits) * Decimal("0.08")
            return base + entity_bonus - section_penalty

        best_cluster, _, _, _ = max(clusters, key=_cluster_score)

    # Apply safety margin around the isolated primary plot cluster (tighter 2% when bounded by
    # an explicit inner sheet frame with big blank outer page margins, 8% for standard full sheets)
    margin_ratio = (
        Decimal("0.02")
        if (content_bounds is not None and (content_bounds[2] - content_bounds[0]) < Decimal("0.80"))
        else CROP_MARGIN_RATIO
    )
    margin_x = best_cluster.width * margin_ratio
    margin_y = best_cluster.height * margin_ratio
    frame_x0 = content_bounds[0] if content_bounds else Decimal("0.0")
    frame_y0 = content_bounds[1] if content_bounds else Decimal("0.0")
    frame_y1 = content_bounds[3] if content_bounds else Decimal("1.0")
    x_min = _clamp01(max(frame_x0, best_cluster.x0 - margin_x))
    y_min = _clamp01(max(frame_y0, best_cluster.y0 - margin_y))
    x_max = _clamp01(min(plot_x_limit, best_cluster.x1 + margin_x))
    y_max = _clamp01(min(frame_y1, best_cluster.y1 + margin_y))

    # Guarantee minimum valid viewport dimensions
    if x_max - x_min < Decimal("0.05"):
        x_min, x_max = Decimal("0.0000"), _clamp01(plot_x_limit)
    if y_max - y_min < Decimal("0.05"):
        y_min, y_max = Decimal("0.0000"), Decimal("1.0000")

    return SheetLayoutAnalysis(
        has_right_side_notes=has_right_notes,
        sheet_notes_text=notes_text,
        plot_crop_box=PlotCropBox(
            x_min=float(x_min),
            y_min=float(y_min),
            x_max=float(x_max),
            y_max=float(y_max),
        ),
        right_strip_x_min=strip_x_min,
        cluster_count=len(clusters),
    )


def _enhance_cad_raster_contrast(image_path: Path) -> None:
    """Crisp dark-charcoal (`#111827`) CAD linework enhancement on rendered high-DPI PDF rasters.

    Converts faint light-gray AutoCAD line layers into sharp dark charcoal strokes while
    keeping pure white backgrounds untouched and text crisp.
    """
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Identify neutral faint gray CAD linework (low saturation, lightness between 70 and 242)
    b_ch, g_ch, r_ch = cv2.split(bgr)
    max_ch = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    min_ch = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    chroma = max_ch - min_ch

    faint_cad_mask = (gray < 242) & (gray > 45) & (chroma < 28)
    if np.any(faint_cad_mask):
        # Darken faint neutral CAD hairlines cleanly toward #111827 (BGR: 39, 24, 17)
        bgr[faint_cad_mask, 0] = np.minimum(bgr[faint_cad_mask, 0], 52)
        bgr[faint_cad_mask, 1] = np.minimum(bgr[faint_cad_mask, 1], 36)
        bgr[faint_cad_mask, 2] = np.minimum(bgr[faint_cad_mask, 2], 28)

    cv2.imwrite(str(image_path), bgr)


def _render_dxf_cropped_high_dpi(
    dxf_path: Path,
    output_path: Path,
    crop: PlotCropBox,
    target_width_px: int = TARGET_PLOT_WIDTH_PX,
    *,
    render_hatches: bool = False,
) -> tuple[Path, int, int]:
    """Render cropped 1:1 WCS DXF geometry at `2400px` wide with dark charcoal strokes (>= 2px)."""
    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        ext = ezdxf_bbox.extents(msp, fast=True)
    except Exception:  # noqa: BLE001
        ext = None
        msp = None

    if ext is None or not ext.has_data or msp is None:
        width = target_width_px
        height = int(round(target_width_px / 1.414))
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = _load_font(26, bold=True)
        draw.text((80, 80), f"CAD Drawing Preview: {dxf_path.name}", fill=CAD_CHARCOAL_RGB, font=font)
        img.save(output_path, format="PNG")
        return output_path, width, height

    full_min_x = float(ext.extmin.x)
    full_max_x = float(ext.extmax.x)
    full_min_y = float(ext.extmin.y)
    full_max_y = float(ext.extmax.y)
    full_span_x = max(full_max_x - full_min_x, 1e-6)
    full_span_y = max(full_max_y - full_min_y, 1e-6)

    # Convert normalized crop [0..1] (top-down Y) into WCS coordinates (bottom-up Y)
    view_min_x = full_min_x + crop.x_min * full_span_x
    view_max_x = full_min_x + crop.x_max * full_span_x
    view_max_y = full_max_y - crop.y_min * full_span_y
    view_min_y = full_max_y - crop.y_max * full_span_y

    view_span_x = max(view_max_x - view_min_x, 1e-6)
    view_span_y = max(view_max_y - view_min_y, 1e-6)

    width = target_width_px
    raw_height = int(round(width * (view_span_y / view_span_x)))
    height = max(600, min(raw_height, 3600))

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    pad = 24.0
    draw_w = width - 2.0 * pad
    draw_h = height - 2.0 * pad
    scale = min(draw_w / view_span_x, draw_h / view_span_y)
    off_x = (width - view_span_x * scale) * 0.5
    off_y = (height - view_span_y * scale) * 0.5

    def _to_px(wx: float, wy: float) -> tuple[float, float]:
        return (
            off_x + (wx - view_min_x) * scale,
            height - (off_y + (wy - view_min_y) * scale),
        )

    stroke_w = 2  # >= 1.8px crisp dark charcoal CAD linework
    for entity in iter_expanded_dxf_entities(msp):
        kind = entity.dxftype()
        if kind == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            if len(pts) >= 2:
                if entity.closed and pts[0] != pts[-1]:
                    pts.append(pts[0])
                draw.line([_to_px(x, y) for x, y in pts], fill=CAD_CHARCOAL_RGB, width=stroke_w)
        elif kind == "POLYLINE":
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
            if len(pts) >= 2:
                if entity.is_closed and pts[0] != pts[-1]:
                    pts.append(pts[0])
                draw.line([_to_px(x, y) for x, y in pts], fill=CAD_CHARCOAL_RGB, width=stroke_w)
        elif kind == "LINE":
            s, e = entity.dxf.start, entity.dxf.end
            draw.line(
                [_to_px(float(s.x), float(s.y)), _to_px(float(e.x), float(e.y))],
                fill=CAD_CHARCOAL_RGB,
                width=stroke_w,
            )
        elif kind == "CIRCLE":
            cx, cy, r = float(entity.dxf.center.x), float(entity.dxf.center.y), float(entity.dxf.radius)
            if r > 0:
                pts = [
                    _to_px(cx + r * math.cos(2 * math.pi * i / 48), cy + r * math.sin(2 * math.pi * i / 48))
                    for i in range(49)
                ]
                draw.line(pts, fill=CAD_CHARCOAL_RGB, width=stroke_w)
        elif kind == "ARC":
            cx, cy, r = float(entity.dxf.center.x), float(entity.dxf.center.y), float(entity.dxf.radius)
            a0 = math.radians(float(entity.dxf.start_angle))
            a1 = math.radians(float(entity.dxf.end_angle))
            if a1 < a0:
                a1 += 2 * math.pi
            steps = 28
            pts = [
                _to_px(
                    cx + r * math.cos(a0 + (a1 - a0) * i / steps),
                    cy + r * math.sin(a0 + (a1 - a0) * i / steps),
                )
                for i in range(steps + 1)
            ]
            draw.line(pts, fill=CAD_CHARCOAL_RGB, width=stroke_w)
        elif kind == "HATCH" and render_hatches:
            # Render structural HATCH boundary outlines (lines + arcs) so Revit/CAD hatch-driven
            # excavation plans display crisp zone perimeters on `plot_base.png`.
            try:
                for path in entity.paths:
                    h_pts: list[tuple[float, float]] = []
                    if hasattr(path, "vertices"):
                        h_pts = [(float(v[0]), float(v[1])) for v in path.vertices]
                    elif hasattr(path, "edges"):
                        for ed in path.edges:
                            if hasattr(ed, "start") and hasattr(ed, "end"):
                                if not h_pts:
                                    h_pts.append((float(ed.start[0]), float(ed.start[1])))
                                h_pts.append((float(ed.end[0]), float(ed.end[1])))
                            elif hasattr(ed, "center") and hasattr(ed, "radius"):
                                hcx, hcy, hr = (
                                    float(ed.center[0]),
                                    float(ed.center[1]),
                                    float(ed.radius),
                                )
                                ha0 = math.radians(float(ed.start_angle))
                                ha1 = math.radians(float(ed.end_angle))
                                if not getattr(ed, "ccw", True):
                                    ha0, ha1 = ha1, ha0
                                if ha1 <= ha0:
                                    ha1 += 2 * math.pi
                                for step_i in range(0, 17):
                                    ang = ha0 + (ha1 - ha0) * step_i / 16.0
                                    h_pts.append((hcx + hr * math.cos(ang), hcy + hr * math.sin(ang)))
                    if len(h_pts) >= 3:
                        if h_pts[0] != h_pts[-1]:
                            h_pts.append(h_pts[0])
                        draw.line([_to_px(x, y) for x, y in h_pts], fill=CAD_CHARCOAL_RGB, width=stroke_w)
            except Exception:  # noqa: BLE001
                continue

    canvas.save(output_path, format="PNG")
    return output_path, width, height


def render_cropped_high_dpi_plot_base(
    source_path: Path,
    estimation_id: str,
    crop_box: PlotCropBox,
    target_width_px: int = TARGET_PLOT_WIDTH_PX,
    *,
    legend_swatch_mode: bool = False,
) -> tuple[Path, int, int]:
    """Render `plot_base.png` at `2400px` wide framed precisely to `crop_box` (non-destructive)."""
    est_dir = get_estimation_dir(estimation_id, create=True)
    output_path = est_dir / "plot_base.png"
    ext = source_path.suffix.lower()

    if ext == ".pdf":
        with pymupdf.open(source_path) as doc:
            if len(doc) == 0:
                raise ValueError("Plot PDF has zero pages.")
            page = doc[0]
            pw = max(float(page.rect.width), 1.0)
            ph = max(float(page.rect.height), 1.0)
            clip_rect = pymupdf.Rect(
                crop_box.x_min * pw,
                crop_box.y_min * ph,
                crop_box.x_max * pw,
                crop_box.y_max * ph,
            )
            clip_w = max(float(clip_rect.width), 1.0)
            zoom = float(target_width_px) / clip_w
            # Cap extreme vertical zoom for ultra-narrow strips while guaranteeing 2400px normal plots
            if float(clip_rect.height) * zoom > 4800.0:
                zoom = 4800.0 / max(float(clip_rect.height), 1.0)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip_rect, alpha=False)
            pix.save(output_path)
            _enhance_cad_raster_contrast(output_path)

            # Normalize PyMuPDF +/-1px clip rounding to exact target_width_px (2400px)
            with Image.open(output_path) as rendered_img:
                cur_w, cur_h = rendered_img.size
                if cur_w != target_width_px and cur_w > 0:
                    exact_h = max(1, int(round(cur_h * (target_width_px / cur_w))))
                    resized = rendered_img.resize(
                        (target_width_px, exact_h), Image.Resampling.LANCZOS
                    )
                    resized.save(output_path, format="PNG")
                    return output_path, target_width_px, exact_h
                return output_path, cur_w, cur_h

    if ext in {".png", ".jpg", ".jpeg"}:
        with Image.open(source_path) as raw_img:
            rgb_img = raw_img.convert("RGB")
            img_w, img_h = rgb_img.size
            x0 = max(0, min(img_w - 1, int(round(crop_box.x_min * img_w))))
            y0 = max(0, min(img_h - 1, int(round(crop_box.y_min * img_h))))
            x1 = max(x0 + 1, min(img_w, int(round(crop_box.x_max * img_w))))
            y1 = max(y0 + 1, min(img_h, int(round(crop_box.y_max * img_h))))
            cropped = rgb_img.crop((x0, y0, x1, y1))
            cw, ch = cropped.size
            if cw > 0 and cw != target_width_px:
                scaled_h = max(1, int(round(ch * (target_width_px / cw))))
                if scaled_h > 4800:
                    scaled_w = max(1, int(round(cw * (4800.0 / ch))))
                    cropped = cropped.resize((scaled_w, 4800), Image.Resampling.LANCZOS)
                else:
                    cropped = cropped.resize((target_width_px, scaled_h), Image.Resampling.LANCZOS)
            cropped.save(output_path, format="PNG")
            return output_path, cropped.width, cropped.height

    return _render_dxf_cropped_high_dpi(
        dxf_path=source_path,
        output_path=output_path,
        crop=crop_box,
        target_width_px=target_width_px,
        render_hatches=legend_swatch_mode,
    )

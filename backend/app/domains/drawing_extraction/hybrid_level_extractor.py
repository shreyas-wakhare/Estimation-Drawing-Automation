"""Multi-Layer Hybrid Excavation Level Extractor (CAD/PDF Text + High-DPI Overlapping Tile Vision/OCR).

Combines three extraction layers over the active cropped `plot_base.png` viewport
without ever modifying `documents/originals/`:

- Layer 1 (`CAD_ENTITY` / `PDF_TEXT`): Direct DXF/converted-DWG entities (`ezdxf`) and
  selectable PDF spans (`PyMuPDF`) mapped into the active `plot_crop_box` `[0..1]` space.
- Layer 2 (`VISION_TILE` / `OCR_TILE`): Slices `2400px` `plot_base.png` into a full overview
  plus an overlapping `2x2` zoomed tile grid (`15%` overlap). Uses Multimodal Vision API
  (`GEMINI_API_KEY` / `OPENAI_API_KEY`) when configured, with a deterministic offline
  multi-angle (`0°` & `90°`) RapidOCR + OpenCV contour fallback for SHX vector strokes
  and scanned raster drawings.
- Layer 3 (Spatial Deduplication): Merges detections within `2.5%` Euclidean distance,
  preserving highest confidence and provenance (`detection_source`, `x_ratio`, `y_ratio`).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

from app.core.config import get_settings
from app.domains.drawing_extraction.base import DrawingDocumentContent
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.schemas.canonical import ConfidenceLevel, DetectionSource, PlotCropBox

TWO_DP = Decimal("0.01")
SPATIAL_DEDUPE_THRESHOLD = 0.025  # 2.5% Euclidean distance in normalized [0..1] space

# Singleton lazy-loaded RapidOCR engine (avoids re-loading ONNX models per request)
_RAPID_OCR_ENGINE: Any = None
_RAPID_OCR_UNAVAILABLE: bool = False

# Patterns for excavation elevation extraction (accepts prefixed & negative standalone elevations)
_PREFIXED_ELEV_RE = re.compile(
    r"(?P<prefix>(?:bot\.?\s*of\s*exc\.?(?:avation)?|exc\.?\s*(?:level|lvl)|excavation\s*(?:level|lvl)|"
    r"formation\s*level|lift\s*pit|sump\s*pit|water\s*tank|raft(?:\s+slab)?|podium|basement\s*\d*|"
    r"b[1-5]\s*(?:level|slab)?|el\.?|elev\.?|ffl|ssl|toc|tos|lvl|level\s*\d+))"
    r"\s*(?:[:=@]|(?:\s+))?\s*"
    r"(?P<val>[+\-−–]?\d{1,2}\.\d{1,3})\s*(?P<unit>m\s*d\.?m\.?d\.?|d\.?m\.?d\.?|m)?",
    re.IGNORECASE,
)

# Dual-datum equation format printed directly on Dubai shoring drawings:
# e.g., "-7.92 = -3.39 DMD", "-7.56=-2.97MD", "-6.00=-1.47MO", "-9.1=-4.59", "-6.06==1.47M0"
# Captures the RHS DMD elevation directly so datum_offset is NOT double-applied!
_EQUATION_LHS_ELEV_RE = re.compile(
    r"(?<![A-Za-z0-9/])(?P<lhs>[+\-−–]?\s*\d{1,2}[.,]\d{1,3})\s*(?:m\.?\s*)?(?:==|=)",
    re.IGNORECASE,
)
_EQUATION_RHS_NEG_RE = re.compile(
    r"=\s*[\-−–]\s*(?P<val>\d{1,2}[.,]\d{1,3})(?![0-9])",
    re.IGNORECASE,
)
_SPLIT_LHS_NUMERIC_RE = re.compile(
    r"^(?:(?:el\.?|elev\.?|ffl|ssl|bot\.?\s*of\s*exc\.?|lvl)\s*[:=]?\s*)?"
    r"[+\-−–]\s*\d{1,2}[.,]\d{1,3}\s*(?:m\b)?$",
    re.IGNORECASE,
)
_ROW_CONNECTOR_TOKEN_RE = re.compile(r"^(?:m\.?\s*)?={1,2}$|^[:/]$", re.IGNORECASE)
_ROW_STARTS_WITH_CONNECTOR_RE = re.compile(r"^(?:m\.?\s*)?={1,2}\s*[+\-−–]?\d", re.IGNORECASE)
_ROW_ENDS_WITH_CONNECTOR_OR_PREFIX_RE = re.compile(
    r"(?:={1,2}|:|(?:el\.?|elev\.?|exc\.?\s*lev\.?|bot\.?\s*of\s*exc\.?|lvl|ffl|ssl))$",
    re.IGNORECASE,
)
_ROW_PURE_UNIT_TOKEN_RE = re.compile(r"^(?:m\.?\s*)?d\.?m\.?d\.?$|^m\.?$", re.IGNORECASE)
_HAS_NUMBER_RE = re.compile(r"[+\-−–]?\d{1,2}[.,]\d{1,3}")
_SPLIT_RHS_WITH_NUM_RE = re.compile(
    r"(?:^(?:m\.?\s*)?={1,2}\s*[+\-−–]?\d)|(?:[+\-−–]\s*\d{1,2}[.,]\d{1,3}.*d\.?m\.?d\.?)",
    re.IGNORECASE,
)
_EQUATION_RHS_OCR_DMD_RE = re.compile(
    r"(?:==|=[=\-−–]?)\s*(?P<sign>[\-−–])?\s*(?P<val>\d{1,2}[.,]\d{2})\s*"
    r"(?:d?\.?m\.?[do0b]|[nhwvμu][do0b]|dmd)\b",
    re.IGNORECASE,
)
# Standalone negative elevation with OCR'd DMD suffix (e.g., "-3.89HD", "-3.49ND", "-0.97MO", "-2.09VD")
_OCR_DMD_SUFFIX_ELEV_RE = re.compile(
    r"(?<![A-Za-z0-9/])(?P<val>[\-−–]\s*\d{1,2}\.\d{2})\s*"
    r"(?:d?\.?m\.?[do0b]|[nhwvμu][do0b]|dmd)\b",
    re.IGNORECASE,
)

# Explicit DMD elevation without prefix: e.g., "-0.97m DMD", "+1.20 M DMD"
_EXPLICIT_DMD_ELEV_RE = re.compile(
    r"(?P<val>[+\-−–]\d{1,2}\.\d{1,3})\s*m?\s*d\.?m\.?d\.?",
    re.IGNORECASE,
)

# Standalone negative elevation inside plot boxes (e.g., "-0.97", "-1.50", "-4.89", "-5.50")
# Rejects positive plain numbers like "12.50" or "500" which are typically bay/wall dimensions.
_STANDALONE_NEGATIVE_ELEV_RE = re.compile(
    r"(?<![A-Za-z0-9/])(?P<val>[\-−–]\s*\d{1,2}\.\d{2,3})(?:\s*(?P<unit>m\s*d\.?m\.?d\.?|d\.?m\.?d\.?|m))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Noise rejection filters: gridlines, dimension units (mm/cm), scales, section tags, soil/piling metadata
_IGNORE_TEXT_RE = re.compile(
    r"(?:mm\b|cm\b|\bscale\s*1\s*:|section\s+[a-z0-9]|sec\.?\s*[a-z0-9]|detail\s+\d|"
    r"ground\s*water|water\s*table|natural\s+water|g\.?w\.?t\.?|g\.?w\.?l\.?|"
    r"existing\s+ground|e\.?g\.?l\.?|gate\s*level\s*(?:±|\+/-)?\s*0|"
    r"pile\s+cut[\-\s]?off|c\.?o\.?l\.?|b\.?o\.?f\.?|bottom\s+of\s+foundation|"
    r"diameter|dia\.?|spacing|c/c|@\s*\d)",
    re.IGNORECASE,
)

_SOURCE_PRIORITY: dict[str, int] = {
    DetectionSource.CAD_ENTITY.value: 5,
    DetectionSource.PDF_TEXT.value: 4,
    DetectionSource.VISION_TILE.value: 3,
    DetectionSource.OCR_TILE.value: 2,
    DetectionSource.SHEET_NOTE.value: 1,
}

_CONFIDENCE_PRIORITY: dict[ConfidenceLevel, int] = {
    ConfidenceLevel.HIGH: 3,
    ConfidenceLevel.MEDIUM: 2,
    ConfidenceLevel.LOW: 1,
}


def _q2(value: Decimal) -> Decimal:
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def _normalize_minus(raw: str) -> str:
    return raw.replace("−", "-").replace("–", "-").replace(" ", "").strip()


def _parse_valid_elevation(raw_val: str) -> Decimal | None:
    cleaned = _normalize_minus(raw_val)
    try:
        dec = _q2(Decimal(cleaned))
    except (InvalidOperation, ValueError):
        return None
    # Geotechnical excavation levels in Dubai/UAE realistically lie within [-60.00, +30.00] m
    if dec < Decimal("-60.00") or dec > Decimal("30.00"):
        return None
    return dec


@dataclass
class HybridLevelDetection:
    """Single spatially positioned excavation level reading from any extraction layer."""

    raw_elevation_m: Decimal
    raw_text: str
    source_tag: str
    x_ratio: float
    y_ratio: float
    detection_source: str
    confidence: ConfidenceLevel
    explicit_dmd: bool = False
    local_reference_m: Decimal | None = None


def _extract_lhs_local_elevation(cleaned: str, rhs_dmd: Decimal) -> Decimal | None:
    """Extract LHS local elevation (e.g. `-5.50` in `-5.50 = -0.97 DMD`) when distinct from RHS."""
    match = _EQUATION_LHS_ELEV_RE.search(cleaned)
    if not match:
        return None
    lhs_dec = _parse_valid_elevation(match.group("lhs").replace(",", "."))
    if lhs_dec is None:
        return None
    if abs(rhs_dmd - lhs_dec) < Decimal("0.01"):
        return None
    return lhs_dec


def _infer_pass2_consensus_offset(
    row_merged: list[tuple[str, float, float, str]],
    agreement_tol: Decimal = Decimal("0.05"),
    min_consistent_pairs: int = 2,
) -> Decimal | None:
    """Self-calibrate dominant `DMD - Local` offset from Pass 1 complete dual-datum equations."""
    diffs: list[Decimal] = []
    for txt, _x, _y, _src in row_merged:
        if "=" not in txt:
            continue
        parsed = parse_elevation_detections_from_string(
            text=txt,
            x_ratio=0.5,
            y_ratio=0.5,
            detection_source=DetectionSource.CAD_ENTITY.value,
        )
        for det in parsed:
            if det.explicit_dmd and det.local_reference_m is not None:
                diff = (det.raw_elevation_m - det.local_reference_m).quantize(
                    TWO_DP, rounding=ROUND_HALF_UP
                )
                if abs(diff) >= Decimal("0.05"):
                    diffs.append(diff)
    if len(diffs) < min_consistent_pairs:
        return None
    best_cluster: list[Decimal] = []
    for pivot in diffs:
        cluster = [d for d in diffs if abs(d - pivot) <= agreement_tol]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster
    if len(best_cluster) < min_consistent_pairs:
        return None
    best_cluster.sort()
    mid = len(best_cluster) // 2
    if len(best_cluster) % 2 == 1:
        return best_cluster[mid].quantize(TWO_DP, rounding=ROUND_HALF_UP)
    return ((best_cluster[mid - 1] + best_cluster[mid]) / Decimal("2")).quantize(
        TWO_DP, rounding=ROUND_HALF_UP
    )


def recombine_split_dual_datum_tokens(
    items: list[tuple[str, float, float, str]],
    max_dy: float = 0.025,
    max_dx: float = 0.065,
    max_dist: float = 0.048,
    row_max_dy: float = 0.012,
    row_step_dx: float = 0.055,
) -> list[tuple[str, float, float, str]]:
    """Recombine split CAD/PDF dual-datum text tokens in two universal, drawing-independent passes:

    - **Pass 1 (Same-Row Multi-Token Chaining):** Left-to-right assembly of adjacent tokens on
      the same horizontal row (`abs(dy) <= 0.012`, consecutive step `dx <= 0.055`) linked by
      connectors (`=`, `m=`, `==`, `:`) or trailing unit tokens (`DMD`, `m DMD`). Handles 2-, 3-,
      and 4-part CAD block attribute callouts like `["-5.50", "m=", "-0.97", "DMD"]` ->
      `"-5.50 m= -0.97 DMD"` AND `["-0.97", "DMD"]` -> `"-0.97 DMD"` without ever merging
      unrelated adjacent pit numbers or letting an LHS token steal a bare `"DMD"` unit.
    - **Pass 2 (2D Proximity / Stacked Split-Equation Pairing):** Merges vertically stacked or
      rotated pairs (`abs(dy) <= 0.025`, `abs(dx) <= 0.065`, `hypot <= 0.048`) where one token
      is a standalone signed decimal and the companion contains BOTH a numeric elevation AND
      `=` / `DMD`, recombining them at their geometric midpoint `(x, y)` while rejecting any
      pairing whose `RHS - LHS` deviates from the sheet's self-calibrated consensus offset by
      `> 0.05 m`.
    """
    if len(items) < 2:
        return list(items)

    # --- Pass 1: Same-Row Left-to-Right Connector & Unit Chaining ---
    cleaned_items: list[tuple[str, float, float, str]] = []
    for txt, x, y, src in items:
        clean = " ".join((txt or "").strip().split())
        if clean:
            cleaned_items.append((clean, float(x), float(y), src))
    if len(cleaned_items) < 2:
        return cleaned_items

    # Sort strictly by y-bands then x ascending so left-to-right row scanning is deterministic
    cleaned_items.sort(key=lambda it: (round(it[2] / max(row_max_dy, 1e-4)), it[1]))

    # Group into horizontal rows (each row has all items within `row_max_dy` of row anchor y)
    rows: list[list[tuple[str, float, float, str]]] = []
    for it in cleaned_items:
        placed = False
        for row in reversed(rows[-8:]):
            if abs(it[2] - row[0][2]) <= row_max_dy:
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])

    row_merged: list[tuple[str, float, float, str]] = []
    for row in rows:
        row.sort(key=lambda it: it[1])
        # Track active chain: (text, x_first, x_last, y_sum, count, src)
        cur_txt, cur_x0, cur_x1, cur_ysum, cur_n, cur_src = (
            row[0][0],
            row[0][1],
            row[0][1],
            row[0][2],
            1,
            row[0][3],
        )
        for nxt_txt, nxt_x, nxt_y, nxt_src in row[1:]:
            step_dx = nxt_x - cur_x1
            should_chain = False
            if -0.002 <= step_dx <= row_step_dx:
                nxt_is_conn = bool(_ROW_CONNECTOR_TOKEN_RE.match(nxt_txt))
                nxt_starts_conn = bool(_ROW_STARTS_WITH_CONNECTOR_RE.match(nxt_txt))
                nxt_is_unit = bool(_ROW_PURE_UNIT_TOKEN_RE.match(nxt_txt))
                cur_ends_conn = bool(_ROW_ENDS_WITH_CONNECTOR_OR_PREFIX_RE.search(cur_txt))
                cur_has_num = bool(_HAS_NUMBER_RE.search(cur_txt))
                nxt_has_num = bool(_HAS_NUMBER_RE.search(nxt_txt))

                if (
                    (cur_has_num and (nxt_is_conn or nxt_starts_conn))
                    or (cur_has_num and nxt_is_unit and "dmd" not in cur_txt.lower())
                    or (cur_ends_conn and nxt_has_num)
                ):
                    should_chain = True

            if should_chain:
                cur_txt = f"{cur_txt} {nxt_txt}"
                cur_x1 = max(cur_x1, nxt_x)
                cur_ysum += nxt_y
                cur_n += 1
            else:
                row_merged.append((cur_txt, (cur_x0 + cur_x1) * 0.5, cur_ysum / cur_n, cur_src))
                cur_txt, cur_x0, cur_x1, cur_ysum, cur_n, cur_src = (
                    nxt_txt,
                    nxt_x,
                    nxt_x,
                    nxt_y,
                    1,
                    nxt_src,
                )
        row_merged.append((cur_txt, (cur_x0 + cur_x1) * 0.5, cur_ysum / cur_n, cur_src))

    if len(row_merged) < 2:
        return row_merged

    # --- Pass 2: Offset-Consistent 2D Proximity / Stacked Split-Equation Pairing ---
    consensus_offset = _infer_pass2_consensus_offset(row_merged)
    ordered = sorted(row_merged, key=lambda it: (round(it[2], 3), it[1]))
    used = [False] * len(ordered)
    combined: list[tuple[str, float, float, str]] = []

    for i, (txt_a, xa, ya, src_a) in enumerate(ordered):
        if used[i]:
            continue
        can_be_lhs = (
            "=" not in txt_a
            and "dmd" not in txt_a.lower()
            and "d.m.d" not in txt_a.lower()
            and bool(_SPLIT_LHS_NUMERIC_RE.match(txt_a))
        )
        if can_be_lhs:
            lhs_val = _parse_valid_elevation(re.sub(r"\s*m\.?$", "", txt_a.strip(), flags=re.IGNORECASE))
            best_j = -1
            best_dist = float("inf")
            for j, (txt_b, xb, yb, _src_b) in enumerate(ordered):
                if j == i or used[j]:
                    continue
                dx = abs(xb - xa)
                dy = abs(yb - ya)
                if dy > max_dy or dx > max_dx:
                    continue
                dist = math.hypot(dx, dy)
                if dist > max_dist:
                    continue
                # Companion MUST carry an actual RHS numeric elevation + ('=' or 'DMD'),
                # never a bare unit string and never an already-complete LHS=RHS equation.
                if not _SPLIT_RHS_WITH_NUM_RE.search(txt_b):
                    continue
                if "=" in txt_b and not re.match(r"^(?:m\.?\s*)?=", txt_b, re.IGNORECASE):
                    continue
                if consensus_offset is not None and lhs_val is not None:
                    rhs_dets = parse_elevation_detections_from_string(
                        text=txt_b,
                        x_ratio=xb,
                        y_ratio=yb,
                        detection_source=DetectionSource.CAD_ENTITY.value,
                    )
                    if rhs_dets:
                        rhs_val = rhs_dets[0].raw_elevation_m
                        pair_diff = (rhs_val - lhs_val).quantize(TWO_DP, rounding=ROUND_HALF_UP)
                        if abs(pair_diff - consensus_offset) > Decimal("0.05"):
                            continue
                if dist < best_dist:
                    best_dist = dist
                    best_j = j

            if best_j >= 0:
                txt_b, xb, yb, _src_b = ordered[best_j]
                used[i] = True
                used[best_j] = True
                fused_text = (
                    f"{txt_a} {txt_b}"
                    if re.match(r"^(?:m\.?\s*)?=", txt_b, re.IGNORECASE)
                    else f"{txt_a} = {txt_b}"
                )
                combined.append((fused_text, (xa + xb) * 0.5, (ya + yb) * 0.5, src_a))
                continue

        used[i] = True
        combined.append((txt_a, xa, ya, src_a))

    return combined


def _get_rapid_ocr() -> Any:
    """Lazily initialize singleton RapidOCR ONNX engine."""
    global _RAPID_OCR_ENGINE, _RAPID_OCR_UNAVAILABLE
    if _RAPID_OCR_UNAVAILABLE:
        return None
    if _RAPID_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR_ENGINE = RapidOCR()
        except Exception:  # noqa: BLE001
            _RAPID_OCR_UNAVAILABLE = True
            return None
    return _RAPID_OCR_ENGINE


def parse_elevation_detections_from_string(
    text: str,
    x_ratio: float,
    y_ratio: float,
    detection_source: str,
    base_confidence: ConfidenceLevel = ConfidenceLevel.HIGH,
) -> list[HybridLevelDetection]:
    """Extract valid excavation elevation reading(s) from a single positioned text string."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned or _IGNORE_TEXT_RE.search(cleaned):
        return []

    found: list[HybridLevelDetection] = []
    clamped_x = min(max(float(x_ratio), 0.0), 1.0)
    clamped_y = min(max(float(y_ratio), 0.0), 1.0)

    # 0. Dual-datum equation format ("-7.92 = -3.39 DMD" or OCR "-7.56=-2.97MD", "-9.1=-4.59"):
    # Always extract the RHS DMD elevation once with explicit_dmd=True so offset is never double-added.
    eq_match = _EQUATION_RHS_NEG_RE.search(cleaned)
    if eq_match:
        val_str = "-" + eq_match.group("val").replace(",", ".")
        dec = _parse_valid_elevation(val_str)
        if dec is not None:
            local_ref = _extract_lhs_local_elevation(cleaned, dec)
            return [
                HybridLevelDetection(
                    raw_elevation_m=dec,
                    raw_text=cleaned[:120],
                    source_tag="Plot DMD Callout",
                    x_ratio=clamped_x,
                    y_ratio=clamped_y,
                    detection_source=detection_source,
                    confidence=base_confidence,
                    explicit_dmd=True,
                    local_reference_m=local_ref,
                )
            ]

    eq_dmd_match = _EQUATION_RHS_OCR_DMD_RE.search(cleaned)
    if eq_dmd_match:
        raw_num = eq_dmd_match.group("val").replace(",", ".")
        # In "LOCAL == 1.47MD" or "=4,19ND", "-" is frequently OCR'd as "="; infer negative below 0 DMD
        dec = _parse_valid_elevation("-" + raw_num)
        if dec is not None:
            local_ref = _extract_lhs_local_elevation(cleaned, dec)
            return [
                HybridLevelDetection(
                    raw_elevation_m=dec,
                    raw_text=cleaned[:120],
                    source_tag="Plot DMD Callout",
                    x_ratio=clamped_x,
                    y_ratio=clamped_y,
                    detection_source=detection_source,
                    confidence=base_confidence,
                    explicit_dmd=True,
                    local_reference_m=local_ref,
                )
            ]

    ocr_dmd_match = _OCR_DMD_SUFFIX_ELEV_RE.search(cleaned)
    if ocr_dmd_match:
        dec = _parse_valid_elevation(ocr_dmd_match.group("val"))
        if dec is not None:
            return [
                HybridLevelDetection(
                    raw_elevation_m=dec,
                    raw_text=cleaned[:120],
                    source_tag="Plot DMD Callout",
                    x_ratio=clamped_x,
                    y_ratio=clamped_y,
                    detection_source=detection_source,
                    confidence=base_confidence,
                    explicit_dmd=True,
                )
            ]

    # 1. Prefixed elevation callouts (e.g., "EL. -7.92", "BOT. OF EXC. -5.50", "Lift Pit -4.89m DMD")
    for match in _PREFIXED_ELEV_RE.finditer(cleaned):
        dec = _parse_valid_elevation(match.group("val"))
        if dec is None:
            continue
        unit_str = (match.group("unit") or "").lower()
        explicit_dmd = "dmd" in unit_str or "d.m.d" in unit_str
        prefix_clean = " ".join(match.group("prefix").strip().split())[:64]
        found.append(
            HybridLevelDetection(
                raw_elevation_m=dec,
                raw_text=cleaned[:120],
                source_tag=prefix_clean or "Plot Callout",
                x_ratio=clamped_x,
                y_ratio=clamped_y,
                detection_source=detection_source,
                confidence=base_confidence,
                explicit_dmd=explicit_dmd,
            )
        )

    if found:
        return found

    # 2. Explicit DMD elevation (e.g., "-0.97m DMD", "+1.20 M DMD")
    for match in _EXPLICIT_DMD_ELEV_RE.finditer(cleaned):
        dec = _parse_valid_elevation(match.group("val"))
        if dec is None:
            continue
        found.append(
            HybridLevelDetection(
                raw_elevation_m=dec,
                raw_text=cleaned[:120],
                source_tag="Plot DMD Callout",
                x_ratio=clamped_x,
                y_ratio=clamped_y,
                detection_source=detection_source,
                confidence=base_confidence,
                explicit_dmd=True,
            )
        )

    if found:
        return found

    # 3. Standalone negative elevation inside a plot box (e.g., "-1.25", "-4.65", "-5.50")
    for match in _STANDALONE_NEGATIVE_ELEV_RE.finditer(cleaned):
        dec = _parse_valid_elevation(match.group("val"))
        if dec is None or dec >= Decimal("0.00"):
            continue
        unit_str = (match.group("unit") or "").lower()
        explicit_dmd = "dmd" in unit_str or "d.m.d" in unit_str
        found.append(
            HybridLevelDetection(
                raw_elevation_m=dec,
                raw_text=cleaned[:120],
                source_tag="Plot Level Callout",
                x_ratio=clamped_x,
                y_ratio=clamped_y,
                detection_source=detection_source,
                confidence=base_confidence,
                explicit_dmd=explicit_dmd,
            )
        )

    return found


def extract_dxf_expanded_block_detections(
    cad_path: Path,
    crop_box: PlotCropBox | None = None,
) -> list[HybridLevelDetection]:
    """Read `TEXT`, `MTEXT`, and `ATTRIB` entities directly from a DXF (or converted DWG),
    expanding AutoCAD `INSERT` blocks via `virtual_entities()` into 1:1 WCS coordinates."""
    import ezdxf
    from ezdxf import bbox as ezdxf_bbox

    active_path = cad_path
    if cad_path.suffix.lower() == ".dwg":
        conv = convert_dwg_to_working_dxf(cad_path)
        if not conv.success or conv.working_dxf_path is None:
            return []
        active_path = conv.working_dxf_path
    elif cad_path.suffix.lower() != ".dxf":
        return []

    try:
        doc = ezdxf.readfile(str(active_path))
        msp = doc.modelspace()
    except Exception:  # noqa: BLE001
        return []

    raw_items: list[tuple[str, float, float]] = []
    for entity in iter_expanded_dxf_entities(msp):
        kind = entity.dxftype()
        if kind in {"TEXT", "ATTRIB"}:
            txt = str(entity.dxf.text or "").strip()
            ins = entity.dxf.insert
            if txt:
                raw_items.append((txt, float(ins.x), float(ins.y)))
        elif kind == "MTEXT":
            txt = entity.plain_text().replace("\n", " ").strip()
            ins = entity.dxf.insert
            if txt:
                raw_items.append((txt, float(ins.x), float(ins.y)))

    if not raw_items:
        return []

    ext = ezdxf_bbox.extents(msp, fast=True)
    if ext.has_data:
        min_x, max_x = float(ext.extmin.x), float(ext.extmax.x)
        min_y, max_y = float(ext.extmin.y), float(ext.extmax.y)
    else:
        min_x = min(it[1] for it in raw_items)
        max_x = max(it[1] for it in raw_items)
        min_y = min(it[2] for it in raw_items)
        max_y = max(it[2] for it in raw_items)

    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    active_crop = crop_box or PlotCropBox()
    c_span_x = max(active_crop.x_max - active_crop.x_min, 1e-6)
    c_span_y = max(active_crop.y_max - active_crop.y_min, 1e-6)

    norm_tokens: list[tuple[str, float, float, str]] = []
    for txt, wx, wy in raw_items:
        fx = (wx - min_x) / span_x
        fy = 1.0 - (wy - min_y) / span_y
        if not (active_crop.x_min <= fx <= active_crop.x_max and active_crop.y_min <= fy <= active_crop.y_max):
            continue
        nx = min(max((fx - active_crop.x_min) / c_span_x, 0.0), 1.0)
        ny = min(max((fy - active_crop.y_min) / c_span_y, 0.0), 1.0)
        norm_tokens.append((txt, nx, ny, active_path.name))

    fused_tokens = recombine_split_dual_datum_tokens(norm_tokens)
    detections: list[HybridLevelDetection] = []
    for txt, nx, ny, _src_name in fused_tokens:
        detections.extend(
            parse_elevation_detections_from_string(
                text=txt,
                x_ratio=nx,
                y_ratio=ny,
                detection_source=DetectionSource.CAD_ENTITY.value,
                base_confidence=ConfidenceLevel.HIGH,
            )
        )
    return detections


@dataclass(frozen=True)
class DxfPointerVector:
    """Normalized `[0..1]` cropped-plot pointer vector from a CAD LEADER, MLEADER, or pointer LINE."""

    tail_x: float
    tail_y: float
    tip_x: float
    tip_y: float
    source_kind: str  # "LEADER" | "MLEADER" | "POINTER_LINE"
    directed: bool = True


# Universal annotation/tag/callout layer pattern for standalone pointer LINE / 2-vertex LWPOLYLINE
_POINTER_LAYER_RE = re.compile(
    r"(?:^0$|tag|lvl|level|text|txt|anno|lead|callout|dim|note|label)",
    re.IGNORECASE,
)


def extract_dxf_pointer_vectors(
    cad_path: Path | None,
    crop_box: PlotCropBox | None = None,
) -> list[DxfPointerVector]:
    """Extract CAD `LEADER`, `MLEADER`, and annotation pointer `LINE`/`LWPOLYLINE` vectors
    in normalized `[0..1]` cropped-plot space (including expanded `INSERT` blocks).

    - `LEADER`: `vertices[0]` is arrowhead tip, `vertices[-1]` is callout tail (`directed=True`).
    - `MLEADER` / `MULTILEADER`: leader line `vertices[0]` is tip, `last_leader_point` (or landing) is tail (`directed=True`).
    - Standalone `LINE` / 2-vertex `LWPOLYLINE` on annotation/tag/callout/0 layers with
      normalized length in `[0.008, 0.14]` (`directed=False`, resolved by anchor proximity).
    """
    if cad_path is None or not cad_path.exists():
        return []

    import ezdxf
    from ezdxf import bbox as ezdxf_bbox

    active_path = cad_path
    if cad_path.suffix.lower() == ".dwg":
        conv = convert_dwg_to_working_dxf(cad_path)
        if not conv.success or conv.working_dxf_path is None:
            return []
        active_path = conv.working_dxf_path
    elif cad_path.suffix.lower() != ".dxf":
        return []

    try:
        doc = ezdxf.readfile(str(active_path))
        msp = doc.modelspace()
    except Exception:  # noqa: BLE001
        return []

    ext = ezdxf_bbox.extents(msp, fast=True)
    if not ext.has_data:
        return []

    min_x, max_x = float(ext.extmin.x), float(ext.extmax.x)
    min_y, max_y = float(ext.extmin.y), float(ext.extmax.y)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    active_crop = crop_box or PlotCropBox()
    c_span_x = max(active_crop.x_max - active_crop.x_min, 1e-6)
    c_span_y = max(active_crop.y_max - active_crop.y_min, 1e-6)

    def _world_to_crop_norm(wx: float, wy: float) -> tuple[float, float]:
        fx = (wx - min_x) / span_x
        fy = 1.0 - (wy - min_y) / span_y
        return (
            (fx - active_crop.x_min) / c_span_x,
            (fy - active_crop.y_min) / c_span_y,
        )

    def _in_extended_viewport(x: float, y: float) -> bool:
        return -0.10 <= x <= 1.10 and -0.10 <= y <= 1.10

    pointers: list[DxfPointerVector] = []
    for entity in iter_expanded_dxf_entities(msp):
        kind = entity.dxftype()
        if kind == "LEADER":
            try:
                verts = [(float(v[0]), float(v[1])) for v in entity.vertices]
            except Exception:  # noqa: BLE001
                continue
            if len(verts) < 2:
                continue
            tip_x, tip_y = _world_to_crop_norm(verts[0][0], verts[0][1])
            tail_x, tail_y = _world_to_crop_norm(verts[-1][0], verts[-1][1])
            if not (_in_extended_viewport(tip_x, tip_y) or _in_extended_viewport(tail_x, tail_y)):
                continue
            seg_len = math.hypot(tip_x - tail_x, tip_y - tail_y)
            if 0.006 <= seg_len <= 0.25:
                pointers.append(
                    DxfPointerVector(
                        tail_x=tail_x,
                        tail_y=tail_y,
                        tip_x=tip_x,
                        tip_y=tip_y,
                        source_kind="LEADER",
                        directed=True,
                    )
                )
        elif kind in {"MLEADER", "MULTILEADER"}:
            ctx = getattr(entity, "context", None)
            if ctx is None or not hasattr(ctx, "leaders"):
                continue
            # Optional fallback text/block landing point if leader line has only 1 vertex
            fallback_landing: tuple[float, float] | None = None
            mtext_ctx = getattr(ctx, "mtext", None)
            if mtext_ctx is not None and getattr(mtext_ctx, "insert", None) is not None:
                ins = mtext_ctx.insert
                fallback_landing = (float(ins[0]), float(ins[1]))
            elif getattr(ctx, "block", None) is not None and getattr(ctx.block, "base_point", None) is not None:
                bp = ctx.block.base_point
                fallback_landing = (float(bp[0]), float(bp[1]))

            for ld in getattr(ctx, "leaders", []):
                last_pt = getattr(ld, "last_leader_point", None)
                tail_w = (float(last_pt[0]), float(last_pt[1])) if last_pt is not None else fallback_landing
                for ln in getattr(ld, "lines", []):
                    raw_vs = list(getattr(ln, "vertices", []))
                    if not raw_vs:
                        continue
                    tip_w = (float(raw_vs[0][0]), float(raw_vs[0][1]))
                    eff_tail_w = tail_w if tail_w is not None else (
                        (float(raw_vs[-1][0]), float(raw_vs[-1][1])) if len(raw_vs) >= 2 else None
                    )
                    if eff_tail_w is None:
                        continue
                    tip_x, tip_y = _world_to_crop_norm(tip_w[0], tip_w[1])
                    tail_x, tail_y = _world_to_crop_norm(eff_tail_w[0], eff_tail_w[1])
                    if not (_in_extended_viewport(tip_x, tip_y) or _in_extended_viewport(tail_x, tail_y)):
                        continue
                    seg_len = math.hypot(tip_x - tail_x, tip_y - tail_y)
                    if 0.006 <= seg_len <= 0.25:
                        pointers.append(
                            DxfPointerVector(
                                tail_x=tail_x,
                                tail_y=tail_y,
                                tip_x=tip_x,
                                tip_y=tip_y,
                                source_kind="MLEADER",
                                directed=True,
                            )
                        )
        elif kind == "LINE":
            layer = str(getattr(entity.dxf, "layer", "0") or "0").strip()
            if not _POINTER_LAYER_RE.search(layer):
                continue
            x1, y1 = _world_to_crop_norm(float(entity.dxf.start.x), float(entity.dxf.start.y))
            x2, y2 = _world_to_crop_norm(float(entity.dxf.end.x), float(entity.dxf.end.y))
            if not (_in_extended_viewport(x1, y1) or _in_extended_viewport(x2, y2)):
                continue
            seg_len = math.hypot(x2 - x1, y2 - y1)
            if 0.008 <= seg_len <= 0.14:
                pointers.append(
                    DxfPointerVector(
                        tail_x=x1,
                        tail_y=y1,
                        tip_x=x2,
                        tip_y=y2,
                        source_kind="POINTER_LINE",
                        directed=False,
                    )
                )
        elif kind == "LWPOLYLINE":
            layer = str(getattr(entity.dxf, "layer", "0") or "0").strip()
            if not _POINTER_LAYER_RE.search(layer) or bool(getattr(entity, "closed", False)):
                continue
            pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            if not (2 <= len(pts) <= 4):
                continue
            norm_pts = [_world_to_crop_norm(px, py) for px, py in pts]
            x1, y1 = norm_pts[0]
            x2, y2 = norm_pts[-1]
            if not (_in_extended_viewport(x1, y1) or _in_extended_viewport(x2, y2)):
                continue
            chord_len = math.hypot(x2 - x1, y2 - y1)
            if chord_len < 0.006:
                continue
            total_path_len = sum(
                math.hypot(
                    norm_pts[i + 1][0] - norm_pts[i][0],
                    norm_pts[i + 1][1] - norm_pts[i][1],
                )
                for i in range(len(norm_pts) - 1)
            )
            if 0.008 <= total_path_len <= 0.22:
                pointers.append(
                    DxfPointerVector(
                        tail_x=x1,
                        tail_y=y1,
                        tip_x=x2,
                        tip_y=y2,
                        source_kind="POINTER_LINE",
                        directed=False,
                    )
                )

    return pointers


def extract_layer1_cad_and_pdf_detections(
    content: DrawingDocumentContent,
    cad_path: Path | None = None,
    crop_box: PlotCropBox | None = None,
) -> list[HybridLevelDetection]:
    """Layer 1: Extract positioned excavation callouts from DXF/CAD entities (including INSERT blocks) & PDF spans."""
    raw_span_tokens = [
        (span.text, span.center.x, span.center.y, span.source_file) for span in content.spans
    ]
    fused_span_tokens = recombine_split_dual_datum_tokens(raw_span_tokens)
    detections: list[HybridLevelDetection] = []
    for txt, nx, ny, src_file in fused_span_tokens:
        is_cad = src_file.lower().endswith((".dxf", ".dwg"))
        source = DetectionSource.CAD_ENTITY.value if is_cad else DetectionSource.PDF_TEXT.value
        detections.extend(
            parse_elevation_detections_from_string(
                text=txt,
                x_ratio=nx,
                y_ratio=ny,
                detection_source=source,
                base_confidence=ConfidenceLevel.HIGH,
            )
        )
    if cad_path is not None and cad_path.exists() and cad_path.suffix.lower() in {".dxf", ".dwg"}:
        cad_block_hits = extract_dxf_expanded_block_detections(cad_path, crop_box=crop_box)
        if cad_block_hits:
            detections = merge_and_deduplicate_detections(
                [*detections, *cad_block_hits],
                distance_threshold=0.010,
            )
    return detections


def _build_overlapping_tiles(
    img_w: int,
    img_h: int,
    overlap_ratio: float = 0.15,
) -> list[tuple[str, float, float, float, float]]:
    """Build full overview + overlapping 2x2 tile grid (`15%` overlap) in normalized [0..1] coords."""
    half_plus = min(0.5 + overlap_ratio * 0.5, 0.70)
    half_minus = max(0.5 - overlap_ratio * 0.5, 0.30)
    tiles: list[tuple[str, float, float, float, float]] = [
        ("overview", 0.0, 0.0, 1.0, 1.0),
        ("tile_tl", 0.0, 0.0, half_plus, half_plus),
        ("tile_tr", half_minus, 0.0, 1.0, half_plus),
        ("tile_bl", 0.0, half_minus, half_plus, 1.0),
        ("tile_br", half_minus, half_minus, 1.0, 1.0),
    ]
    return tiles


def _run_gemini_vision_on_tile(
    tile_png_bytes: bytes,
    tile_bounds: tuple[float, float, float, float],
    api_key: str,
) -> list[HybridLevelDetection]:
    """Invoke Gemini Multimodal Vision API with strict JSON schema on a single tile."""
    tx0, ty0, tx1, ty1 = tile_bounds
    b64_img = base64.b64encode(tile_png_bytes).decode("ascii")
    model = get_settings().vision_model
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    prompt = (
        "You are a Geotechnical Engineer reading an AutoCAD shoring/excavation plot tile. "
        "Extract ONLY excavation elevation callouts inside plot zones/pits (e.g., -0.97, -1.50, "
        "-4.89, EL. -7.92, BOT. OF EXC. -5.50, FFL, SSL). "
        "IGNORE gridlines, wall/bay dimension lengths (e.g., 12.50m, 500mm), and section cut tags (A-A). "
        "Return exact normalized (x_ratio, y_ratio) in [0.0, 1.0] within this tile."
    )

    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "levels": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "value": {"type": "STRING"},
                                "raw_text": {"type": "STRING"},
                                "unit_or_datum": {"type": "STRING"},
                                "source_type": {"type": "STRING"},
                                "x_ratio": {"type": "NUMBER"},
                                "y_ratio": {"type": "NUMBER"},
                                "confidence": {"type": "STRING"},
                            },
                            "required": ["value", "raw_text", "x_ratio", "y_ratio"],
                        },
                    }
                },
                "required": ["levels"],
            },
        },
    }

    try:
        # Pass API key strictly via HTTP header (never URL query params) to avoid log/trace leakage.
        resp = httpx.post(
            endpoint,
            headers={"x-goog-api-key": api_key},
            json=body,
            timeout=25.0,
        )
        if resp.status_code != 200:
            return []
        payload = resp.json()
        text_out = payload["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text_out)
    except Exception:  # noqa: BLE001
        return []

    results: list[HybridLevelDetection] = []
    for item in parsed.get("levels", []):
        dec = _parse_valid_elevation(str(item.get("value", "")))
        if dec is None:
            continue
        raw_text = str(item.get("raw_text", str(dec))).strip()
        if _IGNORE_TEXT_RE.search(raw_text):
            continue
        lx = min(max(float(item.get("x_ratio", 0.5)), 0.0), 1.0)
        ly = min(max(float(item.get("y_ratio", 0.5)), 0.0), 1.0)
        gx = tx0 + lx * (tx1 - tx0)
        gy = ty0 + ly * (ty1 - ty0)
        unit_hint = str(item.get("unit_or_datum", "")).lower()
        explicit_dmd = "dmd" in unit_hint or "dmd" in raw_text.lower()
        conf_str = str(item.get("confidence", "MEDIUM")).upper()
        conf = (
            ConfidenceLevel(conf_str)
            if conf_str in {"HIGH", "MEDIUM", "LOW"}
            else ConfidenceLevel.MEDIUM
        )
        results.append(
            HybridLevelDetection(
                raw_elevation_m=dec,
                raw_text=raw_text[:120],
                source_tag=str(item.get("source_type", "Vision Plot Callout"))[:64],
                x_ratio=min(max(gx, 0.0), 1.0),
                y_ratio=min(max(gy, 0.0), 1.0),
                detection_source=DetectionSource.VISION_TILE.value,
                confidence=conf,
                explicit_dmd=explicit_dmd,
            )
        )
    return results


def _run_rapidocr_on_array(
    tile_bgr: np.ndarray,
    tile_bounds: tuple[float, float, float, float],
    rotated_90_cw: bool = False,
) -> list[HybridLevelDetection]:
    """Run offline RapidOCR on a BGR tile array (0° or 90° CW) and map centroids to [0..1]."""
    ocr = _get_rapid_ocr()
    if ocr is None or tile_bgr is None or tile_bgr.size == 0:
        return []

    orig_h, orig_w = tile_bgr.shape[:2]
    if orig_w < 16 or orig_h < 16:
        return []

    work_img = cv2.rotate(tile_bgr, cv2.ROTATE_90_CLOCKWISE) if rotated_90_cw else tile_bgr
    work_h, work_w = work_img.shape[:2]

    try:
        ocr_result, _ = ocr(work_img)
    except Exception:  # noqa: BLE001
        return []

    if not ocr_result:
        return []

    tx0, ty0, tx1, ty1 = tile_bounds
    detections: list[HybridLevelDetection] = []
    for entry in ocr_result:
        if not entry or len(entry) < 3:
            continue
        box_pts, text_str, score_raw = entry[0], str(entry[1] or ""), entry[2]
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.75

        if score < 0.50 or not box_pts:
            continue

        cx_work = sum(float(p[0]) for p in box_pts) / len(box_pts)
        cy_work = sum(float(p[1]) for p in box_pts) / len(box_pts)

        if rotated_90_cw:
            # Inverse of 90° clockwise rotation:
            # (x_rot, y_rot) = (orig_h - 1 - y_orig, x_orig)
            # => x_orig = y_rot, y_orig = orig_h - 1 - x_rot
            cx_orig = cy_work
            cy_orig = max(0.0, float(orig_h - 1) - cx_work)
        else:
            cx_orig = cx_work
            cy_orig = cy_work

        lx = min(max(cx_orig / max(float(orig_w), 1.0), 0.0), 1.0)
        ly = min(max(cy_orig / max(float(orig_h), 1.0), 0.0), 1.0)
        gx = tx0 + lx * (tx1 - tx0)
        gy = ty0 + ly * (ty1 - ty0)

        conf = (
            ConfidenceLevel.HIGH
            if score >= 0.86
            else ConfidenceLevel.MEDIUM
            if score >= 0.65
            else ConfidenceLevel.LOW
        )
        detections.extend(
            parse_elevation_detections_from_string(
                text=text_str,
                x_ratio=gx,
                y_ratio=gy,
                detection_source=DetectionSource.OCR_TILE.value,
                base_confidence=conf,
            )
        )

    return detections


def extract_layer2_tile_vision_and_ocr(
    plot_image_path: Path | None,
    enable_rotated_pass: bool = True,
) -> list[HybridLevelDetection]:
    """Layer 2: Overlapping 2x2 tile (+ overview) Vision API / Multi-Angle RapidOCR scan."""
    if plot_image_path is None or not plot_image_path.exists():
        return []

    full_bgr = cv2.imread(str(plot_image_path), cv2.IMREAD_COLOR)
    if full_bgr is None or full_bgr.size == 0:
        return []

    img_h, img_w = full_bgr.shape[:2]
    tiles = _build_overlapping_tiles(img_w, img_h, overlap_ratio=0.15)
    gemini_key = get_settings().get_gemini_api_key()

    detections: list[HybridLevelDetection] = []
    for tile_name, tx0, ty0, tx1, ty1 in tiles:
        px0 = max(0, int(round(tx0 * img_w)))
        py0 = max(0, int(round(ty0 * img_h)))
        px1 = min(img_w, int(round(tx1 * img_w)))
        py1 = min(img_h, int(round(ty1 * img_h)))
        tile_bgr = full_bgr[py0:py1, px0:px1]
        if tile_bgr.size == 0:
            continue

        # Prefer Multimodal Vision API on zoomed 2x2 tiles if GEMINI_API_KEY is configured
        if gemini_key and tile_name != "overview":
            ok, encoded = cv2.imencode(".png", tile_bgr)
            if ok:
                vision_hits = _run_gemini_vision_on_tile(
                    tile_png_bytes=encoded.tobytes(),
                    tile_bounds=(tx0, ty0, tx1, ty1),
                    api_key=gemini_key,
                )
                if vision_hits:
                    detections.extend(vision_hits)
                    continue

        # Offline deterministic RapidOCR pass (0° + optional 90° CW for rotated CAD labels)
        detections.extend(
            _run_rapidocr_on_array(tile_bgr, (tx0, ty0, tx1, ty1), rotated_90_cw=False)
        )
        if enable_rotated_pass and tile_name != "overview":
            detections.extend(
                _run_rapidocr_on_array(tile_bgr, (tx0, ty0, tx1, ty1), rotated_90_cw=True)
            )

    return detections


def merge_and_deduplicate_detections(
    detections: list[HybridLevelDetection],
    distance_threshold: float = SPATIAL_DEDUPE_THRESHOLD,
) -> list[HybridLevelDetection]:
    """Layer 3: Spatially merge detections within `2.5%` Euclidean distance, keeping best source."""
    if not detections:
        return []

    # Sort highest source priority & highest confidence first so best reading wins every cluster
    ranked = sorted(
        detections,
        key=lambda d: (
            _SOURCE_PRIORITY.get(d.detection_source, 0),
            _CONFIDENCE_PRIORITY.get(d.confidence, 0),
            1 if d.explicit_dmd else 0,
            1 if d.local_reference_m is not None else 0,
        ),
        reverse=True,
    )

    merged: list[HybridLevelDetection] = []
    for candidate in ranked:
        duplicate_found = False
        for existing in merged:
            dist = math.hypot(
                candidate.x_ratio - existing.x_ratio,
                candidate.y_ratio - existing.y_ratio,
            )
            if dist <= distance_threshold:
                # Merge if same/near-identical value or overlapping exact OCR/text box
                if abs(candidate.raw_elevation_m - existing.raw_elevation_m) <= Decimal("0.05"):
                    if existing.local_reference_m is None and candidate.local_reference_m is not None:
                        existing.local_reference_m = candidate.local_reference_m
                    duplicate_found = True
                    break
        if not duplicate_found:
            merged.append(candidate)

    return merged


def run_hybrid_level_extraction(
    content: DrawingDocumentContent,
    plot_image_path: Path | None,
    skip_tile_ocr: bool = False,
) -> list[HybridLevelDetection]:
    """Execute Layers 1 -> 2 -> 3 hybrid extraction and return spatially deduplicated pins."""
    layer1 = extract_layer1_cad_and_pdf_detections(content)

    # Run Layer 2 overlapping tile Vision/OCR when:
    # - GEMINI_API_KEY is configured (Multimodal Vision), OR
    # - Layer 1 found zero selectable CAD/PDF callouts (SHX vector strokes / scanned raster)
    should_run_layer2 = (
        not skip_tile_ocr
        and plot_image_path is not None
        and plot_image_path.exists()
        and (bool(get_settings().get_gemini_api_key()) or len(layer1) == 0)
    )

    layer2: list[HybridLevelDetection] = []
    if should_run_layer2:
        layer2 = extract_layer2_tile_vision_and_ocr(
            plot_image_path=plot_image_path,
            enable_rotated_pass=True,
        )

    return merge_and_deduplicate_detections([*layer1, *layer2])

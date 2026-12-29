"""Strategy-Pattern 3-Condition Drawing Extraction Router.

Reads uploaded PDF/DXF drawings, builds a unified positioned text representation,
auto-detects or routes to the requested `BaseExtractionStrategy` (Condition 1, 2, or 3),
and returns structured level callouts and warnings.
"""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import ezdxf
from ezdxf import bbox as ezdxf_bbox
import pymupdf

from app.domains.drawing_extraction.base import (
    BaseExtractionStrategy,
    DrawingDocumentContent,
    ExtractedCallout,
    RawTextSpan,
    StrategyExtractionOutput,
    detect_drawing_scale,
)
from app.domains.drawing_extraction.condition1_box_grouper import (
    Condition1BoxGroupingResult,
    run_condition1_box_first_pipeline,
)
from app.domains.drawing_extraction.condition1_legend_matcher import (
    run_condition1_legend_swatch_pipeline,
)
from app.domains.drawing_extraction.condition2_pile_extractor import (
    Condition2ExtractionResult,
    run_condition2_pile_extraction,
)
from app.domains.drawing_extraction.datum_resolver import (
    apply_datum_offset,
    resolve_sheet_datum,
)
from app.domains.drawing_extraction.direct_level_parser import DirectExcavationStrategy
from app.domains.drawing_extraction.dwg_converter import (
    convert_dwg_to_working_dxf,
    iter_expanded_dxf_entities,
)
from app.domains.drawing_extraction.dwg_handler import (
    DWG_FALLBACK_NOTICE,
    extract_readonly_dwg_text_callouts,
)
from app.domains.drawing_extraction.foundation_parser import FoundationLayoutStrategy
from app.domains.drawing_extraction.hybrid_level_extractor import (
    SPATIAL_DEDUPE_THRESHOLD,
    run_hybrid_level_extraction,
)
from app.domains.drawing_extraction.pile_level_parser import PileLayoutStrategy
from app.domains.drawing_extraction.sheet_layout_isolator import map_point_to_crop_frame
from app.schemas.canonical import (
    Condition1SubMode,
    ConfidenceLevel,
    DatumStatus,
    DetectionSource,
    DrawingExtractionMode,
    EXTRACTION_CONDITION_TO_MODE,
    NormalizedPoint,
    PlotCropBox,
    SiteDatumMode,
    SiteParametersConfig,
)


def _extract_pdf_spans_and_text(pdf_path: Path) -> tuple[str, list[RawTextSpan]]:
    """Extract normalized positioned text spans and line text from a PDF via PyMuPDF."""
    spans: list[RawTextSpan] = []
    text_parts: list[str] = []

    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc):
            width = max(float(page.rect.width), 1.0)
            height = max(float(page.rect.height), 1.0)
            text_parts.append(page.get_text("text"))

            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_spans = line.get("spans", [])
                    line_text = " ".join(
                        str(s.get("text", "")).strip()
                        for s in line_spans
                        if str(s.get("text", "")).strip()
                    ).strip()
                    if not line_text:
                        continue
                    bbox = line.get("bbox")
                    if bbox and len(bbox) == 4:
                        cx = min(max(((bbox[0] + bbox[2]) * 0.5) / width, 0.0), 1.0)
                        cy = min(max(((bbox[1] + bbox[3]) * 0.5) / height, 0.0), 1.0)
                        spans.append(
                            RawTextSpan(
                                text=line_text,
                                center=NormalizedPoint(x=cx, y=cy),
                                page_index=page_idx,
                                source_file=pdf_path.name,
                            )
                        )

    return "\n".join(text_parts), spans


def _extract_dxf_spans_and_text(dxf_path: Path) -> tuple[str, list[RawTextSpan]]:
    """Extract TEXT, MTEXT, and block ATTRIB entities from a DXF using `ezdxf` (1:1 WCS)."""
    raw_entities: list[tuple[str, float, float]] = []
    wcs_bounds: tuple[float, float, float, float] | None = None

    try:
        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()
        ext = ezdxf_bbox.extents(msp, fast=True)
        if ext.has_data:
            wcs_bounds = (
                float(ext.extmin.x),
                float(ext.extmax.x),
                float(ext.extmin.y),
                float(ext.extmax.y),
            )
        for entity in iter_expanded_dxf_entities(msp):
            kind = entity.dxftype()
            if kind in {"TEXT", "ATTRIB"}:
                txt = str(entity.dxf.text or "").strip()
                ins = entity.dxf.insert
                if txt:
                    raw_entities.append((txt, float(ins.x), float(ins.y)))
            elif kind == "MTEXT":
                txt = entity.plain_text().replace("\n", " ").strip()
                ins = entity.dxf.insert
                if txt:
                    raw_entities.append((txt, float(ins.x), float(ins.y)))
    except Exception:  # noqa: BLE001
        raw_entities = []

    # Fallback ASCII scanner if DXF uses non-standard formatting
    if not raw_entities:
        try:
            lines = dxf_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return "", []
        idx = 0
        total = len(lines)
        while idx + 1 < total:
            code = lines[idx].strip()
            val = lines[idx + 1].strip()
            if code == "0" and val.upper() in {"TEXT", "MTEXT"}:
                idx += 2
                text_val = ""
                x_val = 0.0
                y_val = 0.0
                while idx + 1 < total:
                    c = lines[idx].strip()
                    v = lines[idx + 1].strip()
                    if c == "0":
                        break
                    if c == "1":
                        text_val += v
                    elif c == "10":
                        try:
                            x_val = float(v)
                        except ValueError:
                            pass
                    elif c == "20":
                        try:
                            y_val = float(v)
                        except ValueError:
                            pass
                    idx += 2
                cleaned = text_val.replace("\\P", " ").strip()
                if cleaned:
                    raw_entities.append((cleaned, x_val, y_val))
            else:
                idx += 2

    if not raw_entities:
        return "", []

    if wcs_bounds is not None:
        min_x, max_x, min_y, max_y = wcs_bounds
    else:
        min_x = min(e[1] for e in raw_entities)
        max_x = max(e[1] for e in raw_entities)
        min_y = min(e[2] for e in raw_entities)
        max_y = max(e[2] for e in raw_entities)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)

    spans: list[RawTextSpan] = []
    text_lines: list[str] = []
    for text_val, x_val, y_val in raw_entities:
        text_lines.append(text_val)
        nx = min(max((x_val - min_x) / span_x, 0.0), 1.0)
        ny = min(max(1.0 - (y_val - min_y) / span_y, 0.0), 1.0)
        spans.append(
            RawTextSpan(
                text=text_val,
                center=NormalizedPoint(x=nx, y=ny),
                page_index=0,
                source_file=dxf_path.name,
            )
        )

    return "\n".join(text_lines), spans


def _extract_readonly_dwg_spans_and_text(dwg_path: Path) -> tuple[str, list[RawTextSpan]]:
    """Read-only fallback text extraction directly from an untouched `.dwg` binary."""
    callouts = extract_readonly_dwg_text_callouts(dwg_path)
    if not callouts:
        return "", []
    spans: list[RawTextSpan] = []
    count = len(callouts)
    for idx, line in enumerate(callouts):
        ny = min(max(0.15 + (0.7 * idx / max(count, 1)), 0.1), 0.9)
        spans.append(
            RawTextSpan(
                text=line,
                center=NormalizedPoint(x=0.5, y=ny),
                page_index=0,
                source_file=dwg_path.name,
            )
        )
    return "\n".join(callouts), spans


def _is_full_sheet_crop(crop: PlotCropBox | None) -> bool:
    if crop is None:
        return True
    return (
        crop.x_min <= 0.001
        and crop.y_min <= 0.001
        and crop.x_max >= 0.999
        and crop.y_max >= 0.999
    )


def load_drawing_documents(
    file_paths: list[Path],
    primary_crop_box: PlotCropBox | None = None,
    sheet_notes_text: str | None = None,
) -> tuple[DrawingDocumentContent, bool]:
    """Ingest PDF/DXF/DWG drawing files into unified content; returns (content, used_dwg_fallback).

    When `primary_crop_box` is narrower than the full sheet (e.g., Main Plot Plan isolated from
    section cuts and right-side title strip), spans on the primary drawing are filtered and
    remapped 1:1 into cropped `[0..1]` coordinates so callout anchors match `plot_base.png`.
    """
    all_texts: list[str] = []
    all_spans: list[RawTextSpan] = []
    filenames: list[str] = []
    used_dwg_fallback = False
    apply_crop = not _is_full_sheet_crop(primary_crop_box)

    for idx, path in enumerate(file_paths):
        if not path.exists():
            continue
        filenames.append(path.name)
        ext = path.suffix.lower()
        if ext == ".pdf":
            text, spans = _extract_pdf_spans_and_text(path)
        elif ext == ".dxf":
            text, spans = _extract_dxf_spans_and_text(path)
        elif ext == ".dwg":
            conv = convert_dwg_to_working_dxf(path)
            if conv.success and conv.working_dxf_path is not None:
                text, spans = _extract_dxf_spans_and_text(conv.working_dxf_path)
            else:
                used_dwg_fallback = True
                text, spans = _extract_readonly_dwg_spans_and_text(path)
        else:
            continue

        if idx == 0 and apply_crop and primary_crop_box is not None and ext != ".dwg":
            cropped_spans: list[RawTextSpan] = []
            for sp in spans:
                mapped = map_point_to_crop_frame(sp.center, primary_crop_box)
                if mapped is not None:
                    cropped_spans.append(
                        RawTextSpan(
                            text=sp.text,
                            center=mapped,
                            page_index=sp.page_index,
                            source_file=sp.source_file,
                        )
                    )
            spans = cropped_spans
            # Keep cropped plot text + extracted sheet notes (for datum rules) without section clutter
            cropped_lines = [s.text for s in cropped_spans]
            if sheet_notes_text:
                cropped_lines.append(sheet_notes_text)
            text = "\n".join(cropped_lines) if cropped_lines else text

        all_texts.append(text)
        all_spans.extend(spans)

    combined = "\n".join(all_texts)
    scale, is_explicit = detect_drawing_scale(combined)
    return (
        DrawingDocumentContent(
            full_text=combined,
            spans=all_spans,
            source_filenames=filenames,
            drawing_scale=scale,
            scale_explicit=is_explicit,
            sheet_notes_text=sheet_notes_text,
        ),
        used_dwg_fallback,
    )


class DrawingExtractionRouter:
    """OCP Strategy Router dispatching drawing extraction across Conditions 1, 2, and 3."""

    def __init__(self, strategies: list[BaseExtractionStrategy] | None = None) -> None:
        registered = strategies or [
            DirectExcavationStrategy(),
            PileLayoutStrategy(),
            FoundationLayoutStrategy(),
        ]
        self._strategies: dict[DrawingExtractionMode, BaseExtractionStrategy] = {
            strategy.mode: strategy for strategy in registered
        }

    def select_strategy(
        self,
        content: DrawingDocumentContent,
        requested_mode: DrawingExtractionMode,
    ) -> tuple[BaseExtractionStrategy, list[str]]:
        """Resolve concrete extraction strategy from user selection or AUTO_DETECT scoring."""
        notes: list[str] = []
        if requested_mode != DrawingExtractionMode.AUTO_DETECT:
            strategy = self._strategies[requested_mode]
            return strategy, notes

        scored = [
            (strategy.score_document(content), strategy)
            for strategy in self._strategies.values()
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        best_score, best_strategy = scored[0]
        if best_score == 0:
            notes.append(
                "AUTO_DETECT found low keyword signal across drawing types; defaulted to "
                "Condition 1 (Direct Excavation Levels). Please verify levels in Stage 3."
            )
            return self._strategies[DrawingExtractionMode.DIRECT_EXCAVATION], notes

        return best_strategy, notes

    def extract_from_content(
        self,
        content: DrawingDocumentContent,
        requested_mode: DrawingExtractionMode = DrawingExtractionMode.AUTO_DETECT,
    ) -> StrategyExtractionOutput:
        """Run the selected strategy against pre-parsed DrawingDocumentContent."""
        strategy, routing_notes = self.select_strategy(content, requested_mode)
        output = strategy.extract(content)
        output.warnings = [*routing_notes, *output.warnings]
        if not content.scale_explicit:
            output.warnings.append(
                f"Drawing scale was not explicitly printed on sheet; assumed 1:{content.drawing_scale} "
                "for initial zone area calculation."
            )
        return output

    def extract_from_files(
        self,
        file_paths: list[Path],
        requested_mode: DrawingExtractionMode = DrawingExtractionMode.AUTO_DETECT,
        primary_crop_box: PlotCropBox | None = None,
        sheet_notes_text: str | None = None,
        plot_image_path: Path | None = None,
        skip_tile_ocr: bool = False,
        site_parameters: SiteParametersConfig | None = None,
    ) -> tuple[StrategyExtractionOutput, DrawingDocumentContent]:
        """Load drawing files, execute pre-configured/3-condition + Hybrid extraction, and resolve datum."""
        content, used_dwg_fallback = load_drawing_documents(
            file_paths,
            primary_crop_box=primary_crop_box,
            sheet_notes_text=sheet_notes_text,
        )
        effective_mode = requested_mode
        if site_parameters is not None:
            effective_mode = EXTRACTION_CONDITION_TO_MODE[site_parameters.extraction_condition]
            content.default_pile_cap_depth_m = site_parameters.default_pile_cap_depth_m
            content.default_pcc_thickness_m = site_parameters.default_pcc_thickness_m

        output = self.extract_from_content(content, requested_mode=effective_mode)

        # Tag CAD provenance on strategy callouts when primary source is DXF
        primary_is_cad = bool(file_paths) and file_paths[0].suffix.lower() in {".dxf", ".dwg"}
        for callout in output.callouts:
            if callout.raw_elevation_m is None and callout.excavation_level_dmd is not None:
                callout.raw_elevation_m = callout.excavation_level_dmd
            if primary_is_cad and callout.detection_source == DetectionSource.PDF_TEXT.value:
                callout.detection_source = DetectionSource.CAD_ENTITY.value

        # Run Hybrid CAD + Overlapping High-DPI Tile Vision/OCR Extractor on direct/SHX/raster plots
        should_run_hybrid = (
            not used_dwg_fallback
            and (
                output.mode == DrawingExtractionMode.DIRECT_EXCAVATION
                or len(output.callouts) == 0
            )
        )
        if should_run_hybrid:
            hybrid_hits = run_hybrid_level_extraction(
                content=content,
                plot_image_path=plot_image_path,
                skip_tile_ocr=skip_tile_ocr,
            )
            for hit in hybrid_hits:
                # Spatial deduplication against existing strategy callouts (2.5% threshold)
                is_dup = False
                for existing in output.callouts:
                    if existing.anchor is not None and existing.raw_elevation_m is not None:
                        dist = math.hypot(
                            existing.anchor.x - hit.x_ratio,
                            existing.anchor.y - hit.y_ratio,
                        )
                        if (
                            dist <= SPATIAL_DEDUPE_THRESHOLD
                            and abs(existing.raw_elevation_m - hit.raw_elevation_m)
                            <= Decimal("0.05")
                        ):
                            is_dup = True
                            break
                if not is_dup:
                    output.callouts.append(
                        ExtractedCallout(
                            source_tag=hit.source_tag,
                            condition_used=output.mode,
                            excavation_level_dmd=hit.raw_elevation_m,
                            raw_elevation_m=hit.raw_elevation_m,
                            explicit_dmd=hit.explicit_dmd,
                            detection_source=hit.detection_source,
                            raw_text=hit.raw_text,
                            anchor=NormalizedPoint(x=hit.x_ratio, y=hit.y_ratio),
                            confidence=hit.confidence,
                            needs_review=(hit.confidence != ConfidenceLevel.HIGH),
                            formula_audit=(
                                f"{hit.detection_source} '{hit.raw_text}' "
                                f"@ ({round(hit.x_ratio * 100)}%, {round(hit.y_ratio * 100)}%)"
                            ),
                        )
                    )
            if output.callouts:
                # Clear empty-callout warning if hybrid tile extraction recovered levels
                output.warnings = [
                    w
                    for w in output.warnings
                    if "No direct excavation elevation callouts" not in w
                ]

        # Smart Datum & Offset Resolution (honor Stage 1A pre-configured SiteParameters when present)
        if site_parameters is not None:
            if site_parameters.datum_mode == SiteDatumMode.LOCAL_OFFSET:
                pre_offset = site_parameters.datum_offset_m
                output.datum_status = DatumStatus.MANUAL_OFFSET_APPLIED
                output.datum_offset_m = pre_offset
                output.datum_rule_summary = (
                    f"Pre-Configured Local Datum: ±0.00 = {pre_offset:+.2f} M DMD"
                )
                for callout in output.callouts:
                    if callout.raw_elevation_m is not None and not callout.explicit_dmd:
                        converted = apply_datum_offset(callout.raw_elevation_m, pre_offset)
                        callout.excavation_level_dmd = converted
                        callout.datum_offset_m = pre_offset
                        callout.formula_audit = (
                            f"Local ({callout.raw_elevation_m:+.2f}) + Pre-Configured Offset "
                            f"({pre_offset:+.2f}) = {converted:+.2f} m DMD"
                        )
            else:
                output.datum_status = DatumStatus.DMD_DIRECT
                output.datum_offset_m = Decimal("0.00")
                output.datum_rule_summary = "Pre-Configured Reference Datum: Already in DMD (±0.00 m)."
        else:
            has_explicit_dmd = any(c.explicit_dmd for c in output.callouts)
            datum_res = resolve_sheet_datum(
                sheet_notes_text=sheet_notes_text,
                full_drawing_text=content.full_text,
                has_explicit_dmd_callouts=has_explicit_dmd,
            )
            output.datum_status = datum_res.datum_status
            output.datum_offset_m = datum_res.datum_offset_m
            output.datum_rule_summary = datum_res.datum_rule_summary

            if datum_res.datum_status == DatumStatus.AUTO_OFFSET_DETECTED:
                for callout in output.callouts:
                    if callout.raw_elevation_m is not None and not callout.explicit_dmd:
                        converted = apply_datum_offset(
                            callout.raw_elevation_m, datum_res.datum_offset_m
                        )
                        callout.excavation_level_dmd = converted
                        callout.datum_offset_m = datum_res.datum_offset_m
                        callout.formula_audit = (
                            f"Local ({callout.raw_elevation_m:+.2f}) + Offset "
                            f"({datum_res.datum_offset_m:+.2f}) = {converted:+.2f} m DMD"
                        )
            elif datum_res.datum_status == DatumStatus.UNSPECIFIED_CHECK_OFFSET:
                for callout in output.callouts:
                    callout.needs_review = True
                output.warnings.append(datum_res.datum_rule_summary)

        if used_dwg_fallback:
            for callout in output.callouts:
                if callout.confidence == ConfidenceLevel.HIGH:
                    callout.confidence = ConfidenceLevel.MEDIUM
                callout.needs_review = True
            output.warnings.insert(0, DWG_FALLBACK_NOTICE)
        return output, content

    def extract_condition1_box_grouped(
        self,
        file_paths: list[Path],
        plot_image_path: Path | None,
        plot_width_px: int,
        plot_height_px: int,
        natural_water_level_dmd: Decimal | None,
        primary_crop_box: PlotCropBox | None = None,
        sheet_notes_text: str | None = None,
        site_parameters: SiteParametersConfig | None = None,
        skip_box_ocr: bool = False,
        condition1_sub_mode: Condition1SubMode | None = None,
    ) -> tuple[Condition1BoxGroupingResult, DrawingDocumentContent, bool]:
        """Dispatch Condition 1 across sub-modes (`1.1` Direct Labels, `1.2` Legend Swatch)."""
        content, used_dwg_fallback = load_drawing_documents(
            file_paths,
            primary_crop_box=primary_crop_box,
            sheet_notes_text=sheet_notes_text,
        )
        primary_path = file_paths[0] if file_paths else None
        active_sub_mode = (
            condition1_sub_mode
            or (
                site_parameters.condition1_sub_mode
                if site_parameters is not None
                else Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
            )
        )

        if active_sub_mode == Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH:
            result = run_condition1_legend_swatch_pipeline(
                primary_drawing_path=primary_path,
                plot_image_path=plot_image_path,
                content=content,
                plot_width_px=plot_width_px,
                plot_height_px=plot_height_px,
                natural_water_level_dmd=natural_water_level_dmd,
                crop_box=primary_crop_box,
                sheet_notes_text=sheet_notes_text,
                site_parameters=site_parameters,
                skip_ocr=skip_box_ocr or used_dwg_fallback,
            )
            return result, content, used_dwg_fallback

        # Default: Condition 1.1 (Direct Labels — baseline preserved untouched)
        result = run_condition1_box_first_pipeline(
            primary_drawing_path=primary_path,
            plot_image_path=plot_image_path,
            content=content,
            plot_width_px=plot_width_px,
            plot_height_px=plot_height_px,
            natural_water_level_dmd=natural_water_level_dmd,
            crop_box=primary_crop_box,
            sheet_notes_text=sheet_notes_text,
            site_parameters=site_parameters,
            skip_box_ocr=skip_box_ocr or used_dwg_fallback,
        )
        return result, content, used_dwg_fallback

    def extract_condition2_pile_layout(
        self,
        file_paths: list[Path],
        plot_image_path: Path | None,
        plot_width_px: int,
        plot_height_px: int,
        natural_water_level_dmd: Decimal | None,
        primary_crop_box: PlotCropBox | None = None,
        sheet_notes_text: str | None = None,
        site_parameters: SiteParametersConfig | None = None,
        skip_ocr: bool = False,
    ) -> tuple[Condition2ExtractionResult, DrawingDocumentContent, bool]:
        """Execute Condition 2 (Pile Cap / Pile Layout) polygon + pile extraction pipeline."""
        content, used_dwg_fallback = load_drawing_documents(
            file_paths,
            primary_crop_box=primary_crop_box,
            sheet_notes_text=sheet_notes_text,
        )
        primary_path = file_paths[0] if file_paths else None
        result = run_condition2_pile_extraction(
            primary_drawing_path=primary_path,
            plot_image_path=plot_image_path,
            content=content,
            plot_width_px=plot_width_px,
            plot_height_px=plot_height_px,
            natural_water_level_dmd=natural_water_level_dmd,
            crop_box=primary_crop_box,
            sheet_notes_text=sheet_notes_text,
            site_parameters=site_parameters,
            skip_ocr=skip_ocr or used_dwg_fallback,
        )
        if used_dwg_fallback:
            result.warnings.insert(0, DWG_FALLBACK_NOTICE)
        return result, content, used_dwg_fallback

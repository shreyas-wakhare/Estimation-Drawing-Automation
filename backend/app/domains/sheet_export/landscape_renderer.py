"""1:1 Screen-to-PDF A3 Horizontal Landscape Sheet Renderer (ReportLab).

Derives exact sheet coordinates from `LANDSCAPE_SHEET_GRID` (`420mm x 297mm` =
`1190.55 x 841.89 pt`, `1.414:1` ratio; `78%` left plot canvas | `22%` right-side
`NOTES & LEGEND` & DWEX Title Block strip) to guarantee visual parity with Stage 4.
"""

from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path

from PIL import Image
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas

from app.core.config import LANDSCAPE_SHEET_GRID
from app.domains.drawing_extraction.callout_layout import (
    compute_collision_free_labels,
    format_dual_elevation_label,
    nearest_pill_edge_point,
)
from app.domains.sheet_export.stamp_injector import draw_dwex_stamp_in_box
from app.schemas.canonical import EstimationWorkspace, PlotZone

NAVY = HexColor("#0F2952")
CHARCOAL_BORDER = HexColor("#111827")
SLATE_900 = HexColor("#0F172A")
SLATE_700 = HexColor("#334155")
SLATE_500 = HexColor("#64748B")
SLATE_300 = HexColor("#CBD5E1")
SLATE_100 = HexColor("#F1F5F9")
WHITE = HexColor("#FFFFFF")

ZONE_FILL_ALPHA = 0.60
ZONE_BORDER_WIDTH_PT = 1.2
LEGEND_SWATCH_BORDER_WIDTH_PT = 0.8


def _hex_to_rgb_color(hex_code: str, alpha: float = 1.0) -> Color:
    cleaned = hex_code.strip().lstrip("#")
    if len(cleaned) != 6:
        return Color(0.15, 0.39, 0.92, alpha=alpha)
    r = int(cleaned[0:2], 16) / 255.0
    g = int(cleaned[2:4], 16) / 255.0
    b = int(cleaned[4:6], 16) / 255.0
    return Color(r, g, b, alpha=alpha)


def _format_signed_dmd(val: Decimal | str | None) -> str:
    if val is None:
        return "N/A"
    dec = Decimal(str(val))
    return f"{dec:+.2f} M DMD"


def _draw_fallback_engineering_grid(
    pdf: Canvas,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> None:
    """Render a clean CAD coordinate grid when no `plot_base.png` exists on disk."""
    pdf.saveState()
    pdf.setFillColor(HexColor("#FAFCFF"))
    pdf.rect(x0, y0, w, h, stroke=0, fill=1)
    pdf.setStrokeColor(HexColor("#E2E8F0"))
    pdf.setLineWidth(0.5)
    step = 28.0
    cx = x0 + step
    while cx < x0 + w:
        pdf.line(cx, y0, cx, y0 + h)
        cx += step
    cy = y0 + step
    while cy < y0 + h:
        pdf.line(x0, cy, x0 + w, cy)
        cy += step
    pdf.setFillColor(SLATE_500)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(x0 + 12, y0 + 12, "DWEX Plot Coordinate Canvas (Base raster not provided)")
    pdf.restoreState()


def _draw_plot_canvas(
    pdf: Canvas,
    workspace: EstimationWorkspace,
    plot_x: float,
    plot_y: float,
    plot_w: float,
    plot_h: float,
    plot_base_path: Path | None,
) -> None:
    """Render the left 78% plot diagram, z-sorted translucent zones, and callout pills."""
    pdf.saveState()
    pdf.setFillColor(WHITE)
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(1.2)
    pdf.rect(plot_x, plot_y, plot_w, plot_h, stroke=1, fill=1)

    pad = 8.0
    avail_x = plot_x + pad
    avail_y = plot_y + pad
    avail_w = plot_w - 2.0 * pad
    avail_h = plot_h - 2.0 * pad

    img_x = avail_x
    img_y = avail_y
    img_w = avail_w
    img_h = avail_h

    if plot_base_path is not None and plot_base_path.exists():
        try:
            with Image.open(plot_base_path) as img:
                pw, ph = img.size
            if pw > 0 and ph > 0:
                scale = min(avail_w / pw, avail_h / ph)
                img_w = pw * scale
                img_h = ph * scale
                img_x = avail_x + (avail_w - img_w) * 0.5
                img_y = avail_y + (avail_h - img_h) * 0.5
                pdf.drawImage(
                    ImageReader(str(plot_base_path)),
                    img_x,
                    img_y,
                    width=img_w,
                    height=img_h,
                    preserveAspectRatio=True,
                )
        except OSError:
            _draw_fallback_engineering_grid(pdf, avail_x, avail_y, avail_w, avail_h)
    else:
        _draw_fallback_engineering_grid(pdf, avail_x, avail_y, avail_w, avail_h)

    # Sort zones ascending by z_index so inner deeper zones draw cleanly on top,
    # and resolve collision-free callout positions (preserving any engineer-dragged label_x/label_y)
    ordered_zones: list[PlotZone] = compute_collision_free_labels(
        sorted(workspace.zones, key=lambda z: z.z_index),
        force_recompute=False,
    )

    # 1. Draw crisp high-contrast zone fills (0.60 alpha) & 1.2pt dark charcoal (#111827) borders
    for zone in ordered_zones:
        if len(zone.points) < 3:
            continue
        path = pdf.beginPath()
        for idx, pt in enumerate(zone.points):
            px = img_x + pt.x * img_w
            py = img_y + (1.0 - pt.y) * img_h
            if idx == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        path.close()

        pdf.saveState()
        pdf.setFillColor(_hex_to_rgb_color(zone.color_hex, alpha=ZONE_FILL_ALPHA))
        pdf.setStrokeColor(CHARCOAL_BORDER)
        pdf.setLineWidth(ZONE_BORDER_WIDTH_PT)
        pdf.setLineJoin(1)
        pdf.drawPath(path, stroke=1, fill=1)
        pdf.restoreState()

    # 2. Draw collision-free / custom-positioned callout pills with nearest-edge leader lines
    # (When > 8 unique levels exist, only primary zone per level group carries `show_callout=True`
    # and compact 6.8pt / 13.5pt pills keep all 16–20 labels crisp and zero-overlap.)
    visible_callouts = [z for z in ordered_zones if z.show_callout]
    compact_pills = len(visible_callouts) > 8
    has_dual_pills = any(
        z.raw_elevation_m is not None
        and abs(z.excavation_level_dmd - z.raw_elevation_m) >= Decimal("0.01")
        for z in visible_callouts
    )
    pill_font_sz = (
        6.0 if (compact_pills and has_dual_pills)
        else 6.8 if compact_pills
        else 7.2 if has_dual_pills
        else 7.5
    )
    pill_h = 13.5 if compact_pills else 15.5

    for zone in visible_callouts:
        anchor_x = img_x + zone.label_anchor.x * img_w
        anchor_y = img_y + (1.0 - zone.label_anchor.y) * img_h
        label_text = format_dual_elevation_label(
            zone.level_id,
            zone.excavation_level_dmd,
            zone.raw_elevation_m,
            for_legend=False,
        )

        pdf.saveState()
        pdf.setFont("Helvetica-Bold", pill_font_sz)
        text_w = pdf.stringWidth(label_text, "Helvetica-Bold", pill_font_sz)
        pill_w = text_w + (15.0 if compact_pills else 18.0)

        lx_norm = zone.label_x if zone.label_x is not None else zone.label_anchor.x
        ly_norm = zone.label_y if zone.label_y is not None else zone.label_anchor.y
        pill_cx = img_x + lx_norm * img_w
        pill_cy = img_y + (1.0 - ly_norm) * img_h

        # Clamp pill strictly inside the legend-safe zone (x∈[0.06, 0.88], y∈[0.05, 0.94]) of the 78% viewport
        safe_min_x = plot_x + max(10.0, plot_w * 0.04)
        safe_max_x = min(plot_x + plot_w * 0.88, plot_x + plot_w - 14.0) - pill_w
        if safe_max_x < safe_min_x:
            safe_max_x = safe_min_x
        safe_min_y = plot_y + max(16.0, plot_h * 0.05)
        safe_max_y = plot_y + plot_h * 0.95 - pill_h
        if safe_max_y < safe_min_y:
            safe_max_y = safe_min_y
        pill_x = min(max(pill_cx - pill_w * 0.5, safe_min_x), safe_max_x)
        pill_y = min(max(pill_cy - pill_h * 0.5, safe_min_y), safe_max_y)
        clamped_cx = pill_x + pill_w * 0.5
        clamped_cy = pill_y + pill_h * 0.5

        # Crisp leader line & anchor dot (omitted when pill sits centered directly inside a large zone)
        dist_to_anchor = ((clamped_cx - anchor_x) ** 2 + (clamped_cy - anchor_y) ** 2) ** 0.5
        if dist_to_anchor >= max(pill_w * 0.35, 10.0):
            edge_x, edge_y = nearest_pill_edge_point(
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                pill_cx=clamped_cx,
                pill_cy=clamped_cy,
                pill_w=pill_w,
                pill_h=pill_h,
            )
            pdf.setStrokeColor(SLATE_900)
            pdf.setLineWidth(0.8 if compact_pills else 0.9)
            pdf.line(anchor_x, anchor_y, edge_x, edge_y)
            pdf.setFillColor(_hex_to_rgb_color(zone.color_hex, alpha=1.0))
            pdf.circle(anchor_x, anchor_y, 2.5 if compact_pills else 2.8, stroke=1, fill=1)

        # White pill with colored left indicator bar
        pdf.setFillColor(WHITE)
        pdf.setStrokeColor(_hex_to_rgb_color(zone.color_hex, alpha=1.0))
        pdf.setLineWidth(1.05 if compact_pills else 1.15)
        pdf.roundRect(pill_x, pill_y, pill_w, pill_h, 2.8, stroke=1, fill=1)
        pdf.setFillColor(_hex_to_rgb_color(zone.color_hex, alpha=1.0))
        pdf.rect(pill_x + 2.2, pill_y + 2.5, 4.5, pill_h - 5.0, stroke=0, fill=1)

        pdf.setFillColor(SLATE_900)
        pdf.drawString(pill_x + 9.5, pill_y + (4.2 if compact_pills else 5.0), label_text)
        pdf.restoreState()

    # Subtle bottom-left drawing scale watermark
    pdf.setFillColor(SLATE_500)
    pdf.setFont("Helvetica", 7)
    pdf.drawString(
        plot_x + 10,
        plot_y + 6,
        f"DWEX DEWATERING COLOR-CODED EXCAVATION LAYOUT  |  {workspace.estimation.estimation_number}",
    )
    pdf.restoreState()


def _draw_wrapped_field_box(
    pdf: Canvas,
    x: float,
    top_y: float,
    width: float,
    height: float,
    label: str,
    value: str,
    bg_color: Color | None = None,
    value_color: Color = SLATE_900,
    font_size: float = 7.5,
) -> float:
    """Draw a bordered Title Block metadata cell from `top_y` downward and return new `y`."""
    bottom_y = top_y - height
    pdf.saveState()
    if bg_color is not None:
        pdf.setFillColor(bg_color)
        pdf.rect(x, bottom_y, width, height, stroke=0, fill=1)
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(0.75)
    pdf.rect(x, bottom_y, width, height, stroke=1, fill=0)

    pdf.setFillColor(SLATE_500)
    pdf.setFont("Helvetica-Bold", 6.0)
    pdf.drawString(x + 6, top_y - 10, label.upper())

    pdf.setFillColor(value_color)
    pdf.setFont("Helvetica-Bold", font_size)
    lines = simpleSplit(value or "-", "Helvetica-Bold", font_size, width - 12)
    max_lines = max(1, int((height - 16) // (font_size + 2.2)))
    cursor_y = top_y - 20.5
    for line in lines[:max_lines]:
        pdf.drawString(x + 6, cursor_y, line)
        cursor_y -= font_size + 2.2
    pdf.restoreState()
    return bottom_y


def _draw_right_legend_and_title_block(
    pdf: Canvas,
    workspace: EstimationWorkspace,
    panel_x: float,
    panel_y: float,
    panel_w: float,
    panel_h: float,
    stamp_path: Path | None,
) -> None:
    """Render the right 22% vertical strip: NOTES & LEGEND, EXCAVATION LEVELS, NOTES, Title Block."""
    est = workspace.estimation
    top_y = panel_y + panel_h

    pdf.saveState()
    pdf.setFillColor(WHITE)
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(1.2)
    pdf.rect(panel_x, panel_y, panel_w, panel_h, stroke=1, fill=1)

    # 1. Header Banner: NOTES & LEGEND
    header_h = 24.0
    pdf.setFillColor(NAVY)
    pdf.rect(panel_x, top_y - header_h, panel_w, header_h, stroke=0, fill=1)
    pdf.setFillColor(WHITE)
    pdf.setFont("Helvetica-Bold", 9.5)
    pdf.drawCentredString(panel_x + panel_w * 0.5, top_y - 15.5, "NOTES & LEGEND")
    cursor_y = top_y - header_h

    # Reserve exact bottom space for the structured Title Block so Legend & Notes never collide
    title_block_heights = {
        "client": 36.0,
        "project": 48.0,
        "consultant": 34.0,
        "shoring": 34.0,
        "subcontractor": 46.0,
        "stamp": 76.0,
        "footer": 34.0,
    }
    title_block_total_h = sum(title_block_heights.values())
    title_block_top_y = panel_y + title_block_total_h

    # Dynamically allocate Legend vs Notes height so 1 to 25+ levels always fit cleanly above NOTES
    upper_avail_h = max(cursor_y - title_block_top_y, 120.0)
    level_count = len(workspace.levels)
    notes_h = (
        max(min(upper_avail_h * 0.22, 105.0), 70.0)
        if level_count > 14
        else max(min(upper_avail_h * 0.30, 145.0), 82.0)
    )
    legend_h = upper_avail_h - notes_h

    # 2. EXCAVATION LEVELS Section
    legend_bottom_y = cursor_y - legend_h
    pdf.setFillColor(SLATE_100)
    pdf.rect(panel_x, cursor_y - 16.0, panel_w, 16.0, stroke=0, fill=1)
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(0.75)
    pdf.line(panel_x, cursor_y - 16.0, panel_x + panel_w, cursor_y - 16.0)
    pdf.setFillColor(NAVY)
    pdf.setFont("Helvetica-Bold", 7.5)
    pdf.drawString(panel_x + 6, cursor_y - 11.5, "EXCAVATION LEVELS")

    levels = workspace.levels
    list_top = cursor_y - 19.0
    list_avail = max(list_top - (legend_bottom_y + 3.0), 20.0)
    row_h = min(15.5, list_avail / max(len(levels), 1))
    font_sz = 7.5 if row_h >= 12.0 else 6.3 if row_h >= 9.0 else 5.4 if row_h >= 7.0 else 4.8
    swatch_sz = max(4.2, min(9.5, row_h - 2.2))

    max_legend_text_w = max(panel_w - (20.0 + swatch_sz), 60.0)
    for idx, lvl in enumerate(levels):
        ry = list_top - idx * row_h - swatch_sz
        if ry < legend_bottom_y + 2.0:
            break
        pdf.setFillColor(_hex_to_rgb_color(lvl.color_hex, alpha=1.0))
        pdf.setStrokeColor(CHARCOAL_BORDER)
        pdf.setLineWidth(LEGEND_SWATCH_BORDER_WIDTH_PT)
        pdf.rect(panel_x + 7, ry, swatch_sz + 3.0, swatch_sz, stroke=1, fill=1)

        entry_text = format_dual_elevation_label(
            lvl.level_id,
            lvl.excavation_level_dmd,
            lvl.raw_elevation_m,
            for_legend=True,
        )
        row_font_sz = font_sz
        while row_font_sz > 4.4 and pdf.stringWidth(entry_text, "Helvetica-Bold", row_font_sz) > max_legend_text_w:
            row_font_sz -= 0.3

        pdf.setFillColor(SLATE_900)
        pdf.setFont("Helvetica-Bold", row_font_sz)
        pdf.drawString(panel_x + 15 + swatch_sz, ry + 1.5, entry_text)

    if not levels:
        pdf.setFillColor(SLATE_500)
        pdf.setFont("Helvetica-Oblique", 7.0)
        pdf.drawString(panel_x + 8, list_top - 14, "No verified excavation levels.")

    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(0.9)
    pdf.line(panel_x, legend_bottom_y, panel_x + panel_w, legend_bottom_y)

    # 3. NOTES Section
    notes_top_y = legend_bottom_y
    pdf.setFillColor(SLATE_100)
    pdf.rect(panel_x, notes_top_y - 16.0, panel_w, 16.0, stroke=0, fill=1)
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(0.75)
    pdf.line(panel_x, notes_top_y - 16.0, panel_x + panel_w, notes_top_y - 16.0)
    pdf.setFillColor(NAVY)
    pdf.setFont("Helvetica-Bold", 7.5)
    pdf.drawString(panel_x + 6, notes_top_y - 11.5, "NOTES")

    gwt_raw = (workspace.soil or {}).get("natural_water_level_dmd")
    note_lines: list[str] = [
        f"1. Natural Water Level = {_format_signed_dmd(gwt_raw)}",
        "2. All elevations are referenced to DMD unless noted.",
    ]
    for idx, extra_note in enumerate(workspace.engineer_notes[:3], start=3):
        note_lines.append(f"{idx}. {extra_note}")

    ny = notes_top_y - 26.0
    pdf.setFillColor(SLATE_700)
    pdf.setFont("Helvetica", 6.8)
    for note in note_lines:
        wrapped = simpleSplit(note, "Helvetica", 6.8, panel_w - 14)
        for line in wrapped:
            if ny < title_block_top_y + 4.0:
                break
            pdf.drawString(panel_x + 7, ny, line)
            ny -= 9.0

    # 4. Structured DWEX Title Block Boxes
    ty = title_block_top_y
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(1.1)
    pdf.line(panel_x, ty, panel_x + panel_w, ty)

    ty = _draw_wrapped_field_box(
        pdf, panel_x, ty, panel_w, title_block_heights["client"], "CLIENT", est.client_name
    )
    ty = _draw_wrapped_field_box(
        pdf,
        panel_x,
        ty,
        panel_w,
        title_block_heights["project"],
        "PROJECT TITLE",
        est.project_title,
        font_size=7.0,
    )
    ty = _draw_wrapped_field_box(
        pdf, panel_x, ty, panel_w, title_block_heights["consultant"], "CONSULTANT", est.consultant
    )
    ty = _draw_wrapped_field_box(
        pdf,
        panel_x,
        ty,
        panel_w,
        title_block_heights["shoring"],
        "SHORING CONTRACTOR",
        est.shoring_contractor,
    )
    ty = _draw_wrapped_field_box(
        pdf,
        panel_x,
        ty,
        panel_w,
        title_block_heights["subcontractor"],
        "SUB-CONTRACTOR",
        est.sub_contractor,
        bg_color=SLATE_100,
        value_color=NAVY,
        font_size=6.8,
    )

    # SIGN & STAMP BOX
    stamp_h = title_block_heights["stamp"]
    stamp_bottom = ty - stamp_h
    pdf.setStrokeColor(SLATE_900)
    pdf.setLineWidth(0.75)
    pdf.rect(panel_x, stamp_bottom, panel_w, stamp_h, stroke=1, fill=0)
    pdf.setFillColor(SLATE_500)
    pdf.setFont("Helvetica-Bold", 6.0)
    pdf.drawString(panel_x + 6, ty - 10, "SIGN & STAMP")
    if est.sign_and_stamp_enabled:
        draw_dwex_stamp_in_box(
            pdf=pdf,
            box_x=panel_x + 4,
            box_y=stamp_bottom + 2,
            box_w=panel_w - 8,
            box_h=stamp_h - 14,
            stamp_path=stamp_path,
        )
    else:
        pdf.setFillColor(SLATE_500)
        pdf.setFont("Helvetica-Oblique", 6.8)
        pdf.drawCentredString(panel_x + panel_w * 0.5, stamp_bottom + stamp_h * 0.42, "Not Included")
    ty = stamp_bottom

    # Footer: ESTIMATION NO. | DATE
    footer_h = title_block_heights["footer"]
    half_w = panel_w * 0.55
    _draw_wrapped_field_box(
        pdf,
        panel_x,
        ty,
        half_w,
        footer_h,
        "ESTIMATION NO.",
        est.estimation_number,
        bg_color=SLATE_100,
        font_size=7.5,
    )
    _draw_wrapped_field_box(
        pdf,
        panel_x + half_w,
        ty,
        panel_w - half_w,
        footer_h,
        "DATE",
        est.estimation_date.isoformat(),
        bg_color=SLATE_100,
        font_size=7.5,
    )
    pdf.restoreState()


def render_landscape_sheet_pdf(
    workspace: EstimationWorkspace,
    plot_base_path: Path | None,
    stamp_path: Path | None,
) -> bytes:
    """Render the exact A3 Horizontal Landscape Sheet (1190.55 x 841.89 pt) to PDF bytes."""
    page_w = LANDSCAPE_SHEET_GRID.page_width_mm * mm
    page_h = LANDSCAPE_SHEET_GRID.page_height_mm * mm
    margin = LANDSCAPE_SHEET_GRID.outer_margin_mm * mm

    usable_w = page_w - 2.0 * margin
    usable_h = page_h - 2.0 * margin
    gutter = 4.0

    plot_w = (usable_w - gutter) * LANDSCAPE_SHEET_GRID.plot_canvas_width_ratio
    right_w = (usable_w - gutter) * LANDSCAPE_SHEET_GRID.right_panel_width_ratio

    buffer = io.BytesIO()
    pdf = Canvas(buffer, pagesize=(page_w, page_h))
    pdf.setTitle(f"DWEX Dewatering Estimation - {workspace.estimation.estimation_number}")
    pdf.setAuthor("DWEX Dewatering & Specialized Equipment Experts, Dubai UAE")

    # Outer CAD Sheet Frame
    pdf.setStrokeColor(NAVY)
    pdf.setLineWidth(1.6)
    pdf.rect(margin - 3, margin - 3, usable_w + 6, usable_h + 6, stroke=1, fill=0)

    # Left/Center 78% Plot Canvas
    _draw_plot_canvas(
        pdf=pdf,
        workspace=workspace,
        plot_x=margin,
        plot_y=margin,
        plot_w=plot_w,
        plot_h=usable_h,
        plot_base_path=plot_base_path,
    )

    # Right 22% Vertical Strip
    _draw_right_legend_and_title_block(
        pdf=pdf,
        workspace=workspace,
        panel_x=margin + plot_w + gutter,
        panel_y=margin,
        panel_w=right_w,
        panel_h=usable_h,
        stamp_path=stamp_path,
    )

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()

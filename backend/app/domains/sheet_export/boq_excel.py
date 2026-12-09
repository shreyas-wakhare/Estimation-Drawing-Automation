"""Styled multi-sheet OpenPyXL BOQ workbook generator for Stage 5 Excel export."""

from __future__ import annotations

import io

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from app.domains.sheet_export.schemas import BoqSummaryResponse
from app.schemas.canonical import EstimationWorkspace

_NAVY_FILL = PatternFill(start_color="0F2952", end_color="0F2952", fill_type="solid")
_SUBHEADER_FILL = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
_STRIPE_FILL = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
_TOTAL_FILL = PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid")

_THIN_SIDE = Side(style="thin", color="CBD5E1")
_DARK_SIDE = Side(style="medium", color="0F2952")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)
_TOTAL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_DARK_SIDE, bottom=_DARK_SIDE)


def _auto_fit_columns(ws, min_width: int = 12, max_width: int = 38) -> None:
    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        longest = min_width
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                longest = max(longest, len(str(val)) + 3)
        ws.column_dimensions[letter].width = min(longest, max_width)


def build_boq_excel_bytes(
    workspace: EstimationWorkspace,
    summary: BoqSummaryResponse,
) -> bytes:
    """Generate formatted two-sheet Excel BOQ workbook (.xlsx) bytes."""
    wb = Workbook()
    est = workspace.estimation

    # -----------------------------------------------------------------------
    # Sheet 1: Estimation Summary & BOQ
    # -----------------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "Estimation Summary & BOQ"
    ws1.views.sheetView[0].showGridLines = True

    ws1.merge_cells("A1:K1")
    title_cell = ws1["A1"]
    title_cell.value = "DWEX — DEWATERING ESTIMATION SUMMARY & BILL OF QUANTITIES (BOQ)"
    title_cell.font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    title_cell.fill = _NAVY_FILL
    title_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws1.row_dimensions[1].height = 30

    meta_pairs = [
        ("Estimation No.", est.estimation_number, "Date", est.estimation_date.isoformat()),
        ("Client", est.client_name, "Consultant", est.consultant),
        ("Project Title", est.project_title, "Shoring Contractor", est.shoring_contractor),
        (
            "Sub-Contractor",
            est.sub_contractor,
            "Natural Water Level (GWT)",
            f"{summary.natural_water_level_dmd:+.2f} M DMD",
        ),
        (
            "Recommended System",
            summary.overall_recommended_system,
            "Max Required Drawdown",
            f"{summary.max_drawdown_m:.2f} m",
        ),
    ]

    row_cursor = 3
    for left_lbl, left_val, right_lbl, right_val in meta_pairs:
        ws1.cell(row=row_cursor, column=1, value=left_lbl).font = Font(bold=True, size=10)
        ws1.cell(row=row_cursor, column=1).fill = _SUBHEADER_FILL
        ws1.merge_cells(start_row=row_cursor, start_column=2, end_row=row_cursor, end_column=5)
        ws1.cell(row=row_cursor, column=2, value=left_val).font = Font(size=10)

        ws1.cell(row=row_cursor, column=6, value=right_lbl).font = Font(bold=True, size=10)
        ws1.cell(row=row_cursor, column=6).fill = _SUBHEADER_FILL
        ws1.merge_cells(start_row=row_cursor, start_column=7, end_row=row_cursor, end_column=11)
        ws1.cell(row=row_cursor, column=7, value=right_val).font = Font(size=10)

        for col in range(1, 12):
            ws1.cell(row=row_cursor, column=col).border = _CELL_BORDER
        row_cursor += 1

    header_row = row_cursor + 1
    headers = [
        "Level ID",
        "Excavation Level (M DMD)",
        "Source Member / Tag",
        "Required Drawdown (m)",
        "Zone Count",
        "Net Area (m²)",
        "Perimeter (m)",
        "Recommended System",
        "Est. Pump / Well Count",
        "Unit Rate (AED)",
        "Tentative Cost (AED)",
    ]
    ws1.row_dimensions[header_row].height = 26
    for col_idx, text in enumerate(headers, start=1):
        cell = ws1.cell(row=header_row, column=col_idx, value=text)
        cell.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        cell.fill = _NAVY_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _CELL_BORDER

    data_start = header_row + 1
    for idx, row in enumerate(summary.levels):
        r = data_start + idx
        ws1.row_dimensions[r].height = 20

        values = [
            row.level_id,
            float(row.excavation_level_dmd),
            row.source_member_tag,
            float(row.required_drawdown_m),
            row.zone_count,
            float(row.net_area_sqm),
            float(row.perimeter_m),
            row.recommended_system,
            row.estimated_equipment_count,
            float(row.unit_rate_aed),
            float(row.tentative_cost_aed),
        ]
        for col_idx, val in enumerate(values, start=1):
            c = ws1.cell(row=r, column=col_idx, value=val)
            c.border = _CELL_BORDER
            if idx % 2 == 1:
                c.fill = _STRIPE_FILL
            if col_idx == 1:
                swatch_hex = row.color_hex.lstrip("#")
                c.fill = PatternFill(start_color=swatch_hex, end_color=swatch_hex, fill_type="solid")
                c.font = Font(bold=True, color="FFFFFF")
                c.alignment = Alignment(horizontal="center")
            elif col_idx in {2, 4, 6, 7}:
                c.number_format = "#,##0.00"
                c.alignment = Alignment(horizontal="right")
            elif col_idx in {5, 9}:
                c.number_format = "#,##0"
                c.alignment = Alignment(horizontal="center")
            elif col_idx in {10, 11}:
                c.number_format = "#,##0.00"
                c.alignment = Alignment(horizontal="right")

    total_row = data_start + len(summary.levels)
    ws1.row_dimensions[total_row].height = 24
    ws1.cell(row=total_row, column=1, value="GRAND TOTAL").font = Font(bold=True, size=10)
    ws1.cell(row=total_row, column=4, value=float(summary.max_drawdown_m)).number_format = "#,##0.00"
    ws1.cell(row=total_row, column=5, value=sum(r.zone_count for r in summary.levels)).number_format = "#,##0"
    ws1.cell(
        row=total_row,
        column=6,
        value=float(sum((r.net_area_sqm for r in summary.levels), start=0)),
    ).number_format = "#,##0.00"
    ws1.cell(row=total_row, column=7, value=float(summary.total_perimeter_m)).number_format = "#,##0.00"
    ws1.cell(row=total_row, column=8, value=summary.overall_recommended_system)
    ws1.cell(row=total_row, column=9, value=summary.total_equipment_count).number_format = "#,##0"
    ws1.cell(row=total_row, column=11, value=float(summary.total_tentative_cost_aed)).number_format = "#,##0.00"

    for col_idx in range(1, 12):
        c = ws1.cell(row=total_row, column=col_idx)
        c.fill = _TOTAL_FILL
        c.border = _TOTAL_BORDER
        c.font = Font(bold=True, size=10, color="0F2952")

    _auto_fit_columns(ws1)

    # -----------------------------------------------------------------------
    # Sheet 2: Zone-by-Zone Schedule
    # -----------------------------------------------------------------------
    ws2 = wb.create_sheet(title="Zone-by-Zone Schedule")
    ws2.merge_cells("A1:J1")
    z_title = ws2["A1"]
    z_title.value = f"ZONE-BY-ZONE GEOMETRIC SCHEDULE — {est.estimation_number}"
    z_title.font = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    z_title.fill = _NAVY_FILL
    z_title.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws2.row_dimensions[1].height = 28

    z_headers = [
        "Zone ID",
        "Assigned Level",
        "Source Tag",
        "Excavation Level (M DMD)",
        "Gross Area (m²)",
        "Net Area (m²)",
        "Perimeter (m)",
        "Required Drawdown (m)",
        "Nesting Depth",
        "Parent Zone",
    ]
    ws2.row_dimensions[3].height = 24
    for col_idx, text in enumerate(z_headers, start=1):
        c = ws2.cell(row=3, column=col_idx, value=text)
        c.font = Font(bold=True, size=10, color="FFFFFF")
        c.fill = _NAVY_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = _CELL_BORDER

    for idx, z in enumerate(summary.zones):
        r = 4 + idx
        vals = [
            z.zone_id,
            z.level_id,
            z.source_tag,
            float(z.excavation_level_dmd),
            float(z.gross_area_sqm),
            float(z.net_area_sqm),
            float(z.perimeter_m),
            float(z.required_drawdown_m),
            z.nesting_depth,
            z.parent_zone_id or "—",
        ]
        for col_idx, val in enumerate(vals, start=1):
            c = ws2.cell(row=r, column=col_idx, value=val)
            c.border = _CELL_BORDER
            if idx % 2 == 1:
                c.fill = _STRIPE_FILL
            if col_idx in {4, 5, 6, 7, 8}:
                c.number_format = "#,##0.00"
                c.alignment = Alignment(horizontal="right")
            elif col_idx in {1, 2, 9, 10}:
                c.alignment = Alignment(horizontal="center")

    _auto_fit_columns(ws2)

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()

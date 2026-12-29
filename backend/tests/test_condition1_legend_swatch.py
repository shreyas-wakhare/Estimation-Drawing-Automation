"""Automated unit & integration tests for Condition 1.2 (Embedded Swatch + Level Table).

Covers:
1. Visual pattern descriptor discrimination across solid colors, same-color solid vs. hatch,
   +45°/-45°/0°/90° hatches, cross-hatch, dense vs. sparse spacing, dots/stipples, and crossing gridlines.
2. End-to-end PNG upload -> Condition 1.2 solid-color right-side legend -> nested lift pit subtraction
   -> Stage 3 approval -> Stage 5 A3 Landscape PDF & Excel BOQ export.
3. End-to-end PDF upload -> Condition 1.2 horizontal bottom legend with monochrome & colored hatch/dot
   patterns + Stage 1A LOCAL_OFFSET exact Decimal datum conversion.
4. Native DXF with HATCH patterns, 3-column legend (`Label | Swatch | Level`), and multi-level row.
5. Sub-mode routing: Condition 1.1 baseline unchanged, legacy persisted sub-mode fallback to 1.1,
   unmatched region warning, and missing-legend graceful handling (never silently falling back to 1.1).
6. Real-world benchmark verification against `Docs/DEW-1-P698D-R1.pdf`.
"""

from __future__ import annotations

import hashlib
import io
import math
from decimal import Decimal
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.drawing_extraction.base import DrawingDocumentContent
from app.domains.drawing_extraction.callout_layout import (
    check_callout_bounds,
    check_callout_overlaps,
)
from app.domains.drawing_extraction.condition1_legend_matcher import (
    run_condition1_legend_swatch_pipeline,
)
from app.domains.drawing_extraction.dwg_converter import (
    find_accoreconsole,
    find_libredwg_converter,
    find_oda_file_converter,
)
from app.domains.drawing_extraction.legend_table_extractor import extract_legend_table
from app.domains.drawing_extraction.pattern_descriptor import (
    compute_pattern_similarity,
    extract_fill_signature_from_masked_region,
    extract_swatch_signature,
    grade_match_confidence,
)
from app.domains.drawing_extraction.sheet_layout_isolator import analyze_sheet_layout
from app.schemas.canonical import (
    Condition1SubMode,
    ConfidenceLevel,
    DetectionSource,
    ExtractionCondition,
    PlotCropBox,
    PlotZone,
    SiteDatumMode,
    SiteParametersConfig,
)
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide an isolated TestClient with temporary SQLite DB and storage vault."""
    test_storage = tmp_path / "storage"
    test_est_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    test_db_path = test_storage / "test_dwex_c12.db"

    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_est_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_storage.mkdir(parents=True, exist_ok=True)
    test_engine = create_engine(
        f"sqlite:///{test_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    testing_session_local = sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    from app.domains.estimations import models as _est_models  # noqa: F401
    from app.domains.level_verification import models as _lv_models  # noqa: F401

    Base.metadata.create_all(bind=test_engine)

    def _override_get_db():
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    storage_module.get_or_create_default_dwex_stamp_path()

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    test_engine.dispose()


def _create_estimation(client: TestClient, est_no: str) -> str:
    resp = client.post(
        "/api/estimations",
        json={
            "estimation_number": est_no,
            "client_name": "DWEX QA Geotechnical",
            "project_title": "Condition 1.2 Legend Swatch Verification",
            "consultant": "Ecogreen Consultants",
            "shoring_contractor": "Power Axes Shoring",
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def _draw_pattern_on_canvas(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    kind: str,
    bgr: tuple[int, int, int] = (20, 20, 20),
    spacing: int = 10,
    thickness: int = 2,
    border: bool = True,
) -> None:
    """Draw a deterministic solid, stripe, hatch, cross-hatch, or dot pattern inside `(x0,y0,x1,y1)`."""
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    patch = np.full((h, w, 3), 255, dtype=np.uint8)
    diag = int(math.hypot(w, h)) + 20
    cx, cy = w // 2, h // 2

    if kind == "solid":
        patch[:, :] = bgr
    elif kind == "dots":
        for py in range(spacing // 2, h, spacing):
            for px in range(spacing // 2, w, spacing):
                cv2.circle(patch, (px, py), max(2, thickness), bgr, -1)
    else:
        angle_map: dict[str, list[float]] = {
            "diag_pos45": [45.0],
            "diag_neg45": [135.0],
            "horiz": [0.0],
            "vert": [90.0],
            "cross_45": [45.0, 135.0],
            "grid_0_90": [0.0, 90.0],
        }
        for ang in angle_map[kind]:
            rad = math.radians(ang)
            ux, uy = math.cos(rad), math.sin(rad)
            nx, ny = -uy, ux
            for off in range(-diag, diag + 1, spacing):
                ox, oy = cx + off * nx, cy + off * ny
                p1 = (int(round(ox - diag * ux)), int(round(oy - diag * uy)))
                p2 = (int(round(ox + diag * ux)), int(round(oy + diag * uy)))
                cv2.line(patch, p1, p2, bgr, thickness)

    img[y0:y1, x0:x1] = patch
    if border:
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (17, 24, 39), 2)


# ---------------------------------------------------------------------------
# 1. Visual Pattern Descriptor Discrimination Unit Test
# ---------------------------------------------------------------------------


def test_pattern_descriptor_distinguishes_solid_colors_hatches_orientations_spacings_and_dots() -> None:
    """Verify `FillPatternSignature` achieves 100% 1-to-1 top-1 accuracy across solid fills,
    solid-vs-hatch of the same color, directional hatches (+45°/-45°/0°/90°), cross-hatch,
    dense vs. sparse spacing, and dots/stipples—even with crossing gridlines in plot polygons."""
    specs: list[tuple[str, str, tuple[int, int, int], int]] = [
        ("solid_blue", "solid", (235, 99, 37), 10),
        ("solid_green", "solid", (74, 163, 22), 10),
        ("solid_lavender", "solid", (229, 204, 205), 10),
        ("solid_gray", "solid", (155, 155, 155), 10),
        ("blue_diag45", "diag_pos45", (235, 99, 37), 10),
        ("blk_diag_pos45", "diag_pos45", (20, 20, 20), 10),
        ("blk_diag_neg45", "diag_neg45", (20, 20, 20), 10),
        ("blk_horiz_dense", "horiz", (20, 20, 20), 6),
        ("blk_horiz_sparse", "horiz", (20, 20, 20), 18),
        ("blk_vert", "vert", (20, 20, 20), 10),
        ("blk_cross45", "cross_45", (20, 20, 20), 11),
        ("blk_dots", "dots", (20, 20, 20), 11),
    ]

    swatch_sigs = {}
    poly_sigs = {}
    for name, kind, bgr, spacing in specs:
        sw_canvas = np.full((60, 90, 3), 255, dtype=np.uint8)
        _draw_pattern_on_canvas(sw_canvas, 2, 2, 88, 58, kind, bgr=bgr, spacing=spacing, border=True)
        swatch_sigs[name] = extract_swatch_signature(sw_canvas[2:58, 2:88])
        assert not swatch_sigs[name].is_blank_white, f"Swatch {name} should not be blank white"

        poly_canvas = np.full((220, 260, 3), 255, dtype=np.uint8)
        _draw_pattern_on_canvas(poly_canvas, 10, 10, 250, 210, kind, bgr=bgr, spacing=spacing, border=True)
        # Overlay a thin crossing CAD gridline on solid polygons to prove gridline resilience
        if kind == "solid":
            cv2.line(poly_canvas, (10, 110), (250, 110), (25, 25, 25), 1)
            cv2.line(poly_canvas, (130, 10), (130, 210), (25, 25, 25), 1)
        mask = np.zeros((220, 260), dtype=np.uint8)
        mask[16:204, 16:244] = 255
        poly_sigs[name] = extract_fill_signature_from_masked_region(poly_canvas, mask)

    for expected_name, _kind, _bgr, _sp in specs:
        psig = poly_sigs[expected_name]
        scores = sorted(
            ((compute_pattern_similarity(psig, ssig)[0], sname) for sname, ssig in swatch_sigs.items()),
            reverse=True,
        )
        best_score, best_name = scores[0]
        second_score, second_name = scores[1]
        assert best_name == expected_name, (
            f"Pattern '{expected_name}' mismatched to '{best_name}' "
            f"({best_score:.3f} vs expected {dict((n, s) for s, n in scores)[expected_name]:.3f})"
        )
        conf = grade_match_confidence(best_score, second_score)
        assert conf in {ConfidenceLevel.HIGH, ConfidenceLevel.MEDIUM}, (
            f"Expected HIGH/MEDIUM confidence for '{expected_name}', got {conf} "
            f"(best={best_score:.3f}, second={second_score:.3f} [{second_name}])"
        )

    # Explicit solid-vs-hatch same-color separation check
    cross_sim, _ = compute_pattern_similarity(poly_sigs["solid_blue"], swatch_sigs["blue_diag45"])
    assert cross_sim < 0.48


# ---------------------------------------------------------------------------
# 2. End-to-End PNG Upload -> Solid-Color Right Legend -> Nested Pit -> Export
# ---------------------------------------------------------------------------


def test_condition1_2_solid_color_png_with_right_legend_nested_pit_and_full_export(
    isolated_client: TestClient,
) -> None:
    """End-to-end Condition 1.2 on a PNG drawing with right-side embedded color legend:
    - Outer slab (-0.97m) enclosing a nested deep lift pit (-4.89m) -> exact net area subtraction!
    - Separate borderless solid slab (-2.09m) -> segmented cleanly even without black outline!
    - Uncolored white corridor between zones -> strictly excluded!
    - Legend swatch boxes -> strictly excluded from plot zones!
    - Full flow through Stage 3 approval and Stage 5 PDF + Excel BOQ export.
    """
    w, h = 1800, 1200
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    # Colors (BGR)
    col_outer = (225, 195, 185)  # soft slate-lavender (-0.97m)
    col_mid = (85, 185, 70)      # emerald green (-2.09m)
    col_pit = (45, 45, 220)      # crimson red (-4.89m)

    # Plot diagram on left 74% (x in 60..1280)
    # Zone 1: Outer slab (-0.97m) with nested deep pit (-4.89m) inside it
    _draw_pattern_on_canvas(canvas, 100, 140, 740, 1040, "solid", bgr=col_outer, border=True)
    _draw_pattern_on_canvas(canvas, 320, 440, 520, 680, "solid", bgr=col_pit, border=True)

    # White unnumbered corridor between x=740 and x=860 (stays pure white!)
    # Zone 2: Borderless solid slab (-2.09m) on right side of plot (border=False!)
    _draw_pattern_on_canvas(canvas, 860, 220, 1220, 960, "solid", bgr=col_mid, border=False)

    # Right-side embedded legend table (x in 1340..1760)
    cv2.rectangle(canvas, (1330, 80), (1760, 520), (30, 41, 59), 2)
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    title_font = storage_module._load_font(26, bold=True)
    row_font = storage_module._load_font(22, bold=False)
    draw.text((1360, 102), "EXCAVATION LEVELS", fill=(15, 41, 82), font=title_font)

    legend_rows = [
        (170, col_outer, "Raft: -0.97 M DMD"),
        (260, col_mid, "Step: -2.09 M DMD"),
        (350, col_pit, "Lift Pit: -4.89 M DMD"),
    ]
    canvas = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    for ry, bgr, _txt in legend_rows:
        _draw_pattern_on_canvas(canvas, 1360, ry, 1445, ry + 48, "solid", bgr=bgr, border=True)
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    for ry, _bgr, txt in legend_rows:
        draw.text((1468, ry + 10), txt, fill=(17, 24, 39), font=row_font)

    png_buf = io.BytesIO()
    pil_img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    est_id = _create_estimation(isolated_client, "EST-2026-301")

    # Stage 1A: Configure Condition 1.2 via concise alias "1.2"
    sp_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "plot_area_sqm": "1000.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "1.2",
        },
    )
    assert sp_resp.status_code == 200
    assert (
        sp_resp.json()["site_parameters"]["condition1_sub_mode"]
        == Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH.value
    )

    # Stage 1B: Upload PNG drawing
    up_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("plot_with_legend.png", png_bytes, "image/png"))],
    )
    assert up_resp.status_code == 201
    doc_item = up_resp.json()["structural_drawings"][0]
    assert doc_item["file_format"] == "PNG"
    assert doc_item["integrity_verified"] is True

    # Stage 2: Extract via Condition 1.2
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()
    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-0.97"),
        Decimal("-2.09"),
        Decimal("-4.89"),
    ]
    assert all(l["detection_source"] == DetectionSource.LEGEND_SWATCH.value for l in ws["levels"])

    # Verify zero zones lie inside the right-side legend table (x >= 0.74) or inside white corridor
    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    for z in ws["zones"]:
        zp = ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]]).buffer(0)
        assert zp.is_valid
        assert zp.centroid.x < 0.74, f"Legend swatch leaked into plot zones: {z}"
        assert not zp.contains(ShapelyPoint(800 / w, 600 / h)), "White corridor must stay uncolored"

    # Verify nested Lift Pit subtraction inside Outer Slab
    outer_z = zones_by_dmd[Decimal("-0.97")]
    pit_z = zones_by_dmd[Decimal("-4.89")]
    assert pit_z["nesting_depth"] == 1
    assert pit_z["parent_zone_id"] == outer_z["zone_id"]
    assert pit_z["z_index"] > outer_z["z_index"]
    assert Decimal(outer_z["area_sqm"]) == (
        Decimal(outer_z["raw_area_sqm"]) - Decimal(pit_z["raw_area_sqm"])
    )

    # Collision-free callouts
    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []

    # Verify downstream Stage 3 approval + Stage 5 PDF & Excel BOQ work seamlessly unchanged
    approve_resp = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "2.00",
            "existing_ground_level_dmd": "3.50",
            "levels": [
                {
                    "level_id": lvl["level_id"],
                    "excavation_level_dmd": lvl["excavation_level_dmd"],
                    "raw_elevation_m": lvl["raw_elevation_m"],
                    "source_member_tag": lvl["source_member_tag"],
                    "color_hex": lvl["color_hex"],
                    "zone_ids": lvl["zone_ids"],
                }
                for lvl in ws["levels"]
            ],
            "engineer_notes": ["Verified Condition 1.2 legend-matched zones."],
        },
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["is_engineer_approved"] is True

    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    xlsx_resp = isolated_client.get(f"/api/estimations/{est_id}/export/excel")
    assert xlsx_resp.status_code == 200
    assert len(xlsx_resp.content) > 1000


# ---------------------------------------------------------------------------
# 3. PDF with Monochrome & Colored Hatch/Dot Patterns + Horizontal Bottom Legend
# ---------------------------------------------------------------------------


def test_condition1_2_hatched_and_dotted_pdf_with_bottom_horizontal_legend_and_datum_offset(
    isolated_client: TestClient,
) -> None:
    """Verify Condition 1.2 matches pure hatch/stripe/dot patterns (NO solid color fills) from a
    horizontal bottom legend table and applies Stage 1A LOCAL_OFFSET (+4.53 m) using exact Decimal."""
    w, h = 1800, 1250
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    # 4 hatched/patterned excavation zones on top 72% of sheet (plus unhatched white void in center)
    _draw_pattern_on_canvas(canvas, 100, 100, 500, 440, "diag_pos45", bgr=(20, 20, 20), spacing=10)
    _draw_pattern_on_canvas(canvas, 640, 100, 1040, 440, "diag_neg45", bgr=(20, 20, 20), spacing=10)
    _draw_pattern_on_canvas(canvas, 1180, 100, 1660, 440, "horiz", bgr=(215, 70, 30), spacing=10)
    _draw_pattern_on_canvas(canvas, 100, 520, 620, 840, "dots", bgr=(20, 20, 20), spacing=11)
    # Unhatched white room (800..1500 x 520..840) framed in black -> MUST remain white!
    cv2.rectangle(canvas, (800, 520), (1500, 840), (17, 24, 39), 2)

    # Horizontal legend table along bottom strip (y in 940..1180)
    cv2.rectangle(canvas, (80, 920), (1720, 1190), (30, 41, 59), 2)
    horiz_entries = [
        (130, "diag_pos45", (20, 20, 20), 10, "A: -5.50 m"),
        (530, "diag_neg45", (20, 20, 20), 10, "B: -6.50 m"),
        (930, "horiz", (215, 70, 30), 10, "C: -7.50 m"),
        (1330, "dots", (20, 20, 20), 11, "D: -8.50 m"),
    ]
    for sx, pkind, pbgr, psp, _lbl in horiz_entries:
        _draw_pattern_on_canvas(canvas, sx, 1005, sx + 96, 1070, pkind, bgr=pbgr, spacing=psp)

    png_buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(png_buf, format="PNG")

    # Embed raster image + crisp selectable PDF legend text on a single landscape PDF page
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=900, height=625)
    page.insert_image(page.rect, stream=png_buf.getvalue())
    page.insert_text((65, 488), "HATCH LEGEND", fontsize=14, color=(0.06, 0.16, 0.32))
    for sx, _pk, _pb, _ps, lbl in horiz_entries:
        page.insert_text((sx / 2.0 + 55, 523), lbl, fontsize=11, color=(0.07, 0.09, 0.15))
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    est_id = _create_estimation(isolated_client, "EST-2026-302")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.53",
            "datum_label": "Gate Level",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("hatched_bottom_legend.pdf", pdf_bytes, "application/pdf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    # Exact 4 hatched zones matched, offset (+4.53) applied cleanly in Decimal; white void stays uncolored!
    assert len(ws["levels"]) == 4
    assert len(ws["zones"]) == 4
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-0.97"),
        Decimal("-1.97"),
        Decimal("-2.97"),
        Decimal("-3.97"),
    ]
    assert [Decimal(l["raw_elevation_m"]) for l in ws["levels"]] == [
        Decimal("-5.50"),
        Decimal("-6.50"),
        Decimal("-7.50"),
        Decimal("-8.50"),
    ]
    # Unhatched white room center (1150/1800=0.639, 680/1250=0.544) must NOT be colored
    for z in ws["zones"]:
        zp = ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]]).buffer(0)
        assert not zp.contains(ShapelyPoint(1150 / w, 680 / h))


# ---------------------------------------------------------------------------
# 4. Native DXF with HATCH Entities + 3-Column Legend + Multi-Level Row
# ---------------------------------------------------------------------------


def test_condition1_2_dxf_hatches_three_column_legend_and_multi_level_row(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Verify native DXF HATCH rendering & matching with a 3-column (`Label | Swatch | Level`)
    legend table including a multi-level entry (`-3.10 m / -3.80 M DMD`)."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()

    # Outer sheet boundary (0..120 x 0..80)
    msp.add_lwpolyline([(0, 0), (120, 0), (120, 80), (0, 80)], close=True)
    # Right-side vertical divider at x=86
    msp.add_line((86, 0), (86, 80))

    def _add_hatched_rect(x0: float, y0: float, x1: float, y1: float, pattern: str, aci: int, angle: float = 0.0) -> None:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        msp.add_lwpolyline(pts, close=True)
        h_ent = msp.add_hatch(color=aci)
        if pattern == "SOLID":
            h_ent.set_solid_fill(color=aci)
        else:
            h_ent.set_pattern_fill(pattern, scale=1.0, angle=angle)
        h_ent.paths.add_polyline_path(pts, is_closed=True)

    # Plot zones on left (x in 6..78)
    _add_hatched_rect(8, 44, 40, 72, "SOLID", aci=5)              # Blue solid -> -1.20 M DMD
    _add_hatched_rect(46, 44, 78, 72, "ANSI31", aci=7, angle=0)   # +45° black hatch -> -2.40 M DMD
    _add_hatched_rect(8, 10, 44, 36, "CROSS", aci=1, angle=0)     # Red cross-hatch -> -3.80 M DMD (multi-level row)

    # 3-Column Legend Table on right (x in 88..118): [Label] | [Swatch] | [Level(s)]
    msp.add_text("EXCAVATION LEVELS", dxfattribs={"height": 2.0}).set_placement((90, 72))
    legend_spec = [
        (60, "Zone A", "SOLID", 5, 0.0, "-1.20 M DMD"),
        (48, "Zone B", "ANSI31", 7, 0.0, "-2.40 M DMD"),
        (36, "Zone C", "CROSS", 1, 0.0, "-3.10 m / -3.80 M DMD"),
    ]
    for ly, lbl, pat, aci, ang, elev_txt in legend_spec:
        msp.add_text(lbl, dxfattribs={"height": 1.6}).set_placement((88.5, ly + 1.2))
        _add_hatched_rect(96.5, ly, 102.5, ly + 4.5, pat, aci=aci, angle=ang)
        msp.add_text(elev_txt, dxfattribs={"height": 1.5}).set_placement((104.0, ly + 1.2))

    dxf_path = tmp_path / "c12_dxf_hatches.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-303")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("c12_dxf_hatches.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-1.20"),
        Decimal("-2.40"),
        Decimal("-3.80"),
    ]
    # Verify multi-level row preserved secondary level (-3.10) in pin audit trail
    deepest_pins = [p for p in ws["pins"] if Decimal(p["excavation_level_dmd"]) == Decimal("-3.80")]
    assert deepest_pins and "-3.10" in deepest_pins[0]["raw_text"]


# ---------------------------------------------------------------------------
# 5. Sub-Mode Routing: 1.1 Preserved, Legacy Fallback, Unmatched & Missing Legend
# ---------------------------------------------------------------------------


def test_condition1_submode_routing_preserves_1_1_and_handles_legacy_fallback_and_unmatched(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Verify clean sub-mode isolation:
    1. Condition 1.1 default still extracts direct labels identically.
    2. Legacy persisted DB rows with retired sub-mode strings coerce safely to 1.1, while
       unsupported sub-modes in API requests fail validation with 422.
    3. Condition 1.2 on a drawing with an unmatched extra color leaves it unmatched with warning.
    4. Condition 1.2 on a drawing with NO legend returns 0 levels + advisory (never falls back to 1.1).
    """
    from app.schemas.canonical import Condition1SubMode, SiteParametersConfig

    # Build a simple Condition 1.1 DXF (no legend, direct labels)
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (80, 0), (80, 60), (0, 60)], close=True)
    msp.add_lwpolyline([(10, 10), (35, 10), (35, 50), (10, 50)], close=True)
    msp.add_text("-1.80 DMD", dxfattribs={"height": 1.5}).set_placement((18, 30))
    msp.add_lwpolyline([(45, 10), (70, 10), (70, 50), (45, 50)], close=True)
    msp.add_text("-3.20 DMD", dxfattribs={"height": 1.5}).set_placement((52, 30))
    dxf_path = tmp_path / "direct_1_1.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-304")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("direct_1_1.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )

    # 1. Default Condition 1.1 extracts both direct levels
    ws_11 = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()
    assert len(ws_11["levels"]) == 2
    assert [Decimal(l["excavation_level_dmd"]) for l in ws_11["levels"]] == [
        Decimal("-1.80"),
        Decimal("-3.20"),
    ]
    assert all(l["detection_source"] != DetectionSource.LEGEND_SWATCH.value for l in ws_11["levels"])

    # 2. Legacy persisted JSON with retired sub-mode coerces safely to Condition 1.1;
    #    new API requests reject unsupported sub-modes with 422.
    legacy_cfg = SiteParametersConfig.model_validate_json(
        '{"datum_mode":"DMD_DIRECT","datum_offset_m":"0.00","gwt_dmd":"1.00",'
        '"extraction_condition":"CONDITION_1_DIRECT","condition1_sub_mode":"RETIRED_LEGACY_SUB_MODE"}'
    )
    assert legacy_cfg.condition1_sub_mode == Condition1SubMode.CONDITION_1_1_DIRECT_LABELS
    assert legacy_cfg.gwt_dmd == Decimal("1.00")

    bad_resp = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"condition1_sub_mode": "RETIRED_LEGACY_SUB_MODE"},
    )
    assert bad_resp.status_code == 422

    # 3. Condition 1.2 on no-legend drawing returns 0 levels + warning (does NOT fall back to 1.1)
    ws_12_noleg = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"condition1_sub_mode": "1.2"},
    ).json()
    assert ws_12_noleg["levels"] == []
    assert any("legend table" in w.lower() for w in ws_12_noleg["warnings"])

    # 4. Condition 1.2 with an unmatched extra colored zone not in legend -> leaves it unmatched + warns
    w, h = 1400, 900
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    _draw_pattern_on_canvas(img, 80, 120, 440, 760, "solid", bgr=(220, 100, 40), border=True)   # Matches Blue
    _draw_pattern_on_canvas(img, 500, 120, 860, 760, "solid", bgr=(40, 210, 230), border=True)  # Unmatched Yellow!
    cv2.rectangle(img, (960, 100), (1340, 420), (30, 41, 59), 2)
    _draw_pattern_on_canvas(img, 990, 180, 1070, 225, "solid", bgr=(220, 100, 40), border=True)
    _draw_pattern_on_canvas(img, 990, 270, 1070, 315, "solid", bgr=(60, 160, 50), border=True)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    f_hdr = storage_module._load_font(22, bold=True)
    f_row = storage_module._load_font(20, bold=False)
    dr.text((990, 120), "LEGEND", fill=(15, 41, 82), font=f_hdr)
    dr.text((1090, 190), "-1.50 M DMD", fill=(17, 24, 39), font=f_row)
    dr.text((1090, 280), "-3.00 M DMD", fill=(17, 24, 39), font=f_row)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")

    est_id_2 = _create_estimation(isolated_client, "EST-2026-305")
    isolated_client.put(
        f"/api/estimations/{est_id_2}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "1.2",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id_2}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("unmatched_zone.png", buf.getvalue(), "image/png"))],
    )
    ws_unm = isolated_client.post(f"/api/estimations/{est_id_2}/extract", json={}).json()
    assert len(ws_unm["levels"]) == 1
    assert Decimal(ws_unm["levels"][0]["excavation_level_dmd"]) == Decimal("-1.50")
    assert any("unmatched" in w.lower() for w in ws_unm["warnings"])


# ---------------------------------------------------------------------------
# 6. Real-World Benchmark Verification (`Docs/DEW-1-P698D-R1.pdf`)
# ---------------------------------------------------------------------------


def _find_repo_doc(repo_root: Path, filename: str) -> Path | None:
    """Locate a real-world test drawing anywhere under `Docs/` (supports reorganized subfolders)."""
    docs_dir = repo_root / "Docs"
    if not docs_dir.exists():
        return None
    direct = docs_dir / filename
    if direct.is_file():
        return direct
    return next((p for p in docs_dir.rglob(filename) if p.is_file()), None)


def test_condition1_2_real_world_benchmark_pdf_dew_1_p698d_r1() -> None:
    """Real-world verification on `DEW-1-P698D-R1.pdf`: extracts all 16 embedded legend
    swatches from the 3-column right-side legend table and matches excavation polygons cleanly."""
    repo_root = Path(__file__).resolve().parents[2]
    pdf_path = _find_repo_doc(repo_root, "DEW-1-P698D-R1.pdf")
    if pdf_path is None:
        pytest.skip("Real-world benchmark PDF DEW-1-P698D-R1.pdf not present.")

    layout = analyze_sheet_layout(pdf_path, legend_swatch_mode=True)
    sp = SiteParametersConfig(
        datum_mode=SiteDatumMode.DMD_DIRECT,
        datum_offset_m=Decimal("0.00"),
        gwt_dmd=Decimal("2.00"),
        extraction_condition=ExtractionCondition.CONDITION_1_DIRECT,
        condition1_sub_mode=Condition1SubMode.CONDITION_1_2_LEGEND_SWATCH,
    )

    leg = extract_legend_table(
        source_path=pdf_path,
        sheet_notes_text=layout.sheet_notes_text,
        site_parameters=sp,
        plot_crop_box=layout.plot_crop_box,
        plot_width_px=2400,
    )
    assert len(leg.entries) == 16
    assert leg.legend_bbox_norm is not None
    assert leg.legend_bbox_norm[0] >= 0.84  # Strictly confined to right-side legend strip
    extracted_dmds = [e.excavation_level_dmd for e in leg.entries]
    assert extracted_dmds[0] == Decimal("-0.97")
    assert extracted_dmds[-1] == Decimal("-4.89")
    assert len(set(extracted_dmds)) == 16

    res = run_condition1_legend_swatch_pipeline(
        primary_drawing_path=pdf_path,
        plot_image_path=None,
        content=DrawingDocumentContent(full_text=leg.full_sheet_text, spans=[]),
        plot_width_px=2400,
        plot_height_px=1700,
        natural_water_level_dmd=Decimal("2.00"),
        crop_box=layout.plot_crop_box,
        sheet_notes_text=layout.sheet_notes_text,
        site_parameters=sp,
    )
    assert len(res.levels) >= 14
    assert all(z.detection_source == DetectionSource.LEGEND_SWATCH.value for z in res.zones)
    assert all(
        ShapelyPolygon([(p.x, p.y) for p in z.points]).is_valid
        for z in res.zones
    )
    assert check_callout_overlaps(res.zones) == []
    assert check_callout_bounds(res.zones) == []


# ---------------------------------------------------------------------------
# 7. Phase 3 Pattern-Based Legend Table & Frontend-Backend Integration Tests
# ---------------------------------------------------------------------------


def _draw_vector_hatch_pdf_rect(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    kind: str,
    color: tuple[float, float, float] = (0.08, 0.08, 0.08),
    bg_fill: tuple[float, float, float] | None = None,
    spacing: float = 6.0,
    width: float = 0.9,
) -> None:
    """Draw native vector PDF hatch primitives (clipped inside `rect`) for true CAD-PDF tests."""
    shape = page.new_shape()
    shape.draw_rect(rect)
    shape.finish(color=(0.07, 0.09, 0.15), fill=bg_fill, width=1.4)
    shape.commit()

    if kind == "solid":
        return

    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    hshape = page.new_shape()
    if kind == "dots":
        r = max(1.0, width * 1.1)
        y = y0 + spacing * 0.5
        while y < y1 - 1.0:
            x = x0 + spacing * 0.5
            while x < x1 - 1.0:
                hshape.draw_circle((x, y), r)
                x += spacing
            y += spacing
        hshape.finish(color=color, fill=color, width=0.3)
        hshape.commit()
        return

    angles_map: dict[str, list[float]] = {
        "diag_pos45": [45.0],
        "diag_neg45": [135.0],
        "horiz": [0.0],
        "vert": [90.0],
        "cross_45": [45.0, 135.0],
        "grid_0_90": [0.0, 90.0],
    }
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    diag = math.hypot(x1 - x0, y1 - y0) + spacing * 2.0

    def _clip_line(px1: float, py1: float, px2: float, py2: float):
        dx, dy = px2 - px1, py2 - py1
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, px1 - x0), (dx, x1 - px1), (-dy, py1 - y0), (dy, y1 - py1)):
            if abs(p) < 1e-9:
                if q < 0:
                    return None
            else:
                r_val = q / p
                if p < 0:
                    if r_val > t1:
                        return None
                    t0 = max(t0, r_val)
                else:
                    if r_val < t0:
                        return None
                    t1 = min(t1, r_val)
        if t1 <= t0:
            return None
        return (px1 + t0 * dx, py1 + t0 * dy), (px1 + t1 * dx, py1 + t1 * dy)

    for ang in angles_map[kind]:
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        off = -diag
        while off <= diag:
            ox, oy = cx + off * nx, cy + off * ny
            seg = _clip_line(ox - diag * ux, oy - diag * uy, ox + diag * ux, oy + diag * uy)
            if seg is not None:
                hshape.draw_line(seg[0], seg[1])
            off += spacing
    hshape.finish(color=color, width=width)
    hshape.commit()


def test_condition1_2_native_vector_hatched_pdf_and_mixed_tinted_hatches_end_to_end(
    isolated_client: TestClient,
) -> None:
    """Verify Condition 1.2 end-to-end via HTTP API on BOTH:
    1. Native Vector PDF with true vector hatch lines (`+45°`, `-45°`, `0°`, `90°`, `±45°`,
       nested `0°/90°` grid pit) -> 6/6 levels, exact nested pit subtraction, Stage 5 PDF export.
    2. Vector PDF mixing light-gray vs. medium-gray solid fills, solid light-blue vs. light-blue
       + black `+45°` hatch, tinted green + `-45°` hatch, yellow solid, red `+45°` hatch, and
       dots -> 8/8 levels, 8/8 zones, zero inter-hatch sliver false positives.
    """
    # --- Part A: 6-Pattern Native Vector Hatched PDF with Nested Pit ---
    doc_a = pymupdf.open()
    page_a = doc_a.new_page(width=900, height=600)
    sh = page_a.new_shape()
    sh.draw_rect(pymupdf.Rect(15, 15, 885, 585))
    sh.draw_line((660, 15), (660, 585))
    sh.finish(color=(0.1, 0.15, 0.25), width=1.6)
    sh.commit()

    _draw_vector_hatch_pdf_rect(page_a, pymupdf.Rect(45, 45, 225, 250), "diag_pos45", spacing=6.0)
    _draw_vector_hatch_pdf_rect(page_a, pymupdf.Rect(245, 45, 425, 250), "diag_neg45", spacing=6.0)
    _draw_vector_hatch_pdf_rect(page_a, pymupdf.Rect(445, 45, 625, 250), "horiz", spacing=5.5)
    _draw_vector_hatch_pdf_rect(page_a, pymupdf.Rect(45, 285, 225, 540), "vert", spacing=6.0)
    _draw_vector_hatch_pdf_rect(page_a, pymupdf.Rect(255, 285, 625, 540), "cross_45", spacing=7.0)
    _draw_vector_hatch_pdf_rect(
        page_a, pymupdf.Rect(380, 365, 505, 465), "grid_0_90", bg_fill=(1.0, 1.0, 1.0), spacing=6.5
    )

    page_a.insert_text((685, 65), "EXCAVATION LEVELS", fontsize=12, color=(0.06, 0.16, 0.32))
    rows_a = [
        (95, "diag_pos45", 6.0, "-1.20 M DMD"),
        (145, "diag_neg45", 6.0, "-2.10 M DMD"),
        (195, "horiz", 5.5, "-3.00 M DMD"),
        (245, "vert", 6.0, "-3.80 M DMD"),
        (295, "cross_45", 7.0, "-4.60 M DMD"),
        (345, "grid_0_90", 6.5, "-5.40 M DMD"),
    ]
    for ry, kind, sp, lbl in rows_a:
        _draw_vector_hatch_pdf_rect(page_a, pymupdf.Rect(685, ry, 738, ry + 26), kind, spacing=sp)
        page_a.insert_text((748, ry + 17), lbl, fontsize=10, color=(0.07, 0.09, 0.15))
    pdf_a_bytes = doc_a.tobytes()
    doc_a.close()

    est_a = _create_estimation(isolated_client, "EST-2026-310")
    isolated_client.put(
        f"/api/estimations/{est_a}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "datum_label": None,
            "gwt_dmd": "2.00",
            "egl_dmd": None,
            "plot_length_m": None,
            "plot_width_m": None,
            "plot_area_sqm": "1200.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
            "default_pile_cap_depth_m": None,
            "default_pcc_thickness_m": "0.10",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_a}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("vector_hatches_6lvl.pdf", pdf_a_bytes, "application/pdf"))],
    )
    ws_a = isolated_client.post(
        f"/api/estimations/{est_a}/extract",
        json={
            "extraction_mode": "DIRECT_EXCAVATION",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    ).json()
    assert [Decimal(l["excavation_level_dmd"]) for l in ws_a["levels"]] == [
        Decimal("-1.20"),
        Decimal("-2.10"),
        Decimal("-3.00"),
        Decimal("-3.80"),
        Decimal("-4.60"),
        Decimal("-5.40"),
    ]
    assert len(ws_a["zones"]) == 6
    zones_a = {Decimal(z["excavation_level_dmd"]): z for z in ws_a["zones"]}
    assert zones_a[Decimal("-5.40")]["nesting_depth"] == 1
    assert zones_a[Decimal("-5.40")]["parent_zone_id"] == zones_a[Decimal("-4.60")]["zone_id"]

    # --- Part B: 8-Level Gray Solids + Tinted-Background Hatches + Colored Hatch + Dots ---
    doc_b = pymupdf.open()
    page_b = doc_b.new_page(width=960, height=640)
    sh_b = page_b.new_shape()
    sh_b.draw_rect(pymupdf.Rect(15, 15, 945, 625))
    sh_b.draw_line((690, 15), (690, 625))
    sh_b.finish(color=(0.1, 0.15, 0.25), width=1.6)
    sh_b.commit()

    specs_b = [
        ("solid", (0.80, 0.80, 0.80), (0.80, 0.80, 0.80), 6.0, "-0.80 M DMD"),
        ("solid", (0.48, 0.48, 0.48), (0.48, 0.48, 0.48), 6.0, "-1.50 M DMD"),
        ("solid", (0.65, 0.82, 0.96), (0.65, 0.82, 0.96), 6.0, "-2.20 M DMD"),
        ("diag_pos45", (0.08, 0.08, 0.08), (0.65, 0.82, 0.96), 6.5, "-2.90 M DMD"),
        ("diag_neg45", (0.08, 0.08, 0.08), (0.72, 0.92, 0.74), 6.5, "-3.60 M DMD"),
        ("solid", (0.98, 0.92, 0.45), (0.98, 0.92, 0.45), 6.0, "-4.30 M DMD"),
        ("diag_pos45", (0.85, 0.15, 0.15), None, 6.0, "-5.00 M DMD"),
        ("dots", (0.10, 0.10, 0.10), None, 7.0, "-5.80 M DMD"),
    ]
    for idx, (kind, col, bg, sp, _lbl) in enumerate(specs_b):
        rx0 = 40 + (idx % 4) * 155
        ry0 = 55 + (idx // 4) * 275
        _draw_vector_hatch_pdf_rect(
            page_b, pymupdf.Rect(rx0, ry0, rx0 + 135, ry0 + 230), kind, color=col, bg_fill=bg, spacing=sp
        )
    page_b.insert_text((710, 58), "LEGEND", fontsize=12, color=(0.06, 0.16, 0.32))
    for idx, (kind, col, bg, sp, lbl) in enumerate(specs_b):
        ry = 82 + idx * 52
        _draw_vector_hatch_pdf_rect(
            page_b, pymupdf.Rect(710, ry, 762, ry + 26), kind, color=col, bg_fill=bg, spacing=sp
        )
        page_b.insert_text((774, ry + 17), lbl, fontsize=10, color=(0.07, 0.09, 0.15))
    pdf_b_bytes = doc_b.tobytes()
    doc_b.close()

    est_b = _create_estimation(isolated_client, "EST-2026-311")
    isolated_client.put(
        f"/api/estimations/{est_b}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_b}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("mixed_gray_tinted_8lvl.pdf", pdf_b_bytes, "application/pdf"))],
    )
    ws_b = isolated_client.post(
        f"/api/estimations/{est_b}/extract",
        json={
            "extraction_mode": "DIRECT_EXCAVATION",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    ).json()
    assert [Decimal(l["excavation_level_dmd"]) for l in ws_b["levels"]] == [
        Decimal("-0.80"),
        Decimal("-1.50"),
        Decimal("-2.20"),
        Decimal("-2.90"),
        Decimal("-3.60"),
        Decimal("-4.30"),
        Decimal("-5.00"),
        Decimal("-5.80"),
    ]
    assert len(ws_b["zones"]) == 8
    assert ws_b["warnings"] == []


def test_condition1_2_touching_hatched_raster_png_with_left_legend_and_nested_dotted_pit(
    isolated_client: TestClient,
) -> None:
    """Verify Condition 1.2 on a pure raster PNG (zero vectors) where `+45°` and `-45°` hatched
    zones touch along a shared wall, a nested `dots` pit sits inside a `cross_45` slab, an
    unhatched white room sits alongside them, and the legend table is on the LEFT side."""
    w, h = 1900, 1200
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    cv2.rectangle(canvas, (30, 80), (430, 620), (30, 41, 59), 2)
    leg_specs = [
        (165, "diag_pos45", 11, "A: -1.40 M DMD"),
        (260, "diag_neg45", 11, "B: -2.60 M DMD"),
        (355, "cross_45", 12, "C: -3.75 M DMD"),
        (450, "dots", 12, "D: -5.10 M DMD"),
    ]
    for ry, kind, sp, _txt in leg_specs:
        _draw_pattern_on_canvas(canvas, 55, ry, 145, ry + 52, kind, spacing=sp, thickness=2)

    # Touching +45° and -45° zones sharing vertical wall at x=1120
    _draw_pattern_on_canvas(canvas, 540, 100, 1120, 520, "diag_pos45", spacing=11, thickness=2)
    _draw_pattern_on_canvas(canvas, 1120, 100, 1780, 520, "diag_neg45", spacing=11, thickness=2)
    # Outer cross_45 slab enclosing nested dots lift pit + white unhatched room
    _draw_pattern_on_canvas(canvas, 540, 620, 1460, 1100, "cross_45", spacing=12, thickness=2)
    _draw_pattern_on_canvas(canvas, 860, 740, 1140, 970, "dots", spacing=12, thickness=2)
    cv2.rectangle(canvas, (1520, 620), (1780, 1100), (17, 24, 39), 2)

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f_hdr = storage_module._load_font(26, bold=True)
    f_row = storage_module._load_font(22, bold=False)
    draw.text((55, 100), "HATCH LEGEND", fill=(15, 41, 82), font=f_hdr)
    for ry, _k, _sp, txt in leg_specs:
        draw.text((162, ry + 12), txt, fill=(17, 24, 39), font=f_row)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")

    est_id = _create_estimation(isolated_client, "EST-2026-312")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("touching_hatches_left_legend.png", buf.getvalue(), "image/png"))],
    )
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={
            "extraction_mode": "DIRECT_EXCAVATION",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    ).json()
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-1.40"),
        Decimal("-2.60"),
        Decimal("-3.75"),
        Decimal("-5.10"),
    ]
    assert len(ws["zones"]) == 4
    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    assert zones_by_dmd[Decimal("-5.10")]["nesting_depth"] == 1
    assert zones_by_dmd[Decimal("-5.10")]["parent_zone_id"] == zones_by_dmd[Decimal("-3.75")]["zone_id"]
    for z in ws["zones"]:
        zp = ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]]).buffer(0)
        assert not zp.contains(ShapelyPoint(1650 / w, 860 / h)), "Unhatched white room must stay uncolored"
        assert zp.centroid.x > 0.24, "Left-side legend must not leak into plot zones"


def test_condition1_2_jpeg_upload_and_multicolumn_bottom_pattern_legend(
    isolated_client: TestClient,
) -> None:
    """Verify `.jpg` upload validation + `RASTER_IMAGE_NATIVE` vaulting + Condition 1.2 matching
    across JPEG compression artifacts (Q=78) and a 2x3 multi-column bottom pattern legend."""
    w, h = 1800, 1280
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    specs = [
        ("solid", (220, 110, 45), 10, "Z1: -1.10 M DMD"),
        ("diag_pos45", (20, 20, 20), 11, "Z2: -2.20 M DMD"),
        ("diag_neg45", (20, 20, 20), 11, "Z3: -3.30 M DMD"),
        ("horiz", (40, 155, 45), 10, "Z4: -4.40 M DMD"),
        ("vert", (40, 40, 210), 10, "Z5: -5.50 M DMD"),
        ("dots", (20, 20, 20), 12, "Z6: -6.60 M DMD"),
    ]
    for idx, (kind, bgr, sp, _txt) in enumerate(specs):
        x0 = 90 + (idx % 3) * 550
        y0 = 70 + (idx // 3) * 390
        _draw_pattern_on_canvas(canvas, x0, y0, x0 + 470, y0 + 330, kind, bgr=bgr, spacing=sp, thickness=2)

    cv2.rectangle(canvas, (70, 895), (1730, 1235), (30, 41, 59), 2)
    for idx, (kind, bgr, sp, _txt) in enumerate(specs):
        sx = 110 + (idx % 3) * 530
        sy = 975 + (idx // 3) * 110
        _draw_pattern_on_canvas(canvas, sx, sy, sx + 95, sy + 52, kind, bgr=bgr, spacing=sp, thickness=2)

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f_hdr = storage_module._load_font(26, bold=True)
    f_row = storage_module._load_font(22, bold=False)
    draw.text((110, 915), "EXCAVATION LEVELS LEGEND", fill=(15, 41, 82), font=f_hdr)
    for idx, (_k, _b, _sp, txt) in enumerate(specs):
        sx = 110 + (idx % 3) * 530
        sy = 975 + (idx // 3) * 110
        draw.text((sx + 115, sy + 12), txt, fill=(17, 24, 39), font=f_row)
    jpg_buf = io.BytesIO()
    pil.save(jpg_buf, format="JPEG", quality=78)

    est_id = _create_estimation(isolated_client, "EST-2026-313")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    )
    up_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("scan_pattern_legend.jpg", jpg_buf.getvalue(), "image/jpeg"))],
    )
    assert up_resp.status_code == 201
    doc_info = up_resp.json()["structural_drawings"][0]
    assert doc_info["file_format"] == "JPG"
    assert doc_info["conversion_engine"] == "RASTER_IMAGE_NATIVE"

    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={
            "extraction_mode": "DIRECT_EXCAVATION",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    ).json()
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-1.10"),
        Decimal("-2.20"),
        Decimal("-3.30"),
        Decimal("-4.40"),
        Decimal("-5.50"),
        Decimal("-6.60"),
    ]
    assert len(ws["zones"]) == 6


def test_frontend_contract_matrix_condition2_and_3_unaffected_by_condition1_submode(
    isolated_client: TestClient,
) -> None:
    """Verify exact Phase 2 Frontend payload shapes across Condition 2 (`PILE_LAYOUT`) and
    Condition 3 (`FOUNDATION_BOF`) so `condition1_sub_mode` on `SiteParametersRequest` never
    hijacks Condition 2 or Condition 3 extraction routing."""
    # Condition 2 Pile Layout PDF (COL - Cap - PCC = -2.00 - 1.50 - 0.10 = -3.60)
    pdf_c2 = pymupdf.open()
    p2 = pdf_c2.new_page(width=842, height=595)
    p2.draw_rect(pymupdf.Rect(90, 90, 720, 480), color=(0.1, 0.1, 0.1), width=1.2)
    p2.insert_text((150, 220), "PILE LAYOUT - PC1 COL = -2.00 M DMD", fontsize=12)
    c2_bytes = pdf_c2.tobytes()
    pdf_c2.close()

    est_c2 = _create_estimation(isolated_client, "EST-2026-314")
    sp_c2 = isolated_client.put(
        f"/api/estimations/{est_c2}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "datum_label": None,
            "gwt_dmd": "1.50",
            "egl_dmd": None,
            "plot_length_m": None,
            "plot_width_m": None,
            "plot_area_sqm": None,
            "extraction_condition": "CONDITION_2_PILE_CAP",
            "condition1_sub_mode": "CONDITION_1_1_DIRECT_LABELS",
            "default_pile_cap_depth_m": "1.50",
            "default_pcc_thickness_m": "0.10",
        },
    )
    assert sp_c2.status_code == 200
    isolated_client.post(
        f"/api/estimations/{est_c2}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("pile_layout.pdf", c2_bytes, "application/pdf"))],
    )
    # Exact payload UploadWorkspace sends for Condition 2 (NO condition1_sub_mode key!)
    ws_c2 = isolated_client.post(
        f"/api/estimations/{est_c2}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()
    assert ws_c2["detected_mode"] == "PILE_LAYOUT"
    assert [Decimal(l["excavation_level_dmd"]) for l in ws_c2["levels"]] == [Decimal("-3.60")]

    # Condition 3 Foundation Layout PDF (BOF - PCC = -3.20 - 0.10 = -3.30)
    pdf_c3 = pymupdf.open()
    p3 = pdf_c3.new_page(width=842, height=595)
    p3.draw_rect(pymupdf.Rect(90, 90, 720, 480), color=(0.1, 0.1, 0.1), width=1.2)
    p3.insert_text((150, 220), "FOUNDATION LAYOUT - F1 BOF = -3.20 M DMD", fontsize=12)
    c3_bytes = pdf_c3.tobytes()
    pdf_c3.close()

    est_c3 = _create_estimation(isolated_client, "EST-2026-315")
    isolated_client.put(
        f"/api/estimations/{est_c3}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "datum_label": None,
            "gwt_dmd": "1.50",
            "egl_dmd": None,
            "plot_length_m": None,
            "plot_width_m": None,
            "plot_area_sqm": None,
            "extraction_condition": "CONDITION_3_FOUNDATION_BOF",
            "condition1_sub_mode": "CONDITION_1_1_DIRECT_LABELS",
            "default_pile_cap_depth_m": None,
            "default_pcc_thickness_m": "0.10",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_c3}/documents",
        data={"extraction_mode": "FOUNDATION_LAYOUT"},
        files=[("structural_drawings", ("foundation_layout.pdf", c3_bytes, "application/pdf"))],
    )
    ws_c3 = isolated_client.post(
        f"/api/estimations/{est_c3}/extract",
        json={"extraction_mode": "FOUNDATION_LAYOUT"},
    ).json()
    assert ws_c3["detected_mode"] == "FOUNDATION_LAYOUT"
    assert [Decimal(l["excavation_level_dmd"]) for l in ws_c3["levels"]] == [Decimal("-3.30")]


# ---------------------------------------------------------------------------
# 8. Real-World AutoCAD DWG Schedule + Curved Hatch Plot Verification (`R8GO`)
# ---------------------------------------------------------------------------


def test_condition1_2_real_world_dwg_r8go_excavation_schedule_end_to_end(
    isolated_client: TestClient,
) -> None:
    """End-to-end verification on `R8GO-STI-POD-FNL-DWG-STR-030100-EXCAVATION.dwg`:
    1. Lossless zero-mutation DWG vaulting + conversion (handles paths with parentheses),
    2. Extracts all 8 `EXCAVATION SCHEDULE` rows (Local & DMD, auto `+3.50 m` datum offset)
       from Paperspace `Layout1`,
    3. Matches all 7 active excavation levels and 18 curved/rotated interior plot `HATCH`
       polygons accurately (0 white-corridor leaks, 0 warnings),
    4. Completes Stage 3 Engineer Approval and Stage 5 A3 Landscape PDF & Excel BOQ exports.
    """
    repo_root = Path(__file__).resolve().parents[2]
    dwg_path = _find_repo_doc(repo_root, "R8GO-STI-POD-FNL-DWG-STR-030100-EXCAVATION.dwg")
    if dwg_path is None:
        pytest.skip("Real-world DWG R8GO-STI-POD-FNL-DWG-STR-030100-EXCAVATION.dwg not present.")
    if not (find_accoreconsole() or find_oda_file_converter() or find_libredwg_converter()):
        pytest.skip("Local DWG->DXF converter (AutoCAD Core Console / ODA / LibreDWG) not available.")

    dwg_bytes = dwg_path.read_bytes()
    orig_sha = hashlib.sha256(dwg_bytes).hexdigest()

    est_id = _create_estimation(isolated_client, "EST-2026-R8GO-C12")
    sp_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "0.14",
            "extraction_condition": "CONDITION_1_DIRECT",
            "condition1_sub_mode": "CONDITION_1_2_LEGEND_SWATCH",
        },
    )
    assert sp_resp.status_code == 200

    up_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", (dwg_path.name, dwg_bytes, "application/acad"))],
    )
    assert up_resp.status_code in (200, 201), up_resp.text
    doc_meta = up_resp.json()["structural_drawings"][0]
    assert doc_meta["sha256_checksum"] == orig_sha
    assert doc_meta["conversion_status"] == "LOSSLESS_VERIFIED"
    assert doc_meta["integrity_verified"] is True

    ext_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert ext_resp.status_code == 200, ext_resp.text
    ws = ext_resp.json()

    # Exact +3.50 m datum offset auto-calibrated from Layout1 EXCAVATION SCHEDULE (LOCAL vs DMD)
    assert Decimal(ws["datum_offset_m"]) == Decimal("3.50")
    assert ws["warnings"] == []

    # Exact 7 active excavation levels (Schedule row 08 at -7.25/-3.75 has 0 plot hatches)
    expected_pairs = [
        (Decimal("-6.25"), Decimal("-2.75"), 1),
        (Decimal("-6.45"), Decimal("-2.95"), 7),
        (Decimal("-6.75"), Decimal("-3.25"), 4),
        (Decimal("-6.85"), Decimal("-3.35"), 2),
        (Decimal("-6.95"), Decimal("-3.45"), 1),
        (Decimal("-9.65"), Decimal("-6.15"), 2),
        (Decimal("-10.85"), Decimal("-7.35"), 1),
    ]
    assert len(ws["levels"]) == len(expected_pairs)
    actual_pairs = [
        (Decimal(lv["raw_elevation_m"]), Decimal(lv["excavation_level_dmd"]), lv["zones_count"])
        for lv in ws["levels"]
    ]
    assert actual_pairs == expected_pairs

    # Exact 18 curved & rotated interior plot polygons, all valid & collision-free
    assert len(ws["zones"]) == 18
    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert all(z.detection_source == DetectionSource.LEGEND_SWATCH.value for z in zone_models)
    assert all(ShapelyPolygon([(p.x, p.y) for p in z.points]).is_valid for z in zone_models)
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []

    # Downstream Stage 3 approval + Stage 5 A3 Landscape PDF & Excel BOQ export
    app_resp = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "0.14",
            "existing_ground_level_dmd": "3.50",
            "levels": [
                {
                    "level_id": lv["level_id"],
                    "excavation_level_dmd": lv["excavation_level_dmd"],
                    "raw_elevation_m": lv["raw_elevation_m"],
                    "source_member_tag": lv["source_member_tag"],
                    "color_hex": lv["color_hex"],
                    "zone_ids": lv["zone_ids"],
                }
                for lv in ws["levels"]
            ],
            "engineer_notes": ["Verified Condition 1.2 R8GO DWG schedule match."],
        },
    )
    assert app_resp.status_code == 200
    assert app_resp.json()["is_engineer_approved"] is True

    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    xls_resp = isolated_client.get(f"/api/estimations/{est_id}/export/excel")
    assert xls_resp.status_code == 200
    assert len(xls_resp.content) > 1000

    # Original file on disk must remain 100% byte-for-byte untouched
    assert hashlib.sha256(dwg_path.read_bytes()).hexdigest() == orig_sha


def test_condition1_1_layout_isolation_strictly_decoupled_from_condition1_2_hatch_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Condition 1.1 default `sheet_layout_isolator` matches `06719ad` baseline:
    - `legend_swatch_mode=False` (default, 1.1): excludes DXF HATCH footprints from layout extents
      and does NOT stroke HATCH boundaries onto `plot_base.png` (preventing false contour injection).
    - `legend_swatch_mode=True` (1.2 only): includes DXF HATCH footprints and strokes HATCH outlines.
    """
    dxf_path = tmp_path / "hatch_isolation_check.dxf"
    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    # Main structural box on the left (0..40 x 0..40)
    msp.add_lwpolyline([(0, 0), (40, 0), (40, 40), (0, 40)], close=True)
    # Detached HATCH polygon in the middle-right (52..72 x 0..40)
    hatch = msp.add_hatch(color=3)
    hatch.paths.add_polyline_path([(52, 0), (72, 0), (72, 40), (52, 40)], is_closed=True)
    # Right-side notes & title block frame (84..100 x 0..40)
    msp.add_line((84, 0), (84, 40))
    msp.add_lwpolyline([(84, 0), (100, 0), (100, 40), (84, 40)], close=True)
    msp.add_text("GENERAL NOTES", dxfattribs={"insert": (86, 35), "height": 0.5})
    msp.add_text("GATE LEVEL = +4.53 DMD", dxfattribs={"insert": (86, 30), "height": 0.5})
    msp.add_text("EXCAVATION NOTES", dxfattribs={"insert": (86, 25), "height": 0.5})
    msp.add_text("SCALE 1:100", dxfattribs={"insert": (86, 20), "height": 0.5})
    doc.saveas(str(dxf_path))

    # Condition 1.1 default (legend_swatch_mode=False): ignores detached HATCH, isolates left box only
    lay_11 = analyze_sheet_layout(dxf_path)
    # Condition 1.2 opt-in (legend_swatch_mode=True): includes HATCH & unions multi-zone blocks
    lay_12 = analyze_sheet_layout(dxf_path, legend_swatch_mode=True)
    assert lay_11.has_right_side_notes is True
    assert lay_12.has_right_side_notes is True
    assert lay_11.plot_crop_box.x_max < 0.50
    assert lay_12.plot_crop_box.x_max > 0.72

    # Verify plot_base.png rendering isolation: 1.1 does NOT draw HATCH outlines; 1.2 DOES
    from app.domains.drawing_extraction.sheet_layout_isolator import (
        render_cropped_high_dpi_plot_base,
    )
    from uuid import uuid4

    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", tmp_path / "est")
    full_crop = PlotCropBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0)
    p11, w11, h11 = render_cropped_high_dpi_plot_base(
        dxf_path, str(uuid4()), full_crop, target_width_px=800
    )
    p12, w12, h12 = render_cropped_high_dpi_plot_base(
        dxf_path, str(uuid4()), full_crop, target_width_px=800, legend_swatch_mode=True
    )
    img11 = cv2.imread(str(p11), cv2.IMREAD_GRAYSCALE)
    img12 = cv2.imread(str(p12), cv2.IMREAD_GRAYSCALE)
    assert img11 is not None and img12 is not None
    # HATCH box region (x in ~52%..72% of sheet): blank white in 1.1, stroked dark outline in 1.2
    dark_11 = int(np.count_nonzero(img11[:, int(w11 * 0.50) : int(w11 * 0.74)] < 200))
    dark_12 = int(np.count_nonzero(img12[:, int(w12 * 0.50) : int(w12 * 0.74)] < 200))
    assert dark_11 == 0
    assert dark_12 > 500

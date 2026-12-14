"""Automated tests for Condition 1 (`CONDITION_1_DIRECT`) Box-First Polygon Grouper.

Verifies:
1. Synthetic shoring plot PDF with 6 interior boxes (3× `-5.50`, 2× `-6.62`, 1× `-8.02`),
   exterior ground-anchor lines, outer shoring perimeter (>45%), and 1 blank unnumbered box
   with `datum_offset_m = +4.53`:
   - Exterior ground anchors, giant outer hull, and blank box are ignored.
   - Exactly 3 unique levels are produced (`Level 01: -0.97` [3 zones], `Level 02: -2.09`
     [2 zones], `Level 03: -3.49` [1 zone]).
   - All polygons within each group share the exact same unique `color_hex`.
   - Zero callout overlaps and strict `x <= 0.88` clamping.
2. Native `.dxf` interior `LWPOLYLINE` box-first grouping with exterior `LINE` anchors & blank box.
3. Pure raster/SHX plot (zero selectable PDF text) per-box masked RapidOCR reading & grouping.
"""

from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path

import ezdxf
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.drawing_extraction.callout_layout import (
    check_callout_bounds,
    check_callout_overlaps,
)
from app.schemas.canonical import PlotZone
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex_cond1.db"
    test_storage.mkdir(parents=True, exist_ok=True)
    test_engine = create_engine(
        f"sqlite:///{test_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    from app.domains.estimations import models as _est_models  # noqa: F401
    from app.domains.level_verification import models as _lv_models  # noqa: F401

    Base.metadata.create_all(bind=test_engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    test_engine.dispose()


def _create_estimation(client: TestClient, number: str) -> str:
    resp = client.post(
        "/api/estimations",
        json={
            "estimation_number": number,
            "estimation_date": "2026-04-12",
            "client_name": "EMAAR DEVELOPMENT PJSC",
            "project_title": "Shoring Layout Condition 1 Box-First Test",
            "consultant": "KHATIB & ALAMI",
            "shoring_contractor": "DUTCO BALFOUR BEATTY",
            "sign_and_stamp_enabled": True,
            "use_default_stamp": True,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _build_six_box_shoring_pdf() -> bytes:
    """Build a shoring plot PDF with outer perimeter (>45%), exterior anchors, 6 numbered boxes, 1 blank box."""
    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=700)

    # 1. Outer shoring wall boundary (> 45% of page area: 720x520 / 700000 = 53.5%) -> excluded from fill
    page.draw_rect(pymupdf.Rect(140, 90, 860, 610), color=(0, 0, 0), width=2.0)

    # 2. Exterior tie-back / ground-anchor lines radiating outside the shoring wall -> excluded
    for y in (150, 250, 350, 450, 550):
        page.draw_line(pymupdf.Point(40, y), pymupdf.Point(140, y), color=(0.3, 0.3, 0.3), width=1.0)
        page.draw_line(pymupdf.Point(860, y), pymupdf.Point(960, y), color=(0.3, 0.3, 0.3), width=1.0)

    # 3. Three interior boxes marked -5.50 (each ~2.6% of page area)
    boxes_minus_550 = [
        pymupdf.Rect(175, 130, 335, 245),
        pymupdf.Rect(375, 130, 535, 245),
        pymupdf.Rect(575, 130, 735, 245),
    ]
    for r in boxes_minus_550:
        page.draw_rect(r, color=(0, 0, 0), width=1.4)
        page.insert_text((r.x0 + 50, r.y0 + 62), "-5.50", fontsize=12)

    # 4. Two interior boxes marked -6.62
    boxes_minus_662 = [
        pymupdf.Rect(175, 290, 355, 420),
        pymupdf.Rect(395, 290, 575, 420),
    ]
    for r in boxes_minus_662:
        page.draw_rect(r, color=(0, 0, 0), width=1.4)
        page.insert_text((r.x0 + 55, r.y0 + 70), "-6.62", fontsize=12)

    # 5. One interior box marked -8.02
    box_minus_802 = pymupdf.Rect(615, 290, 820, 420)
    page.draw_rect(box_minus_802, color=(0, 0, 0), width=1.4)
    page.insert_text((box_minus_802.x0 + 65, box_minus_802.y0 + 70), "-8.02", fontsize=12)

    # 6. One blank unnumbered interior structural box -> must be ignored/uncolored
    blank_box = pymupdf.Rect(220, 460, 480, 575)
    page.draw_rect(blank_box, color=(0, 0, 0), width=1.4)

    data = doc.tobytes()
    doc.close()
    return data


def _build_four_box_shoring_dxf(tmp_path: Path) -> bytes:
    """Create a native DXF with outer shoring perimeter (>45%), exterior anchors, 4 numbered boxes, 1 blank."""
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 6  # meters
    msp = doc.modelspace()

    # Outer shoring boundary: 80m x 60m inside a 100m x 70m anchor span (>55% area)
    msp.add_lwpolyline([(10, 5), (90, 5), (90, 65), (10, 65)], close=True)
    # Exterior tie-back anchor lines
    for y in (15, 35, 55):
        msp.add_line((0, y), (10, y))
        msp.add_line((90, y), (100, y))

    # 2 interior boxes marked -1.50
    for x0 in (15, 42):
        msp.add_lwpolyline([(x0, 38), (x0 + 20, 38), (x0 + 20, 56), (x0, 56)], close=True)
        msp.add_text("-1.50", dxfattribs={"height": 1.2}).set_placement((x0 + 8, 46))

    # 2 interior boxes marked -4.20
    for x0 in (15, 42):
        msp.add_lwpolyline([(x0, 12), (x0 + 20, 12), (x0 + 20, 30), (x0, 30)], close=True)
        msp.add_text("-4.20", dxfattribs={"height": 1.2}).set_placement((x0 + 8, 20))

    # 1 blank unnumbered interior box
    msp.add_lwpolyline([(68, 12), (85, 12), (85, 30), (68, 30)], close=True)

    dxf_file = tmp_path / "shoring_cond1.dxf"
    doc.saveas(str(dxf_file))
    return dxf_file.read_bytes()


def _build_raster_shx_three_box_pdf() -> bytes:
    """Build a pure raster (zero selectable PDF text) shoring plot with 3 numbered boxes + 1 blank."""
    w, h = 1800, 1200
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = storage_module._load_font(44, bold=True)

    # Outer shoring boundary (>50% area) + exterior anchor strokes
    draw.rectangle((180, 120, 1620, 1080), outline=(15, 23, 42), width=5)
    for y in (260, 520, 780):
        draw.line((40, y, 180, y), fill=(60, 60, 60), width=3)
        draw.line((1620, y, 1760, y), fill=(60, 60, 60), width=3)

    # 2 interior boxes marked -5.50
    draw.rectangle((260, 200, 680, 520), outline=(15, 23, 42), width=5)
    draw.text((390, 330), "-5.50", fill=(15, 23, 42), font=font)

    draw.rectangle((760, 200, 1180, 520), outline=(15, 23, 42), width=5)
    draw.text((890, 330), "-5.50", fill=(15, 23, 42), font=font)

    # 1 interior box marked -6.62
    draw.rectangle((260, 620, 680, 940), outline=(15, 23, 42), width=5)
    draw.text((390, 750), "-6.62", fill=(15, 23, 42), font=font)

    # 1 blank unnumbered interior box -> discarded
    draw.rectangle((760, 620, 1180, 940), outline=(15, 23, 42), width=5)

    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=900, height=600)
    page.insert_image(page.rect, stream=png_buf.getvalue())
    assert page.get_text("text").strip() == ""
    data = doc.tobytes()
    doc.close()
    return data


def test_condition1_six_interior_boxes_grouping_color_assignment_and_anchor_exclusion(
    isolated_client: TestClient,
) -> None:
    """6 numbered boxes (3× -5.50, 2× -6.62, 1× -8.02) + blank box + anchors -> 3 exact color groups."""
    est_id = _create_estimation(isolated_client, "EST-2026-201")

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.53",
            "datum_label": "Gate Level",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "default_pcc_thickness_m": "0.10",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            (
                "structural_drawings",
                ("01_SHORING_LAYOUT_TEST.pdf", _build_six_box_shoring_pdf(), "application/pdf"),
            )
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    # Exactly 3 unique levels (blank box, outer perimeter hull, and exterior anchors ignored!)
    levels = ws["levels"]
    assert len(levels) == 3

    assert levels[0]["level_id"] == "Level 01"
    assert levels[0]["excavation_level_dmd"] == "-0.97"  # -5.50 + 4.53
    assert levels[0]["zones_count"] == 3
    assert levels[0]["required_drawdown_m"] == "2.97"

    assert levels[1]["level_id"] == "Level 02"
    assert levels[1]["excavation_level_dmd"] == "-2.09"  # -6.62 + 4.53
    assert levels[1]["zones_count"] == 2
    assert levels[1]["required_drawdown_m"] == "4.09"

    assert levels[2]["level_id"] == "Level 03"
    assert levels[2]["excavation_level_dmd"] == "-3.49"  # -8.02 + 4.53
    assert levels[2]["zones_count"] == 1
    assert levels[2]["required_drawdown_m"] == "5.49"

    # Exactly 6 zones & 6 box pins total
    zones = ws["zones"]
    pins = ws["pins"]
    assert len(zones) == 6
    assert len(pins) == 6

    # Verify every polygon in Level 01 shares the exact same color, distinct from Level 02 & Level 03
    lvl1_colors = {z["color_hex"] for z in zones if z["level_id"] == "Level 01"}
    lvl2_colors = {z["color_hex"] for z in zones if z["level_id"] == "Level 02"}
    lvl3_colors = {z["color_hex"] for z in zones if z["level_id"] == "Level 03"}
    assert len(lvl1_colors) == 1
    assert len(lvl2_colors) == 1
    assert len(lvl3_colors) == 1
    assert len(lvl1_colors | lvl2_colors | lvl3_colors) == 3

    # Verify zero callout pill overlaps and strict legend-safe x <= 0.88 clamping
    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []



def _draw_dashed_polygon(
    page: pymupdf.Page,
    vertices: list[tuple[float, float]],
    dash_len: float = 8.0,
    gap_len: float = 5.0,
) -> None:
    """Draw any arbitrary (rotated / L-shaped / polygonal) outline as disconnected dashed lines."""
    import math

    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        edge_len = math.hypot(dx, dy)
        if edge_len < 1e-6:
            continue
        ux, uy = dx / edge_len, dy / edge_len
        # Leave a real 2.5pt gap at corners too so Shapely endpoint bridging is exercised!
        dist = 2.5
        end_limit = max(dist, edge_len - 2.5)
        while dist < end_limit:
            nxt = min(dist + dash_len, end_limit)
            p1 = pymupdf.Point(x1 + ux * dist, y1 + uy * dist)
            p2 = pymupdf.Point(x1 + ux * nxt, y1 + uy * nxt)
            page.draw_line(p1, p2, color=(0.1, 0.1, 0.1), width=1.2)
            dist += dash_len + gap_len


def _build_vector_dashed_rotated_lshape_and_nested_pit_pdf() -> bytes:
    """Vector PDF with 3 dashed polygons marked -1.97 (including a rotated L-shape),
    2 dashed polygons marked -3.49 (1 nested inside the L-shape, 1 standalone),
    and 1 unnumbered outer shoring wall."""
    doc = pymupdf.open()
    page = doc.new_page(width=1100, height=760)

    # Unnumbered outer shoring wall (~75.8% of page area -> must NOT be colored)
    page.draw_rect(pymupdf.Rect(70, 50, 1030, 710), color=(0, 0, 0), width=2.0)

    # Polygon 1 (-1.97): Rotated 22° dashed L-shaped slab on left side
    l_cx, l_cy = 340.0, 370.0
    l_unrot = [
        (140, 140),
        (530, 140),
        (530, 320),
        (330, 320),
        (330, 590),
        (140, 590),
    ]
    l_rot = _rotate_points(l_unrot, l_cx, l_cy, 22.0)
    _draw_dashed_polygon(page, l_rot)
    l_label_pt = _rotate_points([(235, 455)], l_cx, l_cy, 22.0)[0]
    page.insert_text((l_label_pt[0] - 18, l_label_pt[1] + 4), "-1.97", fontsize=11)

    # Polygon 4 (-3.49): Nested rotated 22° dashed lift pit STRICTLY INSIDE L-shape's upper wing
    pit_unrot = [
        (355, 170),
        (495, 170),
        (495, 290),
        (355, 290),
    ]
    pit_rot = _rotate_points(pit_unrot, l_cx, l_cy, 22.0)
    _draw_dashed_polygon(page, pit_rot)
    pit_label_pt = _rotate_points([(425, 230)], l_cx, l_cy, 22.0)[0]
    page.insert_text((pit_label_pt[0] - 18, pit_label_pt[1] + 4), "-3.49", fontsize=11)

    # Polygon 2 (-1.97): Rotated 18° dashed rectangle top-right
    r2_cx, r2_cy = 815.0, 220.0
    r2_rot = _rotate_points(
        [(710, 145), (920, 145), (920, 295), (710, 295)],
        r2_cx,
        r2_cy,
        18.0,
    )
    _draw_dashed_polygon(page, r2_rot)
    page.insert_text((r2_cx - 18, r2_cy + 4), "-1.97", fontsize=11)

    # Polygon 3 (-1.97): Dashed rectangle bottom-right
    _draw_dashed_polygon(page, [(750, 470), (960, 470), (960, 620), (750, 620)])
    page.insert_text((835, 550), "-1.97", fontsize=11)

    # Polygon 5 (-3.49): Standalone rotated -16° dashed rectangle bottom-center
    r5_cx, r5_cy = 570.0, 545.0
    r5_rot = _rotate_points(
        [(480, 475), (660, 475), (660, 615), (480, 615)],
        r5_cx,
        r5_cy,
        -16.0,
    )
    _draw_dashed_polygon(page, r5_rot)
    page.insert_text((r5_cx - 18, r5_cy + 4), "-3.49", fontsize=11)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition1_vector_dashed_polygonize_containment_same_number_grouping_and_nested_subtraction(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """PyMuPDF + Shapely 2.2 reconstructs 5 dashed rotated/L-shaped polygons, groups by number,
    assigns identical group colors, ignores unnumbered outer wall, and subtracts nested pit net area."""
    from app.domains.drawing_extraction.vector_polygonizer import extract_vector_stage_only

    pdf_bytes = _build_vector_dashed_rotated_lshape_and_nested_pit_pdf()
    raw_pdf_path = tmp_path / "vector_dashed_lshape.pdf"
    raw_pdf_path.write_bytes(pdf_bytes)

    # 1. Verify Stage B vector polygonizer reconstructs all 5 dashed polygons directly from vector segments
    vec_stage = extract_vector_stage_only(primary_drawing_path=raw_pdf_path, crop_box=None)
    assert vec_stage.vector_segments_extracted >= 40
    assert vec_stage.vector_polygons_count >= 5

    # 2. Run full end-to-end Condition 1 extraction API
    est_id = _create_estimation(isolated_client, "EST-2026-207")
    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            (
                "structural_drawings",
                ("vector_dashed_lshape.pdf", pdf_bytes, "application/pdf"),
            )
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    # 3. Exactly 2 unique levels: Level 01 (-1.97, 3 zones) and Level 02 (-3.49, 2 zones)
    levels = ws["levels"]
    assert len(levels) == 2
    assert levels[0]["level_id"] == "Level 01"
    assert Decimal(levels[0]["excavation_level_dmd"]) == Decimal("-1.97")
    assert levels[0]["zones_count"] == 3

    assert levels[1]["level_id"] == "Level 02"
    assert Decimal(levels[1]["excavation_level_dmd"]) == Decimal("-3.49")
    assert levels[1]["zones_count"] == 2

    zones = ws["zones"]
    assert len(zones) == 5  # Unnumbered outer wall excluded!

    # 4. Same-number group color uniformity & inter-group distinctness
    lvl1_zones = [z for z in zones if z["level_id"] == "Level 01"]
    lvl2_zones = [z for z in zones if z["level_id"] == "Level 02"]
    assert len(lvl1_zones) == 3
    assert len(lvl2_zones) == 2
    assert len({z["color_hex"] for z in lvl1_zones}) == 1
    assert len({z["color_hex"] for z in lvl2_zones}) == 1
    assert lvl1_zones[0]["color_hex"] != lvl2_zones[0]["color_hex"]

    # 5. Nested pit inside rotated L-shaped slab: exact parent-child nesting & net area subtraction
    nested_pits = [z for z in lvl2_zones if z["parent_zone_id"] is not None]
    assert len(nested_pits) == 1
    nested_pit = nested_pits[0]
    parent_slab = next(z for z in lvl1_zones if z["zone_id"] == nested_pit["parent_zone_id"])

    assert len(parent_slab["points"]) >= 5  # Rotated dashed L-shape preserved!
    assert nested_pit["nesting_depth"] == 1
    assert nested_pit["z_index"] > parent_slab["z_index"]

    expected_net = Decimal(parent_slab["raw_area_sqm"]) - Decimal(nested_pit["raw_area_sqm"])
    actual_net = Decimal(parent_slab["area_sqm"])
    assert abs(actual_net - expected_net) <= Decimal("0.05")
    assert actual_net < Decimal(parent_slab["raw_area_sqm"])

    # 6. Zero callout overlaps and strict viewport bounds
    zone_models = [PlotZone.model_validate(z) for z in zones]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []



def test_condition1_dxf_interior_boxes_same_number_grouping(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Native DXF closed LWPOLYLINE interior boxes group cleanly by identical number with unique colors."""
    est_id = _create_estimation(isolated_client, "EST-2026-202")
    dxf_bytes = _build_four_box_shoring_dxf(tmp_path)

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("shoring_cond1.dxf", dxf_bytes, "application/dxf"))],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    levels = ws["levels"]
    assert len(levels) == 2
    assert levels[0]["level_id"] == "Level 01"
    assert levels[0]["excavation_level_dmd"] == "-1.50"
    assert levels[0]["zones_count"] == 2
    assert levels[1]["level_id"] == "Level 02"
    assert levels[1]["excavation_level_dmd"] == "-4.20"
    assert levels[1]["zones_count"] == 2
    assert len(ws["zones"]) == 4
    assert levels[0]["color_hex"] != levels[1]["color_hex"]


def test_condition1_raster_shx_boxes_per_box_ocr_grouping(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure raster/SHX shoring plot uses OpenCV interior box detection + per-box RapidOCR grouping."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    est_id = _create_estimation(isolated_client, "EST-2026-203")

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.53",
            "datum_label": "Gate Level",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            (
                "structural_drawings",
                ("shx_raster_shoring.pdf", _build_raster_shx_three_box_pdf(), "application/pdf"),
            )
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    levels = ws["levels"]
    assert len(levels) == 2
    assert levels[0]["level_id"] == "Level 01"
    assert Decimal(levels[0]["excavation_level_dmd"]) == Decimal("-0.97")
    assert levels[0]["zones_count"] == 2
    assert levels[1]["level_id"] == "Level 02"
    assert Decimal(levels[1]["excavation_level_dmd"]) == Decimal("-2.09")
    assert levels[1]["zones_count"] == 1
    assert len(ws["zones"]) == 3
    assert levels[0]["color_hex"] != levels[1]["color_hex"]


def _draw_dashed_rect(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    dash_len: float = 7.0,
    gap_len: float = 5.0,
) -> None:
    """Draw a realistic AutoCAD dashed (`- - -`) rectangular footing outline as separate segments."""
    # Top & bottom horizontal dashed edges
    x = x0
    while x < x1:
        nx = min(x + dash_len, x1)
        page.draw_line(pymupdf.Point(x, y0), pymupdf.Point(nx, y0), color=(0.1, 0.1, 0.1), width=1.1)
        page.draw_line(pymupdf.Point(x, y1), pymupdf.Point(nx, y1), color=(0.1, 0.1, 0.1), width=1.1)
        x += dash_len + gap_len
    # Left & right vertical dashed edges
    y = y0
    while y < y1:
        ny = min(y + dash_len, y1)
        page.draw_line(pymupdf.Point(x0, y), pymupdf.Point(x0, ny), color=(0.1, 0.1, 0.1), width=1.1)
        page.draw_line(pymupdf.Point(x1, y), pymupdf.Point(x1, ny), color=(0.1, 0.1, 0.1), width=1.1)
        y += dash_len + gap_len


def _build_sixteen_level_dashed_shoring_pdf() -> tuple[bytes, list[Decimal]]:
    """Build a realistic 16-level shoring plot with dashed (`- - -`) footing boxes & exterior noise."""
    doc = pymupdf.open()
    page = doc.new_page(width=1100, height=760)

    # Outer closed shoring wall perimeter (~65% of sheet)
    page.draw_rect(pymupdf.Rect(110, 70, 990, 690), color=(0, 0, 0), width=2.0)

    # Exterior ground anchors + road / neighbor annotations outside shoring wall (must be ignored!)
    for y in (140, 260, 380, 500, 620):
        page.draw_line(pymupdf.Point(25, y), pymupdf.Point(110, y), color=(0.3, 0.3, 0.3), width=1.0)
        page.draw_line(pymupdf.Point(990, y), pymupdf.Point(1075, y), color=(0.3, 0.3, 0.3), width=1.0)
    page.insert_text((20, 45), "ROAD 12.0M / BOUNDARY WALL", fontsize=9)
    page.insert_text((760, 735), "EXISTING NEIGHBOR PLOT 3.0M", fontsize=9)

    # 16 distinct local excavation levels arranged in a 4x4 grid of dashed (`- - -`) boxes
    local_levels = [
        Decimal("-5.50"), Decimal("-5.75"), Decimal("-6.00"), Decimal("-6.25"),
        Decimal("-6.50"), Decimal("-6.80"), Decimal("-7.10"), Decimal("-7.40"),
        Decimal("-7.75"), Decimal("-8.02"), Decimal("-8.35"), Decimal("-8.65"),
        Decimal("-9.00"), Decimal("-9.30"), Decimal("-9.65"), Decimal("-10.10"),
    ]

    for idx, local_val in enumerate(local_levels):
        row = idx // 4
        col = idx % 4
        bx0 = 145.0 + col * 205.0
        by0 = 105.0 + row * 140.0
        bx1 = bx0 + 165.0
        by1 = by0 + 105.0
        _draw_dashed_rect(page, bx0, by0, bx1, by1)
        page.insert_text((bx0 + 48.0, by0 + 58.0), f"{local_val:.2f}", fontsize=11)

    data = doc.tobytes()
    doc.close()
    return data, local_levels


def test_condition1_sixteen_dashed_box_levels_tight_snap_and_compact_callouts(
    isolated_client: TestClient,
) -> None:
    """16 distinct dashed-box levels -> 16 unique color groups, max_area < 12%, zero pill overlaps."""
    est_id = _create_estimation(isolated_client, "EST-2026-204")
    pdf_bytes, local_levels = _build_sixteen_level_dashed_shoring_pdf()

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.53",
            "datum_label": "Gate Level",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            (
                "structural_drawings",
                ("16_level_dashed_shoring.pdf", pdf_bytes, "application/pdf"),
            )
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    # 1. All 16 unique levels extracted (Level 01 .. Level 16) with 16 distinct colors
    levels = ws["levels"]
    assert len(levels) == 16
    assert [lvl["level_id"] for lvl in levels] == [f"Level {i:02d}" for i in range(1, 17)]
    assert len({lvl["color_hex"] for lvl in levels}) == 16

    expected_dmds = sorted((v + Decimal("4.53") for v in local_levels), reverse=True)
    actual_dmds = [Decimal(lvl["excavation_level_dmd"]) for lvl in levels]
    assert actual_dmds == expected_dmds

    # 2. Zero giant merged polygons: every snapped zone has normalized area < 12%
    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert len(zone_models) == 16
    for z in zone_models:
        pts = z.points
        shoelace = abs(
            sum(
                pts[i].x * pts[(i + 1) % len(pts)].y - pts[(i + 1) % len(pts)].x * pts[i].y
                for i in range(len(pts))
            )
        ) * 0.5
        assert shoelace < 0.12, f"Zone {z.zone_id} exceeded 12% plot cap: {shoelace:.4f}"

    # 3. All 16 callout pills have zero overlaps and stay strictly clamped inside x <= 0.88
    visible_pills = [z for z in zone_models if z.show_callout]
    assert len(visible_pills) == 16
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []


def _rotate_points(
    pts: list[tuple[float, float]],
    cx: float,
    cy: float,
    angle_deg: float,
) -> list[tuple[float, float]]:
    """Rotate 2D points around `(cx, cy)` by `angle_deg` degrees."""
    import math

    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    out: list[tuple[float, float]] = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


def _build_rotated_32deg_l_shaped_plot_pdf() -> bytes:
    """Create a 32°-rotated L-shaped slab (with twin -1.20 labels) + 2 tilted nested pits."""
    w, h = 1800, 1200
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = storage_module._load_font(38, bold=True)

    cx, cy = 900.0, 600.0
    # L-shaped continuous basement slab (6 vertices) rotated 32 degrees
    l_shape_unrot = [
        (420, 260),
        (1340, 260),
        (1340, 560),
        (860, 560),
        (860, 920),
        (420, 920),
    ]
    l_rot = _rotate_points(l_shape_unrot, cx, cy, 32.0)
    draw.polygon(l_rot, outline=(20, 20, 20), width=6)

    # Tilted Pit 1 inside upper-right wing (-3.80)
    pit1_rot = _rotate_points([(1030, 310), (1270, 310), (1270, 510), (1030, 510)], cx, cy, 32.0)
    draw.polygon(pit1_rot, outline=(20, 20, 20), width=5)

    # Tilted Pit 2 inside lower-left wing (-5.40)
    pit2_rot = _rotate_points([(500, 650), (770, 650), (770, 860), (500, 860)], cx, cy, 32.0)
    draw.polygon(pit2_rot, outline=(20, 20, 20), width=5)

    # Place elevation callouts inside the rotated wings & pits (horizontal readable text)
    lbl1 = _rotate_points([(620, 410)], cx, cy, 32.0)[0]
    lbl2 = _rotate_points([(880, 410)], cx, cy, 32.0)[0]
    p1_c = _rotate_points([(1150, 410)], cx, cy, 32.0)[0]
    p2_c = _rotate_points([(635, 755)], cx, cy, 32.0)[0]

    draw.text((lbl1[0] - 55, lbl1[1] - 20), "-1.20", fill=(15, 15, 15), font=font)
    draw.text((lbl2[0] - 55, lbl2[1] - 20), "-1.20", fill=(15, 15, 15), font=font)
    draw.text((p1_c[0] - 55, p1_c[1] - 20), "-3.80", fill=(15, 15, 15), font=font)
    draw.text((p2_c[0] - 55, p2_c[1] - 20), "-5.40", fill=(15, 15, 15), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=600)
    page.insert_image(page.rect, stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def _build_monochrome_bw_14_level_scan_pdf() -> tuple[bytes, list[Decimal]]:
    """Create a monochrome B&W scan with uneven gray scanner shading & gray-boxed tags for 14 levels."""
    import numpy as np

    w, h = 2100, 1400
    # Simulate uneven monochrome scanner background gradient (220..248 gray, zero color channels)
    grad = np.linspace(222, 246, w, dtype=np.uint8)
    bg_arr = np.tile(grad, (h, 1))
    img = Image.fromarray(bg_arr, mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)
    font = storage_module._load_font(40, bold=True)

    # Outer monochrome shoring wall
    draw.rectangle((110, 90, 1990, 1310), outline=(25, 25, 25), width=6)

    levels_dmd = [
        Decimal("-0.80"), Decimal("-1.15"), Decimal("-1.50"), Decimal("-1.85"),
        Decimal("-2.20"), Decimal("-2.60"), Decimal("-3.00"), Decimal("-3.45"),
        Decimal("-3.90"), Decimal("-4.35"), Decimal("-4.80"), Decimal("-5.30"),
        Decimal("-5.85"), Decimal("-6.40"),
    ]

    # 14 crisp monochrome excavation zones (4 cols x 4 rows, last row has 2 zones)
    for idx, val in enumerate(levels_dmd):
        row = idx // 4
        col = idx % 4
        x0 = 160 + col * 455
        y0 = 135 + row * 285
        x1 = x0 + 385
        y1 = y0 + 225
        draw.rectangle((x0, y0, x1, y1), outline=(30, 30, 30), width=5)
        # On alternating boxes, place a gray shaded tag box behind the monochrome digits
        if idx % 2 == 0:
            draw.rectangle((x0 + 95, y0 + 80, x0 + 285, y0 + 145), fill=(185, 185, 185))
        draw.text((x0 + 115, y0 + 92), f"{val:.2f}", fill=(20, 20, 20), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=1050, height=700)
    page.insert_image(page.rect, stream=buf.getvalue())
    assert page.get_text("text").strip() == ""
    data = doc.tobytes()
    doc.close()
    return data, levels_dmd


def test_universal_rotated_32deg_l_shaped_slab_and_nested_tilted_pits(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orientation-independent region growing preserves 32°-rotated L-shape & merges twin same-level seeds."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    est_id = _create_estimation(isolated_client, "EST-2026-205")

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            (
                "structural_drawings",
                ("rotated_32deg_lshape.pdf", _build_rotated_32deg_l_shaped_plot_pdf(), "application/pdf"),
            )
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    levels = ws["levels"]
    assert len(levels) == 3
    assert [Decimal(lvl["excavation_level_dmd"]) for lvl in levels] == [
        Decimal("-1.20"),
        Decimal("-3.80"),
        Decimal("-5.40"),
    ]
    assert len({lvl["color_hex"] for lvl in levels}) == 3

    # Continuous rotated L-shaped slab should merge its twin -1.20 anchors into 1 non-axis-aligned polygon
    slab_zones = [z for z in ws["zones"] if z["level_id"] == "Level 01"]
    assert len(slab_zones) == 1
    assert len(slab_zones[0]["points"]) >= 5  # Non-rectangular L-shape geometry preserved!


def test_universal_monochrome_bw_scan_14_levels_luminance_flattening(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Color-independent luminance background flattening extracts 14 levels from a monochrome B&W scan."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    est_id = _create_estimation(isolated_client, "EST-2026-206")
    pdf_bytes, expected_levels = _build_monochrome_bw_14_level_scan_pdf()

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            (
                "structural_drawings",
                ("monochrome_bw_14_levels.pdf", pdf_bytes, "application/pdf"),
            )
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    levels = ws["levels"]
    assert len(levels) == 14
    assert [Decimal(lvl["excavation_level_dmd"]) for lvl in levels] == sorted(
        expected_levels, reverse=True
    )
    assert len({lvl["color_hex"] for lvl in levels}) == 14

    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []



def _build_dxf_with_insert_blocks_and_attribs(tmp_path: Path) -> bytes:
    """Create a DXF where footing polygons (`LWPOLYLINE`) & elevations (`TEXT`/`MTEXT`/`ATTRIB`)
    live inside AutoCAD Block Definitions (`INSERT`) including rotated & multi-instance blocks."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6  # meters
    msp = doc.modelspace()

    # Outer unnumbered shoring wall (90m x 66m -> excluded from color fill)
    msp.add_lwpolyline([(5, 4), (95, 4), (95, 70), (5, 70)], close=True)

    # Block 1: Footing box (16m x 14m) with internal TEXT "-1.85"
    blk_shallow = doc.blocks.new(name="FOOTING_SHALLOW")
    blk_shallow.add_lwpolyline([(0, 0), (16, 0), (16, 14), (0, 14)], close=True)
    blk_shallow.add_text("-1.85", dxfattribs={"height": 1.2}).set_placement((6.5, 6.5))

    # Place 2 instances of FOOTING_SHALLOW (one orthogonal, one rotated 20°)
    msp.add_blockref("FOOTING_SHALLOW", insert=(12, 46))
    msp.add_blockref("FOOTING_SHALLOW", insert=(42, 44), dxfattribs={"rotation": 20.0})

    # Block 2: Deep lift pit box (14m x 12m) with internal MTEXT "-4.60"
    blk_deep = doc.blocks.new(name="PIT_DEEP")
    blk_deep.add_lwpolyline([(0, 0), (14, 0), (14, 12), (0, 12)], close=True)
    blk_deep.add_mtext("-4.60", dxfattribs={"char_height": 1.2, "insert": (5.5, 6.0)})
    msp.add_blockref("PIT_DEEP", insert=(14, 14))

    # Block 3: Sump pit box (14m x 12m) whose elevation "-4.60" is stored ONLY in an INSERT ATTRIB!
    blk_attrib = doc.blocks.new(name="PIT_ATTRIB_BLOCK")
    blk_attrib.add_lwpolyline([(0, 0), (14, 0), (14, 12), (0, 12)], close=True)
    blk_attrib.add_attdef("EXC_LVL", insert=(5.5, 6.0), dxfattribs={"height": 1.2})
    ref_attrib = msp.add_blockref("PIT_ATTRIB_BLOCK", insert=(48, 14))
    ref_attrib.add_auto_attribs({"EXC_LVL": "-4.60"})

    # Blank unnumbered block -> must remain uncolored
    blk_blank = doc.blocks.new(name="BLANK_PAD")
    blk_blank.add_lwpolyline([(0, 0), (14, 0), (14, 12), (0, 12)], close=True)
    msp.add_blockref("BLANK_PAD", insert=(74, 14))

    dxf_path = tmp_path / "shoring_insert_blocks.dxf"
    doc.saveas(str(dxf_path))
    return dxf_path.read_bytes()


def test_condition1_dxf_insert_blocks_and_attribs_extraction_and_grouping(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """DXF with footing boxes & levels stored inside AutoCAD INSERT blocks (TEXT/MTEXT/ATTRIB)
    extracts all 4 block zones into 2 exact color-uniform groups and ignores the blank block."""
    est_id = _create_estimation(isolated_client, "EST-2026-208")
    dxf_bytes = _build_dxf_with_insert_blocks_and_attribs(tmp_path)

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("shoring_insert_blocks.dxf", dxf_bytes, "application/dxf"))],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    levels = ws["levels"]
    assert len(levels) == 2
    assert levels[0]["level_id"] == "Level 01"
    assert Decimal(levels[0]["excavation_level_dmd"]) == Decimal("-1.85")
    assert levels[0]["zones_count"] == 2

    assert levels[1]["level_id"] == "Level 02"
    assert Decimal(levels[1]["excavation_level_dmd"]) == Decimal("-4.60")
    assert levels[1]["zones_count"] == 2

    zones = ws["zones"]
    assert len(zones) == 4  # Outer wall & blank block excluded!
    lvl1_colors = {z["color_hex"] for z in zones if z["level_id"] == "Level 01"}
    lvl2_colors = {z["color_hex"] for z in zones if z["level_id"] == "Level 02"}
    assert len(lvl1_colors) == 1
    assert len(lvl2_colors) == 1
    assert lvl1_colors != lvl2_colors

    # Confirm plot_base.png rendered actual dark strokes from the INSERT blocks (not blank white)
    import numpy as np

    preview_resp = isolated_client.get(f"/api/estimations/{est_id}/plot-base")
    assert preview_resp.status_code == 200
    arr = np.array(Image.open(io.BytesIO(preview_resp.content)).convert("L"))
    assert int(np.count_nonzero(arr < 120)) > 500


def test_condition1_dwg_converter_bridge_and_missing_converter_advisory(
    isolated_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DWG->DXF automatic bridge (preserving immutable originals/) and clear Stage 3
    warning when no external ODA/LibreDWG converter is installed."""
    import hashlib

    from app.domains.drawing_extraction import dwg_converter, dwg_handler
    from app.domains.drawing_extraction.dwg_converter import (
        DWG_CONVERTER_MISSING_WARNING,
        convert_dwg_to_working_dxf,
    )

    # Part A: No converter installed -> original .DWG untouched + clear actionable Stage 3 warning
    monkeypatch.setattr(dwg_converter, "find_oda_file_converter", lambda: None)
    monkeypatch.setattr(dwg_converter, "find_accoreconsole", lambda: None)
    monkeypatch.setattr(dwg_converter, "find_libredwg_converter", lambda: None)
    monkeypatch.setattr(dwg_handler, "_find_oda_converter", lambda: None)
    monkeypatch.setattr(dwg_handler, "_find_accoreconsole", lambda: None)
    monkeypatch.setattr(dwg_handler, "_find_libredwg_dwg2dxf", lambda: None)

    est_id = _create_estimation(isolated_client, "EST-2026-209")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )

    raw_dwg = b"AC1032\x00\x00\x00\x00\x00\x29\x00\x00\x01\x00\x11\x22\x33\x44BINARY_ONLY_PAYLOAD"
    orig_sha = hashlib.sha256(raw_dwg).hexdigest()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("site_layout.dwg", raw_dwg, "application/acad"))],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()
    assert any("ODA File Converter" in w and "ASCII .DXF" in w for w in ws["warnings"]), ws["warnings"]

    # Confirm byte-for-byte immutability of original .dwg
    originals_dir = storage_module.get_estimation_originals_dir(est_id, create=False)
    saved_dwgs = list(originals_dir.glob("*.dwg"))
    assert len(saved_dwgs) == 1
    assert hashlib.sha256(saved_dwgs[0].read_bytes()).hexdigest() == orig_sha

    # Part B: Converter available -> converts isolated copy to working .dxf and extracts INSERT blocks!
    sample_dxf_bytes = _build_dxf_with_insert_blocks_and_attribs(tmp_path)

    def _fake_oda_run(oda_bin: Path, in_dir: Path, out_dir: Path, stem: str) -> Path:
        out_path = out_dir / f"{stem}.dxf"
        out_path.write_bytes(sample_dxf_bytes)
        return out_path

    monkeypatch.setattr(dwg_converter, "find_oda_file_converter", lambda: Path("ODAFileConverter.exe"))
    monkeypatch.setattr(dwg_converter, "_run_oda_conversion", _fake_oda_run)

    conv = convert_dwg_to_working_dxf(saved_dwgs[0])
    assert conv.success is True
    assert conv.working_dxf_path is not None and conv.working_dxf_path.exists()
    assert conv.working_dxf_path.parent.name == "working_converted"
    assert hashlib.sha256(saved_dwgs[0].read_bytes()).hexdigest() == orig_sha
    assert DWG_CONVERTER_MISSING_WARNING != ""

    # Now re-running /extract seamlessly picks up the bridged working .dxf & extracts all 4 block zones!
    extract_resp_2 = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp_2.status_code == 200, extract_resp_2.text
    ws2 = extract_resp_2.json()
    assert len(ws2["levels"]) == 2
    assert len(ws2["zones"]) == 4


def _build_split_dual_datum_dxf(tmp_path: Path) -> bytes:
    """Create a DXF with 4 interior excavation boxes whose Local & DMD values are split
    across separate CAD TEXT entities (horizontal 2-part, 3-part, and stacked spatial twins)."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6  # meters
    msp = doc.modelspace()

    # Outer unnumbered shoring wall (100m x 70m)
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 70), (0, 70)], close=True)

    # Box 1 (Top-Left): Horizontal 2-entity split "-5.50" + "= -0.97 DMD" (dx = 3.2m = 0.032 <= 0.055)
    msp.add_lwpolyline([(10, 40), (42, 40), (42, 62), (10, 62)], close=True)
    msp.add_text("-5.50", dxfattribs={"height": 1.2}).set_placement((20.0, 51.0))
    msp.add_text("= -0.97 DMD", dxfattribs={"height": 1.2}).set_placement((23.2, 51.0))

    # Box 2 (Top-Right): Horizontal 2-entity split "-6.62" + "= -2.09 DMD"
    msp.add_lwpolyline([(56, 40), (88, 40), (88, 62), (56, 62)], close=True)
    msp.add_text("-6.62", dxfattribs={"height": 1.2}).set_placement((66.0, 51.0))
    msp.add_text("= -2.09 DMD", dxfattribs={"height": 1.2}).set_placement((69.0, 51.0))

    # Box 3 (Bottom-Left): Vertically stacked spatial twin "-7.50" above "-2.97 DMD" (dy = 1.8m = 0.0257 <= 0.045)
    msp.add_lwpolyline([(10, 10), (42, 10), (42, 32), (10, 32)], close=True)
    msp.add_text("-7.50", dxfattribs={"height": 1.2}).set_placement((22.0, 22.8))
    msp.add_text("-2.97 DMD", dxfattribs={"height": 1.2}).set_placement((22.0, 21.0))

    # Box 4 (Bottom-Right): Horizontal 3-entity split "-8.02" + "=" + "-3.49 DMD"
    msp.add_lwpolyline([(56, 10), (88, 10), (88, 32), (56, 32)], close=True)
    msp.add_text("-8.02", dxfattribs={"height": 1.2}).set_placement((64.0, 21.0))
    msp.add_text("=", dxfattribs={"height": 1.2}).set_placement((67.0, 21.0))
    msp.add_text("-3.49 DMD", dxfattribs={"height": 1.2}).set_placement((69.5, 21.0))

    dxf_file = tmp_path / "split_dual_datum.dxf"
    doc.saveas(str(dxf_file))
    return dxf_file.read_bytes()


def test_condition1_split_dual_datum_fusion_unified_levels_and_pdf_dual_labels(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Split `"-5.50"` + `"= -0.97 DMD"` CAD entities fuse into ONE level (never duplicate 2x levels),
    preserve `raw_elevation_m = -5.50` & `excavation_level_dmd = -0.97`, render both values together
    on callout pills & right-side Legend in exported A3 PDF, and have zero pill overlaps."""
    from app.domains.drawing_extraction.callout_layout import format_dual_elevation_label

    # 1. Verify dual-datum & single-datum formatter strings
    assert (
        format_dual_elevation_label("Level 01", Decimal("-0.97"), Decimal("-5.50"), for_legend=False)
        == "Level 01 / -5.50 = -0.97m DMD"
    )
    assert (
        format_dual_elevation_label("Level 01", Decimal("-0.97"), Decimal("-5.50"), for_legend=True)
        == "Level 01: -5.50 = -0.97 M DMD"
    )
    assert (
        format_dual_elevation_label("Level 01", Decimal("-0.97"), Decimal("-0.97"), for_legend=False)
        == "Level 01 / -0.97m DMD"
    )
    assert (
        format_dual_elevation_label("Level 01", Decimal("-0.97"), None, for_legend=True)
        == "Level 01: -0.97 M DMD"
    )

    est_id = _create_estimation(isolated_client, "EST-2026-210")
    dxf_bytes = _build_split_dual_datum_dxf(tmp_path)

    # Even with DMD_DIRECT selected (datum_offset_m = 0.00), split pairs must fuse into 4 levels (NOT 8!)
    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("split_dual_datum.dxf", dxf_bytes, "application/dxf"))],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    # 2. Exactly 4 unique levels & 4 zones (zero duplicates from LHS local vs RHS DMD!)
    levels = ws["levels"]
    assert len(levels) == 4
    assert len(ws["zones"]) == 4

    expected_pairs = [
        ("Level 01", Decimal("-5.50"), Decimal("-0.97")),
        ("Level 02", Decimal("-6.62"), Decimal("-2.09")),
        ("Level 03", Decimal("-7.50"), Decimal("-2.97")),
        ("Level 04", Decimal("-8.02"), Decimal("-3.49")),
    ]
    for lvl, (exp_id, exp_raw, exp_dmd) in zip(levels, expected_pairs, strict=True):
        assert lvl["level_id"] == exp_id
        assert Decimal(lvl["raw_elevation_m"]) == exp_raw
        assert Decimal(lvl["excavation_level_dmd"]) == exp_dmd
        assert Decimal(lvl["datum_offset_m"]) == Decimal("4.53")

    # Zero callout overlaps & strict x <= 0.88 clamping for wider dual-value pills
    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []


    # 3. Approve Stage 3 preserving raw_elevation_m -> Export A3 Landscape PDF & verify dual text
    approve_resp = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "2.00",
            "levels": [
                {
                    "level_id": lvl["level_id"],
                    "excavation_level_dmd": lvl["excavation_level_dmd"],
                    "raw_elevation_m": lvl["raw_elevation_m"],
                    "source_member_tag": lvl["source_member_tag"],
                    "color_hex": lvl["color_hex"],
                    "zone_ids": lvl["zone_ids"],
                }
                for lvl in levels
            ],
            "zone_reassignments": [],
            "engineer_notes": [],
        },
    )
    assert approve_resp.status_code == 200, approve_resp.text

    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as pdf_doc:
        pdf_text = pdf_doc[0].get_text("text")

    assert "Level 01 / -5.50 = -0.97m DMD" in pdf_text
    assert "Level 01: -5.50 = -0.97 M DMD" in pdf_text
    assert "Level 04 / -8.02 = -3.49m DMD" in pdf_text
    assert "Level 04: -8.02 = -3.49 M DMD" in pdf_text


def test_condition1_self_calibrating_arbitrary_offset_10_25_and_direct_dmd_zero_offset(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Prove 100% zero hardcoding across arbitrary datum offsets (+10.25 m, 0.00 m) and level counts (7, 5):
    - Case A (+10.25 offset, 7 levels, split horizontal + stacked vertical + 5.2% 2D spatial twins)
      self-calibrates +10.25 dynamically from >=2 consensus pairs -> 7 levels (never 14) with dual labels.
    - Case B (0.00 direct DMD, 5 levels) -> 5 levels with single-value labels (no '=').
    """
    # --- Case A: Arbitrary +10.25 m offset across 7 levels ---
    doc_a = ezdxf.new("R2018")
    doc_a.header["$INSUNITS"] = 6
    msp_a = doc_a.modelspace()
    msp_a.add_lwpolyline([(0, 0), (140, 0), (140, 100), (0, 100)], close=True)

    pairs_a = [
        (Decimal("-12.00"), Decimal("-1.75"), (8, 56, 36, 90), "horiz"),
        (Decimal("-12.80"), Decimal("-2.55"), (42, 56, 70, 90), "stacked"),
        (Decimal("-13.60"), Decimal("-3.35"), (76, 56, 104, 90), "spatial_2d"),
        (Decimal("-14.40"), Decimal("-4.15"), (110, 56, 134, 90), "horiz"),
        (Decimal("-15.20"), Decimal("-4.95"), (12, 10, 48, 44), "stacked"),
        (Decimal("-16.10"), Decimal("-5.85"), (54, 10, 90, 44), "spatial_2d"),
        (Decimal("-17.25"), Decimal("-7.00"), (96, 10, 132, 44), "horiz"),
    ]
    for local_v, dmd_v, (x0, y0, x1, y1), mode in pairs_a:
        msp_a.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if mode == "horiz":
            msp_a.add_text(f"{local_v:.2f}", dxfattribs={"height": 1.2}).set_placement((cx - 4.0, cy))
            msp_a.add_text(f"= {dmd_v:.2f} DMD", dxfattribs={"height": 1.2}).set_placement((cx + 1.0, cy))
        elif mode == "stacked":
            # Stacked vertically by 2.0m = 0.020 normalized (<= 0.025)
            msp_a.add_text(f"{local_v:.2f}", dxfattribs={"height": 1.2}).set_placement((cx, cy + 1.0))
            msp_a.add_text(f"= {dmd_v:.2f} DMD", dxfattribs={"height": 1.2}).set_placement((cx, cy - 1.0))
        else:
            # 2D spatial twin separated by dy=3.4m (0.034 > 0.025) & dx=4.0m (0.0286) -> hypot=4.44% <= 6.5%
            # Exercises self-calibrating `_suppress_spatial_local_dmd_twins` directly!
            msp_a.add_text(f"{local_v:.2f}", dxfattribs={"height": 1.2}).set_placement((cx - 2.0, cy + 1.7))
            msp_a.add_text(f"{dmd_v:.2f} DMD", dxfattribs={"height": 1.2}).set_placement((cx + 2.0, cy - 1.7))

    dxf_a_path = tmp_path / "offset_10_25_7_levels.dxf"
    doc_a.saveas(str(dxf_a_path))

    est_a = _create_estimation(isolated_client, "EST-2026-211")
    isolated_client.put(
        f"/api/estimations/{est_a}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_a}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("offset_10_25.dxf", dxf_a_path.read_bytes(), "application/dxf"))],
    )
    ws_a = isolated_client.post(f"/api/estimations/{est_a}/extract", json={}).json()
    assert len(ws_a["levels"]) == 7  # Exact 7 levels (never 14!)
    assert len(ws_a["zones"]) == 7
    for lvl, (exp_local, exp_dmd, _box, _mode) in zip(ws_a["levels"], pairs_a, strict=True):
        assert Decimal(lvl["raw_elevation_m"]) == exp_local
        assert Decimal(lvl["excavation_level_dmd"]) == exp_dmd
        assert Decimal(lvl["datum_offset_m"]) == Decimal("10.25")
    zone_models_a = [PlotZone.model_validate(z) for z in ws_a["zones"]]
    assert check_callout_overlaps(zone_models_a) == []
    assert check_callout_bounds(zone_models_a) == []

    isolated_client.put(
        f"/api/estimations/{est_a}/approve-levels",
        json={
            "natural_water_level_dmd": "1.00",
            "levels": [
                {
                    "level_id": lvl["level_id"],
                    "excavation_level_dmd": lvl["excavation_level_dmd"],
                    "raw_elevation_m": lvl["raw_elevation_m"],
                    "source_member_tag": lvl["source_member_tag"],
                    "color_hex": lvl["color_hex"],
                    "zone_ids": lvl["zone_ids"],
                }
                for lvl in ws_a["levels"]
            ],
            "zone_reassignments": [],
            "engineer_notes": [],
        },
    )
    pdf_a = isolated_client.get(f"/api/estimations/{est_a}/export/pdf")
    assert pdf_a.status_code == 200
    with pymupdf.open(stream=pdf_a.content, filetype="pdf") as pdf_doc:
        txt_a = pdf_doc[0].get_text("text")
    assert "Level 01 / -12.00 = -1.75m DMD" in txt_a
    assert "Level 01: -12.00 = -1.75 M DMD" in txt_a
    assert "Level 07 / -17.25 = -7.00m DMD" in txt_a
    assert "Level 07: -17.25 = -7.00 M DMD" in txt_a

    # --- Case B: Direct DMD (0.00 offset) across 5 levels -> single-value labels (no '=') ---
    doc_b = ezdxf.new("R2018")
    doc_b.header["$INSUNITS"] = 6
    msp_b = doc_b.modelspace()
    msp_b.add_lwpolyline([(0, 0), (120, 0), (120, 80), (0, 80)], close=True)

    dmd_only = [
        (Decimal("-1.20"), (8, 45, 36, 72)),
        (Decimal("-2.40"), (44, 45, 72, 72)),
        (Decimal("-3.60"), (80, 45, 110, 72)),
        (Decimal("-4.80"), (16, 10, 52, 36)),
        (Decimal("-6.10"), (64, 10, 104, 36)),
    ]
    for dmd_v, (x0, y0, x1, y1) in dmd_only:
        msp_b.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True)
        msp_b.add_text(f"{dmd_v:.2f} DMD", dxfattribs={"height": 1.2}).set_placement(
            ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        )

    dxf_b_path = tmp_path / "direct_dmd_5_levels.dxf"
    doc_b.saveas(str(dxf_b_path))

    est_b = _create_estimation(isolated_client, "EST-2026-212")
    isolated_client.put(
        f"/api/estimations/{est_b}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_b}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("direct_dmd.dxf", dxf_b_path.read_bytes(), "application/dxf"))],
    )
    ws_b = isolated_client.post(f"/api/estimations/{est_b}/extract", json={}).json()
    assert len(ws_b["levels"]) == 5
    assert len(ws_b["zones"]) == 5
    for lvl, (exp_dmd, _box) in zip(ws_b["levels"], dmd_only, strict=True):
        assert Decimal(lvl["raw_elevation_m"]) == exp_dmd
        assert Decimal(lvl["excavation_level_dmd"]) == exp_dmd
        assert Decimal(lvl["datum_offset_m"]) == Decimal("0.00")

    isolated_client.put(
        f"/api/estimations/{est_b}/approve-levels",
        json={
            "natural_water_level_dmd": "1.50",
            "levels": [
                {
                    "level_id": lvl["level_id"],
                    "excavation_level_dmd": lvl["excavation_level_dmd"],
                    "raw_elevation_m": lvl["raw_elevation_m"],
                    "source_member_tag": lvl["source_member_tag"],
                    "color_hex": lvl["color_hex"],
                    "zone_ids": lvl["zone_ids"],
                }
                for lvl in ws_b["levels"]
            ],
            "zone_reassignments": [],
            "engineer_notes": [],
        },
    )
    pdf_b = isolated_client.get(f"/api/estimations/{est_b}/export/pdf")
    assert pdf_b.status_code == 200
    with pymupdf.open(stream=pdf_b.content, filetype="pdf") as pdf_doc:
        txt_b = pdf_doc[0].get_text("text")
    assert "Level 01 / -1.20m DMD" in txt_b
    assert "Level 01: -1.20 M DMD" in txt_b
    assert "Level 01 / -1.20 =" not in txt_b


def test_condition1_four_token_cad_block_attribs_chain_without_stealing_unit(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """AutoCAD INSERT blocks storing 4 separate ATTRIBs (`'-5.50'`, `'m='`, `'-0.97'`, `'DMD'`)
    on one horizontal row must chain cleanly into ONE dual-datum level (never stealing `'DMD'`
    onto the LHS local value or doubling the level count)."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 70), (0, 70)], close=True)

    blk = doc.blocks.new(name="ELEV_CALLOUT_4TOK")
    blk.add_attdef("LVL", insert=(0.0, 0.0), dxfattribs={"height": 1.0})
    blk.add_attdef("CONN", insert=(1.1, 0.0), dxfattribs={"height": 1.0})
    blk.add_attdef("DMDVAL", insert=(2.1, 0.0), dxfattribs={"height": 1.0})
    blk.add_attdef("UNIT", insert=(3.3, 0.0), dxfattribs={"height": 1.0})

    boxes = [
        ((10, 40, 42, 62), "-5.50", "-0.97"),
        ((56, 40, 88, 62), "-6.62", "-2.09"),
        ((10, 10, 42, 32), "-9.42", "-4.89"),
    ]
    for (x0, y0, x1, y1), local_s, dmd_s in boxes:
        msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True)
        ref = msp.add_blockref("ELEV_CALLOUT_4TOK", insert=((x0 + x1) * 0.5 - 1.5, (y0 + y1) * 0.5))
        ref.add_auto_attribs({"LVL": local_s, "CONN": "m=", "DMDVAL": dmd_s, "UNIT": "DMD"})

    dxf_path = tmp_path / "four_token_attribs.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-213")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.53",
            "datum_label": "Gate Level",
            "gwt_dmd": "0.33",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("four_token_attribs.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    # Exact 3 unified levels (NOT 6!), every level preserving both local & DMD
    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3
    assert [(Decimal(l["raw_elevation_m"]), Decimal(l["excavation_level_dmd"])) for l in ws["levels"]] == [
        (Decimal("-5.50"), Decimal("-0.97")),
        (Decimal("-6.62"), Decimal("-2.09")),
        (Decimal("-9.42"), Decimal("-4.89")),
    ]


def test_plan1_cad_layer_hygiene_shoring_hull_clipping_and_white_corridors(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Plan 1 verification:
    - Non-structural CAD layers (`GRID`, `DIM`, `HATCH`, `DEEPWELL`, `ANCHOR`, `CENTER` linetype)
      are excluded from polygon geometry while `S-SECANT` pile wall & `TEXT` remain intact.
    - Exterior tie-back anchor triangles outside the shoring perimeter are completely eliminated
      via shoring interior hull hard clipping.
    - Unnumbered closed corridor between numbered bays stays strictly white (uncolored).
    """
    import math
    from shapely.geometry import Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.vector_polygonizer import (
        _is_structural_boundary_entity,
        extract_vector_stage_only,
    )

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-EXCAVATION", "GRID", "DIM", "HATCH", "DEEPWELL", "TIEBACK_ANCHOR"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    if "CENTER" not in doc.linetypes:
        doc.linetypes.add("CENTER", pattern=[1.0, 0.5, -0.25, 0.25, -0.25])
    msp = doc.modelspace()

    # 1. Closed shoring perimeter (18..82 x 14..58) framed by tangent S-SECANT pile circles
    wall_coords = [(18, 14), (82, 14), (82, 58), (18, 58)]
    msp.add_lwpolyline(wall_coords, close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(18, 83, 4):
        msp.add_circle((x, 14), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 58), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(18, 55, 4):
        msp.add_circle((18, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((82, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # 2. Noisy CAD layers that MUST be filtered out of geometry:
    #    - Exterior tie-back anchor triangles sticking far outside the shoring wall (x = 2..18, 82..98)
    for y in (20, 34, 48):
        msp.add_lwpolyline([(2, y), (18, y - 3), (18, y + 3)], close=True, dxfattribs={"layer": "TIEBACK_ANCHOR"})
        msp.add_lwpolyline([(82, y - 3), (98, y), (82, y + 3)], close=True, dxfattribs={"layer": "TIEBACK_ANCHOR"})
    #    - Crossing GRID, DIM, HATCH, DEEPWELL, and CENTER-linetype lines cutting across interior bays
    for gx in (26, 36, 50, 64, 70):
        msp.add_line((gx, 4), (gx, 66), dxfattribs={"layer": "GRID"})
    for gy in (24, 36, 48):
        msp.add_line((8, gy), (92, gy), dxfattribs={"layer": "DIM"})
    msp.add_lwpolyline([(22, 18), (78, 18), (78, 54), (22, 54)], close=True, dxfattribs={"layer": "HATCH"})
    msp.add_circle((50, 36), 1.5, dxfattribs={"layer": "DEEPWELL"})
    msp.add_line((20, 20), (80, 52), dxfattribs={"layer": "PA-EXCAVATION", "linetype": "CENTER"})

    # 3. Two numbered structural excavation bays separated by an UNNUMBERED white corridor (42..58)
    msp.add_lwpolyline([(21, 18), (42, 18), (42, 54), (21, 54)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-1.50 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((30, 36))

    # Unnumbered closed corridor in the middle (42..58 x 18..54) -> MUST stay pure white!
    msp.add_lwpolyline([(42, 18), (58, 18), (58, 54), (42, 54)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})

    msp.add_lwpolyline([(58, 18), (79, 18), (79, 54), (58, 54)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-3.80 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((67, 36))

    dxf_path = tmp_path / "plan1_noisy_layers.dxf"
    doc.saveas(str(dxf_path))

    # Unit check on `_is_structural_boundary_entity`
    sample_secant = next(e for e in msp if e.dxftype() == "CIRCLE" and e.dxf.layer == "S-SECANT")
    sample_grid = next(e for e in msp if e.dxftype() == "LINE" and e.dxf.layer == "GRID")
    sample_center = next(e for e in msp if e.dxftype() == "LINE" and e.dxf.linetype == "CENTER")
    sample_anchor = next(e for e in msp if e.dxf.layer == "TIEBACK_ANCHOR")
    assert _is_structural_boundary_entity(sample_secant) is True
    assert _is_structural_boundary_entity(sample_grid) is False
    assert _is_structural_boundary_entity(sample_center) is False
    assert _is_structural_boundary_entity(sample_anchor) is False

    # Verify vector stage reconstructs shoring hull cleanly without tie-back anchors
    vec_stage = extract_vector_stage_only(dxf_path, crop_box=None)
    assert vec_stage.shoring_pile_hull is not None

    # End-to-end Condition 1 extraction
    est_id = _create_estimation(isolated_client, "EST-2026-214")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("plan1_noisy_layers.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    # Exactly 2 numbered levels & 2 zones (unnumbered middle corridor stays white, zero anchor triangles!)
    assert len(ws["levels"]) == 2
    assert len(ws["zones"]) == 2
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-1.50"),
        Decimal("-3.80"),
    ]

    # Verify zero protrusion outside shoring perimeter in the active crop frame
    # and high compactness (no thin grid/anchor slivers)
    from app.schemas.canonical import PlotCropBox

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])
    hull = extract_vector_stage_only(dxf_path, crop_box=active_crop).shoring_pile_hull
    assert hull is not None
    for z in ws["zones"]:
        zpoly = ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]]).buffer(0)
        assert zpoly.difference(hull.buffer(0.01)).area < 1e-4
        compactness = (4.0 * math.pi * zpoly.area) / max(zpoly.length ** 2, 1e-12)
        assert compactness >= 0.045


def test_plan2_planar_face_partitioning_l_shaped_slab_and_stepped_strip(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Plan 2A verification:
    Open shared CAD step/drop lines touching the shoring perimeter partition the interior via
    `_partition_shoring_interior_faces` into exact edge-to-edge planar faces:
    - Continuous L-shaped raft slab fills edge-to-edge (non-rectangular L-shape, NOT a tiny fallback box).
    - Stepped excavation strip bounded by shared step lines + shoring wall fills edge-to-edge.
    - Unnumbered corner void stays strictly white (uncolored).
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.vector_polygonizer import (
        extract_vector_stage_only,
        merge_raster_contours_into_candidates,
    )
    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6  # meters
    for lay in ("S-SECANT", "PA-STEP", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    # 1. Outer shoring perimeter (10..90 x 10..66) inside a 100x76 site sheet, framed by S-SECANT piles
    #    Note: NO pre-closed sub-polygons are drawn! Only OPEN shared step LINE segments!
    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 76), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 66), (10, 66)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 4):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 66), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(14, 63, 4):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # 2. Open shared step lines partitioning interior into:
    #    - Upper-right stepped strip: x in [52, 90], y in [36, 66] (area = 38 * 30 = 1140 m2)
    #    - Bottom-left unnumbered void: x in [10, 32], y in [10, 28] (area = 22 * 18 = 396 m2 -> MUST stay white)
    #    - Continuous L/C-shaped outer raft slab: remainder of 80x56 = 4480 - 1140 - 396 = 2944 m2
    #      Notice step lines stop 0.6m short of shoring wall to verify shoring-wall closure snap!
    msp.add_line((52, 36), (89.4, 36), dxfattribs={"layer": "PA-STEP"})
    msp.add_line((52, 36), (52, 65.4), dxfattribs={"layer": "PA-STEP"})
    msp.add_line((10.6, 28), (32, 28), dxfattribs={"layer": "PA-STEP"})
    msp.add_line((32, 10.6), (32, 28), dxfattribs={"layer": "PA-STEP"})

    # Place elevation callouts inside the L-shaped slab and the stepped strip (none in bottom-left void)
    msp.add_text("-1.20 DMD", dxfattribs={"layer": "TEXT", "height": 1.4}).set_placement((28, 48))
    msp.add_text("-2.60 DMD", dxfattribs={"layer": "TEXT", "height": 1.4}).set_placement((70, 50))

    dxf_path = tmp_path / "plan2_planar_faces.dxf"
    doc.saveas(str(dxf_path))

    # Direct unit verification of `_partition_shoring_interior_faces`
    vec_stage = extract_vector_stage_only(dxf_path, crop_box=None)
    merged_stage = merge_raster_contours_into_candidates(vec_stage, plot_bgr=None)
    assert merged_stage.planar_faces_count >= 3

    # End-to-end API pipeline
    est_id = _create_estimation(isolated_client, "EST-2026-215")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("plan2_planar_faces.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 2
    assert len(ws["zones"]) == 2  # Unnumbered bottom-left void stays strictly white!
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-1.20"),
        Decimal("-2.60"),
    ]

    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    l_raft = zones_by_dmd[Decimal("-1.20")]
    step_strip = zones_by_dmd[Decimal("-2.60")]

    l_poly = ShapelyPolygon([(p["x"], p["y"]) for p in l_raft["points"]])
    s_poly = ShapelyPolygon([(p["x"], p["y"]) for p in step_strip["points"]])
    assert l_poly.is_valid and s_poly.is_valid

    # L-shaped slab must NOT collapse to a tiny fallback rectangle:
    # It must be non-convex (solidity < 0.90) and significantly larger than the stepped strip (> 1.8x)
    l_solidity = float(l_poly.area) / max(float(l_poly.convex_hull.area), 1e-9)
    assert l_solidity < 0.90, f"Expected non-rectangular L-shaped face, got solidity={l_solidity:.3f}"
    assert float(l_poly.area) > float(s_poly.area) * 1.8

    # Mutually disjoint planar faces (zero overlap) & unnumbered bottom-left void untouched
    inter_iou = float(l_poly.intersection(s_poly).area) / max(float(l_poly.union(s_poly).area), 1e-9)
    assert inter_iou < 0.02

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])
    # Map bottom-left unnumbered void center (21, 19) into crop frame -> neither zone may contain it
    fx = (21.0 - 0.0) / 100.0
    fy = 1.0 - (19.0 - 0.0) / 76.0
    vx = (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6)
    vy = (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6)
    void_pt = ShapelyPoint(vx, vy)
    assert not l_poly.contains(void_pt)
    assert not s_poly.contains(void_pt)

    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []



def test_plan2_cad_leader_and_pointer_line_snapping_into_narrow_pit(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Plan 2B verification:
    Exterior elevation callouts (`-4.89 DMD` via CAD `LEADER`, `-3.59 DMD` via annotation pointer
    `LINE`) placed outside the shoring perimeter snap to their arrowhead tips inside narrow target
    pits while keeping the adjacent unnumbered corridor strictly white.
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.hybrid_level_extractor import extract_dxf_pointer_vectors
    from app.domains.drawing_extraction.vector_polygonizer import extract_vector_stage_only
    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6  # meters
    for lay in ("S-SECANT", "PA-EXCAVATION", "36-TAGLVL", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    # 1. Shoring perimeter (12..78 x 12..62) inside a 100x74 site sheet, framed by S-SECANT piles
    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 74), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(12, 12), (78, 12), (78, 62), (12, 62)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(12, 79, 4):
        msp.add_circle((x, 12), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 62), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(16, 59, 4):
        msp.add_circle((12, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((78, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # 2. Main interior slab (14..46 x 15..59) with direct internal label "-1.50 DMD"
    msp.add_lwpolyline([(14, 15), (46, 15), (46, 59), (14, 59)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-1.50 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((28, 37))

    # 3. Unnumbered middle corridor (46..64 x 15..59) -> MUST remain strictly white!
    msp.add_lwpolyline([(46, 15), (64, 15), (64, 59), (46, 59)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})

    # 4. Narrow deep lift pit (64..76 x 15..34) with NO interior text:
    #    "-4.89 DMD" is placed OUTSIDE the shoring wall at (81.5, 24) with a CAD LEADER pointing into (71, 24)!
    msp.add_lwpolyline([(64, 15), (76, 15), (76, 34), (64, 34)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-4.89 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((81.5, 24))
    # AutoCAD LEADER convention: vertices[0] = arrowhead tip inside pit, vertices[-1] = callout tail
    msp.add_leader([(71, 24), (79, 24), (80.8, 24)], dxfattribs={"layer": "36-TAGLVL"})

    # 5. Narrow sump pit (64..76 x 40..59) with NO interior text:
    #    "-3.59 DMD" is placed OUTSIDE the shoring wall at (81.5, 50) with a standalone pointer LINE on 36-TAGLVL
    msp.add_lwpolyline([(64, 40), (76, 40), (76, 59), (64, 59)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-3.59 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((81.5, 50))
    msp.add_line((80.8, 50), (71, 50), dxfattribs={"layer": "36-TAGLVL"})

    dxf_path = tmp_path / "plan2_leader_snapping.dxf"
    doc.saveas(str(dxf_path))

    # Direct verification of `extract_dxf_pointer_vectors`
    ptrs = extract_dxf_pointer_vectors(dxf_path, crop_box=None)
    assert any(p.source_kind == "LEADER" and p.directed for p in ptrs)
    assert any(p.source_kind == "POINTER_LINE" and not p.directed for p in ptrs)

    # End-to-end API pipeline
    est_id = _create_estimation(isolated_client, "EST-2026-216")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("plan2_leader_snapping.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    # Exact 3 levels & 3 zones (both exterior leader callouts snapped inside; middle corridor stays white!)
    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-1.50"),
        Decimal("-3.59"),
        Decimal("-4.89"),
    ]

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])
    hull = extract_vector_stage_only(dxf_path, crop_box=active_crop).shoring_pile_hull
    assert hull is not None

    # Every zone (including both snapped pit zones) must lie strictly inside `shoring_hull`
    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    for dmd_val in (Decimal("-1.50"), Decimal("-3.59"), Decimal("-4.89")):
        z = zones_by_dmd[dmd_val]
        zp = ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]]).buffer(0)
        assert zp.is_valid
        assert zp.difference(hull.buffer(0.01)).area < 1e-4

    # Both snapped pits must lie to the right of the main slab (x > main_slab centroid x)
    main_x = zones_by_dmd[Decimal("-1.50")]["x_ratio"]
    sump_x = zones_by_dmd[Decimal("-3.59")]["x_ratio"]
    lift_x = zones_by_dmd[Decimal("-4.89")]["x_ratio"]
    assert sump_x > main_x + 0.25
    assert lift_x > main_x + 0.25

    # Lift pit (y=15..34 in world -> bottom in screen y) lies below sump pit (y=40..59 -> top in screen y)
    assert zones_by_dmd[Decimal("-4.89")]["y_ratio"] > zones_by_dmd[Decimal("-3.59")]["y_ratio"] + 0.15

    # Middle corridor center lies between main slab and right pits -> zero zones may contain it
    corridor_x = (main_x + sump_x) * 0.5 + 0.04
    corridor_pt = ShapelyPoint(corridor_x, zones_by_dmd[Decimal("-1.50")]["y_ratio"])
    for z in ws["zones"]:
        zp = ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]])
        assert not zp.contains(corridor_pt)

    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []


def test_dual_datum_tightly_packed_pits_reject_cross_pit_local_mismatch(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Verify offset-consistent Pass 2 pairing & consensus local_reference_m validation:
    - Two tightly packed adjacent pits (`-8.02` / `-3.49 DMD` and `-8.72` / `-4.19 DMD`) where
      `"-8.02"` sits spatially CLOSER to `"-4.19 DMD"` must NEVER pair as `"-8.02 = -4.19 M DMD"`;
      the deeper pit resolves cleanly to `-8.72 = -4.19 M DMD`.
    - A DMD-only callout (`-4.89 DMD`) on the same dual-datum sheet derives `-9.42 = -4.89 M DMD`.
    - Even a pre-mismatched equation string `"-8.02 = -4.19 DMD"` self-corrects via consensus
      offset validation to `raw_elevation_m = -8.72`, `excavation_level_dmd = -4.19`.
    """
    from app.domains.drawing_extraction.base import DrawingDocumentContent, RawTextSpan
    from app.domains.drawing_extraction.condition1_box_grouper import extract_universal_elevation_anchors
    from app.schemas.canonical import NormalizedPoint

    # Part A: Direct unit check on pre-mismatched string `"-8.02 = -4.19 DMD"` alongside consensus pairs
    spans = [
        RawTextSpan(text="-5.50 = -0.97 DMD", center=NormalizedPoint(x=0.25, y=0.25), source_file="plot.dxf"),
        RawTextSpan(text="-6.62 = -2.09 DMD", center=NormalizedPoint(x=0.70, y=0.25), source_file="plot.dxf"),
        RawTextSpan(text="-8.02 = -3.49 DMD", center=NormalizedPoint(x=0.25, y=0.70), source_file="plot.dxf"),
        # Deliberately corrupted cross-pit equation string (-8.02 + 4.53 = -3.49 != -4.19)
        RawTextSpan(text="-8.02 = -4.19 DMD", center=NormalizedPoint(x=0.70, y=0.70), source_file="plot.dxf"),
    ]
    anchors, _tb, _ds, _do, _drs, _warns = extract_universal_elevation_anchors(
        content=DrawingDocumentContent(full_text="", spans=spans),
        plot_bgr=None,
        drawing_primitives_count=0,
        skip_tile_ocr=True,
    )
    by_dmd = {a.excavation_level_dmd: a for a in anchors}
    assert by_dmd[Decimal("-4.19")].raw_elevation_m == Decimal("-8.72")
    assert by_dmd[Decimal("-4.19")].datum_offset_m == Decimal("4.53")

    # Part B: Full DXF end-to-end with tightly packed split tokens where "-8.02" is closer to "-4.19 DMD"
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 70), (0, 70)], close=True)

    # 2 reference boxes establishing consensus offset (+4.53) dynamically under DMD_DIRECT
    msp.add_lwpolyline([(8, 42), (44, 42), (44, 64), (8, 64)], close=True)
    msp.add_text("-5.50 = -0.97 DMD", dxfattribs={"height": 1.2}).set_placement((24, 53))

    msp.add_lwpolyline([(54, 42), (92, 42), (92, 64), (54, 64)], close=True)
    msp.add_text("-6.62 = -2.09 DMD", dxfattribs={"height": 1.2}).set_placement((72, 53))

    # Tightly packed Pit 1 (-8.02 / -3.49 DMD) & Pit 2 (-8.72 / -4.19 DMD)
    # Place "-8.02" at (32.0, 21.0) -> distance 1.8m (0.018) to "-4.19 DMD" at (33.8, 21.0),
    # while "-3.49 DMD" sits vertically at (32.0, 23.2) (dist 0.031) and "-8.72" sits at (36.8, 19.8) (dist 0.034).
    msp.add_lwpolyline([(8, 8), (33, 8), (33, 34), (8, 34)], close=True)
    msp.add_text("-8.02", dxfattribs={"height": 1.1}).set_placement((32.0, 21.0))
    msp.add_text("-3.49 DMD", dxfattribs={"height": 1.1}).set_placement((32.0, 23.2))

    msp.add_lwpolyline([(33, 8), (62, 8), (62, 34), (33, 34)], close=True)
    msp.add_text("-4.19 DMD", dxfattribs={"height": 1.1}).set_placement((33.8, 21.0))
    msp.add_text("-8.72", dxfattribs={"height": 1.1}).set_placement((36.8, 19.8))

    # Box 5: DMD-only callout ("-4.89 DMD") -> derives "-9.42 = -4.89 M DMD" from consensus offset
    msp.add_lwpolyline([(66, 8), (92, 8), (92, 34), (66, 34)], close=True)
    msp.add_text("-4.89 DMD", dxfattribs={"height": 1.2}).set_placement((78, 21.0))

    dxf_path = tmp_path / "tight_pits_dual_datum.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-217")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "2.00",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("tight_pits_dual_datum.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    levels = ws["levels"]
    assert len(levels) == 5
    actual_pairs = [(Decimal(l["raw_elevation_m"]), Decimal(l["excavation_level_dmd"])) for l in levels]
    assert actual_pairs == [
        (Decimal("-5.50"), Decimal("-0.97")),
        (Decimal("-6.62"), Decimal("-2.09")),
        (Decimal("-8.02"), Decimal("-3.49")),
        (Decimal("-8.72"), Decimal("-4.19")),
        (Decimal("-9.42"), Decimal("-4.89")),
    ]


def test_step1_same_level_adjacent_slab_merging_and_subface_absorption(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Step 1 + Anti-Swallow verification:
    - An L-shaped slab split by internal lines into 3 edge-sharing `-2.09 DMD` sub-faces merges
      into ONE continuous non-convex L-shaped polygon with all LevelPins preserved.
    - A compact isolated single-level footing loop (`<= 6.5%` plot area, `solidity >= 0.70`)
      absorbs its tiny internal construction subdivision (`< 1.2%`) cleanly.
    - A nested deeper pit (`-4.89 DMD`) inside the merged L-shaped slab retains `nesting_depth = 1`,
      `z_index > parent.z_index`, and exact `outer.difference(inner)` net area subtraction.
    - An adjacent walled unnumbered corridor remains strictly white (uncolored).
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6  # meters
    for lay in ("S-SECANT", "PA-SLAB", "PA-PIT", "PA-CORRIDOR", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    # 1. Outer 100x76 site extents + shoring perimeter (10..90 x 10..66) framed by S-SECANT piles
    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 76), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 66), (10, 66)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 4):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 66), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(14, 63, 4):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # 2. L-shaped `-2.09 DMD` slab built from 3 edge-sharing planar faces:
    #    - Sub-face A (12..42 x 38..64) with `-2.09 DMD`
    #    - Sub-face B (42..68 x 38..64, sharing edge x=42 with Sub-face A) with `-2.09 DMD`
    #    - Vertical leg (12..42 x 12..38, sharing edge y=38 with Sub-face A) with `-2.09 DMD`
    #      and a deeper nested lift pit (`-4.89 DMD`, 18..32 x 16..28)
    msp.add_lwpolyline([(12, 38), (68, 38), (68, 64), (12, 64)], close=True, dxfattribs={"layer": "PA-SLAB"})
    msp.add_line((42, 38), (42, 64), dxfattribs={"layer": "PA-SLAB"})
    msp.add_text("-2.09 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((25, 51))
    msp.add_text("-2.09 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((55, 51))

    msp.add_lwpolyline([(12, 12), (42, 12), (42, 38), (12, 38)], close=True, dxfattribs={"layer": "PA-SLAB"})
    msp.add_text("-2.09 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((35, 32))

    # Nested deeper lift pit strictly inside the vertical leg
    msp.add_lwpolyline([(18, 16), (32, 16), (32, 28), (18, 28)], close=True, dxfattribs={"layer": "PA-PIT"})
    msp.add_text("-4.89 DMD", dxfattribs={"layer": "TEXT", "height": 1.1}).set_placement((23, 22))

    # 3. Adjacent walled UNNUMBERED corridor on the right (70..88 x 12..64) -> MUST stay strictly white!
    msp.add_lwpolyline([(70, 12), (88, 12), (88, 64), (70, 64)], close=True, dxfattribs={"layer": "PA-CORRIDOR"})

    dxf_path = tmp_path / "step1_merged_l_slab_and_nested_pit.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-218")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("step1_merged_l_slab.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    # Exact 2 levels (-2.09 and -4.89) and ONLY 2 zones (the 3 edge-sharing L-slab pieces merged into ONE!)
    assert len(ws["levels"]) == 2
    assert len(ws["zones"]) == 2
    assert [Decimal(l["excavation_level_dmd"]) for l in ws["levels"]] == [
        Decimal("-2.09"),
        Decimal("-4.89"),
    ]
    # All 4 pins (3 from merged L-slab + 1 from nested pit) are preserved!
    assert len(ws["pins"]) == 4
    assert len(ws["levels"][0]["pin_ids"]) == 3
    assert len(ws["levels"][1]["pin_ids"]) == 1

    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    l_slab = zones_by_dmd[Decimal("-2.09")]
    deep_pit = zones_by_dmd[Decimal("-4.89")]

    # Verify continuous L-shaped merged polygon (valid, non-convex, spans all 3 touching pieces)
    l_poly = ShapelyPolygon([(p["x"], p["y"]) for p in l_slab["points"]])
    pit_poly = ShapelyPolygon([(p["x"], p["y"]) for p in deep_pit["points"]])
    assert l_poly.is_valid and pit_poly.is_valid
    l_solidity = float(l_poly.area) / max(float(l_poly.convex_hull.area), 1e-9)
    assert l_solidity < 0.90, f"Expected merged non-convex L-shaped polygon, got solidity={l_solidity:.3f}"

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])

    def _to_crop(wx: float, wy: float) -> ShapelyPoint:
        fx = wx / 100.0
        fy = 1.0 - (wy / 76.0)
        nx = (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6)
        ny = (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6)
        return ShapelyPoint(nx, ny)

    assert l_poly.contains(_to_crop(55.0, 51.0))
    # Adjacent walled unnumbered corridor center (79, 38) MUST stay strictly white
    corridor_pt = _to_crop(79.0, 38.0)
    assert not l_poly.contains(corridor_pt)
    assert not pit_poly.contains(corridor_pt)

    # Nested deeper pit retains nesting_depth = 1, parent_zone_id = l_slab, higher z_index,
    # and exact outer.difference(inner) Decimal net area subtraction!
    assert deep_pit["nesting_depth"] == 1
    assert deep_pit["parent_zone_id"] == l_slab["zone_id"]
    assert deep_pit["z_index"] > l_slab["z_index"]
    assert Decimal(l_slab["area_sqm"]) == Decimal(l_slab["raw_area_sqm"]) - Decimal(deep_pit["raw_area_sqm"])

    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []


def test_anti_swallow_large_outer_loop_preserves_white_corridors(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Anti-swallow verification:
    A large closed CAD outer loop (`> 6.5%` plot area) enclosing BOTH a numbered bay (`-2.09 DMD`)
    AND an adjacent unnumbered planar corridor (`>= 1.2%` area) must NEVER be auto-promoted across
    the corridor—only the numbered bay gets colored while the corridor stays strictly white.
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-SLAB", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 76), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 66), (10, 66)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 4):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 66), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(14, 63, 4):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # Large outer CAD loop (14..78 x 16..60 -> ~37% plot area, > 6.5%) divided internally at x=44:
    #   - Left bay (14..44 x 16..60) has `-2.09 DMD`
    #   - Right corridor (44..78 x 16..60, ~19% plot area) has NO elevation label -> MUST stay white!
    msp.add_lwpolyline([(14, 16), (78, 16), (78, 60), (14, 60)], close=True, dxfattribs={"layer": "PA-SLAB"})
    msp.add_line((44, 16), (44, 60), dxfattribs={"layer": "PA-SLAB"})
    msp.add_text("-2.09 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((28, 38))

    dxf_path = tmp_path / "anti_swallow_large_loop.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-219")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("anti_swallow_large_loop.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 1
    assert len(ws["zones"]) == 1
    z_poly = ShapelyPolygon([(p["x"], p["y"]) for p in ws["zones"][0]["points"]])
    assert z_poly.is_valid

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])

    def _to_crop(wx: float, wy: float) -> ShapelyPoint:
        fx = wx / 100.0
        fy = 1.0 - (wy / 76.0)
        nx = (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6)
        ny = (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6)
        return ShapelyPoint(nx, ny)

    # Numbered left bay IS colored, unnumbered right corridor inside the large outer loop stays WHITE!
    assert z_poly.contains(_to_crop(28.0, 38.0))
    assert not z_poly.contains(_to_crop(60.0, 38.0))


def test_multi_zone_leader_propagation_colors_companion_pit(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Multi-zone leader propagation verification:
    A single elevation callout (`-3.39 DMD`) placed inside Slab 1 with a CAD `LEADER` whose tail
    sits near `-3.39 DMD` and whose arrowhead tip points into a second unnumbered companion pit at
    the same level must color BOTH true planar faces while keeping an adjacent walled corridor white.
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-SLAB", "PA-PIT", "36-TAGLVL", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 76), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 66), (10, 66)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 4):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 66), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(14, 63, 4):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # 1. Slab 1 (14..42 x 18..58) with internal `-3.39 DMD` callout placed near right side (36, 38)
    msp.add_lwpolyline([(14, 18), (42, 18), (42, 58), (14, 58)], close=True, dxfattribs={"layer": "PA-SLAB"})
    msp.add_text("-3.39 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((36, 38))

    # 2. Companion pit (48..64 x 28..48) separated by a narrow gap, NO interior text,
    #    pointed to by a CAD LEADER whose tail is at (38, 38) and arrowhead tip is at (55, 38)!
    msp.add_lwpolyline([(48, 28), (64, 28), (64, 48), (48, 48)], close=True, dxfattribs={"layer": "PA-PIT"})
    msp.add_leader([(55, 38), (44, 38), (38, 38)], dxfattribs={"layer": "36-TAGLVL"})

    # 3. Adjacent walled unnumbered corridor (70..86 x 18..58) -> MUST remain strictly white!
    msp.add_lwpolyline([(70, 18), (86, 18), (86, 58), (70, 58)], close=True, dxfattribs={"layer": "PA-SLAB"})

    dxf_path = tmp_path / "multi_zone_leader_propagation.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-220")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("multi_zone_leader.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    # Exact 1 level (-3.39 DMD) coloring BOTH Slab 1 AND the pointed companion pit (2 zones total!)
    assert len(ws["levels"]) == 1
    assert Decimal(ws["levels"][0]["excavation_level_dmd"]) == Decimal("-3.39")
    assert len(ws["zones"]) == 2

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])

    def _to_crop(wx: float, wy: float) -> ShapelyPoint:
        fx = wx / 100.0
        fy = 1.0 - (wy / 76.0)
        nx = (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6)
        ny = (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6)
        return ShapelyPoint(nx, ny)

    zone_polys = [ShapelyPolygon([(p["x"], p["y"]) for p in z["points"]]) for z in ws["zones"]]
    assert all(p.is_valid for p in zone_polys)
    assert any(p.contains(_to_crop(26.0, 38.0)) for p in zone_polys)  # Slab 1 colored
    assert any(p.contains(_to_crop(56.0, 38.0)) for p in zone_polys)  # Companion pit colored via LEADER
    corridor_pt = _to_crop(78.0, 38.0)
    assert not any(p.contains(corridor_pt) for p in zone_polys)       # White corridor untouched!

    zone_models = [PlotZone.model_validate(z) for z in ws["zones"]]
    assert check_callout_overlaps(zone_models) == []
    assert check_callout_bounds(zone_models) == []


def test_multi_vertex_lwpolyline_leader_colors_central_multi_stepped_slab(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Multi-vertex `LWPOLYLINE` leader verification:
    A 3-vertex open `LWPOLYLINE` leader (horizontal landing + angled shaft on `36-TAGLVL`)
    pointing from an exterior `-0.97 DMD` callout into a central multi-stepped L-shaped slab
    extracts as a pointer vector and colors the exact stepped slab while keeping an adjacent
    walled corridor strictly white.
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.hybrid_level_extractor import extract_dxf_pointer_vectors
    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-SLAB", "36-TAGLVL", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 76), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 66), (10, 66)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 4):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 66), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(14, 63, 4):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # 1. Central multi-stepped L-shaped slab (NO interior text!)
    stepped_slab = [(26, 20), (62, 20), (62, 38), (46, 38), (46, 56), (26, 56)]
    msp.add_lwpolyline(stepped_slab, close=True, dxfattribs={"layer": "PA-SLAB"})

    # Exterior/edge `-0.97 DMD` callout at (16, 48) with a 3-vertex open LWPOLYLINE leader
    # (landing (18, 48) -> elbow (22, 48) -> arrowhead tip (34, 42) inside the stepped slab!)
    msp.add_text("-0.97 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((16, 48))
    msp.add_lwpolyline([(18, 48), (22, 48), (34, 42)], close=False, dxfattribs={"layer": "36-TAGLVL"})

    # 2. Adjacent walled unnumbered corridor on the right (68..86 x 18..58) -> MUST stay strictly white!
    msp.add_lwpolyline([(68, 18), (86, 18), (86, 58), (68, 58)], close=True, dxfattribs={"layer": "PA-SLAB"})

    dxf_path = tmp_path / "three_vertex_lwpolyline_leader.dxf"
    doc.saveas(str(dxf_path))

    # Direct check that the 3-vertex open LWPOLYLINE is extracted as a pointer vector
    ptrs = extract_dxf_pointer_vectors(dxf_path, crop_box=None)
    assert any(p.source_kind == "POINTER_LINE" and not p.directed for p in ptrs)

    est_id = _create_estimation(isolated_client, "EST-2026-221")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("three_vertex_leader.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 1
    assert Decimal(ws["levels"][0]["excavation_level_dmd"]) == Decimal("-0.97")
    assert len(ws["zones"]) == 1

    z_poly = ShapelyPolygon([(p["x"], p["y"]) for p in ws["zones"][0]["points"]])
    assert z_poly.is_valid
    solidity = float(z_poly.area) / max(float(z_poly.convex_hull.area), 1e-9)
    assert solidity < 0.90, f"Expected multi-stepped L-shaped slab polygon, got solidity={solidity:.3f}"

    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])

    def _to_crop(wx: float, wy: float) -> ShapelyPoint:
        fx = wx / 100.0
        fy = 1.0 - (wy / 76.0)
        nx = (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6)
        ny = (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6)
        return ShapelyPoint(nx, ny)

    assert z_poly.contains(_to_crop(36.0, 44.0))       # Upper arm of central stepped slab colored
    assert z_poly.contains(_to_crop(54.0, 28.0))       # Lower-right wing of stepped slab colored
    assert not z_poly.contains(_to_crop(77.0, 38.0))   # Right unnumbered corridor stays strictly white!


def test_hole_aware_outer_slab_planar_face_passes_pass1_with_nested_pits(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Hole-aware planar containment & utility-layer hygiene verification:
    - `_different_level_anchors_inside` ignores anchors sitting inside punched `poly.interiors`
      pit holes while still flagging anchors inside the solid slab ring.
    - Utility/MEP crossing lines (`UTIL-WATER`, `MEP-DRAIN`) are excluded from planar face
      partitioning so an outer `-2.97 DMD` slab enclosing two deeper nested pits (`-3.39 DMD`,
      `-4.59 DMD`) stays whole, assigns `nesting_depth = 1` to both pits, and computes exact
      `Decimal` `outer.difference(inner)` net area subtraction.
    """
    from shapely.geometry import Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.condition1_box_grouper import (
        ElevationAnchor,
        _different_level_anchors_inside,
    )
    from app.schemas.canonical import ConfidenceLevel

    # Part A: Direct unit check on hole-aware `_different_level_anchors_inside`
    outer_with_holes = ShapelyPolygon(
        [(0.10, 0.10), (0.60, 0.10), (0.60, 0.60), (0.10, 0.60)],
        holes=[
            [(0.18, 0.18), (0.30, 0.18), (0.30, 0.30), (0.18, 0.30)],
            [(0.40, 0.40), (0.52, 0.40), (0.52, 0.52), (0.40, 0.52)],
        ],
    )
    test_anchors = [
        ElevationAnchor("A-01", 0.35, 0.14, Decimal("-2.97"), Decimal("-2.97"), Decimal("0.00"), "-2.97", "Slab", "CAD_ENTITY", ConfidenceLevel.HIGH, True),
        ElevationAnchor("A-02", 0.24, 0.24, Decimal("-3.39"), Decimal("-3.39"), Decimal("0.00"), "-3.39", "Pit1", "CAD_ENTITY", ConfidenceLevel.HIGH, True),
        ElevationAnchor("A-03", 0.46, 0.46, Decimal("-4.59"), Decimal("-4.59"), Decimal("0.00"), "-4.59", "Pit2", "CAD_ENTITY", ConfidenceLevel.HIGH, True),
    ]
    # Both deeper pits sit strictly inside `interiors` holes -> zero false flags!
    assert _different_level_anchors_inside(outer_with_holes, 0, test_anchors) == []

    # An anchor placed inside the SOLID slab ring (outside the holes) MUST still be flagged
    solid_intruder = ElevationAnchor("A-04", 0.14, 0.50, Decimal("-1.50"), Decimal("-1.50"), Decimal("0.00"), "-1.50", "Other", "CAD_ENTITY", ConfidenceLevel.HIGH, True)
    assert _different_level_anchors_inside(outer_with_holes, 0, [*test_anchors, solid_intruder]) == [3]

    # Part B: Full DXF end-to-end with crossing utility lines & 2 nested pits inside outer slab
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-SLAB", "PA-PIT", "UTIL-WATER", "MEP-DRAIN", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()

    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 76), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 66), (10, 66)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 4):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 66), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(14, 63, 4):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # Outer `-2.97 DMD` slab (14..66 x 16..60) with 2 nested deeper pits inside it
    msp.add_lwpolyline([(14, 16), (66, 16), (66, 60), (14, 60)], close=True, dxfattribs={"layer": "PA-SLAB"})
    msp.add_text("-2.97 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((38, 52))

    # Crossing utility/MEP service lines slicing across the slab -> MUST be filtered out!
    msp.add_line((10, 38), (90, 38), dxfattribs={"layer": "UTIL-WATER"})
    msp.add_line((40, 10), (40, 66), dxfattribs={"layer": "MEP-DRAIN"})

    # Nested Pit 1 (-3.39 DMD) & Nested Pit 2 (-4.59 DMD)
    msp.add_lwpolyline([(20, 22), (34, 22), (34, 34), (20, 34)], close=True, dxfattribs={"layer": "PA-PIT"})
    msp.add_text("-3.39 DMD", dxfattribs={"layer": "TEXT", "height": 1.1}).set_placement((25, 28))

    msp.add_lwpolyline([(46, 22), (60, 22), (60, 34), (46, 34)], close=True, dxfattribs={"layer": "PA-PIT"})
    msp.add_text("-4.59 DMD", dxfattribs={"layer": "TEXT", "height": 1.1}).set_placement((51, 28))

    dxf_path = tmp_path / "hole_aware_nested_pits_and_utilities.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-222")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("hole_aware_slab.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3
    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    outer_z = zones_by_dmd[Decimal("-2.97")]
    pit1_z = zones_by_dmd[Decimal("-3.39")]
    pit2_z = zones_by_dmd[Decimal("-4.59")]

    # Outer slab remained intact despite crossing UTIL-WATER/MEP-DRAIN lines and encloses both nested pits!
    assert pit1_z["nesting_depth"] == 1 and pit1_z["parent_zone_id"] == outer_z["zone_id"]
    assert pit2_z["nesting_depth"] == 1 and pit2_z["parent_zone_id"] == outer_z["zone_id"]
    assert pit1_z["z_index"] > outer_z["z_index"]
    assert pit2_z["z_index"] > outer_z["z_index"]
    assert Decimal(outer_z["area_sqm"]) == (
        Decimal(outer_z["raw_area_sqm"]) - Decimal(pit1_z["raw_area_sqm"]) - Decimal(pit2_z["raw_area_sqm"])
    )


def test_square_lift_pit_preserved_xref_layer_stripped_and_spillover_guard() -> None:
    """Verify three universal CAD geometry invariants:
    1. AutoCAD XREF layer prefix (`...DETAIL$0$ST-LEVEL`) is stripped before layer hygiene filtering
       so structural layers inside XREFs named `*DETAIL*` are preserved while `*XREF$0$GRID*` is excluded.
    2. `_is_text_tag_wrapper` exempts wide flat text frames (`cw/ch >= 2.0`) while NEVER discarding
       compact square lift/sump pits (`cw/ch ~ 1.1`, `area ~ 0.0013`).
    3. A low-solidity corridor spillover `planar-face-*` (`area > 0.16`, `solidity < 0.58`) enclosing
       smaller native closed `vec-dxf-loop-*` polygons is rejected in favor of the tight closed loop.
    """
    from types import SimpleNamespace
    from shapely.geometry import Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.condition1_box_grouper import (
        ElevationAnchor,
        _is_text_tag_wrapper,
        assign_anchors_to_smallest_enclosing_polygons,
    )
    from app.domains.drawing_extraction.vector_polygonizer import (
        CandidateCadPolygon,
        VectorPolygonizeResult,
        _is_structural_boundary_entity,
    )
    from app.schemas.canonical import ConfidenceLevel, NormalizedPoint

    # 1. XREF $0$ layer prefix stripping
    xref_structural = SimpleNamespace(
        dxf=SimpleNamespace(layer="1504ST-XREF$0$41-1436-SHORING LAYOUT & DETAIL$0$ST-LEVEL", linetype="CONTINUOUS")
    )
    xref_grid = SimpleNamespace(
        dxf=SimpleNamespace(layer="1504ST-XREF$0$S-GRID", linetype="CONTINUOUS")
    )
    assert _is_structural_boundary_entity(xref_structural) is True
    assert _is_structural_boundary_entity(xref_grid) is False

    # 2. Square lift pit (0.036 x 0.036, aspect=1.0, area=0.0013) MUST NOT be flagged as text wrapper;
    #    flat horizontal text box (0.060 x 0.018, aspect=3.33, area=0.0011) MUST be flagged.
    anchor = ElevationAnchor(
        "A-12", 0.72, 0.41, Decimal("-9.42"), Decimal("-4.89"), Decimal("4.53"),
        "-9.42 = -4.89 DMD", "Lift Pit", "CAD_ENTITY", ConfidenceLevel.HIGH, True,
    )
    tag_bboxes = [(0.69, 0.40, 0.75, 0.42)]

    pit_poly = ShapelyPolygon([(0.702, 0.392), (0.738, 0.392), (0.738, 0.428), (0.702, 0.428)])
    pit_cand = CandidateCadPolygon(
        poly_id="planar-face-pit",
        shapely_poly=pit_poly,
        points=[NormalizedPoint(x=x, y=y) for x, y in list(pit_poly.exterior.coords)[:-1]],
        centroid=NormalizedPoint(x=0.72, y=0.41),
        normalized_area=float(pit_poly.area),
        solidity=1.0,
        bbox=pit_poly.bounds,
        source="VECTOR_DXF",
    )
    assert _is_text_tag_wrapper(pit_cand, anchor, tag_bboxes) is False

    flat_poly = ShapelyPolygon([(0.690, 0.401), (0.750, 0.401), (0.750, 0.419), (0.690, 0.419)])
    flat_cand = CandidateCadPolygon(
        poly_id="planar-face-tag",
        shapely_poly=flat_poly,
        points=[NormalizedPoint(x=x, y=y) for x, y in list(flat_poly.exterior.coords)[:-1]],
        centroid=NormalizedPoint(x=0.72, y=0.41),
        normalized_area=float(flat_poly.area),
        solidity=1.0,
        bbox=flat_poly.bounds,
        source="VECTOR_DXF",
    )
    assert _is_text_tag_wrapper(flat_cand, anchor, tag_bboxes) is True

    # 3. Low-solidity corridor spillover `planar-face-*` (area > 0.16, solidity < 0.58) containing a
    #    smaller native `vec-dxf-loop-*` is rejected so the anchor binds to the clean closed loop.
    spillover_poly = ShapelyPolygon(
        [(0.10, 0.10), (0.85, 0.10), (0.85, 0.25), (0.28, 0.25), (0.28, 0.85), (0.10, 0.85)]
    )  # L-corridor area = 0.2205 (> 0.16), hull = 0.5625, solidity = 0.39 (< 0.58)
    inner_loop = ShapelyPolygon([(0.12, 0.12), (0.32, 0.12), (0.32, 0.24), (0.12, 0.24)])
    spill_cand = CandidateCadPolygon(
        poly_id="planar-face-spill",
        shapely_poly=spillover_poly,
        points=[NormalizedPoint(x=x, y=y) for x, y in list(spillover_poly.exterior.coords)[:-1]],
        centroid=NormalizedPoint(x=0.20, y=0.20),
        normalized_area=float(spillover_poly.area),
        solidity=float(spillover_poly.area / spillover_poly.convex_hull.area),
        bbox=spillover_poly.bounds,
        source="VECTOR_DXF",
    )
    loop_cand = CandidateCadPolygon(
        poly_id="vec-dxf-loop-1",
        shapely_poly=inner_loop,
        points=[NormalizedPoint(x=x, y=y) for x, y in list(inner_loop.exterior.coords)[:-1]],
        centroid=NormalizedPoint(x=0.22, y=0.18),
        normalized_area=float(inner_loop.area),
        solidity=1.0,
        bbox=inner_loop.bounds,
        source="VECTOR_DXF",
    )
    a_slab = ElevationAnchor(
        "A-01", 0.22, 0.18, Decimal("-2.09"), Decimal("-2.09"), Decimal("0.00"),
        "-2.09 DMD", "Slab", "CAD_ENTITY", ConfidenceLevel.HIGH, True,
    )
    poly_res = VectorPolygonizeResult(
        candidates=[spill_cand, loop_cand],
        outer_perimeter=None,
        dxf_dims_m=None,
        page_w_pt=842.0,
        page_h_pt=595.0,
        drawing_primitives_count=20,
        vector_segments_extracted=20,
        vector_polygons_count=2,
        raster_polygons_count=0,
    )
    readings, _ = assign_anchors_to_smallest_enclosing_polygons([a_slab], poly_res, None, [])
    assert len(readings) == 1
    assert readings[0].box.normalized_area == pytest.approx(float(inner_loop.area), rel=0.05)


def test_strut_double_line_exclusion_and_trimmed_wall_and_corner_repair(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Verify universal offline strut exclusion & trim repair:
    1. Strut/bracing/waler CAD layers (`ST-STRUT`, `SHORING-BRACING`) are filtered out.
    2. Unnamed layer `'0'` standalone 2-vertex double-line bracing struts crossing a slab are
       excluded from polygonization so the slab stays whole (zero strut slicing).
    3. Multi-vertex `PA-EXCAVATION` polylines with parallel legs are NEVER falsely flagged as struts.
    4. Collinear wall gaps (`~0.015`) trimmed where a strut crossed AND box corners truncated right
       along a removed strut edge are repaired automatically via degree-1 dangling geometry.
    """
    from types import SimpleNamespace
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.vector_polygonizer import (
        _is_structural_boundary_entity,
        extract_vector_stage_only,
    )
    from app.schemas.canonical import PlotCropBox

    # 1. Layer hygiene check for strut/bracing/waler tokens
    for bad_layer in ("ST-STRUT", "SHORING_BRACING", "WALER-BEAM", "RAKER-01"):
        ent = SimpleNamespace(dxf=SimpleNamespace(layer=bad_layer, linetype="CONTINUOUS"))
        assert _is_structural_boundary_entity(ent) is False

    # 2. Build 100x100 DXF with secant pile perimeter (10..90 x 10..90)
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-EXCAVATION", "PA-SLOPE", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()
    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 100), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 90), (10, 90)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 5):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 90), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(15, 86, 5):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # Zone A (-2.97 DMD): large upper slab (16..76 x 56..84) whose bottom wall at y=56 has a
    # 1.2m strut-trim gap (44.4..45.6) right where a diagonal double-line strut on layer '0' crosses!
    msp.add_lwpolyline([(16, 56), (16, 84), (76, 84), (76, 56)], close=False, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_line((16, 56), (44.4, 56), dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_line((45.6, 56), (76, 56), dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-2.97 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((30, 72))

    # Diagonal double-line strut on layer '0' slicing across Zone A (length ~ 48m, flange gap = 0.85m)
    msp.add_line((26, 88), (62, 44), dxfattribs={"layer": "0"})
    msp.add_line((26.65, 88.55), (62.65, 44.55), dxfattribs={"layer": "0"})

    # Zone B (-2.27 DMD): multi-vertex PA-EXCAVATION U-shape (18..42 x 18..42) with two parallel
    # horizontal step walls 1.0m apart (y=18 and y=19) — MUST NOT be flagged as a strut!
    msp.add_lwpolyline([(18, 42), (18, 18), (42, 18), (42, 42)], close=False, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_lwpolyline([(18, 42), (42, 42)], close=False, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_lwpolyline([(19, 17), (19, 19), (41, 19)], close=False, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-2.27 DMD", dxfattribs={"layer": "TEXT", "height": 1.3}).set_placement((28, 30))

    # Zone C (-2.89 DMD): lower-right pit (58..78 x 18..42) whose right corner (78, 30) was
    # truncated right along a vertical double-line strut on layer '0' at x=76.5 / x=77.3!
    msp.add_lwpolyline(
        [(76.5, 28.5), (58, 18), (58, 42), (76.5, 31.5)],
        close=False,
        dxfattribs={"layer": "PA-EXCAVATION"},
    )
    msp.add_text("-2.89 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((64, 30))
    msp.add_lwpolyline([(76.5, 14), (76.5, 48)], close=False, dxfattribs={"layer": "0"})
    msp.add_lwpolyline([(77.3, 14), (77.3, 48)], close=False, dxfattribs={"layer": "0"})

    dxf_path = tmp_path / "strut_exclusion_and_trim_repair.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-223")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("strut_trim.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3
    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])

    def _w2n(wx: float, wy: float) -> ShapelyPoint:
        fx = wx / 100.0
        fy = 1.0 - wy / 100.0
        return ShapelyPoint(
            (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6),
            (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6),
        )

    # Zone A (-2.97 DMD) must stay whole across the removed diagonal strut (covers BOTH left (24,72) & right (68,72))
    za_poly = ShapelyPolygon([(p["x"], p["y"]) for p in zones_by_dmd[Decimal("-2.97")]["points"]]).buffer(0)
    assert za_poly.is_valid
    assert za_poly.contains(_w2n(24, 72))
    assert za_poly.contains(_w2n(68, 72))

    # Zone B (-2.27 DMD) kept its multi-vertex PA-EXCAVATION wall intact (compact square, zero white-corridor spill)
    zb_poly = ShapelyPolygon([(p["x"], p["y"]) for p in zones_by_dmd[Decimal("-2.27")]["points"]]).buffer(0)
    assert zb_poly.is_valid
    assert (zb_poly.area / max(zb_poly.convex_hull.area, 1e-9)) >= 0.90
    assert not zb_poly.contains(_w2n(50, 30))  # Middle white corridor remains white

    # Zone C (-2.89 DMD) closed its strut-truncated corner cleanly without leaking into the white corridor
    zc_poly = ShapelyPolygon([(p["x"], p["y"]) for p in zones_by_dmd[Decimal("-2.89")]["points"]]).buffer(0)
    assert zc_poly.is_valid
    assert zc_poly.contains(_w2n(64, 30))
    assert not zc_poly.contains(_w2n(50, 30))


def test_slope_hachure_comb_exclusion_and_narrow_strip_anti_leak_guards(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """Verify three universal anti-leak guards:
    1. Dense short parallel slope-batter hachure comb ticks (`>= 5` tight bars) are excluded so
       collinear dangling wall breaks (`~0.022`) behind the comb bridge cleanly, sealing a perimeter
       strip (`-2.09 DMD`) off from an unnumbered central white corridor.
    2. A long narrow structural excavation strip (`cw > 0.095`, `-1.47 DMD`) is NOT falsely treated
       as a text tag wrapper by `_is_text_tag_wrapper`.
    3. An internal detail `LEADER` lying inside an adjacent unnumbered white bay does NOT let the
       neighboring strip's anchor steal that unnumbered white bay.
    """
    from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon
    from app.schemas.canonical import PlotCropBox

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    for lay in ("S-SECANT", "PA-EXCAVATION", "PA-SLOPE", "6-OPEN EXCAVATION", "TEXT"):
        if lay not in doc.layers:
            doc.layers.add(lay)
    msp = doc.modelspace()
    msp.add_point((0, 0), dxfattribs={"layer": "TEXT"})
    msp.add_point((100, 100), dxfattribs={"layer": "TEXT"})
    msp.add_lwpolyline([(10, 10), (90, 10), (90, 90), (10, 90)], close=True, dxfattribs={"layer": "S-SECANT"})
    for x in range(10, 91, 5):
        msp.add_circle((x, 10), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((x, 90), 0.7, dxfattribs={"layer": "S-SECANT"})
    for y in range(15, 86, 5):
        msp.add_circle((10, y), 0.7, dxfattribs={"layer": "S-SECANT"})
        msp.add_circle((90, y), 0.7, dxfattribs={"layer": "S-SECANT"})

    # Right-side perimeter strip (-2.09 DMD, x in 76..90, y in 10..62) separated from the big
    # unnumbered central white corridor (x in 10..76) by a PA-SLOPE wall at x=76 that has a
    # 1.8m symbol break (y=36.0..37.8) filled with 9 short slope hachure comb ticks!
    msp.add_lwpolyline([(76, 10), (76, 36.0)], close=False, dxfattribs={"layer": "PA-SLOPE"})
    msp.add_lwpolyline([(76, 37.8), (76, 62), (90, 62)], close=False, dxfattribs={"layer": "PA-SLOPE"})
    for k in range(9):
        ty = 36.1 + k * 0.14
        tick_len = 1.0 if k % 2 == 0 else 0.6
        msp.add_lwpolyline([(75.9, ty), (75.9 - tick_len, ty)], close=False, dxfattribs={"layer": "6-OPEN EXCAVATION"})
    msp.add_text("-2.09 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((82, 30))

    # Separate closed footing (-1.99 DMD) inside the central white corridor
    msp.add_lwpolyline([(20, 20), (40, 20), (40, 42), (20, 42)], close=True, dxfattribs={"layer": "PA-EXCAVATION"})
    msp.add_text("-1.99 DMD", dxfattribs={"layer": "TEXT", "height": 1.2}).set_placement((28, 31))

    # Narrow horizontal excavation strip (-1.47 DMD, x in 46..88, y in 74..76.5 -> width=42% plot!)
    msp.add_lwpolyline([(46, 74), (88, 74), (88, 76.5), (46, 76.5)], close=True, dxfattribs={"layer": "PA-SLOPE"})
    msp.add_text("-1.47 DMD", dxfattribs={"layer": "TEXT", "height": 1.1}).set_placement((70, 75.2))

    # Unnumbered white bay directly below the narrow strip (46..88 x 62..74) with an unrelated
    # internal DETAIL D leader completely inside that bay (tail=(71,72.5) -> tip=(76,68))
    msp.add_lwpolyline([(46, 62), (46, 74), (88, 74), (88, 62), (46, 62)], close=True, dxfattribs={"layer": "PA-SLOPE"})
    msp.add_text("DETAIL D", dxfattribs={"layer": "TEXT", "height": 1.0}).set_placement((71, 72.5))
    msp.add_leader([(76, 68), (71, 72.5)], dxfattribs={"layer": "TEXT"})

    dxf_path = tmp_path / "hachure_comb_and_narrow_strip.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-224")
    isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_1_DIRECT",
        },
    )
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[("structural_drawings", ("hachure_strip.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(f"/api/estimations/{est_id}/extract", json={}).json()

    assert len(ws["levels"]) == 3
    assert len(ws["zones"]) == 3  # Neither the central corridor nor the DETAIL D bay may be colored!
    zones_by_dmd = {Decimal(z["excavation_level_dmd"]): z for z in ws["zones"]}
    active_crop = PlotCropBox.model_validate(ws["plot_crop_box"])

    def _w2n(wx: float, wy: float) -> ShapelyPoint:
        fx = wx / 100.0
        fy = 1.0 - wy / 100.0
        return ShapelyPoint(
            (fx - active_crop.x_min) / max(active_crop.x_max - active_crop.x_min, 1e-6),
            (fy - active_crop.y_min) / max(active_crop.y_max - active_crop.y_min, 1e-6),
        )

    # -2.09 DMD stayed strictly inside right perimeter strip (zero leak into central corridor at (58, 35))
    z_strip = ShapelyPolygon([(p["x"], p["y"]) for p in zones_by_dmd[Decimal("-2.09")]["points"]]).buffer(0)
    assert z_strip.contains(_w2n(82, 30))
    assert not z_strip.contains(_w2n(58, 35))

    # -1.47 DMD stayed strictly inside its narrow horizontal strip; white bay below at (65, 68) stays white
    z_narrow = ShapelyPolygon([(p["x"], p["y"]) for p in zones_by_dmd[Decimal("-1.47")]["points"]]).buffer(0)
    assert z_narrow.contains(_w2n(70, 75.2))
    assert not z_narrow.contains(_w2n(65, 68))


def test_anti_leak_corridor_spillover_guard_rejects_midsize_swiss_cheese_sea() -> None:
    """Defense-in-depth: `_is_corridor_spillover_face` rejects a reconstructed leaky white-corridor
    sea (`area > 0.075`, `solidity < 0.60`, wrapping >= 2 separate closed bays) while keeping
    compact solid slabs and native closed `vec-dxf-loop-*` slabs untouched."""
    from shapely.geometry import Polygon as ShapelyPolygon

    from app.domains.drawing_extraction.condition1_box_grouper import _is_corridor_spillover_face
    from app.domains.drawing_extraction.vector_polygonizer import CandidateCadPolygon
    from app.schemas.canonical import NormalizedPoint

    def _mk(pid: str, poly: ShapelyPolygon) -> CandidateCadPolygon:
        pts = [NormalizedPoint(x=float(x), y=float(y)) for x, y in list(poly.exterior.coords)[:-1]]
        return CandidateCadPolygon(
            poly_id=pid,
            shapely_poly=poly,
            points=pts,
            centroid=NormalizedPoint(x=float(poly.centroid.x), y=float(poly.centroid.y)),
            normalized_area=float(poly.area),
            solidity=float(poly.area / max(poly.convex_hull.area, 1e-9)),
            bbox=poly.bounds,
            source="VECTOR_DXF",
        )

    # Mid-size (~0.105 area, solidity ~0.46) C-shaped corridor wrapping around two closed bays
    hull = ShapelyPolygon([(0.10, 0.10), (0.85, 0.10), (0.85, 0.85), (0.10, 0.85)])
    sea_poly = ShapelyPolygon(
        [
            (0.15, 0.15), (0.75, 0.15), (0.75, 0.23), (0.23, 0.23),
            (0.23, 0.67), (0.75, 0.67), (0.75, 0.75), (0.15, 0.75),
        ]
    )  # area = 0.1312, hull = 0.36, solidity = 0.36
    bay1 = _mk("vec-dxf-loop-1", ShapelyPolygon([(0.30, 0.28), (0.50, 0.28), (0.50, 0.44), (0.30, 0.44)]))
    bay2 = _mk("vec-dxf-loop-2", ShapelyPolygon([(0.30, 0.48), (0.50, 0.48), (0.50, 0.62), (0.30, 0.62)]))
    sea_cand = _mk("planar-face-sea", sea_poly)
    native_loop_sea = _mk("vec-dxf-loop-sea", sea_poly)
    solid_slab = _mk("planar-face-solid", ShapelyPolygon([(0.15, 0.15), (0.55, 0.15), (0.55, 0.45), (0.15, 0.45)]))

    all_cands = [sea_cand, bay1, bay2, solid_slab]
    assert _is_corridor_spillover_face(sea_cand, all_cands, hull) is True
    assert _is_corridor_spillover_face(native_loop_sea, all_cands, hull) is False
    assert _is_corridor_spillover_face(solid_slab, all_cands, hull) is False










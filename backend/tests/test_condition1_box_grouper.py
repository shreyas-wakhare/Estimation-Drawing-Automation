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




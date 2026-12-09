"""Phase B automated tests: Hybrid CAD/Tile OCR Extraction, Smart Datum Offset & Stage 3 Pins.

Verifies:
1. SHX-vector / rasterized plot callout extraction (zero selectable PDF text) -> detects
   `-1.25`, `-2.80`, and `-4.65` with accurate `(x_ratio, y_ratio)` pin coordinates.
2. Smart Datum Conversion (`GATE LEVEL ±0.00 = +4.53 DMD`): `-5.50` converts to `-0.97 M DMD`
   using `Decimal`, plus live `POST /api/estimations/{id}/apply-datum-offset` recalculation.
3. Plot-Only Diagram (no right-side notes): plain `-3.40` and `-5.10` callouts extract cleanly
   with `datum_status == "UNSPECIFIED_CHECK_OFFSET"` and pin positions preserved.
"""

from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.drawing_extraction.datum_resolver import (
    apply_datum_offset,
    resolve_sheet_datum,
)
from app.schemas.canonical import DatumStatus
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex_phaseB.db"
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


def _create_estimation(client: TestClient, est_no: str) -> str:
    resp = client.post(
        "/api/estimations",
        json={
            "estimation_number": est_no,
            "client_name": "Emaar Development PJSC",
            "project_title": "Phase B Hybrid Extraction Test",
            "consultant": "Khatib & Alami",
            "shoring_contractor": "Dutch Foundation",
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def _make_soil_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), "Natural Groundwater Table (GWT): +2.00 M DMD", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_raster_only_shx_plot_pdf() -> bytes:
    """Create a PDF whose plot boxes & elevation labels (-1.25, -2.80, -4.65) are pure raster pixels.

    Contains ZERO selectable PDF text to simulate SHX vector-stroke / scanned CAD plots.
    """
    w, h = 1600, 1100
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = storage_module._load_font(42, bold=True)

    # Outer main excavation zone + 2 inner deeper zones
    draw.rectangle((100, 100, 1500, 1000), outline=(17, 24, 39), width=4)
    draw.text((220, 220), "-1.25", fill=(17, 24, 39), font=font)

    draw.rectangle((480, 420, 960, 820), outline=(17, 24, 39), width=4)
    draw.text((620, 580), "-2.80", fill=(17, 24, 39), font=font)

    draw.rectangle((1060, 460, 1420, 860), outline=(17, 24, 39), width=4)
    draw.text((1160, 620), "-4.65", fill=(17, 24, 39), font=font)

    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=842, height=580)
    page.insert_image(page.rect, stream=png_buf.getvalue())
    # Confirm zero selectable text exists in this PDF
    assert page.get_text("text").strip() == ""
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_gate_level_full_sheet_pdf() -> bytes:
    """Full sheet with right-side note `GATE LEVEL ±0.00 = +4.53 DMD` and local `-5.50` callout."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)
    page.draw_rect(pymupdf.Rect(15, 15, 1175, 827), color=(0.2, 0.2, 0.2), width=1.0)

    # Main Plot Plan box in left/center with local Gate Level callout "-5.50"
    page.draw_rect(pymupdf.Rect(80, 80, 740, 560), color=(0.1, 0.1, 0.1), width=1.4)
    page.insert_text((260, 280), "BOT. OF EXC. -5.50", fontsize=12)

    # Right-side vertical divider + General Notes strip (x >= 910)
    page.draw_line(pymupdf.Point(910, 20), pymupdf.Point(910, 822), color=(0, 0, 0), width=1.2)
    notes = [
        "GENERAL NOTES",
        "1. GATE LEVEL +/-0.00 = +4.53 DMD",
        "2. ALL DIMENSIONS IN MILLIMETERS",
        "CLIENT: EMAAR DEVELOPMENT PJSC",
        "DRAWING NO: SH-02",
        "SCALE: 1:100",
    ]
    ny = 80
    for line in notes:
        page.insert_text((930, ny), line, fontsize=10)
        ny += 65

    raw = doc.tobytes()
    doc.close()
    return raw


def _make_plot_only_unspecified_datum_pdf() -> bytes:
    """Plot-Only PDF with no right-side notes and plain `-3.40` / `-5.10` callouts."""
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(pymupdf.Rect(70, 70, 770, 520), color=(0.1, 0.1, 0.1), width=1.4)
    page.draw_rect(pymupdf.Rect(420, 240, 660, 440), color=(0.1, 0.1, 0.1), width=1.4)
    page.insert_text((160, 180), "-3.40", fontsize=13)
    page.insert_text((500, 340), "-5.10", fontsize=13)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_datum_resolver_exact_decimal_math() -> None:
    res = resolve_sheet_datum(
        sheet_notes_text="GENERAL NOTES\n1. GATE LEVEL ±0.00 = +4.53 DMD",
    )
    assert res.datum_status == DatumStatus.AUTO_OFFSET_DETECTED
    assert res.datum_offset_m == Decimal("4.53")
    assert apply_datum_offset(Decimal("-5.50"), res.datum_offset_m) == Decimal("-0.97")


def test_shx_raster_plot_tile_ocr_extracts_levels_and_pins(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure purely offline mode (no external Vision API key)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    est_id = _create_estimation(isolated_client, "EST-2026-601")

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil.pdf", _make_soil_pdf(), "application/pdf")),
            ("structural_drawings", ("SHX_Raster_Plot.pdf", _make_raster_only_shx_plot_pdf(), "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 201

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract")
    assert extract_resp.status_code == 200
    ws = extract_resp.json()

    extracted_elevs = [Decimal(lvl["excavation_level_dmd"]) for lvl in ws["levels"]]
    assert Decimal("-1.25") in extracted_elevs
    assert Decimal("-2.80") in extracted_elevs
    assert Decimal("-4.65") in extracted_elevs
    assert len(ws["pins"]) >= 3

    by_elev = {Decimal(lvl["excavation_level_dmd"]): lvl for lvl in ws["levels"]}
    assert by_elev[Decimal("-1.25")]["detection_source"] == "OCR_TILE"
    assert by_elev[Decimal("-1.25")]["x_ratio"] is not None
    assert by_elev[Decimal("-1.25")]["y_ratio"] is not None
    # Verify spatial ordering: -1.25 is in upper-left quadrant, -4.65 is in lower-right quadrant
    assert by_elev[Decimal("-1.25")]["x_ratio"] < by_elev[Decimal("-4.65")]["x_ratio"]
    assert by_elev[Decimal("-1.25")]["y_ratio"] < by_elev[Decimal("-4.65")]["y_ratio"]


def test_gate_level_auto_datum_conversion_and_apply_offset_endpoint(
    isolated_client: TestClient,
) -> None:
    est_id = _create_estimation(isolated_client, "EST-2026-602")

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil.pdf", _make_soil_pdf(), "application/pdf")),
            ("structural_drawings", ("Gate_Level_Sheet.pdf", _make_gate_level_full_sheet_pdf(), "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 201

    ws = isolated_client.post(f"/api/estimations/{est_id}/extract").json()
    assert ws["datum_status"] == "AUTO_OFFSET_DETECTED"
    assert Decimal(ws["datum_offset_m"]) == Decimal("4.53")
    assert len(ws["levels"]) == 1
    assert Decimal(ws["levels"][0]["raw_elevation_m"]) == Decimal("-5.50")
    assert Decimal(ws["levels"][0]["excavation_level_dmd"]) == Decimal("-0.97")
    assert Decimal(ws["levels"][0]["required_drawdown_m"]) == Decimal("2.97")  # 2.00 - (-0.97)

    # Engineer applies a manual datum offset (+3.00m) via POST /apply-datum-offset
    offset_resp = isolated_client.post(
        f"/api/estimations/{est_id}/apply-datum-offset",
        json={"datum_offset_m": "3.00", "use_dmd_direct": False},
    )
    assert offset_resp.status_code == 200
    ws_manual = offset_resp.json()
    assert ws_manual["datum_status"] == "MANUAL_OFFSET_APPLIED"
    assert Decimal(ws_manual["datum_offset_m"]) == Decimal("3.00")
    assert Decimal(ws_manual["levels"][0]["excavation_level_dmd"]) == Decimal("-2.50")
    assert Decimal(ws_manual["levels"][0]["required_drawdown_m"]) == Decimal("4.50")

    # Engineer clicks "Already in DMD (+0.00m)"
    direct_resp = isolated_client.post(
        f"/api/estimations/{est_id}/apply-datum-offset",
        json={"datum_offset_m": "0.00", "use_dmd_direct": True},
    )
    assert direct_resp.status_code == 200
    ws_direct = direct_resp.json()
    assert ws_direct["datum_status"] == "DMD_DIRECT"
    assert Decimal(ws_direct["levels"][0]["excavation_level_dmd"]) == Decimal("-5.50")


def test_plot_only_unspecified_datum_extracts_plain_levels_and_flags_check(
    isolated_client: TestClient,
) -> None:
    est_id = _create_estimation(isolated_client, "EST-2026-603")

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil.pdf", _make_soil_pdf(), "application/pdf")),
            (
                "structural_drawings",
                ("Plot_Only_Plain.pdf", _make_plot_only_unspecified_datum_pdf(), "application/pdf"),
            ),
        ],
    )
    assert upload_resp.status_code == 201

    ws = isolated_client.post(f"/api/estimations/{est_id}/extract").json()
    assert ws["has_right_side_notes"] is False
    assert ws["datum_status"] == "UNSPECIFIED_CHECK_OFFSET"
    assert Decimal(ws["datum_offset_m"]) == Decimal("0.00")
    assert [Decimal(lvl["excavation_level_dmd"]) for lvl in ws["levels"]] == [
        Decimal("-3.40"),
        Decimal("-5.10"),
    ]
    assert all(lvl["x_ratio"] is not None and lvl["y_ratio"] is not None for lvl in ws["levels"])

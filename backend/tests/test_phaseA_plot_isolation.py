"""Phase A automated tests: Adaptive Sheet Layout Isolation, Section-Cut Filtering & 2400px Crop API.

Verifies:
- Case A (Full Multi-Detail Sheet with Right-Side Notes + Bottom Section Cuts)
- Case B (Plot-Only Diagram without Right-Side Text — 100% viewport preserved)
- Manual Crop API (`POST /api/estimations/{id}/crop-plot`) + Reset + 2400px width + Zero Mutation
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex_phaseA.db"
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
            "project_title": "Shoring & Dewatering Sheet Isolation Test",
            "consultant": "Khatib & Alami",
            "shoring_contractor": "Dutch Foundation",
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def _make_full_multidetail_sheet_pdf() -> bytes:
    """Create a realistic full landscape sheet (1190 x 842 pt) with:
    - Main Plot Plan in top-left (x: 70..730, y: 60..480)
    - Detached bottom row of 4 Section Cuts (y: 640..765)
    - Right-side vertical divider (x = 910) + Notes & Title Block strip (x: 925..1160)
    """
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # Outer sheet frame border
    page.draw_rect(pymupdf.Rect(15, 15, 1175, 827), color=(0.2, 0.2, 0.2), width=1.0)

    # Main Plot Plan Cluster (large site footprint + inner lift pit)
    page.draw_rect(pymupdf.Rect(70, 60, 730, 480), color=(0.5, 0.5, 0.5), width=1.2)
    page.draw_rect(pymupdf.Rect(320, 200, 480, 340), color=(0.5, 0.5, 0.5), width=1.2)
    page.insert_text((110, 120), "MAIN SHORING LAYOUT PLAN - SCALE 1:100", fontsize=11)
    page.insert_text((120, 170), "Raft Slab -0.97m DMD", fontsize=11)
    page.insert_text((345, 270), "Lift Pit -4.89m DMD", fontsize=11)

    # Detached bottom row of Section Cuts (separated by >150pt vertical gap)
    for idx, label in enumerate(["SECTION A-A", "SECTION B-B", "SECTION C-C", "DETAIL 1"]):
        sx0 = 70 + idx * 195
        page.draw_rect(pymupdf.Rect(sx0, 645, sx0 + 140, 755), color=(0.4, 0.4, 0.4), width=0.8)
        page.insert_text((sx0 + 18, 775), label, fontsize=9)

    # Vertical divider & Right-Side Notes / Title Block strip (x >= 910 -> x >= 0.76)
    page.draw_line(pymupdf.Point(910, 20), pymupdf.Point(910, 822), color=(0, 0, 0), width=1.2)
    notes_lines = [
        "GENERAL NOTES",
        "1. GATE LEVEL +/-0.00 = +4.53 DMD",
        "2. ALL DIMENSIONS IN MILLIMETERS",
        "3. SHORING PILE CUT-OFF AS PER SCHEDULE",
        "CLIENT: EMAAR DEVELOPMENT PJSC",
        "CONSULTANT: KHATIB & ALAMI",
        "DRAWING NO: SH-01-REV02",
        "SCALE: 1:100",
    ]
    ny = 70
    for line in notes_lines:
        page.insert_text((930, ny), line, fontsize=9)
        ny += 65

    raw = doc.tobytes()
    doc.close()
    return raw


def _make_plot_only_pdf() -> bytes:
    """Create a clean standalone Plot-Only diagram with zero right-side notes or section cuts."""
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(pymupdf.Rect(80, 70, 760, 520), color=(0.3, 0.3, 0.3), width=1.2)
    page.draw_rect(pymupdf.Rect(340, 220, 520, 380), color=(0.3, 0.3, 0.3), width=1.2)
    page.insert_text((130, 140), "Raft Slab -1.10m DMD", fontsize=11)
    page.insert_text((365, 300), "Lift Pit -4.60m DMD", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_case_a_full_sheet_isolates_main_plot_and_extracts_right_notes(
    isolated_client: TestClient,
) -> None:
    est_id = _create_estimation(isolated_client, "EST-2026-501")
    sheet_pdf = _make_full_multidetail_sheet_pdf()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[("structural_drawings", ("01_SHORING_FULL_SHEET.pdf", sheet_pdf, "application/pdf"))],
    )
    assert upload_resp.status_code == 201

    ws = isolated_client.get(f"/api/estimations/{est_id}/workspace").json()
    assert ws["has_right_side_notes"] is True
    assert ws["sheet_notes_text"] is not None
    assert "GATE LEVEL" in ws["sheet_notes_text"]
    assert "+4.53 DMD" in ws["sheet_notes_text"]

    crop = ws["plot_crop_box"]
    # Auto-crop must exclude both the right-side notes strip (x >= 0.76) and bottom section cuts (y >= 0.76)
    assert crop["x_max"] < 0.77
    assert crop["y_max"] < 0.72
    assert ws["plot_image_width_px"] == 2400

    # Verify rendered plot_base.png is genuinely 2400px wide
    img_resp = isolated_client.get(f"/api/estimations/{est_id}/plot-base")
    assert img_resp.status_code == 200
    with Image.open(io.BytesIO(img_resp.content)) as rendered:
        assert rendered.width == 2400
        assert rendered.height > 800


def test_case_b_plot_only_diagram_preserves_full_viewport(
    isolated_client: TestClient,
) -> None:
    est_id = _create_estimation(isolated_client, "EST-2026-502")
    plot_pdf = _make_plot_only_pdf()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[("structural_drawings", ("Plot_Only_Cutout.pdf", plot_pdf, "application/pdf"))],
    )
    assert upload_resp.status_code == 201

    ws = isolated_client.get(f"/api/estimations/{est_id}/workspace").json()
    assert ws["has_right_side_notes"] is False
    assert ws["sheet_notes_text"] is None
    assert ws["plot_crop_box"] == {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}
    assert ws["plot_image_width_px"] == 2400

    img_resp = isolated_client.get(f"/api/estimations/{est_id}/plot-base")
    assert img_resp.status_code == 200
    with Image.open(io.BytesIO(img_resp.content)) as rendered:
        assert rendered.width == 2400


def test_manual_crop_plot_api_rerenders_2400px_without_mutating_original(
    isolated_client: TestClient,
) -> None:
    est_id = _create_estimation(isolated_client, "EST-2026-503")
    sheet_pdf = _make_full_multidetail_sheet_pdf()
    expected_sha256 = hashlib.sha256(sheet_pdf).hexdigest()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[("structural_drawings", ("Shoring_Manual_Crop.pdf", sheet_pdf, "application/pdf"))],
    )
    assert upload_resp.status_code == 201

    # Manual focus crop
    crop_resp = isolated_client.post(
        f"/api/estimations/{est_id}/crop-plot",
        json={"x_min": 0.05, "y_min": 0.05, "x_max": 0.65, "y_max": 0.60},
    )
    assert crop_resp.status_code == 200
    ws = crop_resp.json()
    assert ws["plot_crop_box"] == {"x_min": 0.05, "y_min": 0.05, "x_max": 0.65, "y_max": 0.60}
    assert ws["plot_image_width_px"] == 2400

    img_resp = isolated_client.get(f"/api/estimations/{est_id}/plot-base")
    assert img_resp.status_code == 200
    with Image.open(io.BytesIO(img_resp.content)) as rendered:
        assert rendered.width == 2400

    # Reset back to full sheet
    reset_resp = isolated_client.post(
        f"/api/estimations/{est_id}/crop-plot",
        json={"reset_full": True},
    )
    assert reset_resp.status_code == 200
    assert reset_resp.json()["plot_crop_box"] == {
        "x_min": 0.0,
        "y_min": 0.0,
        "x_max": 1.0,
        "y_max": 1.0,
    }

    # Confirm original PDF inside documents/originals/ was never altered
    originals_dir = storage_module.get_estimation_originals_dir(est_id, create=False)
    stored_pdfs = list(originals_dir.glob("*Shoring_Manual_Crop.pdf"))
    assert len(stored_pdfs) == 1
    assert storage_module.compute_file_sha256_hex(stored_pdfs[0]) == expected_sha256

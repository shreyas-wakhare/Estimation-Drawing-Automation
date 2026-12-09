"""Phase 3 automated tests: BOQ calculator, zone reassignment, 1:1 A3 PDF, and Excel BOQ export."""

from __future__ import annotations

import io
from decimal import Decimal
from pathlib import Path

import openpyxl
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.sheet_export.boq_calculator import (
    classify_dewatering_system,
    compute_level_boq_row,
)
from app.domains.sheet_export.schemas import DewateringRateConfig
from app.schemas.canonical import NormalizedPoint, PlotZone, UniqueLevel
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex_p3.db"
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


def _create_soil_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), "Existing Ground Level (EGL): +3.50 m DMD", fontsize=11)
    page.insert_text((50, 96), "Natural Groundwater Table (GWT): +2.00 M DMD", fontsize=11)
    page.insert_text((50, 120), "0.00 - 6.00 m: Medium dense silty sand", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _create_plot_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.insert_text((40, 35), "EXCAVATION LAYOUT PLAN - SCALE 1:100", fontsize=12)
    page.draw_rect(pymupdf.Rect(100, 100, 700, 480), color=(0, 0, 0), width=1.5)
    page.insert_text((140, 160), "Raft Slab -0.97m DMD", fontsize=11)
    page.draw_rect(pymupdf.Rect(340, 230, 500, 360), color=(0, 0, 0), width=1.5)
    page.insert_text((365, 295), "Lift Pit -4.89m DMD", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _setup_approved_estimation(client: TestClient) -> tuple[str, dict]:
    """Create estimation, upload Soil + Plot PDFs, extract, and approve Stage 3."""
    created = client.post(
        "/api/estimations",
        json={
            "estimation_number": "EST-2026-301",
            "estimation_date": "2026-12-07",
            "client_name": "Emaar Development PJSC",
            "project_title": "Dubai Creek Harbour 2B + G + 28 Tower",
            "consultant": "Khatib & Alami",
            "shoring_contractor": "Dutch Foundation",
            "sign_and_stamp_enabled": True,
            "use_default_stamp": True,
        },
    ).json()
    est_id = created["id"]

    client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil.pdf", _create_soil_pdf(), "application/pdf")),
            ("structural_drawings", ("Plot.pdf", _create_plot_pdf(), "application/pdf")),
        ],
    )
    extracted = client.post(f"/api/estimations/{est_id}/extract").json()

    approve_payload = {
        "natural_water_level_dmd": "2.00",
        "existing_ground_level_dmd": "3.50",
        "levels": [
            {
                "level_id": lvl["level_id"],
                "excavation_level_dmd": lvl["excavation_level_dmd"],
                "source_member_tag": lvl["source_member_tag"],
                "color_hex": lvl["color_hex"],
                "zone_ids": lvl["zone_ids"],
            }
            for lvl in extracted["levels"]
        ],
        "zone_reassignments": [],
        "engineer_notes": ["Maintain 1.00m dry working margin below formation level."],
    }
    approved = client.put(f"/api/estimations/{est_id}/approve-levels", json=approve_payload)
    assert approved.status_code == 200
    return est_id, approved.json()


# ---------------------------------------------------------------------------
# Unit Tests: BOQ System Classification & Decimal Cost Math
# ---------------------------------------------------------------------------


def test_boq_dewatering_system_classification_and_decimal_costs() -> None:
    assert classify_dewatering_system(Decimal("0.00")) == "No Dewatering"
    assert classify_dewatering_system(Decimal("-0.50")) == "No Dewatering"
    assert classify_dewatering_system(Decimal("2.97")) == "Wellpoint System"
    assert classify_dewatering_system(Decimal("4.50")) == "Wellpoint System"
    assert classify_dewatering_system(Decimal("4.51")) == "Deep Well System"
    assert classify_dewatering_system(Decimal("6.89")) == "Deep Well System"

    rates = DewateringRateConfig(
        wellpoint_pump_unit_rate_aed=Decimal("10000.00"),
        wellpoint_header_rate_per_m_aed=Decimal("100.00"),
        deep_well_rate_per_well_aed=Decimal("20000.00"),
        wellpoint_perimeter_per_set_m=Decimal("60.00"),
        deep_well_area_per_well_sqm=Decimal("400.00"),
        deep_well_perimeter_per_well_m=Decimal("40.00"),
    )

    dummy_pts = [
        NormalizedPoint(x=0.1, y=0.1),
        NormalizedPoint(x=0.5, y=0.1),
        NormalizedPoint(x=0.5, y=0.5),
    ]

    # Case A: No Dewatering (drawdown = 0)
    dry_level = UniqueLevel(
        level_id="Level 01",
        excavation_level_dmd=Decimal("2.50"),
        source_member_tag="Podium",
        required_drawdown_m=Decimal("0.00"),
        color_hex="#2563EB",
    )
    dry_row = compute_level_boq_row(dry_level, [], rates)
    assert dry_row.recommended_system == "No Dewatering"
    assert dry_row.estimated_equipment_count == 0
    assert dry_row.tentative_cost_aed == Decimal("0.00")

    # Case B: Wellpoint System (drawdown = 2.97m, perimeter = 100.00m -> 2 sets)
    wp_level = UniqueLevel(
        level_id="Level 02",
        excavation_level_dmd=Decimal("-0.97"),
        source_member_tag="Raft Slab",
        required_drawdown_m=Decimal("2.97"),
        color_hex="#059669",
    )
    wp_zone = PlotZone(
        zone_id="Z-01",
        level_id="Level 02",
        source_tag="Raft",
        excavation_level_dmd=Decimal("-0.97"),
        color_hex="#059669",
        points=dummy_pts,
        label_anchor=NormalizedPoint(x=0.3, y=0.3),
        raw_area_sqm=Decimal("500.00"),
        area_sqm=Decimal("400.00"),
        perimeter_m=Decimal("100.00"),
    )
    wp_row = compute_level_boq_row(wp_level, [wp_zone], rates)
    assert wp_row.recommended_system == "Wellpoint System"
    assert wp_row.estimated_equipment_count == 2  # ceil(100 / 60)
    assert wp_row.tentative_cost_aed == Decimal("30000.00")  # 2 * 10000 + 100 * 100

    # Case C: Deep Well System (drawdown = 6.89m, net_area = 900 -> 3 wells, perim = 120 -> 3 wells)
    dw_level = UniqueLevel(
        level_id="Level 03",
        excavation_level_dmd=Decimal("-4.89"),
        source_member_tag="Lift Pit",
        required_drawdown_m=Decimal("6.89"),
        color_hex="#DC2626",
    )
    dw_zone = PlotZone(
        zone_id="Z-02",
        level_id="Level 03",
        source_tag="Lift Pit",
        excavation_level_dmd=Decimal("-4.89"),
        color_hex="#DC2626",
        points=dummy_pts,
        label_anchor=NormalizedPoint(x=0.3, y=0.3),
        raw_area_sqm=Decimal("900.00"),
        area_sqm=Decimal("900.00"),
        perimeter_m=Decimal("120.00"),
    )
    dw_row = compute_level_boq_row(dw_level, [dw_zone], rates)
    assert dw_row.recommended_system == "Deep Well System"
    assert dw_row.estimated_equipment_count == 3
    assert dw_row.tentative_cost_aed == Decimal("60000.00")  # 3 * 20000


# ---------------------------------------------------------------------------
# Integration Tests: Hard Gate, Zone Reassignment, Landscape PDF, Excel BOQ
# ---------------------------------------------------------------------------


def test_stage4_and_stage5_enforce_engineer_approval_hard_gate(
    isolated_client: TestClient,
) -> None:
    created = isolated_client.post(
        "/api/estimations",
        json={
            "estimation_number": "EST-2026-300",
            "client_name": "Nakheel",
            "project_title": "Unapproved Gate Test",
            "consultant": "Atkins",
            "shoring_contractor": "Bauer",
        },
    ).json()
    est_id = created["id"]

    assert isolated_client.get(f"/api/estimations/{est_id}/summary").status_code == 409
    assert isolated_client.get(f"/api/estimations/{est_id}/export/pdf").status_code == 409
    assert isolated_client.get(f"/api/estimations/{est_id}/export/excel").status_code == 409


def test_zone_level_reassignment_persists_and_recalculates(isolated_client: TestClient) -> None:
    est_id, approved_ws = _setup_approved_estimation(isolated_client)
    assert len(approved_ws["zones"]) == 2
    first_zone = approved_ws["zones"][0]
    other_level_id = next(
        lvl["level_id"] for lvl in approved_ws["levels"] if lvl["level_id"] != first_zone["level_id"]
    )

    patch_resp = isolated_client.patch(
        f"/api/estimations/{est_id}/zones/{first_zone['zone_id']}",
        json={"target_level_id": other_level_id},
    )
    assert patch_resp.status_code == 200
    updated_ws = patch_resp.json()
    reassigned = next(z for z in updated_ws["zones"] if z["zone_id"] == first_zone["zone_id"])
    assert reassigned["level_id"] == other_level_id


def test_export_landscape_pdf_and_missing_asset_fallback(isolated_client: TestClient) -> None:
    est_id, _ = _setup_approved_estimation(isolated_client)

    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    # Inspect generated PDF page geometry and embedded title block content via PyMuPDF
    with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as pdf_doc:
        assert len(pdf_doc) == 1
        page = pdf_doc[0]
        # ISO A3 Landscape: ~1190.55 x 841.89 pt (ratio 1.414:1, width > height)
        assert page.rect.width > page.rect.height
        assert 1188.0 <= page.rect.width <= 1193.0
        assert 839.0 <= page.rect.height <= 845.0

        text = page.get_text("text")
        assert "NOTES & LEGEND" in text
        assert "EXCAVATION LEVELS" in text
        assert "Natural Water Level = +2.00 M DMD" in text
        assert "Emaar Development PJSC" in text
        assert "EST-2026-301" in text

    # Workflow status transitions to COMPLETED upon export
    ws_after = isolated_client.get(f"/api/estimations/{est_id}/workspace").json()
    assert ws_after["estimation"]["workflow_status"] == "COMPLETED"

    # Graceful fallback when plot_base.png is missing on disk (zero 500 errors)
    plot_base = storage_module.get_estimation_dir(est_id, create=False) / "plot_base.png"
    plot_base.unlink(missing_ok=True)
    fallback_pdf = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert fallback_pdf.status_code == 200
    assert fallback_pdf.content.startswith(b"%PDF-")


def test_summary_and_excel_boq_export_accuracy(isolated_client: TestClient) -> None:
    est_id, _ = _setup_approved_estimation(isolated_client)

    summary_resp = isolated_client.get(f"/api/estimations/{est_id}/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert Decimal(summary["max_drawdown_m"]) == Decimal("6.89")
    assert summary["overall_recommended_system"] == "Combined Wellpoint & Deep Well System"
    assert Decimal(summary["total_tentative_cost_aed"]) > Decimal("0.00")

    excel_resp = isolated_client.get(f"/api/estimations/{est_id}/export/excel")
    assert excel_resp.status_code == 200
    assert (
        excel_resp.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    wb = openpyxl.load_workbook(io.BytesIO(excel_resp.content))
    assert wb.sheetnames == ["Estimation Summary & BOQ", "Zone-by-Zone Schedule"]

    ws1 = wb["Estimation Summary & BOQ"]
    # Find GRAND TOTAL row and verify exact AED match with /summary
    total_row_idx = None
    for r in range(1, ws1.max_row + 1):
        if ws1.cell(row=r, column=1).value == "GRAND TOTAL":
            total_row_idx = r
            break
    assert total_row_idx is not None
    excel_total_aed = Decimal(str(ws1.cell(row=total_row_idx, column=11).value)).quantize(
        Decimal("0.01")
    )
    assert excel_total_aed == Decimal(summary["total_tentative_cost_aed"])

    ws2 = wb["Zone-by-Zone Schedule"]
    assert ws2.max_row >= 5  # Header rows + 2 detected zones

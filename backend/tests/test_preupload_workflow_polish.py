"""Automated tests for Pre-Upload Engineering Parameters Gate, Plot-Only Workflow & Visual Polish.

Verifies:
1. Stage 1A `PUT /site-parameters` + Plot-Only upload (zero Soil Report) under Condition 1 with
   `LOCAL_OFFSET +4.53` (`-5.50 + 4.53 = -0.97 M DMD`), GWT `+2.00` (drawdown `2.97 m`), and
   `L × W` (`50m × 40m = 2000.00 m²`) plot calibration.
2. Stage 1A Condition 2 (`COL - Pile Cap Depth - PCC`) applied directly without a Soil Report.
3. `0.01m` tolerance level deduplication in both Stage 2 extraction (`sorter.py`) and Stage 3
   approval (`POST /approve-levels`), ensuring zero duplicate `Level XX` legend rows.
4. Exterior ground-anchor polygon clipping inside the primary closed shoring plot boundary AND
   strict callout pill bounding-box clamping (`x ∈ [0.06, 0.88]`, `y ∈ [0.05, 0.94]`) with zero
   overlaps.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.drawing_extraction.base import ExtractedCallout
from app.domains.drawing_extraction.callout_layout import (
    check_callout_bounds,
    check_callout_overlaps,
    compute_collision_free_labels,
    estimate_pill_half_size,
)
from app.domains.drawing_extraction.zone_detector import clip_polygon_to_boundary
from app.domains.level_verification.sorter import deduplicate_and_sort_levels
from app.schemas.canonical import (
    ConfidenceLevel,
    DrawingExtractionMode,
    NormalizedPoint,
    PlotZone,
)
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex_preupload.db"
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
            "project_title": "Dubai Creek Plot Shoring & Dewatering",
            "consultant": "DAR AL-HANDASAH",
            "shoring_contractor": "DUTCO BALFOUR BEATTY",
            "sign_and_stamp_enabled": True,
            "use_default_stamp": True,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _build_plot_pdf_condition1() -> bytes:
    """Create a vector plot PDF with outer shoring boundary, inner lift pit, and local levels."""
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    # Main shoring perimeter (outer excavation box)
    page.draw_rect(pymupdf.Rect(140, 100, 680, 490), color=(0, 0, 0), width=1.6)
    # Inner deeper lift pit
    page.draw_rect(pymupdf.Rect(340, 220, 490, 350), color=(0, 0, 0), width=1.2)
    # Local excavation callouts (relative to Gate Level ±0.00 = +4.53 M DMD)
    page.insert_text((190, 160), "EXCAVATION LEVEL -5.50", fontsize=11)
    page.insert_text((360, 290), "LIFT PIT -10.03", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _build_plot_pdf_condition2_piles() -> bytes:
    """Create a Pile Layout PDF with COL callouts where Pile Cap Depth is supplied in Stage 1A."""
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(pymupdf.Rect(150, 110, 680, 480), color=(0, 0, 0), width=1.5)
    page.insert_text((180, 140), "PILE LAYOUT PLAN", fontsize=12)
    page.insert_text((220, 220), "P1 COL -2.00", fontsize=11)
    page.insert_text((440, 320), "P2 COL -3.50", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_preupload_condition1_local_offset_and_plot_only_workflow(
    isolated_client: TestClient,
) -> None:
    """Stage 1A LOCAL_OFFSET (+4.53) + GWT (+2.00) + L×W (50×40) works cleanly with Plot-Only upload."""
    est_id = _create_estimation(isolated_client, "EST-2026-101")

    # 1. Configure Stage 1A Pre-Upload Site Parameters
    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.53",
            "datum_label": "Gate Level",
            "gwt_dmd": "2.00",
            "egl_dmd": "4.20",
            "plot_length_m": "50.00",
            "plot_width_m": "40.00",
            "extraction_condition": "CONDITION_1_DIRECT",
            "default_pcc_thickness_m": "0.10",
        },
    )
    assert save_resp.status_code == 200, save_resp.text
    ws_after_params = save_resp.json()
    assert ws_after_params["site_parameters"]["datum_mode"] == "LOCAL_OFFSET"
    assert ws_after_params["site_parameters"]["datum_offset_m"] == "4.53"
    assert ws_after_params["site_parameters"]["plot_area_sqm"] == "2000.00"
    assert ws_after_params["soil"]["natural_water_level_dmd"] == "2.00"
    assert ws_after_params["soil"]["existing_ground_level_dmd"] == "4.20"

    # 2. Upload ONLY Plot Drawing (no Soil Report PDF!)
    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "DIRECT_EXCAVATION"},
        files=[
            ("structural_drawings", ("shoring_plot_only.pdf", _build_plot_pdf_condition1(), "application/pdf"))
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text
    assert upload_resp.json()["soil_report"] is None
    assert len(upload_resp.json()["structural_drawings"]) == 1

    # 3. Run Stage 2 Extraction — should apply +4.53 offset & GWT +2.00 with zero missing-soil warnings
    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    assert not any("Soil Investigation Report was not uploaded" in w for w in ws["warnings"])
    assert ws["soil"]["natural_water_level_dmd"] == "2.00"
    assert ws["datum_offset_m"] == "4.53"

    levels = ws["levels"]
    assert len(levels) == 2
    # Shallowest Level 01: -5.50 + 4.53 = -0.97 M DMD; drawdown = 2.00 - (-0.97) = 2.97 m
    assert levels[0]["level_id"] == "Level 01"
    assert levels[0]["excavation_level_dmd"] == "-0.97"
    assert levels[0]["required_drawdown_m"] == "2.97"
    # Deepest Level 02: -10.03 + 4.53 = -5.50 M DMD; drawdown = 2.00 - (-5.50) = 7.50 m
    assert levels[1]["level_id"] == "Level 02"
    assert levels[1]["excavation_level_dmd"] == "-5.50"
    assert levels[1]["required_drawdown_m"] == "7.50"

    # Total calibrated net area across outer + inner nested polygons should equal ~2000.00 m²
    total_net = sum(Decimal(z["area_sqm"]) for z in ws["zones"])
    assert Decimal("1950.00") <= total_net <= Decimal("2050.00")


def test_preupload_condition2_pile_cap_and_pcc_without_soil_report(
    isolated_client: TestClient,
) -> None:
    """Stage 1A Condition 2 deducts configured Default Pile Cap Depth & PCC cleanly."""
    est_id = _create_estimation(isolated_client, "EST-2026-102")

    save_resp = isolated_client.put(
        f"/api/estimations/{est_id}/site-parameters",
        json={
            "datum_mode": "DMD_DIRECT",
            "datum_offset_m": "0.00",
            "gwt_dmd": "1.50",
            "extraction_condition": "CONDITION_2_PILE_CAP",
            "default_pile_cap_depth_m": "1.50",
            "default_pcc_thickness_m": "0.10",
        },
    )
    assert save_resp.status_code == 200, save_resp.text

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            ("structural_drawings", ("pile_layout.pdf", _build_plot_pdf_condition2_piles(), "application/pdf"))
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text

    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract", json={})
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    assert ws["detected_mode"] == "PILE_LAYOUT"
    assert not any("Soil Investigation Report was not uploaded" in w for w in ws["warnings"])
    elevs = [lvl["excavation_level_dmd"] for lvl in ws["levels"]]
    # P1: -2.00 - 1.50 - 0.10 = -3.60 ; P2: -3.50 - 1.50 - 0.10 = -5.10
    assert "-3.60" in elevs
    assert "-5.10" in elevs
    lvl1 = next(lvl for lvl in ws["levels"] if lvl["excavation_level_dmd"] == "-3.60")
    assert lvl1["required_drawdown_m"] == "5.10"


def test_level_deduplication_within_0_01m_tolerance_in_extraction_and_approval(
    isolated_client: TestClient,
) -> None:
    """Identical and <= 0.01m-apart elevations merge into one Level XX in both extraction & approval."""
    # 1. Unit verification on sorter.deduplicate_and_sort_levels
    callouts = [
        ExtractedCallout(
            source_tag="Zone A",
            condition_used=DrawingExtractionMode.DIRECT_EXCAVATION,
            excavation_level_dmd=Decimal("-0.97"),
            raw_elevation_m=Decimal("-0.97"),
            confidence=ConfidenceLevel.HIGH,
            anchor=NormalizedPoint(x=0.25, y=0.35),
        ),
        ExtractedCallout(
            source_tag="Zone B",
            condition_used=DrawingExtractionMode.DIRECT_EXCAVATION,
            excavation_level_dmd=Decimal("-0.97"),
            raw_elevation_m=Decimal("-0.97"),
            confidence=ConfidenceLevel.HIGH,
            anchor=NormalizedPoint(x=0.55, y=0.35),
        ),
        ExtractedCallout(
            source_tag="Zone C (within 0.01m)",
            condition_used=DrawingExtractionMode.DIRECT_EXCAVATION,
            excavation_level_dmd=Decimal("-0.98"),
            raw_elevation_m=Decimal("-0.98"),
            confidence=ConfidenceLevel.HIGH,
            anchor=NormalizedPoint(x=0.65, y=0.55),
        ),
        ExtractedCallout(
            source_tag="Lift Pit",
            condition_used=DrawingExtractionMode.DIRECT_EXCAVATION,
            excavation_level_dmd=Decimal("-4.89"),
            raw_elevation_m=Decimal("-4.89"),
            confidence=ConfidenceLevel.HIGH,
            anchor=NormalizedPoint(x=0.45, y=0.65),
        ),
    ]
    levels, lookup = deduplicate_and_sort_levels(callouts, natural_water_level_dmd=Decimal("2.00"))
    assert len(levels) == 2
    assert levels[0].level_id == "Level 01"
    assert levels[0].excavation_level_dmd == Decimal("-0.97")
    assert levels[1].level_id == "Level 02"
    assert levels[1].excavation_level_dmd == Decimal("-4.89")
    assert lookup[Decimal("-0.97")][0] == "Level 01"
    assert lookup[Decimal("-0.98")][0] == "Level 01"

    # 2. API Stage 3 approval deduplication check (two duplicate/near-duplicate rows merge cleanly)
    est_id = _create_estimation(isolated_client, "EST-2026-103")
    approve_resp = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "2.00",
            "existing_ground_level_dmd": "4.00",
            "levels": [
                {
                    "level_id": "Level 01",
                    "excavation_level_dmd": "-0.97",
                    "source_member_tag": "Main Raft North",
                    "color_hex": "#2563EB",
                    "zone_ids": [],
                },
                {
                    "level_id": "Level 02",
                    "excavation_level_dmd": "-0.98",
                    "source_member_tag": "Main Raft South",
                    "color_hex": "#2563EB",
                    "zone_ids": [],
                },
                {
                    "level_id": "Level 03",
                    "excavation_level_dmd": "-4.89",
                    "source_member_tag": "Lift Pit",
                    "color_hex": "#DC2626",
                    "zone_ids": [],
                },
            ],
            "zone_reassignments": [],
            "engineer_notes": [],
        },
    )
    assert approve_resp.status_code == 200, approve_resp.text
    approved_levels = approve_resp.json()["levels"]
    assert len(approved_levels) == 2
    assert approved_levels[0]["level_id"] == "Level 01"
    assert approved_levels[0]["excavation_level_dmd"] == "-0.97"
    assert "Main Raft North" in approved_levels[0]["source_member_tag"]
    assert "Main Raft South" in approved_levels[0]["source_member_tag"]
    assert approved_levels[1]["level_id"] == "Level 02"
    assert approved_levels[1]["excavation_level_dmd"] == "-4.89"


def test_exterior_ground_anchor_exclusion_and_strict_callout_clamping() -> None:
    """Exterior shoring anchor protrusions are clipped out, and all pills stay inside x∈[0.06, 0.88]."""
    # 1. Shoring boundary rectangle: [0.20, 0.75] × [0.20, 0.80]
    shoring_boundary = [
        NormalizedPoint(x=0.20, y=0.20),
        NormalizedPoint(x=0.75, y=0.20),
        NormalizedPoint(x=0.75, y=0.80),
        NormalizedPoint(x=0.20, y=0.80),
    ]
    # Zone polygon erroneously protruding outside left & right walls onto exterior ground anchors
    protruding_zone = [
        NormalizedPoint(x=0.05, y=0.30),
        NormalizedPoint(x=0.92, y=0.30),
        NormalizedPoint(x=0.92, y=0.70),
        NormalizedPoint(x=0.05, y=0.70),
    ]
    clipped = clip_polygon_to_boundary(protruding_zone, shoring_boundary)
    assert len(clipped) >= 4
    for pt in clipped:
        assert 0.199 <= pt.x <= 0.751
        assert 0.199 <= pt.y <= 0.801

    # 2. Six zones clustered right near the right edge of the plot (x = 0.80..0.92)
    right_edge_zones = [
        PlotZone(
            zone_id=f"Z-{i + 1:02d}",
            level_id=f"Level {i + 1:02d}",
            source_tag=f"East Zone {i + 1}",
            excavation_level_dmd=Decimal(f"-{i + 1}.50"),
            color_hex="#2563EB",
            points=[
                NormalizedPoint(x=0.78, y=0.15 + i * 0.11),
                NormalizedPoint(x=0.90, y=0.15 + i * 0.11),
                NormalizedPoint(x=0.90, y=0.23 + i * 0.11),
                NormalizedPoint(x=0.78, y=0.23 + i * 0.11),
            ],
            label_anchor=NormalizedPoint(x=0.84, y=0.19 + i * 0.11),
            raw_area_sqm=Decimal("120.00"),
            area_sqm=Decimal("120.00"),
            perimeter_m=Decimal("44.00"),
            z_index=i,
        )
        for i in range(6)
    ]

    arranged = compute_collision_free_labels(right_edge_zones, force_recompute=True)
    assert check_callout_overlaps(arranged) == []
    assert check_callout_bounds(arranged) == []
    for z in arranged:
        assert z.label_x is not None and z.label_y is not None
        hw, hh = estimate_pill_half_size(z)
        assert z.label_x - hw >= 0.059
        assert z.label_x + hw <= 0.881
        assert z.label_y - hh >= 0.049
        assert z.label_y + hh <= 0.941

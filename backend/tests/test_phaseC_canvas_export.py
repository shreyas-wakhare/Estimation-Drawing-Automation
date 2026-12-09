"""Phase C automated tests: Collision-Free Callout Solver, Zone Paint/Drag/Delete CRUD & 1:1 A3 PDF.

Verifies:
1. Collision-Free Callout Layout Solver handles 6 tightly clustered zones with zero bounding-box
   overlaps and all pill centers strictly clamped within `[0.04, 0.96]`.
2. Custom Zone Draw (`POST /zones`), Callout Pill Drag (`PATCH /zones/{id}` with `label_x`,
   `label_y`), Auto-Arrange (`POST /zones/auto-arrange-labels`), and Zone Delete (`DELETE /zones/{id}`)
   update workspace state, BOQ totals, and 1:1 A3 Landscape PDF (`1190.55 x 841.89 pt`) cleanly.
"""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.drawing_extraction.callout_layout import (
    check_callout_overlaps,
    compute_collision_free_labels,
)
from app.schemas.canonical import NormalizedPoint, PlotZone
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex_phaseC.db"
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


def _make_soil_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), "Natural Groundwater Table (GWT): +2.00 M DMD", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_plot_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(pymupdf.Rect(90, 90, 720, 500), color=(0, 0, 0), width=1.4)
    page.insert_text((130, 150), "Raft Slab -0.97m DMD", fontsize=11)
    page.draw_rect(pymupdf.Rect(340, 230, 510, 370), color=(0, 0, 0), width=1.4)
    page.insert_text((360, 295), "Lift Pit -4.89m DMD", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_collision_free_callout_solver_on_six_tightly_clustered_zones() -> None:
    """6 densely packed zones at (0.50, 0.50) must resolve with zero overlaps inside [0.04, 0.96]."""
    clustered_zones: list[PlotZone] = []
    for idx in range(6):
        cx = 0.49 + (idx % 3) * 0.008
        cy = 0.49 + (idx // 3) * 0.008
        clustered_zones.append(
            PlotZone(
                zone_id=f"Z-{idx + 1:02d}",
                level_id=f"Level {idx + 1:02d}",
                source_tag=f"Pit {idx + 1}",
                excavation_level_dmd=Decimal(f"-{1.0 + idx * 0.75:.2f}"),
                color_hex="#2563EB",
                points=[
                    NormalizedPoint(x=cx - 0.03, y=cy - 0.03),
                    NormalizedPoint(x=cx + 0.03, y=cy - 0.03),
                    NormalizedPoint(x=cx + 0.03, y=cy + 0.03),
                    NormalizedPoint(x=cx - 0.03, y=cy + 0.03),
                ],
                label_anchor=NormalizedPoint(x=cx, y=cy),
                raw_area_sqm=Decimal("50.00"),
                area_sqm=Decimal("50.00"),
                perimeter_m=Decimal("30.00"),
            )
        )

    resolved = compute_collision_free_labels(clustered_zones, force_recompute=True)
    assert len(resolved) == 6
    assert check_callout_overlaps(resolved) == []

    for z in resolved:
        assert z.label_x is not None and z.label_y is not None
        assert 0.04 <= z.label_x <= 0.96
        assert 0.04 <= z.label_y <= 0.96


def test_stage4_zone_draw_label_drag_delete_and_1to1_a3_pdf(
    isolated_client: TestClient,
) -> None:
    created = isolated_client.post(
        "/api/estimations",
        json={
            "estimation_number": "EST-2026-701",
            "client_name": "Emaar Development PJSC",
            "project_title": "Phase C Canvas Paint & 1:1 PDF Export Test",
            "consultant": "Khatib & Alami",
            "shoring_contractor": "Dutch Foundation",
        },
    ).json()
    est_id = created["id"]

    plot_pdf = _make_plot_pdf()
    expected_sha256 = hashlib.sha256(plot_pdf).hexdigest()

    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil.pdf", _make_soil_pdf(), "application/pdf")),
            ("structural_drawings", ("Plot_PhaseC.pdf", plot_pdf, "application/pdf")),
        ],
    )
    extracted = isolated_client.post(f"/api/estimations/{est_id}/extract").json()
    approved = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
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
            "engineer_notes": [],
        },
    ).json()

    initial_zone_count = len(approved["zones"])
    initial_summary = isolated_client.get(f"/api/estimations/{est_id}/summary").json()
    initial_total_area = Decimal(initial_summary["total_net_area_sqm"])

    # 1. Draw a new custom zone polygon via POST /zones
    create_zone_resp = isolated_client.post(
        f"/api/estimations/{est_id}/zones",
        json={
            "level_id": "Level 02",
            "source_tag": "Custom Sump Pit",
            "points": [
                {"x": 0.14, "y": 0.60},
                {"x": 0.28, "y": 0.60},
                {"x": 0.28, "y": 0.78},
                {"x": 0.14, "y": 0.78},
            ],
        },
    )
    assert create_zone_resp.status_code == 201
    ws_after_draw = create_zone_resp.json()
    assert len(ws_after_draw["zones"]) == initial_zone_count + 1
    new_zone = next(z for z in ws_after_draw["zones"] if z["source_tag"] == "Custom Sump Pit")
    assert Decimal(new_zone["area_sqm"]) > Decimal("0.00")
    assert new_zone["label_x"] is not None and new_zone["label_y"] is not None

    # 2. Drag callout pill to custom (label_x, label_y) via PATCH /zones/{id}
    drag_resp = isolated_client.patch(
        f"/api/estimations/{est_id}/zones/{new_zone['zone_id']}",
        json={"label_x": 0.22, "label_y": 0.88},
    )
    assert drag_resp.status_code == 200
    dragged_zone = next(
        z for z in drag_resp.json()["zones"] if z["zone_id"] == new_zone["zone_id"]
    )
    assert dragged_zone["label_x"] == 0.22
    assert dragged_zone["label_y"] == 0.88

    # 3. Export 1:1 A3 Landscape PDF (1190.55 x 841.89 pt) containing the updated zones
    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")
    with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as pdf_doc:
        page = pdf_doc[0]
        assert 1188.0 <= page.rect.width <= 1193.0
        assert 839.0 <= page.rect.height <= 845.0
        pdf_text = page.get_text("text")
        assert "Level 01" in pdf_text
        assert "Level 02" in pdf_text

    # 4. Auto-Arrange Labels works cleanly
    arrange_resp = isolated_client.post(f"/api/estimations/{est_id}/zones/auto-arrange-labels")
    assert arrange_resp.status_code == 200
    arranged_zones = [PlotZone.model_validate(z) for z in arrange_resp.json()["zones"]]
    assert check_callout_overlaps(arranged_zones) == []

    # 5. Delete custom zone via DELETE /zones/{id} & confirm BOQ net area restores cleanly
    del_resp = isolated_client.delete(f"/api/estimations/{est_id}/zones/{new_zone['zone_id']}")
    assert del_resp.status_code == 200
    assert len(del_resp.json()["zones"]) == initial_zone_count
    final_summary = isolated_client.get(f"/api/estimations/{est_id}/summary").json()
    assert Decimal(final_summary["total_net_area_sqm"]) == initial_total_area

    # 6. Confirm immutable original PDF in documents/originals/ was never mutated
    originals_dir = storage_module.get_estimation_originals_dir(est_id, create=False)
    stored_pdfs = list(originals_dir.glob("*Plot_PhaseC.pdf"))
    assert len(stored_pdfs) == 1
    assert storage_module.compute_file_sha256_hex(stored_pdfs[0]) == expected_sha256

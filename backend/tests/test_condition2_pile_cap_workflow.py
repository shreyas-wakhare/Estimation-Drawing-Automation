"""Automated Unit & End-to-End Integration Tests for Condition 2 (Pile Cap / Pile Layout).

Covers:
1. Exact Decimal (`0.01 m`, `ROUND_HALF_UP`) excavation formula:
   `Excavation Level (DMD) = Top Level - Thickness - PCC (0.15m default) - Roadbase (+ Offset)`.
2. Carousel bypass / direct Stage 1B upload without prior Stage 1A `PUT /site-parameters`
   on a vector Pile Cap & Raft layout with PILE CAP SCHEDULE depths (mm -> m) and datum notes.
3. DXF individual pile `CIRCLE` detection + closed pile-cap polygon binding + 0-pile empty state
   with manual `POST /piles` recovery.
4. Stage 3 pile-aware verification:
   - Validation blocking `✓` when Top Level / Thickness missing (`HTTP 422`),
   - Per-row 4-field edits + `✓` (VERIFIED) / `✗` (EXCLUDED),
   - Guarded global `GWT` / `Datum Offset` / `PCC` / `Roadbase` updates (`recalculate_verified=False`
     updates ONLY un-ticked rows; `recalculate_verified=True` recalculates all),
   - Stage 3 -> Stage 4/5 `HTTP 409` hard gate enforcement,
   - Stage 4 & Stage 5 BOQ summary, A3 Landscape PDF, and Excel BOQ export continuity.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import ezdxf
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.database import Base, get_db
from app.domains.drawing_extraction.condition2_pile_extractor import (
    compute_condition2_excavation_level,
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

    test_db_path = test_storage / "test_dwex_condition2.db"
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
            "estimation_date": "2026-05-01",
            "client_name": "AMBERTON ECHO PROPERTIES LLC",
            "project_title": "Proposed G+7 Hotel Apartment Pile Cap Layout",
            "consultant": "YAD ARCHITECTURAL ENGINEERING",
            "shoring_contractor": "BAUER INTERNATIONAL",
            "sign_and_stamp_enabled": True,
            "use_default_stamp": True,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _build_pile_cap_schedule_pdf() -> bytes:
    """Create a vector Pile Cap & Raft layout PDF with closed caps, piles, schedule, and datum note."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # Outer plot plan frame (left 72%)
    page.draw_rect(pymupdf.Rect(50, 50, 820, 540), color=(0, 0, 0), width=1.2)

    # Closed pile caps inside plot
    page.draw_rect(pymupdf.Rect(110, 120, 260, 250), color=(0, 0, 0), width=1.6)
    page.draw_circle(pymupdf.Point(160, 185), 10, color=(0, 0, 0), width=1.0)
    page.draw_circle(pymupdf.Point(210, 185), 10, color=(0, 0, 0), width=1.0)
    page.insert_text((165, 160), "PC1", fontsize=12)

    page.draw_rect(pymupdf.Rect(320, 120, 490, 270), color=(0, 0, 0), width=1.6)
    page.draw_circle(pymupdf.Point(375, 195), 10, color=(0, 0, 0), width=1.0)
    page.draw_circle(pymupdf.Point(435, 195), 10, color=(0, 0, 0), width=1.0)
    page.insert_text((390, 160), "PC2", fontsize=12)

    page.draw_rect(pymupdf.Rect(540, 120, 740, 310), color=(0, 0, 0), width=1.6)
    page.insert_text((600, 200), "PC-F1", fontsize=12)

    # Raft zone with inline thickness + TOF
    page.draw_rect(pymupdf.Rect(140, 330, 460, 480), color=(0, 0, 0), width=1.6)
    page.insert_text((210, 395), "400mm THK. RAFT", fontsize=11)
    page.insert_text((210, 415), "TOF = -3.10 m", fontsize=11)

    # Pile Cap Schedule (bottom)
    page.insert_text((500, 590), "PILE CAP SCHEDULE", fontsize=12)
    page.insert_text((500, 615), "PC1 1200 1200 1900 9", fontsize=10)
    page.insert_text((500, 635), "PC2 1200 1900 2500 12", fontsize=10)
    page.insert_text((500, 655), "PC-F1 4200 4200 3100 2", fontsize=10)

    # Right-side general notes with datum offset rule
    page.draw_rect(pymupdf.Rect(880, 50, 1150, 780), color=(0, 0, 0), width=1.0)
    page.insert_text((900, 120), "GENERAL NOTES", fontsize=12)
    page.insert_text((900, 155), "GATE LEVEL 0.000 = +4.150m DMD", fontsize=11)
    page.insert_text((900, 190), "PILE CAP LAYOUT 1:150", fontsize=10)

    data = doc.tobytes()
    doc.close()
    return data


def _build_empty_pdf() -> bytes:
    """Create a blank drawing PDF with 0 piles and 0 polygons."""
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.insert_text((100, 100), "EMPTY SITE SKETCH", fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_decimal_excavation_formula_and_default_pcc_0_15m() -> None:
    """Verify exact Decimal formula (0.15m default PCC, optional Roadbase & Local Offset)."""
    raw_exc, dmd_exc, audit = compute_condition2_excavation_level(
        top_level_m=Decimal("-3.10"),
        thickness_m=Decimal("1.90"),
        pcc_thickness_m=Decimal("0.15"),
        roadbase_thickness_m=Decimal("0.20"),
        datum_offset_m=Decimal("4.15"),
        explicit_dmd=False,
        tag_label="PC1",
    )
    # Raw: -3.10 - 1.90 - 0.15 - 0.20 = -5.35; DMD: -5.35 + 4.15 = -1.20
    assert raw_exc == Decimal("-5.35")
    assert dmd_exc == Decimal("-1.20")
    assert "PC1" in audit and "-1.20" in audit

    # Explicit DMD ignores local offset
    raw_dmd, exc_dmd, _ = compute_condition2_excavation_level(
        top_level_m=Decimal("-2.00"),
        thickness_m=Decimal("1.50"),
        pcc_thickness_m=Decimal("0.15"),
        roadbase_thickness_m=Decimal("0.00"),
        datum_offset_m=Decimal("4.15"),
        explicit_dmd=True,
        tag_label="PC2",
    )
    assert raw_dmd == Decimal("-3.65")
    assert exc_dmd == Decimal("-3.65")

    # Missing Top Level or Thickness produces None (zero hallucination)
    raw_none, dmd_none, pending_audit = compute_condition2_excavation_level(
        top_level_m=None,
        thickness_m=Decimal("1.90"),
        tag_label="PC3",
    )
    assert raw_none is None
    assert dmd_none is None
    assert "Awaiting Top Level" in pending_audit


def test_condition2_direct_upload_bypasses_stage1a_extracts_polygons_piles_and_schedule_depths(
    isolated_client: TestClient,
) -> None:
    """Condition 2 direct upload works with NO Stage 1A save, extracts polygons + piles + 0.15m PCC."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-001")

    # Bypass Stage 1A completely — upload directly in Stage 1B as PILE_LAYOUT
    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            ("structural_drawings", ("pile_cap_layout.pdf", _build_pile_cap_schedule_pdf(), "application/pdf"))
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text
    assert upload_resp.json()["plot_base_url"] is not None

    extract_resp = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    )
    assert extract_resp.status_code == 200, extract_resp.text
    ws = extract_resp.json()

    assert ws["detected_mode"] == "PILE_LAYOUT"
    assert ws["site_parameters"] is None
    assert ws["pile_defaults"]["default_pcc_thickness_m"] == "0.15"
    assert ws["pile_defaults"]["default_roadbase_thickness_m"] == "0.00"
    assert ws["datum_offset_m"] == "4.15"

    piles_by_tag = {p["pile_tag"]: p for p in ws["pile_items"]}
    assert "PC1" in piles_by_tag
    assert "PC2" in piles_by_tag
    assert "PC-F1" in piles_by_tag
    assert "RAFT 400MM" in piles_by_tag

    # Schedule depths parsed from mm -> m
    assert piles_by_tag["PC1"]["thickness_m"] == "1.90"
    assert piles_by_tag["PC2"]["thickness_m"] == "2.50"
    assert piles_by_tag["PC-F1"]["thickness_m"] == "3.10"
    assert piles_by_tag["PC1"]["pcc_thickness_m"] == "0.15"

    # Raft with TOF = -3.10m, Thk = 0.40m, PCC = 0.15m, Offset = +4.15m -> +0.50m DMD
    assert piles_by_tag["RAFT 400MM"]["top_level_m"] == "-3.10"
    assert piles_by_tag["RAFT 400MM"]["thickness_m"] == "0.40"
    assert piles_by_tag["RAFT 400MM"]["computed_excavation_level_dmd"] == "0.50"

    # Pile caps without printed Top Level remain PENDING with None (no fabricated level)
    assert piles_by_tag["PC1"]["computed_excavation_level_dmd"] is None
    assert piles_by_tag["PC1"]["verification_status"] == "PENDING"

    # Closed polygons and spatial pins detected
    assert len(ws["zones"]) >= 3
    assert len(ws["pins"]) >= 4


def test_condition2_dxf_pile_circles_polygons_and_empty_drawing_manual_recovery(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """DXF pile layout detects closed cap polylines + individual pile CIRCLE pins; empty PDF allows manual POST /piles."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    # Outer plot perimeter
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 80), (0, 80)], close=True)
    # Pile Cap PC1 with 2 circular piles inside
    msp.add_lwpolyline([(12, 15), (42, 15), (42, 45), (12, 45)], close=True)
    msp.add_circle((21, 30), radius=1.2)
    msp.add_circle((33, 30), radius=1.2)
    msp.add_text("PC1", dxfattribs={"height": 2.0}).set_placement((24, 36))
    msp.add_text("PC1 | COL: -2.00 | Cap Depth: 1.50m", dxfattribs={"height": 1.5}).set_placement((12, 55))

    dxf_path = tmp_path / "pile_caps_with_circles.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-C2-002")
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("pile_caps.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    assert len(ws["pile_items"]) >= 1
    pc1 = next(p for p in ws["pile_items"] if p["pile_tag"] == "PC1")
    # Default Condition 2 PCC = 0.15 -> -2.00 - 1.50 - 0.15 = -3.65
    assert pc1["computed_excavation_level_dmd"] == "-3.65"
    assert len(pc1["zone_ids"]) >= 1
    # Individual pile circles detected as PILE_CAP pins inside PC1
    assert any(pin["detection_source"] == "PILE_CAP" for pin in ws["pins"])

    # Empty drawing (0 piles, 0 polygons) -> non-crashing warning + manual pile pin recovery
    est_empty = _create_estimation(isolated_client, "EST-2026-C2-003")
    isolated_client.post(
        f"/api/estimations/{est_empty}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("empty.pdf", _build_empty_pdf(), "application/pdf"))],
    )
    ws_empty = isolated_client.post(
        f"/api/estimations/{est_empty}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()
    assert ws_empty["pile_items"] == []
    assert any("0 pile" in w.lower() for w in ws_empty["warnings"])

    # Manual pile creation with pin drop succeeds and defaults PCC to 0.15m
    add_resp = isolated_client.post(
        f"/api/estimations/{est_empty}/piles",
        json={
            "pile_tag": "PC-MANUAL-1",
            "top_level_m": "-1.50",
            "thickness_m": "1.20",
            "x_ratio": 0.42,
            "y_ratio": 0.55,
            "verification_status": "VERIFIED",
        },
    )
    assert add_resp.status_code == 201, add_resp.text
    ws_added = add_resp.json()
    assert len(ws_added["pile_items"]) == 1
    added = ws_added["pile_items"][0]
    assert added["pcc_thickness_m"] == "0.15"
    assert added["computed_excavation_level_dmd"] == "-2.85"
    assert added["is_verified"] is True
    assert len(ws_added["pins"]) == 1


def test_condition2_stage3_verify_exclude_guarded_global_recalc_and_export_e2e(
    isolated_client: TestClient,
) -> None:
    """Verify ✓/✗ actions, 422 guard, guarded global GWT/Offset recalc, 409 lock, and Stage 4/5 export."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-004")
    isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            ("structural_drawings", ("pile_cap_layout.pdf", _build_pile_cap_schedule_pdf(), "application/pdf"))
        ],
    )
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    # 1. Stage 4/5 strictly locked with HTTP 409 before approval
    assert isolated_client.get(f"/api/estimations/{est_id}/summary").status_code == 409
    assert isolated_client.get(f"/api/estimations/{est_id}/export/pdf").status_code == 409

    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    pc1_id = piles["PC1"]["pile_id"]
    pc2_id = piles["PC2"]["pile_id"]
    pcf1_id = piles["PC-F1"]["pile_id"]

    # 2. Attempting to ✓ Verify PC1 while Top Level is still None -> HTTP 422
    bad_verify = isolated_client.patch(
        f"/api/estimations/{est_id}/piles/{pc1_id}",
        json={"verification_status": "VERIFIED"},
    )
    assert bad_verify.status_code == 422

    # 3. Fill 4 fields on PC1 and Verify (✓); fill PC-F1 as PENDING; Exclude (✗) PC2
    # Current auto offset = +4.15; PC1: Top -4.50 - Thk 1.90 - PCC 0.15 - RB 0.10 + 4.15 = -2.50 M DMD
    r1 = isolated_client.patch(
        f"/api/estimations/{est_id}/piles/{pc1_id}",
        json={
            "top_level_m": "-4.50",
            "thickness_m": "1.90",
            "pcc_thickness_m": "0.15",
            "roadbase_thickness_m": "0.10",
            "verification_status": "VERIFIED",
        },
    )
    assert r1.status_code == 200, r1.text
    pc1_after = next(p for p in r1.json()["pile_items"] if p["pile_id"] == pc1_id)
    assert pc1_after["computed_excavation_level_dmd"] == "-2.50"
    assert pc1_after["is_verified"] is True

    # PC-F1 remains PENDING: Top -5.00 - Thk 3.10 - PCC 0.15 - RB 0.00 + 4.15 = -4.10 M DMD
    r_pend = isolated_client.patch(
        f"/api/estimations/{est_id}/piles/{pcf1_id}",
        json={
            "top_level_m": "-5.00",
            "thickness_m": "3.10",
            "pcc_thickness_m": "0.15",
            "roadbase_thickness_m": "0.00",
            "verification_status": "PENDING",
        },
    )
    assert r_pend.status_code == 200
    assert next(p for p in r_pend.json()["pile_items"] if p["pile_id"] == pcf1_id)[
        "computed_excavation_level_dmd"
    ] == "-4.10"

    # Exclude PC2 (✗)
    r_excl = isolated_client.patch(
        f"/api/estimations/{est_id}/piles/{pc2_id}",
        json={"verification_status": "EXCLUDED"},
    )
    assert r_excl.status_code == 200
    pc2_excluded = next(p for p in r_excl.json()["pile_items"] if p["pile_id"] == pc2_id)
    assert pc2_excluded["is_excluded"] is True
    excluded_pc2_zones = set(pc2_excluded["zone_ids"])

    # 4. Guarded global update (recalculate_verified=False): change Offset +4.15 -> +4.50 and GWT -> +1.00
    #    ONLY un-ticked PENDING row (PC-F1) updates (-4.10 -> -3.75); VERIFIED PC1 stays LOCKED at -2.50!
    r_guard = isolated_client.put(
        f"/api/estimations/{est_id}/pile-defaults",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.50",
            "datum_label": "Gate Level",
            "gwt_dmd": "1.00",
            "default_pcc_thickness_m": "0.15",
            "default_roadbase_thickness_m": "0.00",
            "plot_area_sqm": "1800.00",
            "recalculate_verified": False,
        },
    )
    assert r_guard.status_code == 200, r_guard.text
    piles_guarded = {p["pile_id"]: p for p in r_guard.json()["pile_items"]}
    assert piles_guarded[pc1_id]["computed_excavation_level_dmd"] == "-2.50"  # Verified lock preserved!
    assert piles_guarded[pcf1_id]["computed_excavation_level_dmd"] == "-3.75"  # Pending row updated!
    assert piles_guarded[pcf1_id]["required_drawdown_m"] == "4.75"

    # 5. Explicit Re-calculate All (recalculate_verified=True): now PC1 updates too (-2.50 -> -2.15, drawdown 3.15m)
    r_recalc = isolated_client.put(
        f"/api/estimations/{est_id}/pile-defaults",
        json={
            "datum_mode": "LOCAL_OFFSET",
            "datum_offset_m": "4.50",
            "datum_label": "Gate Level",
            "gwt_dmd": "1.00",
            "default_pcc_thickness_m": "0.15",
            "default_roadbase_thickness_m": "0.00",
            "plot_area_sqm": "1800.00",
            "recalculate_verified": True,
        },
    )
    assert r_recalc.status_code == 200, r_recalc.text
    piles_recalc = {p["pile_id"]: p for p in r_recalc.json()["pile_items"]}
    assert piles_recalc[pc1_id]["computed_excavation_level_dmd"] == "-2.15"
    assert piles_recalc[pc1_id]["required_drawdown_m"] == "3.15"

    # 6. Verify PC-F1 (✓) as well, then approve Stage 3 with verified piles ONLY
    r_ver2 = isolated_client.patch(
        f"/api/estimations/{est_id}/piles/{pcf1_id}",
        json={"verification_status": "VERIFIED"},
    )
    assert r_ver2.status_code == 200
    verified_list = [
        p
        for p in r_ver2.json()["pile_items"]
        if p["is_verified"] and not p["is_excluded"] and p["computed_excavation_level_dmd"] is not None
    ]
    assert len(verified_list) == 2

    approve_resp = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "1.00",
            "existing_ground_level_dmd": None,
            "levels": [
                {
                    "level_id": None,
                    "excavation_level_dmd": p["computed_excavation_level_dmd"],
                    "source_member_tag": p["pile_tag"],
                    "color_hex": p["color_hex"],
                    "x_ratio": p["x_ratio"],
                    "y_ratio": p["y_ratio"],
                    "detection_source": p["detection_source"],
                    "zone_ids": p["zone_ids"],
                    "pile_id": p["pile_id"],
                    "pile_tag": p["pile_tag"],
                    "top_level_m": p["top_level_m"],
                    "thickness_m": p["thickness_m"],
                    "pcc_thickness_m": p["pcc_thickness_m"],
                    "roadbase_thickness_m": p["roadbase_thickness_m"],
                    "verification_status": "VERIFIED",
                    "is_verified": True,
                    "computed_excavation_level_dmd": p["computed_excavation_level_dmd"],
                }
                for p in verified_list
            ],
            "zone_reassignments": [],
            "engineer_notes": ["Condition 2 pile cap verification complete."],
        },
    )
    assert approve_resp.status_code == 200, approve_resp.text
    ws_approved = approve_resp.json()
    assert ws_approved["is_engineer_approved"] is True
    assert [lvl["excavation_level_dmd"] for lvl in ws_approved["levels"]] == ["-2.15", "-3.75"]
    # Excluded PC2 zones must never leak into Stage 4/5 approved zones
    approved_zone_ids = {z["zone_id"] for z in ws_approved["zones"]}
    assert excluded_pc2_zones.isdisjoint(approved_zone_ids)

    # 7. Stage 5 BOQ Summary, A3 Landscape PDF, and Excel BOQ export all pass 200 OK
    summary_resp = isolated_client.get(f"/api/estimations/{est_id}/summary")
    assert summary_resp.status_code == 200, summary_resp.text
    summary = summary_resp.json()
    assert summary["natural_water_level_dmd"] == "1.00"
    assert summary["max_drawdown_m"] == "4.75"
    assert len(summary["levels"]) == 2

    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    xlsx_resp = isolated_client.get(f"/api/estimations/{est_id}/export/excel")
    assert xlsx_resp.status_code == 200
    assert xlsx_resp.content.startswith(b"PK")

    ws_final = isolated_client.get(f"/api/estimations/{est_id}/workspace").json()
    assert ws_final["estimation"]["current_stage"] == "STAGE_5_EXPORTED"


def _build_topc_vs_pcol_pile_cap_pdf() -> bytes:
    """Create a vector pile-cap PDF where tags carry both TOPC & PCOL (plus one PCOL-only fallback tag)."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # Outer plot boundary
    page.draw_rect(pymupdf.Rect(40, 40, 1140, 790), color=(0, 0, 0), width=1.2)

    # PC1: T=1900mm, TOPC=+3.950 DMD, PCOL=+2.150 DMD -> 3.95 - 1.90 - 0.15 = +1.90 M DMD
    page.draw_rect(pymupdf.Rect(90, 90, 260, 240), color=(0, 0, 0), width=1.6)
    page.insert_text((110, 125), "PC1", fontsize=10)
    page.insert_text((110, 140), "T = 1900 mm", fontsize=9)
    page.insert_text((110, 155), "TOPC= +3.950 DMD", fontsize=9)
    page.insert_text((110, 170), "PCOL = +2.150 DMD", fontsize=9)

    # PC7: T=2500mm, TOPC=+3.950 DMD, PCOL=+1.550 DMD -> 3.95 - 2.50 - 0.15 = +1.30 M DMD
    page.draw_rect(pymupdf.Rect(330, 90, 520, 240), color=(0, 0, 0), width=1.6)
    page.insert_text((350, 125), "PC7", fontsize=10)
    page.insert_text((350, 140), "T = 2500 mm", fontsize=9)
    page.insert_text((350, 155), "TOPC= +3.950 DMD", fontsize=9)
    page.insert_text((350, 170), "PCOL = +1.550 DMD", fontsize=9)

    # PC10: T=3100mm, TOPC=+3.950 DMD, PCOL=+0.950 DMD -> 3.95 - 3.10 - 0.15 = +0.70 M DMD
    # Place PCOL slightly closer vertically than TOPC to prove TOPC still strictly wins over PCOL.
    page.draw_rect(pymupdf.Rect(590, 90, 810, 260), color=(0, 0, 0), width=1.6)
    page.insert_text((610, 125), "PC10", fontsize=10)
    page.insert_text((610, 139), "PCOL = +0.950 DMD", fontsize=9)
    page.insert_text((610, 153), "T = 3100 mm", fontsize=9)
    page.insert_text((610, 167), "TOPC= +3.950 DMD", fontsize=9)

    # PCF2 (normalizes to PC-F2): T=3100mm, TOPC=+3.950 DMD, PCOL=+0.950 DMD -> +0.70 M DMD
    page.draw_rect(pymupdf.Rect(90, 340, 320, 520), color=(0, 0, 0), width=1.6)
    page.insert_text((115, 385), "PCF2", fontsize=10)
    page.insert_text((115, 400), "T = 3100 mm", fontsize=9)
    page.insert_text((115, 415), "TOPC= +3.950 DMD", fontsize=9)
    page.insert_text((115, 430), "PCOL = +0.950 DMD", fontsize=9)

    # PC99: NO TOPC present -> must fall back cleanly to PCOL (+1.100 DMD) and mark PCOL fallback
    page.draw_rect(pymupdf.Rect(420, 340, 660, 520), color=(0, 0, 0), width=1.6)
    page.insert_text((445, 385), "PC99", fontsize=10)
    page.insert_text((445, 400), "T = 1500 mm", fontsize=9)
    page.insert_text((445, 415), "PCOL = +1.100 DMD", fontsize=9)

    # Schedule table (mm depths)
    page.insert_text((760, 580), "PILE CAP SCHEDULE", fontsize=11)
    page.insert_text((760, 600), "PC1 1200 1200 1900 9", fontsize=9)
    page.insert_text((760, 616), "PC7 1900 1600 2500 1", fontsize=9)
    page.insert_text((760, 632), "PC10 2000 4500 3100 2", fontsize=9)
    page.insert_text((760, 648), "PCF2 11350 12800 3100 1", fontsize=9)
    page.insert_text((760, 664), "PC99 1500 1500 1500 1", fontsize=9)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_prioritizes_topc_over_pcol_and_falls_back_when_topc_absent(
    isolated_client: TestClient,
) -> None:
    """When both TOPC and PCOL exist near a pile tag, TOPC wins; PCOL is used ONLY when TOPC is absent."""
    # Direct unit verification of audit trail wording & Decimal precision
    _, dmd_topc, audit_topc = compute_condition2_excavation_level(
        top_level_m=Decimal("3.95"),
        thickness_m=Decimal("3.10"),
        pcc_thickness_m=Decimal("0.15"),
        roadbase_thickness_m=Decimal("0.00"),
        datum_offset_m=Decimal("4.15"),
        explicit_dmd=True,
        tag_label="PC10",
        top_level_source="TOPC",
    )
    assert dmd_topc == Decimal("0.70")
    assert "TOPC (+3.95)" in audit_topc
    assert "PCOL" not in audit_topc

    _, dmd_pcol, audit_pcol = compute_condition2_excavation_level(
        top_level_m=Decimal("1.10"),
        thickness_m=Decimal("1.50"),
        pcc_thickness_m=Decimal("0.15"),
        roadbase_thickness_m=Decimal("0.00"),
        datum_offset_m=Decimal("0.00"),
        explicit_dmd=True,
        tag_label="PC99",
        top_level_source="PCOL",
    )
    assert dmd_pcol == Decimal("-0.55")
    assert "PCOL fallback (+1.10)" in audit_pcol

    # End-to-end extraction on synthetic vector pile-cap layout
    est_id = _create_estimation(isolated_client, "EST-2026-C2-TOPC")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            ("structural_drawings", ("topc_vs_pcol.pdf", _build_topc_vs_pcol_pile_cap_pdf(), "application/pdf"))
        ],
    )
    assert up.status_code == 201, up.text

    ext = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    )
    assert ext.status_code == 200, ext.text
    piles = {p["pile_tag"]: p for p in ext.json()["pile_items"]}

    # PC1: TOPC 3.95 - 1.90 - 0.15 = +1.90 M DMD (not PCOL 2.15)
    assert piles["PC1"]["top_level_m"] == "3.95"
    assert piles["PC1"]["thickness_m"] == "1.90"
    assert piles["PC1"]["computed_excavation_level_dmd"] == "1.90"
    assert "TOPC" in (piles["PC1"]["formula_audit"] or "")
    assert "PCOL" not in (piles["PC1"]["formula_audit"] or "")

    # PC7: TOPC 3.95 - 2.50 - 0.15 = +1.30 M DMD (not PCOL 1.55)
    assert piles["PC7"]["top_level_m"] == "3.95"
    assert piles["PC7"]["thickness_m"] == "2.50"
    assert piles["PC7"]["computed_excavation_level_dmd"] == "1.30"
    assert "TOPC" in (piles["PC7"]["formula_audit"] or "")

    # PC10: TOPC 3.95 - 3.10 - 0.15 = +0.70 M DMD even though PCOL (+0.95) was placed closer
    assert piles["PC10"]["top_level_m"] == "3.95"
    assert piles["PC10"]["thickness_m"] == "3.10"
    assert piles["PC10"]["computed_excavation_level_dmd"] == "0.70"
    assert "TOPC" in (piles["PC10"]["formula_audit"] or "")
    assert "PCOL" not in (piles["PC10"]["formula_audit"] or "")

    # PCF2 (normalized PC-F2): TOPC 3.95 - 3.10 - 0.15 = +0.70 M DMD
    assert piles["PC-F2"]["top_level_m"] == "3.95"
    assert piles["PC-F2"]["thickness_m"] == "3.10"
    assert piles["PC-F2"]["computed_excavation_level_dmd"] == "0.70"
    assert "TOPC" in (piles["PC-F2"]["formula_audit"] or "")

    # PC99: No TOPC present -> cleanly falls back to PCOL (+1.10) with explicit fallback audit
    assert piles["PC99"]["top_level_m"] == "1.10"
    assert piles["PC99"]["thickness_m"] == "1.50"
    assert piles["PC99"]["computed_excavation_level_dmd"] == "-0.55"
    assert "PCOL fallback" in (piles["PC99"]["formula_audit"] or "")


_REAL_PILE_CAP_PDF = (
    Path(__file__).resolve().parents[2]
    / "Docs"
    / "PileCapLayout"
    / "EST-2026-024_Landscape_Plot.pdf"
)


@pytest.mark.skipif(
    not _REAL_PILE_CAP_PDF.exists(),
    reason="Local sample drawing Docs/PileCapLayout/EST-2026-024_Landscape_Plot.pdf not present",
)
def test_condition2_real_est_2026_024_pdf_uses_topc_for_pc1_pc7_pc10_pcf2_pcf3(
    isolated_client: TestClient,
) -> None:
    """Verify real consultant pile-cap PDF resolves TOPC (not PCOL) and exact thicknesses."""
    est_id = _create_estimation(isolated_client, "EST-2026-024-REGR")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            (
                "structural_drawings",
                (_REAL_PILE_CAP_PDF.name, _REAL_PILE_CAP_PDF.read_bytes(), "application/pdf"),
            )
        ],
    )
    assert up.status_code == 201, up.text

    ext = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    )
    assert ext.status_code == 200, ext.text
    piles = {p["pile_tag"]: p for p in ext.json()["pile_items"]}

    # PC10 must show Top: 3.95 (NOT PCOL 0.95) and +0.70 M DMD (3.95 - 3.10 - 0.15)
    assert piles["PC10"]["top_level_m"] == "3.95"
    assert piles["PC10"]["thickness_m"] == "3.10"
    assert piles["PC10"]["computed_excavation_level_dmd"] == "0.70"
    assert "TOPC" in (piles["PC10"]["formula_audit"] or "")

    # PC1: 3.95 - 1.90 - 0.15 = +1.90 M DMD
    assert piles["PC1"]["top_level_m"] == "3.95"
    assert piles["PC1"]["thickness_m"] == "1.90"
    assert piles["PC1"]["computed_excavation_level_dmd"] == "1.90"

    # PC7: 3.95 - 2.50 - 0.15 = +1.30 M DMD
    assert piles["PC7"]["top_level_m"] == "3.95"
    assert piles["PC7"]["thickness_m"] == "2.50"
    assert piles["PC7"]["computed_excavation_level_dmd"] == "1.30"

    # PC-F2 (PCF2): 3.95 - 3.10 - 0.15 = +0.70 M DMD
    assert piles["PC-F2"]["top_level_m"] == "3.95"
    assert piles["PC-F2"]["thickness_m"] == "3.10"
    assert piles["PC-F2"]["computed_excavation_level_dmd"] == "0.70"

    # PC-F3: 2.65 - 2.50 - 0.15 = 0.00 M DMD (exact thickness from schedule & local T = 2500 mm)
    assert piles["PC-F3"]["top_level_m"] == "2.65"
    assert piles["PC-F3"]["thickness_m"] == "2.50"
    assert piles["PC-F3"]["computed_excavation_level_dmd"] == "0.00"

    # Multi-TOPC disambiguation on PC2 / PC3 / PC5 / PC8 matches Extracted Detail.pdf levels exactly
    assert piles["PC2 (TOPC +3.15)"]["computed_excavation_level_dmd"] == "1.10"
    assert piles["PC2 (TOPC +3.95)"]["computed_excavation_level_dmd"] == "1.90"
    assert piles["PC2 (TOPC +3.15)"]["color_hex"] != piles["PC2 (TOPC +3.95)"]["color_hex"]
    assert piles["PC2 (TOPC +3.95)"]["color_hex"] == piles["PC1"]["color_hex"]
    assert piles["PC5 (TOPC +2.65)"]["computed_excavation_level_dmd"] == "0.00"
    assert piles["PC5 (TOPC +3.15)"]["computed_excavation_level_dmd"] == "0.50"
    assert piles["PC5 (TOPC +3.95)"]["computed_excavation_level_dmd"] == "1.30"
    assert piles["PC8 (TOPC +2.65)"]["computed_excavation_level_dmd"] == "0.00"
    assert piles["PC8 (TOPC +3.95)"]["computed_excavation_level_dmd"] == "1.30"

    # Exactly 7 pile-cap excavation levels (+1.90, +1.30, +1.10, +1.00, +0.70, +0.50, 0.00)
    ws_data = ext.json()
    assert [lvl["excavation_level_dmd"] for lvl in ws_data["levels"]] == [
        "1.90", "1.30", "1.10", "1.00", "0.70", "0.50", "0.00",
    ]
    # Optional Rafts remain PENDING & neutral slate (#64748B) by default (zero Raft color bleed)
    raft_rows = [p for p in ws_data["pile_items"] if p["pile_tag"].upper().startswith("RAFT")]
    assert len(raft_rows) >= 2
    assert all(r["verification_status"] == "PENDING" and r["color_hex"] == "#64748B" for r in raft_rows)

    # Dark-continuous caps bound 1-to-1 (76/76 including 13/13 chamfered PC13 & Raft-adjacent caps!)
    cap_rows = [p for p in ws_data["pile_items"] if not p["pile_tag"].upper().startswith("RAFT")]
    total_cap_zones = sum(p["zones_count"] for p in cap_rows)
    assert total_cap_zones == 76
    assert piles["PC13"]["zones_count"] == 13
    assert piles["PC2 (TOPC +3.15)"]["zones_count"] == 3
    assert piles["PC3 (TOPC +3.15)"]["zones_count"] == 1
    assert piles["PC6"]["zones_count"] == 1
    assert piles["PC8 (TOPC +2.65)"]["zones_count"] == 1
    assert not any("diagnostic:" in w.lower() for w in ws_data["warnings"])

    # Approve non-raft caps -> Stage 4/5 has exact 7 visible per-level callout pills & valid PDF
    for p in cap_rows:
        r_ver = isolated_client.patch(
            f"/api/estimations/{est_id}/piles/{p['pile_id']}",
            json={"verification_status": "VERIFIED"},
        )
        assert r_ver.status_code == 200, r_ver.text

    ws_ver = isolated_client.get(f"/api/estimations/{est_id}/workspace").json()
    verified_caps = [p for p in ws_ver["pile_items"] if p["is_verified"] and not p["is_excluded"]]
    app_r = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "2.00",
            "existing_ground_level_dmd": "4.15",
            "levels": [
                {
                    "level_id": None,
                    "excavation_level_dmd": p["computed_excavation_level_dmd"],
                    "source_member_tag": p["pile_tag"],
                    "color_hex": p["color_hex"],
                    "x_ratio": p["x_ratio"],
                    "y_ratio": p["y_ratio"],
                    "detection_source": p["detection_source"],
                    "zone_ids": p["zone_ids"],
                    "pile_id": p["pile_id"],
                    "pile_tag": p["pile_tag"],
                    "top_level_m": p["top_level_m"],
                    "thickness_m": p["thickness_m"],
                    "pcc_thickness_m": p["pcc_thickness_m"],
                    "roadbase_thickness_m": p["roadbase_thickness_m"],
                    "verification_status": "VERIFIED",
                    "is_verified": True,
                    "computed_excavation_level_dmd": p["computed_excavation_level_dmd"],
                }
                for p in verified_caps
            ],
            "zone_reassignments": [],
            "engineer_notes": ["Verified 76 pile caps; optional Rafts excluded."],
        },
    )
    assert app_r.status_code == 200, app_r.text
    approved_ws = app_r.json()
    assert len(approved_ws["levels"]) == 7
    assert len(approved_ws["zones"]) == total_cap_zones
    # Dense multi-cap layout collapses to 7 clean per-level callout pills (not 75!)
    assert sum(1 for z in approved_ws["zones"] if z["show_callout"]) == 7
    pdf_r = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_r.status_code == 200 and pdf_r.content.startswith(b"%PDF-")


def _build_dotted_bleed_and_multi_topc_pdf() -> bytes:
    """CTB-style PDF: dark continuous caps + dense light-gray dotted gridlines + touching Raft + multi-TOPC PC2."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # Dense light-gray dotted/dashed gridlines & false dotted boxes (MUST NEVER be colored)
    for gx in range(80, 1080, 100):
        page.draw_line((gx, 60), (gx, 740), color=(0.67, 0.67, 0.67), width=0.48, dashes="[4 4] 0")
    for gy in range(80, 740, 90):
        page.draw_line((60, gy), (1100, gy), color=(0.67, 0.67, 0.67), width=0.48, dashes="[4 4] 0")
    # Maroon thin dimension lines across the sheet
    page.draw_rect(pymupdf.Rect(90, 90, 1050, 700), color=(0.36, 0.0, 0.0), width=0.24)

    # Cap 1: PC2 @ TOPC +3.15 (dark continuous black w=0.80) with callout OUTSIDE right below it
    page.draw_rect(pymupdf.Rect(140, 140, 210, 220), color=(0.0, 0.0, 0.0), width=0.80)
    # Thin text-callout wrapper box (w=0.24) around label — MUST be rejected, NOT colored as a cap!
    page.draw_rect(pymupdf.Rect(140, 228, 225, 272), color=(0.0, 0.0, 0.0), width=0.24)
    page.insert_text((146, 240), "PC2", fontsize=9)
    page.insert_text((146, 250), "T = 1900 mm", fontsize=8)
    page.insert_text((146, 260), "TOPC= +3.150 DMD", fontsize=8)
    page.insert_text((146, 269), "PCOL = +1.350 DMD", fontsize=8)

    # Optional Raft touching Cap 1's right edge (210..420) — MUST be quarantined from PC2!
    page.draw_rect(pymupdf.Rect(210, 140, 430, 300), color=(0.0, 0.0, 0.0), width=0.80)
    page.insert_text((260, 215), "400mm THK. RAFT", fontsize=10)
    page.insert_text((260, 232), "TOF +3.150 m", fontsize=9)

    # Cap 2: PC2 @ TOPC +3.95 (same tag PC2, DIFFERENT TOPC!) with outside callout
    page.draw_rect(pymupdf.Rect(560, 140, 630, 220), color=(0.0, 0.0, 0.0), width=0.80)
    page.insert_text((565, 235), "PC2", fontsize=9)
    page.insert_text((565, 246), "T = 1900 mm", fontsize=8)
    page.insert_text((565, 257), "TOPC= +3.950 DMD", fontsize=8)

    # Cap 3: PC1 @ TOPC +3.95 (same final DMD +1.90 as PC2 @ +3.95 -> MUST share same color!)
    page.draw_rect(pymupdf.Rect(780, 140, 845, 210), color=(0.0, 0.0, 0.0), width=0.80)
    page.insert_text((785, 226), "PC1", fontsize=9)
    page.insert_text((785, 237), "T = 1900 mm", fontsize=8)
    page.insert_text((785, 248), "TOPC= +3.950 DMD", fontsize=8)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_zero_dotted_grid_bleed_raft_quarantine_and_multi_topc_split(
    isolated_client: TestClient,
) -> None:
    """Dotted gray gridlines & text-wrapper boxes never color-bleed; Raft stays optional; PC2 splits by TOPC."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-BLEED")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("ctb_grid_bleed.pdf", _build_dotted_bleed_and_multi_topc_pdf(), "application/pdf"))],
    )
    assert up.status_code == 201, up.text
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    assert "PC2 (TOPC +3.15)" in piles
    assert "PC2 (TOPC +3.95)" in piles
    assert "PC1" in piles
    assert "RAFT 400MM" in piles

    assert piles["PC2 (TOPC +3.15)"]["computed_excavation_level_dmd"] == "1.10"
    assert piles["PC2 (TOPC +3.95)"]["computed_excavation_level_dmd"] == "1.90"
    assert piles["PC1"]["computed_excavation_level_dmd"] == "1.90"

    # Same excavation level (+1.90) shares identical color; +1.10 gets distinct color; Raft stays neutral slate
    assert piles["PC1"]["color_hex"] == piles["PC2 (TOPC +3.95)"]["color_hex"]
    assert piles["PC2 (TOPC +3.15)"]["color_hex"] != piles["PC2 (TOPC +3.95)"]["color_hex"]
    assert piles["RAFT 400MM"]["color_hex"] == "#64748B"

    # Each pile cap binds strictly to its own dark cap (never the touching Raft or dotted grid cell)
    zones_by_id = {z["zone_id"]: z for z in ws["zones"]}
    for tag in ("PC2 (TOPC +3.15)", "PC2 (TOPC +3.95)", "PC1"):
        assert piles[tag]["zones_count"] == 1
        z = zones_by_id[piles[tag]["zone_ids"][0]]
        xs = [pt["x"] for pt in z["points"]]
        ys = [pt["y"] for pt in z["points"]]
        # Dark cap width is ~70pt/1190 (~0.06), never swallowing the touching 220pt Raft or grid cell
        assert (max(xs) - min(xs)) < 0.10
        assert (max(ys) - min(ys)) < 0.13
        # Must NOT match the thin text-callout wrapper box below y=228/842 (0.27)
        assert min(ys) < 0.22


def _build_faint_uniform_weight_leader_pdf() -> bytes:
    """Alternate consultant export: uniform single stroke weight (w=0.50), faint dark-gray ink (lum=0.35),
    exploded black dashed box (MUST reject), and shifted callouts bound via angled leader lines."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)
    faint_ink = (0.35, 0.35, 0.35)

    # Exploded dark dashed box (6 short collinear dashes per edge) — MUST be rejected by exploded-dash filter!
    for i in range(6):
        x0 = 120 + i * 18
        page.draw_line((x0, 480), (x0 + 10, 480), color=faint_ink, width=0.50)
        page.draw_line((x0, 580), (x0 + 10, 580), color=faint_ink, width=0.50)
    for i in range(6):
        y0 = 480 + i * 17
        page.draw_line((120, y0), (120, y0 + 9), color=faint_ink, width=0.50)
        page.draw_line((220, y0), (220, y0 + 9), color=faint_ink, width=0.50)

    # Two close uniform-weight faint-ink pile caps (PC5 left, PC6 right)
    page.draw_rect(pymupdf.Rect(280, 180, 360, 260), color=faint_ink, width=0.50)
    page.draw_rect(pymupdf.Rect(385, 180, 465, 260), color=faint_ink, width=0.50)

    # Shifted callout for PC5 connected with a maroon angled leader pointing into LEFT cap (320, 220)
    page.draw_line((240, 290), (310, 235), color=(0.45, 0.05, 0.05), width=0.25)
    page.insert_text((215, 300), "PC5", fontsize=9)
    page.insert_text((215, 312), "T = 2500 mm", fontsize=8)
    page.insert_text((215, 324), "TOPC= +3.950 DMD", fontsize=8)

    # Shifted callout for PC6 connected with a maroon angled leader pointing into RIGHT cap (425, 220)
    page.draw_line((510, 290), (440, 235), color=(0.45, 0.05, 0.05), width=0.25)
    page.insert_text((505, 300), "PC6", fontsize=9)
    page.insert_text((505, 312), "T = 2500 mm", fontsize=8)
    page.insert_text((505, 324), "TOPC= +3.150 DMD", fontsize=8)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_uniform_weight_faint_pdf_and_shifted_leader_binding(
    isolated_client: TestClient,
) -> None:
    """Adaptive stroke thresholds handle faint single-weight PDFs and bind shifted callouts via leaders."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-FAINT")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("faint_uniform_leader.pdf", _build_faint_uniform_weight_leader_pdf(), "application/pdf"))],
    )
    assert up.status_code == 201, up.text
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    assert piles["PC5"]["computed_excavation_level_dmd"] == "1.30"
    assert piles["PC6"]["computed_excavation_level_dmd"] == "0.50"
    assert piles["PC5"]["zones_count"] == 1
    assert piles["PC6"]["zones_count"] == 1
    # Only the 2 real faint-ink caps should produce zones (exploded dashed box must be ignored)
    assert len(ws["zones"]) == 2
    zones_by_id = {z["zone_id"]: z for z in ws["zones"]}
    z_pc5 = zones_by_id[piles["PC5"]["zone_ids"][0]]
    z_pc6 = zones_by_id[piles["PC6"]["zone_ids"][0]]
    # Verify PC5 bound to the LEFT cap and PC6 bound to the RIGHT cap (zero cap swap)
    assert z_pc5["x_ratio"] < z_pc6["x_ratio"]


def _build_unclosed_and_ambiguous_caps_pdf() -> bytes:
    """PDF testing Approval Condition #1: 1 clean cap (PC1), 1 unclosed cap inside dotted box (PC2),
    and 1 equidistant ambiguous tag between two identical caps with no leader (PC3)."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # PC1: Closed dark continuous cap -> MUST bind cleanly
    page.draw_rect(pymupdf.Rect(120, 140, 200, 220), color=(0.0, 0.0, 0.0), width=0.80)
    page.insert_text((130, 238), "PC1", fontsize=9)
    page.insert_text((130, 250), "T = 1900 mm", fontsize=8)
    page.insert_text((130, 262), "TOPC= +3.950 DMD", fontsize=8)

    # PC2: Unclosed U-shape (entire bottom edge missing) overlaid by a gray dotted box -> MUST NOT fill dotted box!
    page.draw_line((420, 140), (500, 140), color=(0.0, 0.0, 0.0), width=0.80)
    page.draw_line((420, 140), (420, 220), color=(0.0, 0.0, 0.0), width=0.80)
    page.draw_line((500, 140), (500, 220), color=(0.0, 0.0, 0.0), width=0.80)
    page.draw_rect(pymupdf.Rect(420, 140, 500, 220), color=(0.67, 0.67, 0.67), width=0.48, dashes="[3 3] 0")
    page.insert_text((435, 238), "PC2", fontsize=9)
    page.insert_text((435, 250), "T = 1900 mm", fontsize=8)
    page.insert_text((435, 262), "TOPC= +3.950 DMD", fontsize=8)

    # PC3: Placed dead-center equidistant between two identical closed caps (no leader) -> MUST flag ambiguous!
    page.draw_rect(pymupdf.Rect(740, 140, 810, 210), color=(0.0, 0.0, 0.0), width=0.80)
    page.draw_rect(pymupdf.Rect(850, 140, 920, 210), color=(0.0, 0.0, 0.0), width=0.80)
    page.insert_text((821, 178), "PC3", fontsize=9)
    page.insert_text((812, 232), "T = 1900 mm", fontsize=8)
    page.insert_text((812, 244), "TOPC= +3.150 DMD", fontsize=8)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_unclosed_and_ambiguous_caps_emit_diagnostics_without_silent_wrong_fills(
    isolated_client: TestClient,
) -> None:
    """Unclosed & equidistant ambiguous caps are never guessed; explicit audit flags & warnings are emitted."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-DIAG")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("diag_unclosed_ambig.pdf", _build_unclosed_and_ambiguous_caps_pdf(), "application/pdf"))],
    )
    assert up.status_code == 201, up.text
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    # PC1 binds cleanly to its closed dark cap
    assert piles["PC1"]["zones_count"] == 1
    assert piles["PC1"]["confidence"] == "HIGH"

    # PC2 has NO closed dark cap -> MUST NOT fill the dotted overlay; emits unclosed audit + warning
    assert piles["PC2"]["zones_count"] == 0
    assert piles["PC2"]["confidence"] == "LOW"
    assert "unclosed" in (piles["PC2"]["formula_audit"] or "").lower()

    # PC3 is dead-center equidistant between two identical caps -> refuses to guess; emits ambiguous audit
    assert piles["PC3"]["zones_count"] == 0
    assert piles["PC3"]["confidence"] == "LOW"
    assert "ambiguous" in (piles["PC3"]["formula_audit"] or "").lower()

    # Workspace warnings surface transparent diagnostics for both
    diag_warnings = " ".join(ws["warnings"]).lower()
    assert "diagnostic:" in diag_warnings
    assert "pc2" in diag_warnings
    assert "pc3" in diag_warnings


def test_condition2_dxf_continuous_only_ignores_dashed_grid_and_tie_beam_layers(
    isolated_client: TestClient,
    tmp_path: Path,
) -> None:
    """DXF Condition 2 keeps ONLY CONTINUOUS structural pile caps and ignores DASHED/GRID/TIE_BEAM loops."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6
    doc.linetypes.add("DASHED", pattern=[0.5, 0.25, -0.25])
    doc.layers.add("PILE_CAPS", linetype="CONTINUOUS")
    doc.layers.add("GRID", linetype="CONTINUOUS")
    doc.layers.add("TIE_BEAM", linetype="CONTINUOUS")
    msp = doc.modelspace()

    # Outer plot perimeter
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 80), (0, 80)], close=True, dxfattribs={"layer": "0"})
    # Non-structural GRID box & TIE_BEAM box & DASHED cap box (ALL must be ignored!)
    msp.add_lwpolyline([(8, 8), (92, 8), (92, 72), (8, 72)], close=True, dxfattribs={"layer": "GRID"})
    msp.add_lwpolyline([(30, 28), (60, 28), (60, 34), (30, 34)], close=True, dxfattribs={"layer": "TIE_BEAM"})
    msp.add_lwpolyline(
        [(10, 50), (26, 50), (26, 66), (10, 66)],
        close=True,
        dxfattribs={"layer": "PILE_CAPS", "linetype": "DASHED"},
    )
    # Two real CONTINUOUS pile caps
    msp.add_lwpolyline([(14, 22), (30, 22), (30, 40), (14, 40)], close=True, dxfattribs={"layer": "PILE_CAPS"})
    msp.add_text("PC1", dxfattribs={"height": 1.6}).set_placement((17, 17))
    msp.add_text("T = 1900 mm", dxfattribs={"height": 1.2}).set_placement((17, 14.5))
    msp.add_text("TOPC= +3.950 DMD", dxfattribs={"height": 1.2}).set_placement((17, 12.0))

    msp.add_lwpolyline([(60, 22), (76, 22), (76, 40), (60, 40)], close=True, dxfattribs={"layer": "PILE_CAPS"})
    msp.add_text("PC7", dxfattribs={"height": 1.6}).set_placement((63, 17))
    msp.add_text("T = 2500 mm", dxfattribs={"height": 1.2}).set_placement((63, 14.5))
    msp.add_text("TOPC= +3.950 DMD", dxfattribs={"height": 1.2}).set_placement((63, 12.0))

    dxf_path = tmp_path / "c2_continuous_only.dxf"
    doc.saveas(str(dxf_path))

    est_id = _create_estimation(isolated_client, "EST-2026-C2-DXF-CONT")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("c2_continuous.dxf", dxf_path.read_bytes(), "application/dxf"))],
    )
    assert up.status_code == 201, up.text
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    assert piles["PC1"]["computed_excavation_level_dmd"] == "1.90"
    assert piles["PC7"]["computed_excavation_level_dmd"] == "1.30"
    assert piles["PC1"]["zones_count"] == 1
    assert piles["PC7"]["zones_count"] == 1
    # Strictly only the 2 CONTINUOUS structural pile caps produce zones (GRID / TIE_BEAM / DASHED ignored)
    assert len(ws["zones"]) == 2


@pytest.mark.skipif(
    not _REAL_PILE_CAP_PDF.exists(),
    reason="Local sample drawing Docs/PileCapLayout/EST-2026-024_Landscape_Plot.pdf not present",
)
def test_condition2_real_est_2026_024_tight_manual_crop_resolves_all_76_caps(
    isolated_client: TestClient,
) -> None:
    """Tight wide horizontal manual crop (mirroring EST-2026-030) stays crop-invariant: 76/76 caps."""
    est_id = _create_estimation(isolated_client, "EST-2026-030-CROP")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            (
                "structural_drawings",
                (_REAL_PILE_CAP_PDF.name, _REAL_PILE_CAP_PDF.read_bytes(), "application/pdf"),
            )
        ],
    )
    assert up.status_code == 201, up.text

    # Apply tight wide horizontal crop excluding bottom schedule & right title block
    crop_r = isolated_client.post(
        f"/api/estimations/{est_id}/crop-plot",
        json={"x_min": 0.04, "y_min": 0.04, "x_max": 0.85, "y_max": 0.66},
    )
    assert crop_r.status_code == 200, crop_r.text

    ext = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    )
    assert ext.status_code == 200, ext.text
    ws = ext.json()
    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    cap_rows = [p for p in ws["pile_items"] if not p["pile_tag"].upper().startswith("RAFT")]

    assert sum(p["zones_count"] for p in cap_rows) == 76
    # All 5 previously missing caps under manual crop resolve cleanly with HIGH confidence
    assert piles["PC13"]["zones_count"] == 13 and piles["PC13"]["confidence"] == "HIGH"
    assert piles["PC2 (TOPC +3.15)"]["zones_count"] == 3 and piles["PC2 (TOPC +3.15)"]["confidence"] == "HIGH"
    assert piles["PC3 (TOPC +3.15)"]["zones_count"] == 1 and piles["PC3 (TOPC +3.15)"]["confidence"] == "HIGH"
    assert piles["PC6"]["zones_count"] == 1 and piles["PC6"]["confidence"] == "HIGH"
    assert piles["PC8 (TOPC +2.65)"]["zones_count"] == 1 and piles["PC8 (TOPC +2.65)"]["confidence"] == "HIGH"
    assert [lvl["excavation_level_dmd"] for lvl in ws["levels"]] == [
        "1.90", "1.30", "1.10", "1.00", "0.70", "0.50", "0.00",
    ]
    assert not any("diagnostic:" in w.lower() for w in ws["warnings"])


def _build_chamfered_135deg_and_open_cap_pdf() -> bytes:
    """Synthetic PDF with a 135-deg chamfered hexagonal cap having a 0.0008 corner micro-gap (PC13)
    plus a genuinely open 3-sided cap (PC14) that must stay unclosed with Diagnostic warning."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # PC13: 6-sided chamfered hexagonal cap with a 0.95pt (~0.0008) gap at a 135-deg corner (220, 200.95 vs 220, 200.0)
    page.draw_line((140, 170), (190, 170), color=(0.0, 0.0, 0.0), width=0.60)
    page.draw_line((190, 170), (220, 200.0), color=(0.0, 0.0, 0.0), width=0.60)
    # 0.95pt micro-gap at 135-deg chamfer vertex (220, 200.0 -> 220, 200.95)
    page.draw_line((220, 200.95), (220, 250), color=(0.0, 0.0, 0.0), width=0.60)
    page.draw_line((220, 250), (190, 280), color=(0.0, 0.0, 0.0), width=0.60)
    page.draw_line((190, 280), (140, 280), color=(0.0, 0.0, 0.0), width=0.60)
    page.draw_line((140, 280), (140, 170), color=(0.0, 0.0, 0.0), width=0.60)
    page.insert_text((155, 296), "PC13", fontsize=9)
    page.insert_text((155, 308), "T = 2500 mm", fontsize=8)
    page.insert_text((155, 320), "TOPC= +3.950 DMD", fontsize=8)

    # PC14: Genuinely open U-shape (entire 80pt bottom edge missing) -> MUST remain unclosed
    page.draw_line((500, 170), (580, 170), color=(0.0, 0.0, 0.0), width=0.60)
    page.draw_line((500, 170), (500, 250), color=(0.0, 0.0, 0.0), width=0.60)
    page.draw_line((580, 170), (580, 250), color=(0.0, 0.0, 0.0), width=0.60)
    page.insert_text((515, 268), "PC14", fontsize=9)
    page.insert_text((515, 280), "T = 2500 mm", fontsize=8)
    page.insert_text((515, 292), "TOPC= +3.950 DMD", fontsize=8)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_chamfered_135deg_micro_snap_closes_without_guessing_open_caps(
    isolated_client: TestClient,
) -> None:
    """Angle-independent micro-snap closes 135-deg chamfered caps while genuinely open caps emit diagnostics."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-CHAMFER")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[("structural_drawings", ("chamfer_135.pdf", _build_chamfered_135deg_and_open_cap_pdf(), "application/pdf"))],
    )
    assert up.status_code == 201, up.text
    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()

    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    # PC13 135-deg chamfered hexagon closed cleanly
    assert piles["PC13"]["computed_excavation_level_dmd"] == "1.30"
    assert piles["PC13"]["zones_count"] == 1
    assert piles["PC13"]["confidence"] == "HIGH"
    # PC14 genuinely open -> NOT guessed, emits transparent unclosed diagnostic
    assert piles["PC14"]["zones_count"] == 0
    assert piles["PC14"]["confidence"] == "LOW"
    assert "unclosed" in (piles["PC14"]["formula_audit"] or "").lower()
    assert any("diagnostic:" in w.lower() and "pc14" in w.lower() for w in ws["warnings"])


def _build_wide_crop_sliced_cap_and_touching_siblings_pdf() -> bytes:
    """Single-weight PDF testing (a) wall-sliced cap reassembly on a wide 2.2:1 manual crop (PC6)
    and (b) Anti-Merge Guard keeping two touching distinct sibling caps (PC1 & PC2) strictly separate."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)

    # Top half (y in 80..420) will be manually cropped to a wide 2.4:1 horizontal strip!
    # 1. PC6: Tall vertical cap sliced right down the middle by an interior wall line (single stroke weight 0.50)
    page.draw_rect(pymupdf.Rect(140, 110, 184, 240), color=(0.0, 0.0, 0.0), width=0.50)
    page.draw_line((162, 110), (162, 240), color=(0.0, 0.0, 0.0), width=0.50)
    page.insert_text((146, 254), "PC6", fontsize=9)
    page.insert_text((146, 265), "T = 2500 mm", fontsize=8)
    page.insert_text((146, 276), "TOPC= +3.150 DMD", fontsize=8)

    # 2. Two TOUCHING distinct pile caps (PC1 left, PC2 right) sharing edge x=560 -> MUST NOT MERGE!
    page.draw_rect(pymupdf.Rect(500, 130, 560, 210), color=(0.0, 0.0, 0.0), width=0.50)
    page.draw_rect(pymupdf.Rect(560, 130, 620, 210), color=(0.0, 0.0, 0.0), width=0.50)
    page.insert_text((512, 224), "PC1", fontsize=9)
    page.insert_text((504, 235), "T = 1900 mm", fontsize=8)
    page.insert_text((504, 246), "TOPC= +3.950 DMD", fontsize=8)

    page.insert_text((582, 224), "PC2", fontsize=9)
    page.insert_text((574, 235), "T = 1900 mm", fontsize=8)
    page.insert_text((574, 246), "TOPC= +3.150 DMD", fontsize=8)

    # Bottom padding text (cropped out)
    page.insert_text((120, 760), "SCHEDULE FOOTER", fontsize=10)

    data = doc.tobytes()
    doc.close()
    return data


def test_condition2_wide_crop_sliced_cap_reassembly_and_anti_merge_guard(
    isolated_client: TestClient,
) -> None:
    """Under a wide 2.4:1 manual crop, wall-sliced PC6 reassembles into one full cap while touching PC1/PC2 stay separate."""
    est_id = _create_estimation(isolated_client, "EST-2026-C2-ANTIMERGE")
    up = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "PILE_LAYOUT"},
        files=[
            (
                "structural_drawings",
                ("wide_sliced_siblings.pdf", _build_wide_crop_sliced_cap_and_touching_siblings_pdf(), "application/pdf"),
            )
        ],
    )
    assert up.status_code == 201, up.text

    # Wide ~2.5:1 manual crop (y spans 0.08..0.46 -> 320pt tall vs 1071pt wide)
    crop_r = isolated_client.post(
        f"/api/estimations/{est_id}/crop-plot",
        json={"x_min": 0.05, "y_min": 0.08, "x_max": 0.95, "y_max": 0.46},
    )
    assert crop_r.status_code == 200, crop_r.text

    ws = isolated_client.post(
        f"/api/estimations/{est_id}/extract",
        json={"extraction_mode": "PILE_LAYOUT"},
    ).json()
    piles = {p["pile_tag"]: p for p in ws["pile_items"]}
    zones_by_id = {z["zone_id"]: z for z in ws["zones"]}

    # Wall-sliced PC6 recovered as ONE full cap polygon (width ~44/1071 ≈ 0.041, not 22/1071 ≈ 0.020!)
    assert piles["PC6"]["computed_excavation_level_dmd"] == "0.50"
    assert piles["PC6"]["zones_count"] == 1
    z_pc6 = zones_by_id[piles["PC6"]["zone_ids"][0]]
    pc6_w = max(pt["x"] for pt in z_pc6["points"]) - min(pt["x"] for pt in z_pc6["points"])
    assert pc6_w >= 0.035

    # Touching distinct sibling caps PC1 (+1.90) & PC2 (+1.10) NEVER merge (2 separate caps, 2 colors!)
    assert piles["PC1"]["computed_excavation_level_dmd"] == "1.90"
    assert piles["PC2"]["computed_excavation_level_dmd"] == "1.10"
    assert piles["PC1"]["zones_count"] == 1
    assert piles["PC2"]["zones_count"] == 1
    assert piles["PC1"]["zone_ids"][0] != piles["PC2"]["zone_ids"][0]
    assert piles["PC1"]["color_hex"] != piles["PC2"]["color_hex"]
    z_pc1 = zones_by_id[piles["PC1"]["zone_ids"][0]]
    z_pc2 = zones_by_id[piles["PC2"]["zone_ids"][0]]
    assert z_pc1["x_ratio"] < z_pc2["x_ratio"]

"""Phase 2 automated unit and end-to-end integration tests.

Covers:
- Soil GWT extraction & NGL -> DMD datum conversion + zero-hallucination guardrails
- Condition 1 (Direct), Condition 2 (Pile COL - Cap - PCC), Condition 3 (Foundation BOF - PCC)
- Level deduplication, shallowest-to-deepest sorting (Level 01..N), and drawdown arithmetic
- Polygon containment detection, z-index ordering, and inner-zone area subtraction
- Full API workflow: create -> upload PDFs -> render plot_base.png -> extract -> engineer approve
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
from app.domains.drawing_extraction.base import DrawingDocumentContent, ExtractedCallout, RawTextSpan
from app.domains.drawing_extraction.foundation_parser import calculate_foundation_excavation_level
from app.domains.drawing_extraction.pile_level_parser import calculate_pile_excavation_level
from app.domains.drawing_extraction.router_engine import DrawingExtractionRouter
from app.domains.drawing_extraction.zone_detector import resolve_polygon_nesting_and_net_areas
from app.domains.level_verification.sorter import (
    compute_required_drawdown_m,
    deduplicate_and_sort_levels,
)
from app.domains.soil_analysis.datum_converter import convert_ngl_depth_to_dmd
from app.domains.soil_analysis.parser import parse_soil_text
from app.schemas.canonical import (
    ConfidenceLevel,
    DatumType,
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

    test_db_path = test_storage / "test_dwex_p2.db"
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
    # Ensure both Phase 1 and Phase 2 ORM models are registered on Base.metadata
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


def _create_soil_report_pdf_bytes(text_lines: list[str]) -> bytes:
    """Generate a real vector PDF containing geotechnical soil report text via PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in text_lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 22
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _create_nested_plot_pdf_bytes() -> bytes:
    """Generate a real landscape vector plot PDF with an outer Raft enclosing an inner Lift Pit."""
    doc = pymupdf.open()
    page = doc.new_page(width=842, height=595)
    page.insert_text((40, 35), "EXCAVATION LAYOUT PLAN - SCALE 1:100", fontsize=12)

    # Outer Raft Slab polygon: (100, 100) -> (700, 480)
    outer_rect = pymupdf.Rect(100, 100, 700, 480)
    page.draw_rect(outer_rect, color=(0, 0, 0), width=1.5)
    page.insert_text((140, 160), "Raft Slab -0.97m DMD", fontsize=11)

    # Inner Lift Pit polygon nested strictly inside outer Raft: (340, 230) -> (500, 360)
    inner_rect = pymupdf.Rect(340, 230, 500, 360)
    page.draw_rect(inner_rect, color=(0, 0, 0), width=1.5)
    page.insert_text((365, 295), "Lift Pit -4.89m DMD", fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# Unit Tests: Soil Analysis & Datum Normalization
# ---------------------------------------------------------------------------


def test_soil_parser_direct_dmd_and_strata() -> None:
    report_text = """
    GEOTECHNICAL SOIL INVESTIGATION REPORT - DUBAI
    Existing Ground Level (EGL): +3.60 m DMD
    Natural Groundwater Table (GWT): +2.00 M DMD
    0.00 - 4.00 m: Loose to medium dense silty sand
    4.00 - 12.00 m: Weak to moderately weak calcarenite sandstone
    """
    soil = parse_soil_text(report_text)
    assert soil.natural_water_level_dmd == Decimal("2.00")
    assert soil.existing_ground_level_dmd == Decimal("3.60")
    assert soil.datum == DatumType.DMD
    assert soil.confidence == ConfidenceLevel.HIGH
    assert soil.needs_review is False
    assert len(soil.strata) == 2


def test_soil_parser_ngl_to_dmd_conversion() -> None:
    assert convert_ngl_depth_to_dmd(Decimal("1.50"), Decimal("3.50")) == Decimal("2.00")
    report_text = """
    Borehole Collar Level (EGL): +3.85 m DMD
    Groundwater Level encountered at 1.65 m below NGL during drilling.
    """
    soil = parse_soil_text(report_text)
    assert soil.existing_ground_level_dmd == Decimal("3.85")
    assert soil.raw_gwt_datum == DatumType.NGL
    assert soil.natural_water_level_dmd == Decimal("2.20")
    assert soil.confidence == ConfidenceLevel.HIGH
    assert soil.needs_review is False


def test_soil_parser_zero_hallucination_when_egl_or_gwt_missing() -> None:
    ngl_without_egl = parse_soil_text("Groundwater table encountered at 2.10 m below NGL.")
    assert ngl_without_egl.natural_water_level_dmd is None
    assert ngl_without_egl.confidence == ConfidenceLevel.LOW
    assert ngl_without_egl.needs_review is True

    empty_soil = parse_soil_text("No water readings recorded in this excerpt.")
    assert empty_soil.natural_water_level_dmd is None
    assert empty_soil.confidence == ConfidenceLevel.LOW
    assert empty_soil.needs_review is True


# ---------------------------------------------------------------------------
# Unit Tests: 3-Condition Drawing Extraction Formulas & Auto-Detection
# ---------------------------------------------------------------------------


def test_condition_1_direct_excavation_parser() -> None:
    router = DrawingExtractionRouter()
    content = DrawingDocumentContent(
        full_text="EXCAVATION PLAN SCALE 1:100\nRaft Slab -0.97m DMD\nLift Pit -4.89m DMD\nB2 Level -3.20m DMD",
        spans=[
            RawTextSpan("Raft Slab -0.97m DMD", NormalizedPoint(x=0.3, y=0.3)),
            RawTextSpan("Lift Pit -4.89m DMD", NormalizedPoint(x=0.5, y=0.5)),
            RawTextSpan("B2 Level -3.20m DMD", NormalizedPoint(x=0.7, y=0.4)),
        ],
        drawing_scale=100,
        scale_explicit=True,
    )
    out = router.extract_from_content(content, requested_mode=DrawingExtractionMode.AUTO_DETECT)
    assert out.mode == DrawingExtractionMode.DIRECT_EXCAVATION
    levels = sorted(c.excavation_level_dmd for c in out.callouts if c.excavation_level_dmd is not None)
    assert levels == [Decimal("-4.89"), Decimal("-3.20"), Decimal("-0.97")]


def test_condition_2_pile_layout_formula_and_router() -> None:
    # Exact formula check: COL - Pile Cap Depth - PCC
    assert calculate_pile_excavation_level(
        Decimal("-1.20"), Decimal("1.50"), Decimal("0.10")
    ) == Decimal("-2.80")

    router = DrawingExtractionRouter()
    text = (
        "PILING LAYOUT & PILING SCHEDULE (SCALE 1:100)\n"
        "PC1 | COL: -1.20m | Pile Cap Depth: 1.50m | PCC: 0.10m\n"
        "PC2 | Cut-Off Level: -2.00m | Cap Thickness: 1800mm | Blinding: 100mm\n"
    )
    content = DrawingDocumentContent(
        full_text=text,
        spans=[
            RawTextSpan("PC1", NormalizedPoint(x=0.25, y=0.4)),
            RawTextSpan("PC2", NormalizedPoint(x=0.65, y=0.5)),
        ],
        drawing_scale=100,
        scale_explicit=True,
    )
    out = router.extract_from_content(content, requested_mode=DrawingExtractionMode.AUTO_DETECT)
    assert out.mode == DrawingExtractionMode.PILE_LAYOUT
    by_tag = {c.source_tag: c.excavation_level_dmd for c in out.callouts}
    assert by_tag["PC1"] == Decimal("-2.80")  # -1.20 - 1.50 - 0.10
    assert by_tag["PC2"] == Decimal("-3.90")  # -2.00 - 1.80 - 0.10


def test_condition_3_foundation_layout_formula_and_unmatched_tag_warning() -> None:
    # Exact formula check: BOF - PCC
    assert calculate_foundation_excavation_level(Decimal("-4.79"), Decimal("0.10")) == Decimal("-4.89")

    router = DrawingExtractionRouter()
    text = (
        "FOUNDATION LAYOUT & FOUNDATION SCHEDULE (SCALE 1:100)\n"
        "PCC Blinding Thickness: 100mm\n"
        "F1 | BOF: -2.40 m DMD\n"
        "Lift Pit | Bottom of Foundation: -4.79 m DMD\n"
    )
    content = DrawingDocumentContent(
        full_text=text,
        spans=[
            RawTextSpan("F1", NormalizedPoint(x=0.3, y=0.3)),
            RawTextSpan("Lift Pit", NormalizedPoint(x=0.5, y=0.5)),
            RawTextSpan("F3", NormalizedPoint(x=0.75, y=0.6)),  # Unmatched plan tag
        ],
        drawing_scale=100,
        scale_explicit=True,
    )
    out = router.extract_from_content(content, requested_mode=DrawingExtractionMode.AUTO_DETECT)
    assert out.mode == DrawingExtractionMode.FOUNDATION_LAYOUT
    by_tag = {c.source_tag: c.excavation_level_dmd for c in out.callouts}
    assert by_tag["F1"] == Decimal("-2.50")  # -2.40 - 0.10
    assert by_tag["LIFT PIT"] == Decimal("-4.89")  # -4.79 - 0.10
    assert any("F3" in warning for warning in out.warnings)


# ---------------------------------------------------------------------------
# Unit Tests: Level Deduplication, Sorting, Drawdown & Polygon Area Subtraction
# ---------------------------------------------------------------------------


def test_level_deduplication_sorting_and_drawdown_math() -> None:
    assert compute_required_drawdown_m(Decimal("2.00"), Decimal("-0.97")) == Decimal("2.97")
    assert compute_required_drawdown_m(Decimal("2.00"), Decimal("-4.89")) == Decimal("6.89")
    assert compute_required_drawdown_m(Decimal("2.00"), Decimal("2.50")) == Decimal("0.00")

    callouts = [
        ExtractedCallout("Lift Pit", DrawingExtractionMode.DIRECT_EXCAVATION, Decimal("-4.89")),
        ExtractedCallout("Raft Zone A", DrawingExtractionMode.DIRECT_EXCAVATION, Decimal("-0.97")),
        ExtractedCallout("Raft Zone B", DrawingExtractionMode.DIRECT_EXCAVATION, Decimal("-0.97")),
        ExtractedCallout("Sump", DrawingExtractionMode.DIRECT_EXCAVATION, Decimal("-2.50")),
    ]
    levels, _ = deduplicate_and_sort_levels(callouts, natural_water_level_dmd=Decimal("2.00"))
    assert [lvl.level_id for lvl in levels] == ["Level 01", "Level 02", "Level 03"]
    assert [lvl.excavation_level_dmd for lvl in levels] == [
        Decimal("-0.97"),
        Decimal("-2.50"),
        Decimal("-4.89"),
    ]
    assert [lvl.required_drawdown_m for lvl in levels] == [
        Decimal("2.97"),
        Decimal("4.50"),
        Decimal("6.89"),
    ]
    assert "Raft Zone A" in levels[0].source_member_tag
    assert "Raft Zone B" in levels[0].source_member_tag
    assert len({lvl.color_hex for lvl in levels}) == 3


def test_nested_polygon_area_subtraction_and_z_index_ordering() -> None:
    outer_raft = PlotZone(
        zone_id="Z-01",
        level_id="Level 01",
        source_tag="Raft Slab",
        excavation_level_dmd=Decimal("-0.97"),
        color_hex="#2563EB",
        points=[
            NormalizedPoint(x=0.1, y=0.1),
            NormalizedPoint(x=0.9, y=0.1),
            NormalizedPoint(x=0.9, y=0.9),
            NormalizedPoint(x=0.1, y=0.9),
        ],
        label_anchor=NormalizedPoint(x=0.5, y=0.5),
        raw_area_sqm=Decimal("1000.00"),
        area_sqm=Decimal("1000.00"),
        perimeter_m=Decimal("140.00"),
    )
    inner_lift_pit = PlotZone(
        zone_id="Z-02",
        level_id="Level 02",
        source_tag="Lift Pit",
        excavation_level_dmd=Decimal("-4.89"),
        color_hex="#059669",
        points=[
            NormalizedPoint(x=0.4, y=0.4),
            NormalizedPoint(x=0.6, y=0.4),
            NormalizedPoint(x=0.6, y=0.6),
            NormalizedPoint(x=0.4, y=0.6),
        ],
        label_anchor=NormalizedPoint(x=0.5, y=0.5),
        raw_area_sqm=Decimal("120.00"),
        area_sqm=Decimal("120.00"),
        perimeter_m=Decimal("44.00"),
    )

    resolved = resolve_polygon_nesting_and_net_areas([inner_lift_pit, outer_raft])
    by_id = {z.zone_id: z for z in resolved}

    assert by_id["Z-02"].parent_zone_id == "Z-01"
    assert by_id["Z-02"].nesting_depth == 1
    assert by_id["Z-01"].nesting_depth == 0
    assert by_id["Z-01"].area_sqm == Decimal("880.00")  # 1000.00 - 120.00
    assert by_id["Z-02"].area_sqm == Decimal("120.00")
    assert by_id["Z-02"].z_index > by_id["Z-01"].z_index


# ---------------------------------------------------------------------------
# End-to-End Integration Test: Upload -> Extract -> Engineer Edit & Approve
# ---------------------------------------------------------------------------


def test_full_phase2_api_workflow_upload_extract_approve(isolated_client: TestClient) -> None:
    # Stage 0: Create Estimation Card
    created = isolated_client.post(
        "/api/estimations",
        json={
            "estimation_number": "EST-2026-200",
            "client_name": "Damac Properties",
            "project_title": "Business Bay Mixed-Use Tower",
            "consultant": "Khatib & Alami",
            "shoring_contractor": "Bauer International",
        },
    )
    assert created.status_code == 201
    est_id = created.json()["id"]

    # Reject spoofed PDF upload without %PDF- magic header
    bad_upload = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files={"soil_report": ("../../fake.pdf", b"NOT_A_PDF", "application/pdf")},
    )
    assert bad_upload.status_code == 400

    # Stage 1: Upload real Soil Report PDF + nested vector Plot PDF
    soil_pdf = _create_soil_report_pdf_bytes(
        [
            "SOIL INVESTIGATION REPORT - BUSINESS BAY, DUBAI",
            "Existing Ground Level (EGL): +3.50 m DMD",
            "Natural Groundwater Table (GWT): +2.00 M DMD",
            "0.00 - 4.50 m: Medium dense silty sand",
        ]
    )
    plot_pdf = _create_nested_plot_pdf_bytes()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil_Report.pdf", soil_pdf, "application/pdf")),
            ("structural_drawings", ("Plot_Layout.pdf", plot_pdf, "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 201
    docs_body = upload_resp.json()
    assert docs_body["soil_report"]["original_filename"] == "Soil_Report.pdf"
    assert len(docs_body["structural_drawings"]) == 1
    assert docs_body["plot_base_url"] == f"/api/estimations/{est_id}/plot-base"

    # Verify plot_base.png renders and serves cleanly
    base_png_resp = isolated_client.get(f"/api/estimations/{est_id}/plot-base")
    assert base_png_resp.status_code == 200
    assert base_png_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

    # Stage 2: Run Extraction
    extract_resp = isolated_client.post(f"/api/estimations/{est_id}/extract")
    assert extract_resp.status_code == 200
    ws = extract_resp.json()
    assert ws["estimation"]["workflow_status"] == "LEVELS_EXTRACTED"
    assert ws["is_engineer_approved"] is False
    assert ws["detected_mode"] == "DIRECT_EXCAVATION"
    assert Decimal(ws["soil"]["natural_water_level_dmd"]) == Decimal("2.00")
    assert len(ws["levels"]) == 2
    assert ws["levels"][0]["level_id"] == "Level 01"
    assert Decimal(ws["levels"][0]["excavation_level_dmd"]) == Decimal("-0.97")
    assert Decimal(ws["levels"][0]["required_drawdown_m"]) == Decimal("2.97")
    assert ws["levels"][1]["level_id"] == "Level 02"
    assert Decimal(ws["levels"][1]["excavation_level_dmd"]) == Decimal("-4.89")
    assert Decimal(ws["levels"][1]["required_drawdown_m"]) == Decimal("6.89")

    # Verify nested Lift Pit was detected inside Raft Slab with parent subtraction & higher z_index
    zones_by_level = {z["level_id"]: z for z in ws["zones"]}
    assert "Level 01" in zones_by_level and "Level 02" in zones_by_level
    raft_zone = zones_by_level["Level 01"]
    pit_zone = zones_by_level["Level 02"]
    assert pit_zone["parent_zone_id"] == raft_zone["zone_id"]
    assert pit_zone["z_index"] > raft_zone["z_index"]
    assert Decimal(raft_zone["area_sqm"]) < Decimal(raft_zone["raw_area_sqm"])

    # Stage 3: Civil Engineer edits GWT to +2.25, edits color, adds deeper Level (-5.50), approves
    approve_resp = isolated_client.put(
        f"/api/estimations/{est_id}/approve-levels",
        json={
            "natural_water_level_dmd": "2.25",
            "existing_ground_level_dmd": "3.50",
            "levels": [
                {
                    "level_id": "Level 02",
                    "excavation_level_dmd": "-4.89",
                    "source_member_tag": "Lift Pit Core",
                    "color_hex": "#DC2626",
                    "zone_ids": [pit_zone["zone_id"]],
                },
                {
                    "level_id": "Level 01",
                    "excavation_level_dmd": "-0.97",
                    "source_member_tag": "Main Raft Slab",
                    "color_hex": "#1D4ED8",
                    "zone_ids": [raft_zone["zone_id"]],
                },
                {
                    "level_id": None,
                    "excavation_level_dmd": "-5.50",
                    "source_member_tag": "Deep Sump Pit",
                    "color_hex": "#7C3AED",
                    "zone_ids": [],
                },
            ],
            "zone_reassignments": [],
            "engineer_notes": ["Natural Water = +2.25 M DMD confirmed by Senior Geotech Engineer."],
        },
    )
    assert approve_resp.status_code == 200
    approved = approve_resp.json()
    assert approved["estimation"]["workflow_status"] == "ENGINEER_APPROVED"
    assert approved["estimation"]["current_stage"] == "STAGE_3_VERIFIED"
    assert approved["is_engineer_approved"] is True
    assert approved["approved_at"] is not None
    assert Decimal(approved["soil"]["natural_water_level_dmd"]) == Decimal("2.25")
    assert [lvl["level_id"] for lvl in approved["levels"]] == ["Level 01", "Level 02", "Level 03"]
    assert [Decimal(lvl["excavation_level_dmd"]) for lvl in approved["levels"]] == [
        Decimal("-0.97"),
        Decimal("-4.89"),
        Decimal("-5.50"),
    ]
    assert [Decimal(lvl["required_drawdown_m"]) for lvl in approved["levels"]] == [
        Decimal("3.22"),
        Decimal("7.14"),
        Decimal("7.75"),
    ]

    # GET /workspace returns identical locked state
    fetched_ws = isolated_client.get(f"/api/estimations/{est_id}/workspace")
    assert fetched_ws.status_code == 200
    assert fetched_ws.json()["is_engineer_approved"] is True
    assert len(fetched_ws.json()["levels"]) == 3

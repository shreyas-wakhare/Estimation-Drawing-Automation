"""Automated tests for Zero-Mutation Lossless AutoCAD .DWG support & SHA-256 vault integrity.

Verifies:
1. Authentic AutoCAD magic-byte validation (`AC1015`..`AC1032`) and HTTP 422 rejection of corrupt/disguised DWG files.
2. Byte-for-byte immutability & SHA-256 checksum parity inside `documents/originals/`.
3. Isolated lossless conversion path (`ODA_LOSSLESS_DXF` + `ezdxf` geometry/layer/extents audit).
4. Read-only fallback extraction (`confidence: MEDIUM` + explicit ODA advisory) and full Stage 1 -> 5 pipeline compatibility.
"""

from __future__ import annotations

import hashlib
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
from app.domains.drawing_extraction import dwg_handler
from app.domains.drawing_extraction.dwg_handler import (
    DWG_FALLBACK_NOTICE,
    verify_dxf_geometry_integrity,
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

    test_db_path = test_storage / "test_dwex_dwg.db"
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
            "client_name": "Nakheel PJSC",
            "project_title": "Shoring & Dewatering Layout — Plot 412, Dubai",
            "consultant": "WS Atkins",
            "shoring_contractor": "Dutch Foundation",
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def _make_valid_dwg_bytes(magic: bytes = b"AC1032", embedded_callouts: bytes = b"") -> bytes:
    """Build synthetic AutoCAD DWG binary stream with authentic header and embedded text."""
    header = magic + b"\x00\x00\x00\x00\x00\x29\x00\x00\x01\x00"
    payload = b"\x00\xFF\x10\x20" + embedded_callouts + b"\x00\x00\xDE\xAD\xBE\xEF"
    return header + payload


def _make_soil_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 72), "Natural Groundwater Table (GWT): +2.00 M DMD", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _create_sample_lossless_dxf(path: Path) -> None:
    """Generate a real 1:1 WCS DXF file with named layers, closed LWPOLYLINEs, and text."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 6  # Meters
    doc.layers.add("SHORING_WALL")
    doc.layers.add("RAFT_SLAB")
    doc.layers.add("LIFT_PIT")
    msp = doc.modelspace()

    # Outer Raft: 40m x 30m
    msp.add_lwpolyline(
        [(0, 0), (40, 0), (40, 30), (0, 30)],
        close=True,
        dxfattribs={"layer": "RAFT_SLAB"},
    )
    msp.add_text("Raft Slab -1.20m DMD", dxfattribs={"layer": "RAFT_SLAB", "insert": (6, 22)})

    # Inner Lift Pit: 10m x 8m nested inside Raft
    msp.add_lwpolyline(
        [(15, 11), (25, 11), (25, 19), (15, 19)],
        close=True,
        dxfattribs={"layer": "LIFT_PIT"},
    )
    msp.add_text("Lift Pit -4.85m DMD", dxfattribs={"layer": "LIFT_PIT", "insert": (17, 15)})

    doc.saveas(str(path))


def test_reject_invalid_or_disguised_dwg_with_422(isolated_client: TestClient) -> None:
    est_id = _create_estimation(isolated_client, "EST-2026-401")

    # Disguised text file renamed to .dwg -> 422 Unprocessable Entity
    bad_magic = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files={
            "structural_drawings": (
                "fake_shoring.dwg",
                b"NOT_AN_AUTOCAD_DWG_BINARY_STREAM",
                "application/octet-stream",
            )
        },
    )
    assert bad_magic.status_code == 422
    assert "Invalid or disguised .DWG" in bad_magic.json()["detail"]

    # Truncated DWG file -> 422 Unprocessable Entity
    truncated = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files={"structural_drawings": ("truncated.dwg", b"AC1032", "application/octet-stream")},
    )
    assert truncated.status_code == 422


def test_valid_dwg_all_autocad_headers_and_sha256_immutability(
    isolated_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force fallback mode deterministically (no external CAD binaries)
    monkeypatch.setattr(dwg_handler, "_find_accoreconsole", lambda: None)
    monkeypatch.setattr(dwg_handler, "_find_oda_converter", lambda: None)
    monkeypatch.setattr(dwg_handler, "_find_libredwg_dwg2dxf", lambda: None)

    est_id = _create_estimation(isolated_client, "EST-2026-402")

    # Verify all supported AutoCAD DWG magic versions (R2000–2024+)
    for magic in (b"AC1015", b"AC1018", b"AC1021", b"AC1024", b"AC1027", b"AC1032"):
        code, _ = storage_module.detect_dwg_magic_version(_make_valid_dwg_bytes(magic))
        assert code == magic.decode("ascii")

    # Upload real-world named AC1032 DWG with embedded excavation callouts + Soil PDF
    dwg_bytes = _make_valid_dwg_bytes(
        b"AC1032",
        b"SCALE 1:100\x00Raft Slab -0.97m DMD\x00Lift Pit -4.89m DMD\x00",
    )
    expected_sha256 = hashlib.sha256(dwg_bytes).hexdigest()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil_Report.pdf", _make_soil_pdf(), "application/pdf")),
            (
                "structural_drawings",
                (
                    "01 SHORING LAYOUT AND DETAIL_REVISED.dwg",
                    dwg_bytes,
                    "application/acad",
                ),
            ),
        ],
    )
    assert upload_resp.status_code == 201
    docs = upload_resp.json()
    dwg_doc = docs["structural_drawings"][0]
    assert dwg_doc["file_format"] == "DWG"
    assert dwg_doc["dwg_version"] == "AC1032"
    assert dwg_doc["sha256_checksum"] == expected_sha256
    assert dwg_doc["conversion_status"] == "READ_ONLY_FALLBACK"
    assert dwg_doc["integrity_verified"] is False
    assert DWG_FALLBACK_NOTICE in dwg_doc["integrity_notes"]

    # Confirm exact byte-for-byte original sits untouched inside documents/originals/
    originals_dir = storage_module.get_estimation_originals_dir(est_id, create=False)
    dwg_files_on_disk = list(originals_dir.glob("*SHORING_LAYOUT*.dwg"))
    assert len(dwg_files_on_disk) == 1
    assert dwg_files_on_disk[0].read_bytes() == dwg_bytes
    assert storage_module.compute_file_sha256_hex(dwg_files_on_disk[0]) == expected_sha256

    # Plot status preview PNG generated cleanly
    preview_resp = isolated_client.get(f"/api/estimations/{est_id}/plot-base")
    assert preview_resp.status_code == 200
    assert preview_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

    # Stage 2 extraction parses embedded callouts read-only with MEDIUM confidence & advisory
    extracted = isolated_client.post(f"/api/estimations/{est_id}/extract")
    assert extracted.status_code == 200
    ws = extracted.json()
    assert DWG_FALLBACK_NOTICE in ws["warnings"]
    assert len(ws["levels"]) == 2
    assert Decimal(ws["levels"][0]["excavation_level_dmd"]) == Decimal("-0.97")
    assert Decimal(ws["levels"][1]["excavation_level_dmd"]) == Decimal("-4.89")
    assert all(lvl["confidence"] == "MEDIUM" and lvl["needs_review"] is True for lvl in ws["levels"])

    # Re-verify original DWG bytes remain 100% immutable after extraction
    assert dwg_files_on_disk[0].read_bytes() == dwg_bytes

    # Stage 3 approval -> Stage 5 PDF & Excel export work cleanly end-to-end
    approve_resp = isolated_client.put(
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
                for lvl in ws["levels"]
            ],
            "zone_reassignments": [],
            "engineer_notes": [],
        },
    )
    assert approve_resp.status_code == 200

    pdf_resp = isolated_client.get(f"/api/estimations/{est_id}/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    excel_resp = isolated_client.get(f"/api/estimations/{est_id}/export/excel")
    assert excel_resp.status_code == 200


def test_lossless_oda_conversion_and_ezdxf_geometry_integrity(
    isolated_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify isolated ODA lossless conversion path preserves 1:1 WCS layers/extents & original SHA-256."""
    est_id = _create_estimation(isolated_client, "EST-2026-403")

    fake_oda_bin = tmp_path / "ODAFileConverter.exe"
    fake_oda_bin.write_bytes(b"fake-bin")

    def _mock_oda_convert(_bin: Path, _in_dir: Path, out_dir: Path, expected_stem: str) -> Path:
        out_dxf = out_dir / f"{expected_stem}.dxf"
        _create_sample_lossless_dxf(out_dxf)
        return out_dxf

    monkeypatch.setattr(dwg_handler, "_find_accoreconsole", lambda: None)
    monkeypatch.setattr(dwg_handler, "_find_oda_converter", lambda: fake_oda_bin)
    monkeypatch.setattr(dwg_handler, "_try_convert_with_oda", _mock_oda_convert)

    dwg_bytes = _make_valid_dwg_bytes(b"AC1032", b"\x00\x01\x02")
    expected_sha256 = hashlib.sha256(dwg_bytes).hexdigest()

    upload_resp = isolated_client.post(
        f"/api/estimations/{est_id}/documents",
        data={"extraction_mode": "AUTO_DETECT"},
        files=[
            ("soil_report", ("Soil.pdf", _make_soil_pdf(), "application/pdf")),
            ("structural_drawings", ("Shoring_WCS.dwg", dwg_bytes, "application/acad")),
        ],
    )
    assert upload_resp.status_code == 201
    dwg_doc = upload_resp.json()["structural_drawings"][0]
    assert dwg_doc["conversion_status"] == "LOSSLESS_VERIFIED"
    assert dwg_doc["conversion_engine"] == "ODA_LOSSLESS_DXF"
    assert dwg_doc["integrity_verified"] is True
    assert dwg_doc["sha256_checksum"] == expected_sha256

    # Confirm converted DXF passes ezdxf audit & original DWG is untouched
    working_dir = storage_module.get_estimation_working_converted_dir(est_id, create=False)
    converted_dxfs = list(working_dir.glob("*.dxf"))
    assert len(converted_dxfs) == 1
    audit = verify_dxf_geometry_integrity(converted_dxfs[0])
    assert audit.is_valid is True
    assert "SHORING_WALL" in audit.layer_names
    assert "RAFT_SLAB" in audit.layer_names
    assert "LIFT_PIT" in audit.layer_names

    # Extraction parses exact 1:1 WCS DXF polygons (outer 1200 m² - inner 80 m² = 1120 m²)
    extracted = isolated_client.post(f"/api/estimations/{est_id}/extract")
    assert extracted.status_code == 200
    ws = extracted.json()
    assert len(ws["levels"]) == 2
    assert Decimal(ws["levels"][0]["excavation_level_dmd"]) == Decimal("-1.20")
    assert Decimal(ws["levels"][1]["excavation_level_dmd"]) == Decimal("-4.85")
    zones_by_level = {z["level_id"]: z for z in ws["zones"]}
    assert Decimal(zones_by_level["Level 01"]["area_sqm"]) == Decimal("1120.00")
    assert Decimal(zones_by_level["Level 02"]["area_sqm"]) == Decimal("80.00")

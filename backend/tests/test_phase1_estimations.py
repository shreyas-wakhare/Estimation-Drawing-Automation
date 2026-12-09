"""Phase 1 automated tests: canonical schemas, Stage 0 CRUD API, stamp security, and DB init."""

from __future__ import annotations

import io
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core import storage as storage_module
from app.core.config import DEFAULT_SUB_CONTRACTOR
from app.core.database import Base, get_db
from app.schemas.canonical import VerifiedLevel
from main import app


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated SQLite DB and storage directory per test."""
    test_storage = tmp_path / "storage"
    test_estimations_dir = test_storage / "estimations"
    test_assets_dir = test_storage / "assets"
    monkeypatch.setattr(storage_module, "ESTIMATIONS_STORAGE_DIR", test_estimations_dir)
    monkeypatch.setattr(storage_module, "ASSETS_STORAGE_DIR", test_assets_dir)

    test_db_path = test_storage / "test_dwex.db"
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


def _make_sample_png_bytes() -> bytes:
    """Create a valid minimal PNG payload in memory."""
    buf = io.BytesIO()
    Image.new("RGBA", (64, 32), (15, 41, 82, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint(isolated_client: TestClient) -> None:
    resp = isolated_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "dwex-dewatering-estimator"}


def test_default_dwex_stamp_asset_returns_valid_png(isolated_client: TestClient) -> None:
    resp = isolated_client.get("/api/estimations/assets/default-stamp")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_stage0_estimation_crud_and_locked_subcontractor(isolated_client: TestClient) -> None:
    create_payload = {
        "estimation_number": "EST-2026-042",
        "date": "2026-12-07",
        "client_name": "Emaar Properties PJSC",
        "project_title": "2B + G + 24 Tower on Plot 345-812, Dubai",
        "consultant": "Khatib & Alami",
        "shoring_contractor": "Dutch Foundation",
        "sub_contractor": "Attempted Override Should Lock To DWEX",
        "sign_and_stamp": True,
        "use_default_stamp": True,
    }
    created_resp = isolated_client.post("/api/estimations", json=create_payload)
    assert created_resp.status_code == 201
    created = created_resp.json()
    assert created["estimation_number"] == "EST-2026-042"
    assert created["estimation_date"] == "2026-12-07"
    assert created["sub_contractor"] == DEFAULT_SUB_CONTRACTOR
    assert created["current_stage"] == "STAGE_0_METADATA"
    assert created["stamp_url"] == "/api/estimations/assets/default-stamp"

    # Duplicate estimation_number must return HTTP 409 Conflict
    dup_resp = isolated_client.post("/api/estimations", json=create_payload)
    assert dup_resp.status_code == 409

    # List endpoint returns created item and increments suggested next number
    list_resp = isolated_client.get("/api/estimations")
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["total"] == 1
    assert list_body["items"][0]["id"] == created["id"]
    expected_next = f"EST-{date.today().year}-043" if date.today().year == 2026 else f"EST-{date.today().year}-001"
    assert list_body["suggested_next_number"] == expected_next

    # Search filter works
    filtered = isolated_client.get("/api/estimations", params={"search": "Emaar"}).json()
    assert filtered["total"] == 1
    empty_filtered = isolated_client.get("/api/estimations", params={"search": "Nonexistent"}).json()
    assert empty_filtered["total"] == 0

    # Patch metadata
    patch_resp = isolated_client.patch(
        f"/api/estimations/{created['id']}",
        json={"consultant": "DAR Al-Handasah"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["consultant"] == "DAR Al-Handasah"

    # Delete removes record
    del_resp = isolated_client.delete(f"/api/estimations/{created['id']}")
    assert del_resp.status_code == 204
    assert isolated_client.get(f"/api/estimations/{created['id']}").status_code == 404


def test_custom_stamp_upload_and_security_validation(isolated_client: TestClient) -> None:
    created = isolated_client.post(
        "/api/estimations",
        json={
            "estimation_number": "EST-2026-099",
            "client_name": "Nakheel",
            "project_title": "Palm Jebel Ali Marina Villa",
            "consultant": "WS Atkins",
            "shoring_contractor": "Bauer International",
        },
    ).json()
    est_id = created["id"]

    # Reject non-image / spoofed file extensions
    bad_ext = isolated_client.post(
        f"/api/estimations/{est_id}/stamp",
        files={"file": ("../../evil.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Reject spoofed PNG magic bytes
    bad_magic = isolated_client.post(
        f"/api/estimations/{est_id}/stamp",
        files={"file": ("fake.png", b"not-a-png-file", "image/png")},
    )
    assert bad_magic.status_code == 400

    # Accept valid PNG even with traversal prefix in filename (sanitized cleanly)
    png_bytes = _make_sample_png_bytes()
    good_resp = isolated_client.post(
        f"/api/estimations/{est_id}/stamp",
        files={"file": ("../../dwex_custom_seal.png", png_bytes, "image/png")},
    )
    assert good_resp.status_code == 200
    updated = good_resp.json()
    assert updated["has_custom_stamp"] is True
    assert updated["use_default_stamp"] is False
    assert updated["stamp_url"] == f"/api/estimations/{est_id}/stamp"

    # Fetch uploaded stamp back
    fetch_stamp = isolated_client.get(f"/api/estimations/{est_id}/stamp")
    assert fetch_stamp.status_code == 200
    assert fetch_stamp.content == png_bytes


def test_canonical_decimal_precision_rounding() -> None:
    level = VerifiedLevel(
        level_id="Level 01",
        excavation_level_dmd=Decimal("-0.974"),
        source_member_tag="Raft Slab",
        drawdown_required_m=Decimal("2.976"),
        color_hex="#1E40AF",
    )
    assert level.excavation_level_dmd == Decimal("-0.97")
    assert level.drawdown_required_m == Decimal("2.98")

"""Security & Environment Configuration Hardening Tests.

Verifies:
1. Centralized `AppSettings` validates env vars, loads safe dev defaults, and masks secrets
   (`SecretStr` + redacted DB credentials).
2. Fail-fast startup invariants reject missing `DATABASE_URL`/`CORS_ORIGINS` in non-dev,
   SQLite in production without opt-in, wildcard `*` CORS with credentials, localhost CORS
   in production/staging, placeholder API keys, `DWEX_REQUIRE_VISION_API=true` without a key,
   and unsafe model identifiers (SSRF/path-injection guard).
3. Outbound Gemini Vision requests transmit `GEMINI_API_KEY` strictly via HTTP header
   (`x-goog-api-key`) and NEVER via URL query parameters (`params={"key": ...}`).
4. Zero raw `os.getenv` / `os.environ` reads exist in `backend/app/` outside `app/core/config.py`.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.core.config import BACKEND_ROOT, AppSettings, SettingsValidationError, get_settings
from app.domains.drawing_extraction.hybrid_level_extractor import _run_gemini_vision_on_tile


def _clear_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "APP_ENV",
        "DATABASE_URL",
        "DWEX_STORAGE_ROOT",
        "DWEX_ALLOW_SQLITE_IN_PROD",
        "CORS_ORIGINS",
        "GEMINI_API_KEY",
        "DWEX_REQUIRE_VISION_API",
        "DWEX_VISION_MODEL",
        "ODA_FILE_CONVERTER_PATH",
        "ACCORECONSOLE_PATH",
        "LIBREDWG_DWG2DXF_PATH",
    ):
        monkeypatch.delenv(var, raising=False)


def test_dev_defaults_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dev defaults load cleanly, secrets stay masked in repr/summary, and DB passwords redact."""
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-gemini-key-non-prod-0001")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://dwex_app:s3cr3tP@ss@db.local:5432/dwex")

    settings = get_settings()
    assert settings.app_env == "development"
    assert settings.get_gemini_api_key() == "unit-test-gemini-key-non-prod-0001"
    assert settings.get_database_url() == "postgresql+psycopg2://dwex_app:s3cr3tP@ss@db.local:5432/dwex"
    assert "unit-test-gemini-key-non-prod-0001" not in repr(settings)
    assert "s3cr3tP@ss" not in repr(settings)
    assert "unit-test-gemini-key-non-prod-0001" not in str(settings.safe_summary())
    assert "s3cr3tP@ss" not in settings.redacted_database_url()
    assert "dwex_app:****@db.local:5432/dwex" in settings.redacted_database_url()

    # Empty DWEX_STORAGE_ROOT= (as in template .env) must fall back to backend/storage, not "."
    monkeypatch.setenv("DWEX_STORAGE_ROOT", "")
    assert get_settings().storage_root == BACKEND_ROOT / "storage"


def test_fail_fast_production_missing_required_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production & staging fail fast when DATABASE_URL or CORS_ORIGINS are missing."""
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(SettingsValidationError, match="DATABASE_URL"):
        AppSettings.from_env()

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://user:pass@db.prod.internal:5432/dwex")
    with pytest.raises(SettingsValidationError, match="CORS_ORIGINS"):
        AppSettings.from_env()

    monkeypatch.setenv("CORS_ORIGINS", "https://estimator.dwex.ae")
    prod = AppSettings.from_env()
    assert prod.app_env == "production"
    assert prod.cors_origins == ["https://estimator.dwex.ae"]


def test_fail_fast_rejects_insecure_cors_sqlite_prod_placeholders_and_bad_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict fail-fast guards against misconfigurations & injection vectors."""
    _clear_app_env(monkeypatch)

    # 1. Wildcard CORS forbidden with allow_credentials=True
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(SettingsValidationError, match="Wildcard"):
        AppSettings.from_env()

    # 2. Embedded credentials in CORS origin forbidden
    monkeypatch.setenv("CORS_ORIGINS", "https://user:secret@app.dwex.ae")
    with pytest.raises(SettingsValidationError, match="credentials"):
        AppSettings.from_env()

    # 3. Localhost CORS forbidden in staging/production
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@db.staging.internal:5432/dwex")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173")
    with pytest.raises(SettingsValidationError, match="Localhost CORS_ORIGINS"):
        AppSettings.from_env()

    # 4. SQLite disallowed in production unless explicitly opted in
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///tmp/prod.db")
    monkeypatch.setenv("CORS_ORIGINS", "https://estimator.dwex.ae")
    with pytest.raises(SettingsValidationError, match="SQLite DATABASE_URL"):
        AppSettings.from_env()

    monkeypatch.setenv("DWEX_ALLOW_SQLITE_IN_PROD", "true")
    assert AppSettings.from_env().allow_sqlite_in_prod is True

    # 5. Placeholder secret values rejected
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "your-gemini-api-key-here")
    with pytest.raises(SettingsValidationError, match="placeholder"):
        AppSettings.from_env()

    # 6. Required vision API guard
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("DWEX_REQUIRE_VISION_API", "true")
    with pytest.raises(SettingsValidationError, match="GEMINI_API_KEY is required"):
        AppSettings.from_env()

    # 7. SSRF / path-traversal guard on DWEX_VISION_MODEL
    _clear_app_env(monkeypatch)
    monkeypatch.setenv("DWEX_VISION_MODEL", "../../evil/endpoint?x=1")
    with pytest.raises(SettingsValidationError, match="DWEX_VISION_MODEL"):
        AppSettings.from_env()

    # 8. Unreplaced placeholder password in DATABASE_URL rejected
    _clear_app_env(monkeypatch)
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg2://dwex_user:REPLACE_WITH_STRONG_PASSWORD@db.internal:5432/dwex",
    )
    with pytest.raises(SettingsValidationError, match="placeholder password"):
        AppSettings.from_env()


def test_gemini_vision_transmits_key_in_header_not_query_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure GEMINI_API_KEY is sent strictly in `x-goog-api-key` header, never URL params."""
    captured: dict[str, Any] = {}

    class _DummyResponse:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '{"levels": []}'}]}}
                ]
            }

    def _fake_post(url: str, **kwargs: Any) -> _DummyResponse:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _DummyResponse()

    monkeypatch.setattr(httpx, "post", _fake_post)
    _run_gemini_vision_on_tile(
        tile_png_bytes=b"\x89PNG\r\n\x1a\nfake",
        tile_bounds=(0.0, 0.0, 1.0, 1.0),
        api_key="unit-test-header-only-key-non-prod-0002",
    )

    assert "key=" not in captured["url"]
    assert "params" not in captured["kwargs"]
    assert captured["kwargs"]["headers"] == {
        "x-goog-api-key": "unit-test-header-only-key-non-prod-0002"
    }


def test_no_raw_env_reads_outside_central_config() -> None:
    """Enforce that all backend env lookups (`backend/app/` + `backend/main.py`) live exclusively in `app/core/config.py`."""
    backend_root = Path(__file__).resolve().parents[1]
    app_root = backend_root / "app"
    config_file = (app_root / "core" / "config.py").resolve()
    targets = [*sorted(app_root.rglob("*.py")), backend_root / "main.py"]
    violations: list[str] = []

    for py_file in targets:
        if not py_file.is_file() or py_file.resolve() == config_file:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in {"getenv", "environ"}:
                    violations.append(
                        f"{py_file.relative_to(backend_root)}:{node.lineno} (os.{node.attr})"
                    )

    assert violations == [], f"Found raw env reads outside app/core/config.py: {violations}"


def test_frontend_env_centralized_and_secret_free() -> None:
    """Enforce that frontend env access lives strictly in `frontend/src/shared/env.ts` and contains zero secrets."""
    repo_root = Path(__file__).resolve().parents[2]
    frontend_src = repo_root / "frontend" / "src"
    allowed_env_file = (frontend_src / "shared" / "env.ts").resolve()

    raw_env_re = re.compile(r"\b(?:import\.meta\.env|process\.env)\b")
    secret_pattern_re = re.compile(
        r"(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|"
        r"AKIA[0-9A-Z]{16}|BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY|"
        r"postgres(?:ql)?://[^/\s]+:[^@\s]+@|GEMINI_API_KEY|OPENAI_API_KEY|DATABASE_URL|"
        r"VITE_[A-Z0-9_]*(?:SECRET|API_KEY|PRIVATE_KEY|PASSWORD|PASSWD|TOKEN)\b)"
    )

    env_violations: list[str] = []
    secret_violations: list[str] = []

    scan_files = [
        *sorted(p for p in frontend_src.rglob("*") if p.is_file() and p.suffix in {".ts", ".tsx", ".js", ".jsx"}),
        repo_root / "frontend" / ".env.example",
    ]
    for fpath in scan_files:
        if not fpath.is_file():
            continue
        text = fpath.read_text(encoding="utf-8")
        if fpath.resolve() != allowed_env_file and fpath.suffix in {".ts", ".tsx", ".js", ".jsx"}:
            if raw_env_re.search(text):
                env_violations.append(str(fpath.relative_to(repo_root)))
        if secret_pattern_re.search(text):
            secret_violations.append(str(fpath.relative_to(repo_root)))

    assert env_violations == [], f"Raw frontend env access outside shared/env.ts: {env_violations}"
    assert secret_violations == [], f"Potential secret or sensitive env var found in frontend/: {secret_violations}"

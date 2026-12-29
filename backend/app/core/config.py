"""Centralized, validated environment configuration and engineering constants for DWEX backend.

Security guarantees:
- All runtime environment variables and `.env` lookups live exclusively in this module.
- Process environment variables always take precedence over `.env` (`override=False`).
- Secret values are wrapped in Pydantic `SecretStr` so `repr()`/`str()`/logs never leak raw keys.
- Non-development environments (`staging`, `production`) fail fast on missing required variables
  (`DATABASE_URL`, `CORS_ORIGINS`), insecure wildcard CORS with credentials, placeholder secrets,
  or malformed URLs/model identifiers.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator, model_validator

BACKEND_ROOT: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = BACKEND_ROOT.parent

AppEnvironment = Literal["development", "test", "staging", "production"]

DEFAULT_CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off", ""})
_VALID_VISION_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,80}$")
_PLACEHOLDER_SECRET_RE = re.compile(
    r"^(?:your[-_]|replace[-_]|changeme|placeholder|dummy|example|test[-_]?key|xxx+|sk-xxx|aiza-?xxx)",
    re.IGNORECASE,
)


class SettingsValidationError(RuntimeError):
    """Raised on startup when required environment variables are missing or insecure."""


def _load_local_dotenv_files() -> None:
    """Load local `.env` files (backend/.env, then repo-root .env) without overriding OS env vars."""
    if os.getenv("DWEX_SKIP_DOTENV", "").strip().lower() in _TRUTHY_VALUES:
        return
    for candidate in (BACKEND_ROOT / ".env", REPO_ROOT / ".env"):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=False)


_load_local_dotenv_files()


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned in _TRUTHY_VALUES:
        return True
    if cleaned in _FALSY_VALUES:
        return False
    raise SettingsValidationError(
        f"Invalid boolean value for environment variable '{name}': expected true/false."
    )


def _parse_optional_path(name: str) -> Path | None:
    raw = os.getenv(name, "").strip()
    return Path(raw) if raw else None


def _parse_cors_origins_env(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SettingsValidationError(
                "CORS_ORIGINS JSON list could not be parsed. Provide a comma-separated list "
                "or valid JSON array of origins."
            ) from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise SettingsValidationError("CORS_ORIGINS JSON value must be an array of strings.")
        return [item.strip() for item in parsed if item.strip()]
    return [item.strip() for item in stripped.split(",") if item.strip()]


class AppSettings(BaseModel):
    """Typed, immutable runtime settings validated from environment variables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_env: AppEnvironment = "development"
    storage_root: Path = Field(default_factory=lambda: BACKEND_ROOT / "storage")
    database_url: SecretStr = Field(default_factory=lambda: SecretStr(""))
    allow_sqlite_in_prod: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: list(DEFAULT_CORS_ORIGINS))
    gemini_api_key: SecretStr | None = None
    require_vision_api: bool = False
    vision_model: str = "gemini-2.5-flash"
    oda_file_converter_path: Path | None = None
    accoreconsole_path: Path | None = None
    libredwg_dwg2dxf_path: Path | None = None
    windows_local_appdata_dir: Path | None = None

    @field_validator("vision_model")
    @classmethod
    def _validate_vision_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not _VALID_VISION_MODEL_RE.match(cleaned):
            raise ValueError(
                "DWEX_VISION_MODEL must be a valid model identifier (alphanumerics, '.', '_', '-')."
            )
        return cleaned

    @field_validator("gemini_api_key")
    @classmethod
    def _validate_gemini_api_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not raw:
            return None
        if _PLACEHOLDER_SECRET_RE.match(raw):
            raise ValueError(
                "GEMINI_API_KEY contains an unreplaced placeholder value. "
                "Set a real key in your environment/.env or leave it unset for offline RapidOCR."
            )
        return SecretStr(raw)

    @field_validator("cors_origins")
    @classmethod
    def _validate_cors_origins(cls, origins: list[str]) -> list[str]:
        if not origins:
            raise ValueError("CORS_ORIGINS must contain at least one allowed origin.")
        cleaned: list[str] = []
        for origin in origins:
            norm = origin.strip().rstrip("/")
            if norm == "*":
                raise ValueError(
                    "Wildcard '*' is forbidden in CORS_ORIGINS when allow_credentials=True."
                )
            parsed = urlparse(norm)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    f"Invalid CORS_ORIGINS entry '{origin}': must be an http:// or https:// origin."
                )
            if parsed.username or parsed.password:
                raise ValueError(
                    "CORS_ORIGINS entries must not contain embedded credentials."
                )
            cleaned.append(norm)
        return cleaned

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: SecretStr) -> SecretStr:
        cleaned = value.get_secret_value().strip()
        if not cleaned:
            raise ValueError("DATABASE_URL must not be empty.")
        valid_prefixes = ("sqlite://", "postgresql://", "postgresql+")
        if not cleaned.startswith(valid_prefixes):
            raise ValueError(
                "DATABASE_URL must use a supported scheme (sqlite:// or postgresql://)."
            )
        parsed = urlparse(cleaned)
        if parsed.password and _PLACEHOLDER_SECRET_RE.match(parsed.password):
            raise ValueError(
                "DATABASE_URL contains an unreplaced placeholder password. "
                "Provide a real credential via your environment or secret manager."
            )
        return SecretStr(cleaned)

    @model_validator(mode="after")
    def _validate_environment_invariants(self) -> AppSettings:
        is_non_dev = self.app_env in {"staging", "production"}
        if self.require_vision_api and self.gemini_api_key is None:
            raise ValueError(
                "GEMINI_API_KEY is required when DWEX_REQUIRE_VISION_API=true."
            )
        if (
            self.app_env == "production"
            and self.database_url.get_secret_value().startswith("sqlite:")
            and not self.allow_sqlite_in_prod
        ):
            raise ValueError(
                "SQLite DATABASE_URL is disallowed when APP_ENV=production. "
                "Provide a managed PostgreSQL DATABASE_URL (or explicitly set "
                "DWEX_ALLOW_SQLITE_IN_PROD=true for single-node deployments)."
            )
        if is_non_dev:
            localhost_origins = [
                origin
                for origin in self.cors_origins
                if urlparse(origin).hostname in {"localhost", "127.0.0.1", "0.0.0.0"}
            ]
            if localhost_origins:
                raise ValueError(
                    f"Localhost CORS_ORIGINS ({localhost_origins}) are forbidden when "
                    f"APP_ENV={self.app_env}. Configure explicit HTTPS frontend origins."
                )
        return self

    def get_database_url(self) -> str:
        """Return the raw database connection URL strictly for SQLAlchemy engine creation."""
        return self.database_url.get_secret_value()

    def get_gemini_api_key(self) -> str | None:
        """Return the raw Gemini API key strictly at the point of outbound request execution."""
        if self.gemini_api_key is None:
            return None
        return self.gemini_api_key.get_secret_value()

    def redacted_database_url(self) -> str:
        """Return DATABASE_URL with any password component masked for safe logging."""
        raw_url = self.database_url.get_secret_value()
        parsed = urlparse(raw_url)
        if parsed.password is None:
            return raw_url
        host_part = parsed.hostname or ""
        if parsed.port:
            host_part = f"{host_part}:{parsed.port}"
        user_part = f"{parsed.username}:****@" if parsed.username else "****@"
        return urlunparse(parsed._replace(netloc=f"{user_part}{host_part}"))

    def safe_summary(self) -> dict[str, object]:
        """Return a non-secret configuration diagnostic summary safe for logs."""
        return {
            "app_env": self.app_env,
            "storage_root": str(self.storage_root),
            "database_url": self.redacted_database_url(),
            "cors_origins": list(self.cors_origins),
            "gemini_vision_configured": self.gemini_api_key is not None,
            "require_vision_api": self.require_vision_api,
            "vision_model": self.vision_model,
        }

    @classmethod
    def from_env(cls) -> AppSettings:
        """Construct and validate settings strictly from the current process environment."""
        raw_env = os.getenv("APP_ENV", "development").strip().lower() or "development"
        is_non_dev = raw_env in {"staging", "production"}

        raw_storage_root = os.getenv("DWEX_STORAGE_ROOT", "").strip()
        storage_root = Path(raw_storage_root) if raw_storage_root else (BACKEND_ROOT / "storage")
        default_sqlite_url = f"sqlite:///{(storage_root / 'dwex_estimations.db').as_posix()}"

        raw_db_url = os.getenv("DATABASE_URL", "").strip()
        if not raw_db_url:
            if is_non_dev:
                raise SettingsValidationError(
                    f"Missing required environment variable 'DATABASE_URL' for APP_ENV={raw_env}."
                )
            database_url = default_sqlite_url
        else:
            database_url = raw_db_url

        parsed_cors = _parse_cors_origins_env(os.getenv("CORS_ORIGINS"))
        if parsed_cors is None:
            if is_non_dev:
                raise SettingsValidationError(
                    f"Missing required environment variable 'CORS_ORIGINS' for APP_ENV={raw_env}."
                )
            cors_origins = list(DEFAULT_CORS_ORIGINS)
        else:
            cors_origins = parsed_cors

        raw_gemini = os.getenv("GEMINI_API_KEY", "").strip()
        gemini_secret = SecretStr(raw_gemini) if raw_gemini else None

        try:
            return cls(
                app_env=raw_env,  # type: ignore[arg-type]
                storage_root=storage_root,
                database_url=SecretStr(database_url),
                allow_sqlite_in_prod=_parse_bool_env("DWEX_ALLOW_SQLITE_IN_PROD", default=False),
                cors_origins=cors_origins,
                gemini_api_key=gemini_secret,
                require_vision_api=_parse_bool_env("DWEX_REQUIRE_VISION_API", default=False),
                vision_model=os.getenv("DWEX_VISION_MODEL", "gemini-2.5-flash").strip()
                or "gemini-2.5-flash",
                oda_file_converter_path=_parse_optional_path("ODA_FILE_CONVERTER_PATH"),
                accoreconsole_path=_parse_optional_path("ACCORECONSOLE_PATH"),
                libredwg_dwg2dxf_path=_parse_optional_path("LIBREDWG_DWG2DXF_PATH"),
                windows_local_appdata_dir=_parse_optional_path("LOCALAPPDATA"),
            )
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'config'}: {err['msg']}"
                for err in exc.errors()
            )
            raise SettingsValidationError(
                f"Invalid runtime environment configuration: {details}"
            ) from exc


def get_settings() -> AppSettings:
    """Return validated runtime settings from the current process environment."""
    return AppSettings.from_env()


def validate_runtime_settings() -> AppSettings:
    """Fail-fast startup validation entrypoint for runtime environment configuration."""
    return AppSettings.from_env()


_BOOT_SETTINGS: AppSettings = validate_runtime_settings()

STORAGE_ROOT: Path = _BOOT_SETTINGS.storage_root
ESTIMATIONS_STORAGE_DIR: Path = STORAGE_ROOT / "estimations"
ASSETS_STORAGE_DIR: Path = STORAGE_ROOT / "assets"

DEFAULT_SQLITE_PATH: Path = STORAGE_ROOT / "dwex_estimations.db"
CORS_ORIGINS: list[str] = list(_BOOT_SETTINGS.cors_origins)

DEFAULT_SUB_CONTRACTOR: str = (
    "DWEX - Dewatering & Specialized Equipment Experts, PO BOX: 20634, DUBAI UAE"
)

ALLOWED_STAMP_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})
ALLOWED_STAMP_MIME_TYPES: frozenset[str] = frozenset({"image/png", "image/jpeg"})
MAX_STAMP_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB

ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".dxf", ".dwg", ".png", ".jpg", ".jpeg"}
)
ALLOWED_DOCUMENT_MIME_TYPES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "application/dxf",
        "image/vnd.dxf",
        "application/acad",
        "application/x-acad",
        "application/dwg",
        "image/vnd.dwg",
        "image/x-dwg",
        "image/png",
        "image/jpeg",
        "text/plain",
        "application/octet-stream",
    }
)
MAX_DOCUMENT_SIZE_BYTES: int = 100 * 1024 * 1024  # 100 MB for full AutoCAD DWG/PDF sheets

# Authentic AutoCAD DWG binary header signatures (R2000 through AutoCAD 2024+)
VALID_DWG_MAGIC_VERSIONS: dict[bytes, tuple[str, str]] = {
    b"AC1015": ("AC1015", "AutoCAD 2000 / 2000i / 2002"),
    b"AC1018": ("AC1018", "AutoCAD 2004 / 2005 / 2006"),
    b"AC1021": ("AC1021", "AutoCAD 2007 / 2008 / 2009"),
    b"AC1024": ("AC1024", "AutoCAD 2010 / 2011 / 2012"),
    b"AC1027": ("AC1027", "AutoCAD 2013 / 2014 / 2015 / 2016 / 2017"),
    b"AC1032": ("AC1032", "AutoCAD 2018 – 2024+"),
}


@dataclass(frozen=True)
class LandscapeSheetGridSpec:
    """Shared 1:1 proportional grid specification for React Stage 4 and ReportLab PDF export.

    ISO A3/A1 landscape maintains a 1.414:1 width-to-height ratio (420mm x 297mm for A3).
    The left/center plot area occupies 78% of usable sheet width and the right-side
    NOTES & LEGEND + DWEX Title Block strip occupies 22%.
    """

    aspect_ratio: float = 1.414
    page_width_mm: float = 420.0
    page_height_mm: float = 297.0
    outer_margin_mm: float = 8.0
    plot_canvas_width_ratio: float = 0.78
    right_panel_width_ratio: float = 0.22


LANDSCAPE_SHEET_GRID = LandscapeSheetGridSpec()

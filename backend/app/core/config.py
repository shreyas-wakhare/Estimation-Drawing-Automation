"""Central configuration and shared engineering constants for the DWEX Estimator backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_ROOT: Path = Path(__file__).resolve().parents[2]
STORAGE_ROOT: Path = Path(os.getenv("DWEX_STORAGE_ROOT", str(BACKEND_ROOT / "storage")))
ESTIMATIONS_STORAGE_DIR: Path = STORAGE_ROOT / "estimations"
ASSETS_STORAGE_DIR: Path = STORAGE_ROOT / "assets"

DEFAULT_SQLITE_PATH: Path = STORAGE_ROOT / "dwex_estimations.db"
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}",
)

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

DEFAULT_CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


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

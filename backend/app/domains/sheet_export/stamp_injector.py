"""Safe aspect-ratio-preserving DWEX Sign & Stamp PNG injector for ReportLab PDFs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from app.core.storage import get_or_create_default_dwex_stamp_path


def resolve_safe_stamp_path(preferred_path: Path | None) -> Path:
    """Return `preferred_path` if readable on disk, else fall back to built-in DWEX seal."""
    if preferred_path is not None and preferred_path.exists() and preferred_path.stat().st_size > 0:
        return preferred_path
    return get_or_create_default_dwex_stamp_path()


def draw_dwex_stamp_in_box(
    pdf: Canvas,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    stamp_path: Path | None,
    padding: float = 4.0,
) -> bool:
    """Embed the DWEX company seal & signature PNG scaled cleanly inside a Title Block cell.

    Never raises on missing/corrupt custom stamp files: automatically falls back to
    the deterministic built-in DWEX seal PNG.
    """
    resolved = resolve_safe_stamp_path(stamp_path)
    inner_w = max(box_w - 2.0 * padding, 10.0)
    inner_h = max(box_h - 2.0 * padding, 10.0)

    try:
        with Image.open(resolved) as img:
            img_w, img_h = img.size
    except OSError:
        resolved = get_or_create_default_dwex_stamp_path()
        with Image.open(resolved) as img:
            img_w, img_h = img.size

    if img_w <= 0 or img_h <= 0:
        return False

    scale = min(inner_w / img_w, inner_h / img_h)
    draw_w = img_w * scale
    draw_h = img_h * scale
    draw_x = box_x + (box_w - draw_w) * 0.5
    draw_y = box_y + (box_h - draw_h) * 0.5

    pdf.drawImage(
        ImageReader(str(resolved)),
        draw_x,
        draw_y,
        width=draw_w,
        height=draw_h,
        preserveAspectRatio=True,
        mask="auto",
    )
    return True

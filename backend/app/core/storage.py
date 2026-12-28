"""Secure, isolated per-estimation file storage and built-in DWEX company seal generator."""

from __future__ import annotations

import hashlib
import io
import math
import re
import shutil
from pathlib import Path
from uuid import UUID, uuid4

import ezdxf
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from app.core.config import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    ALLOWED_STAMP_EXTENSIONS,
    ALLOWED_STAMP_MIME_TYPES,
    ASSETS_STORAGE_DIR,
    ESTIMATIONS_STORAGE_DIR,
    MAX_DOCUMENT_SIZE_BYTES,
    MAX_STAMP_SIZE_BYTES,
    VALID_DWG_MAGIC_VERSIONS,
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_PDF_MAGIC = b"%PDF-"
_DXF_BINARY_MAGIC = b"AutoCAD Binary DXF"


class StorageValidationError(ValueError):
    """Raised when an uploaded file fails security, type, or size validation."""


class DwgValidationError(StorageValidationError):
    """Raised when an uploaded `.dwg` fails AutoCAD binary magic-byte verification (HTTP 422)."""


def compute_sha256_hex(content: bytes) -> str:
    """Compute exact SHA-256 hex digest for cryptographic immutability tracking."""
    return hashlib.sha256(content).hexdigest()


def compute_file_sha256_hex(path: Path) -> str:
    """Compute SHA-256 hex digest of a stored file on disk in read-only mode."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def detect_dwg_magic_version(content: bytes) -> tuple[str, str]:
    """Validate authentic AutoCAD `.dwg` magic bytes (`AC1015`–`AC1032`).

    Returns:
        (version_code, human_readable_description), e.g. `("AC1032", "AutoCAD 2018 – 2024+")`.
    """
    if len(content) < 12:
        raise DwgValidationError(
            "Corrupted or truncated .DWG file: file is shorter than a valid AutoCAD header."
        )
    header_magic = content[:6]
    version_info = VALID_DWG_MAGIC_VERSIONS.get(header_magic)
    if version_info is None:
        detected_preview = header_magic.decode("ascii", errors="replace")
        raise DwgValidationError(
            f"Invalid or disguised .DWG file header '{detected_preview}'. "
            "Expected authentic AutoCAD signature (AC1015, AC1018, AC1021, AC1024, AC1027, or AC1032)."
        )
    return version_info


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters to prevent path traversal."""
    base_name = Path(filename or "").name.strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base_name).lstrip(".")
    if not cleaned:
        raise StorageValidationError("Uploaded filename is empty or invalid.")
    return cleaned[:160]


def get_estimation_dir(estimation_id: str, create: bool = True) -> Path:
    """Return the isolated storage directory for a validated estimation UUID."""
    try:
        normalized_id = str(UUID(estimation_id))
    except ValueError as exc:
        raise StorageValidationError("Invalid estimation identifier format.") from exc

    ESTIMATIONS_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    target = (ESTIMATIONS_STORAGE_DIR / normalized_id).resolve()
    root = ESTIMATIONS_STORAGE_DIR.resolve()
    if not target.is_relative_to(root) or target == root:
        raise StorageValidationError("Storage path escapes estimation boundary.")

    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def validate_stamp_payload(
    filename: str,
    content_type: str | None,
    content: bytes,
) -> tuple[str, str]:
    """Validate uploaded stamp image extension, MIME type, size, and magic bytes.

    Returns:
        Tuple of (sanitized_filename, normalized_extension).
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_STAMP_EXTENSIONS:
        raise StorageValidationError(
            f"Unsupported stamp file extension '{ext or 'none'}'. Allowed: .png, .jpg, .jpeg."
        )

    if content_type and content_type.lower() not in ALLOWED_STAMP_MIME_TYPES:
        raise StorageValidationError(
            f"Unsupported stamp MIME type '{content_type}'. Allowed: image/png, image/jpeg."
        )

    if not content:
        raise StorageValidationError("Uploaded stamp file is empty.")

    if len(content) > MAX_STAMP_SIZE_BYTES:
        raise StorageValidationError(
            f"Stamp file exceeds maximum size of {MAX_STAMP_SIZE_BYTES // (1024 * 1024)} MB."
        )

    is_png = content.startswith(_PNG_MAGIC)
    is_jpeg = content.startswith(_JPEG_MAGIC)
    if ext == ".png" and not is_png:
        raise StorageValidationError("File content does not match PNG signature.")
    if ext in {".jpg", ".jpeg"} and not is_jpeg:
        raise StorageValidationError("File content does not match JPEG signature.")

    return safe_name, ext


def save_estimation_stamp(
    estimation_id: str,
    filename: str,
    content_type: str | None,
    content: bytes,
) -> Path:
    """Validate and save a custom stamp image into the estimation's isolated directory."""
    _, ext = validate_stamp_payload(filename, content_type, content)
    estimation_dir = get_estimation_dir(estimation_id, create=True)

    # Remove any previous custom stamp with a different extension.
    for existing in estimation_dir.glob("custom_stamp.*"):
        existing.unlink(missing_ok=True)

    destination = estimation_dir / f"custom_stamp{ext}"
    destination.write_bytes(content)
    return destination


def delete_estimation_storage(estimation_id: str) -> None:
    """Remove the isolated storage directory for an estimation if present."""
    estimation_dir = get_estimation_dir(estimation_id, create=False)
    if estimation_dir.exists():
        shutil.rmtree(estimation_dir, ignore_errors=True)


def get_estimation_documents_dir(estimation_id: str, create: bool = True) -> Path:
    """Return the isolated `documents/` subfolder inside an estimation directory."""
    est_dir = get_estimation_dir(estimation_id, create=create)
    docs_dir = (est_dir / "documents").resolve()
    if not docs_dir.is_relative_to(est_dir.resolve()):
        raise StorageValidationError("Document directory escapes estimation boundary.")
    if create:
        docs_dir.mkdir(parents=True, exist_ok=True)
    return docs_dir


def get_estimation_originals_dir(estimation_id: str, create: bool = True) -> Path:
    """Return the immutable `documents/originals/` vault for untouched client uploads."""
    docs_dir = get_estimation_documents_dir(estimation_id, create=create)
    originals = (docs_dir / "originals").resolve()
    if not originals.is_relative_to(docs_dir.resolve()):
        raise StorageValidationError("Originals directory escapes estimation boundary.")
    if create:
        originals.mkdir(parents=True, exist_ok=True)
    return originals


def get_estimation_working_converted_dir(estimation_id: str, create: bool = True) -> Path:
    """Return the isolated `documents/working_converted/` directory for lossless CAD conversion."""
    docs_dir = get_estimation_documents_dir(estimation_id, create=create)
    working = (docs_dir / "working_converted").resolve()
    if not working.is_relative_to(docs_dir.resolve()):
        raise StorageValidationError("Working converted directory escapes estimation boundary.")
    if create:
        working.mkdir(parents=True, exist_ok=True)
    return working


def resolve_stored_document_path(estimation_id: str, stored_filename: str) -> Path:
    """Resolve a stored document path across `documents/originals/` and legacy `documents/`."""
    originals_candidate = get_estimation_originals_dir(estimation_id, create=False) / stored_filename
    if originals_candidate.exists():
        return originals_candidate
    return get_estimation_documents_dir(estimation_id, create=False) / stored_filename


def validate_document_payload(
    filename: str,
    content_type: str | None,
    content: bytes,
    allowed_extensions: frozenset[str] = ALLOWED_DOCUMENT_EXTENSIONS,
) -> tuple[str, str, str | None]:
    """Validate uploaded PDF, DXF, or AutoCAD DWG extension, size, and magic bytes.

    Returns:
        (sanitized_filename, extension, dwg_version_code_or_none)
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_extensions:
        allowed_label = ", ".join(sorted(allowed_extensions))
        raise StorageValidationError(
            f"Unsupported document extension '{ext or 'none'}'. Allowed: {allowed_label}."
        )

    if not content:
        if ext == ".dwg":
            raise DwgValidationError(f"Uploaded .DWG file '{safe_name}' is empty (0 bytes).")
        raise StorageValidationError(f"Uploaded file '{safe_name}' is empty.")

    if len(content) > MAX_DOCUMENT_SIZE_BYTES:
        raise StorageValidationError(
            f"File '{safe_name}' exceeds maximum size of "
            f"{MAX_DOCUMENT_SIZE_BYTES // (1024 * 1024)} MB."
        )

    dwg_version_code: str | None = None
    if ext == ".pdf":
        # Per PDF specification, `%PDF-` header must appear within the first 1024 bytes.
        if _PDF_MAGIC not in content[:1024]:
            raise StorageValidationError(
                f"File '{safe_name}' does not have a valid PDF header (%PDF-)."
            )
    elif ext == ".dxf":
        if not content.startswith(_DXF_BINARY_MAGIC):
            head_sample = content[:4096].decode("utf-8", errors="ignore").upper()
            has_dxf_markers = (
                "SECTION" in head_sample
                and ("HEADER" in head_sample or "ENTITIES" in head_sample or "TABLES" in head_sample)
            )
            if not has_dxf_markers:
                raise StorageValidationError(
                    f"File '{safe_name}' does not contain valid DXF SECTION markers."
                )
    elif ext == ".dwg":
        dwg_version_code, _ = detect_dwg_magic_version(content)
    elif ext == ".png":
        if not content.startswith(_PNG_MAGIC):
            raise StorageValidationError(
                f"File '{safe_name}' does not have a valid PNG signature."
            )
    elif ext in {".jpg", ".jpeg"}:
        if not content.startswith(_JPEG_MAGIC):
            raise StorageValidationError(
                f"File '{safe_name}' does not have a valid JPEG signature."
            )

    return safe_name, ext, dwg_version_code


def save_estimation_document(
    estimation_id: str,
    filename: str,
    content_type: str | None,
    content: bytes,
    allowed_extensions: frozenset[str] = ALLOWED_DOCUMENT_EXTENSIONS,
) -> tuple[Path, str, str, str | None, int | None, bool | None]:
    """Validate and save a document byte-for-byte into immutable `documents/originals/`.

    Returns:
        (saved_path, safe_original_name, sha256_hex, dwg_version_code, page_count, is_vector_pdf)
    """
    safe_name, ext, dwg_version_code = validate_document_payload(
        filename=filename,
        content_type=content_type,
        content=content,
        allowed_extensions=allowed_extensions,
    )
    sha256_hex = compute_sha256_hex(content)

    originals_dir = get_estimation_originals_dir(estimation_id, create=True)
    unique_stored_name = f"{uuid4().hex[:10]}_{safe_name}"
    destination = (originals_dir / unique_stored_name).resolve()
    if not destination.is_relative_to(originals_dir.resolve()):
        raise StorageValidationError("Stored document path escapes estimation boundary.")

    # Write exact original bytes without any transformation or mutation
    destination.write_bytes(content)

    page_count: int | None = None
    is_vector_pdf: bool | None = None
    if ext == ".pdf":
        try:
            with pymupdf.open(destination) as doc:
                page_count = len(doc)
                if page_count > 0:
                    first_page = doc[0]
                    is_vector_pdf = (
                        len(first_page.get_drawings()) > 3
                        or len(first_page.get_text("words")) > 3
                    )
        except Exception as exc:  # noqa: BLE001
            destination.unlink(missing_ok=True)
            raise StorageValidationError(f"Corrupted or unreadable PDF '{safe_name}': {exc}") from exc

    elif ext in {".png", ".jpg", ".jpeg"}:
        try:
            with Image.open(destination) as raster_img:
                raster_img.verify()
            page_count = 1
            is_vector_pdf = False
        except Exception as exc:  # noqa: BLE001
            destination.unlink(missing_ok=True)
            raise StorageValidationError(
                f"Corrupted or unreadable image '{safe_name}': {exc}"
            ) from exc

    return destination, safe_name, sha256_hex, dwg_version_code, page_count, is_vector_pdf


def render_plot_base_png(
    source_path: Path,
    estimation_id: str,
    dpi: int = 180,
) -> tuple[Path, int, int]:
    """Render the primary plot drawing page to a crisp PNG (`plot_base.png`) for Stage 3/4 overlays.

    For PDFs, uses PyMuPDF at high DPI (capped around 2400px max dimension for UI responsiveness).
    For DXFs, renders 1:1 WCS polylines, lines, and circles via `ezdxf` (aspect-preserving).
    """
    est_dir = get_estimation_dir(estimation_id, create=True)
    output_path = est_dir / "plot_base.png"
    ext = source_path.suffix.lower()

    if ext == ".pdf":
        with pymupdf.open(source_path) as doc:
            if len(doc) == 0:
                raise StorageValidationError("Plot PDF has zero pages.")
            page = doc[0]
            rect = page.rect
            zoom = dpi / 72.0
            max_dim = max(rect.width * zoom, rect.height * zoom, 1.0)
            if max_dim > 2400.0:
                zoom *= 2400.0 / max_dim
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            pix.save(output_path)
            return output_path, pix.width, pix.height

    # DXF 1:1 aspect-preserving wireframe rendering via ezdxf onto landscape 1600x1131 canvas
    width, height = 1600, 1131
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((20, 20, width - 20, height - 20), outline=(148, 163, 184), width=2)

    polylines = _extract_dxf_geometry_ezdxf(source_path)
    if not polylines:
        polylines = _extract_dxf_polylines_for_preview(source_path)

    if polylines:
        all_pts = [pt for poly in polylines for pt in poly]
        min_x = min(p[0] for p in all_pts)
        max_x = max(p[0] for p in all_pts)
        min_y = min(p[1] for p in all_pts)
        max_y = max(p[1] for p in all_pts)
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        margin = 80.0
        scale = min((width - 2 * margin) / span_x, (height - 2 * margin) / span_y)
        offset_x = (width - span_x * scale) * 0.5
        offset_y = (height - span_y * scale) * 0.5

        for poly in polylines:
            mapped = [
                (
                    offset_x + (x - min_x) * scale,
                    height - (offset_y + (y - min_y) * scale),
                )
                for x, y in poly
            ]
            if len(mapped) >= 2:
                draw.line(mapped, fill=(15, 41, 82), width=2)
    else:
        font = _load_font(22, bold=True)
        draw.text((80, 80), f"CAD Drawing Preview: {source_path.name}", fill=(30, 41, 59), font=font)

    canvas.save(output_path, format="PNG")
    return output_path, width, height


def _extract_dxf_geometry_ezdxf(dxf_path: Path) -> list[list[tuple[float, float]]]:
    """Extract 1:1 WCS polylines, lines, and circles from a DXF using `ezdxf`."""
    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception:  # noqa: BLE001
        return []

    msp = doc.modelspace()
    segments: list[list[tuple[float, float]]] = []
    for entity in msp:
        kind = entity.dxftype()
        if kind == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            if len(pts) >= 2:
                if entity.closed and pts[0] != pts[-1]:
                    pts.append(pts[0])
                segments.append(pts)
        elif kind == "POLYLINE":
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
            if len(pts) >= 2:
                if entity.is_closed and pts[0] != pts[-1]:
                    pts.append(pts[0])
                segments.append(pts)
        elif kind == "LINE":
            start = entity.dxf.start
            end = entity.dxf.end
            segments.append([(float(start.x), float(start.y)), (float(end.x), float(end.y))])
        elif kind == "CIRCLE":
            cx = float(entity.dxf.center.x)
            cy = float(entity.dxf.center.y)
            r = float(entity.dxf.radius)
            if r > 0:
                pts = [
                    (cx + r * math.cos(2 * math.pi * i / 32), cy + r * math.sin(2 * math.pi * i / 32))
                    for i in range(33)
                ]
                segments.append(pts)
    return segments


def _extract_dxf_polylines_for_preview(dxf_path: Path) -> list[list[tuple[float, float]]]:
    """Extract simple ASCII DXF LWPOLYLINE / LINE vertex sequences for preview rendering."""
    try:
        lines = dxf_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []

    polylines: list[list[tuple[float, float]]] = []
    idx = 0
    total = len(lines)
    while idx + 1 < total:
        code = lines[idx].strip()
        val = lines[idx + 1].strip()
        if code == "0" and val.upper() == "LWPOLYLINE":
            idx += 2
            pts: list[tuple[float, float]] = []
            cur_x: float | None = None
            is_closed = False
            while idx + 1 < total:
                c = lines[idx].strip()
                v = lines[idx + 1].strip()
                if c == "0":
                    break
                if c == "70":
                    try:
                        is_closed = bool(int(v) & 1)
                    except ValueError:
                        pass
                elif c == "10":
                    try:
                        cur_x = float(v)
                    except ValueError:
                        cur_x = None
                elif c == "20" and cur_x is not None:
                    try:
                        pts.append((cur_x, float(v)))
                    except ValueError:
                        pass
                    cur_x = None
                idx += 2
            if len(pts) >= 2:
                if is_closed and pts[0] != pts[-1]:
                    pts.append(pts[0])
                polylines.append(pts)
        else:
            idx += 2
    return polylines


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean TrueType font with deterministic fallback across Windows/Linux."""
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    for font_name in candidates:
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_arc_text(
    image: Image.Image,
    text: str,
    center: tuple[int, int],
    radius: float,
    start_angle_deg: float,
    end_angle_deg: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    color: tuple[int, int, int, int],
    bottom: bool = False,
) -> None:
    """Render curved rubber-seal text along a circular arc."""
    if not text:
        return
    step = (end_angle_deg - start_angle_deg) / max(len(text) - 1, 1)
    for idx, char in enumerate(text):
        angle_deg = start_angle_deg + idx * step
        angle_rad = math.radians(angle_deg)
        x = center[0] + radius * math.cos(angle_rad)
        y = center[1] + radius * math.sin(angle_rad)

        char_img = Image.new("RGBA", (44, 44), (0, 0, 0, 0))
        char_draw = ImageDraw.Draw(char_img)
        bbox = char_draw.textbbox((0, 0), char, font=font)
        cw = bbox[2] - bbox[0]
        ch = bbox[3] - bbox[1]
        char_draw.text(((44 - cw) / 2, (44 - ch) / 2 - bbox[1]), char, font=font, fill=color)

        rotation = -(angle_deg - 90) if bottom else -(angle_deg + 90)
        rotated = char_img.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)
        image.alpha_composite(
            rotated,
            (int(x - rotated.width / 2), int(y - rotated.height / 2)),
        )


def get_or_create_default_dwex_stamp_path() -> Path:
    """Generate and cache the built-in DWEX official seal & engineer signature PNG asset."""
    ASSETS_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    asset_path = ASSETS_STORAGE_DIR / "dwex_default_stamp.png"
    if asset_path.exists() and asset_path.stat().st_size > 0:
        return asset_path

    width, height = 640, 260
    img = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)

    seal_blue = (23, 55, 117, 235)
    seal_light = (23, 55, 117, 90)
    ink_dark = (18, 35, 74, 245)

    # Left: Circular DWEX Dubai Company Stamp
    cx, cy = 135, 130
    outer_r = 104
    inner_r = 95
    core_r = 62

    draw.ellipse((cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r), outline=seal_blue, width=4)
    draw.ellipse((cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r), outline=seal_blue, width=2)
    draw.ellipse((cx - core_r, cy - core_r, cx + core_r, cy + core_r), outline=seal_blue, width=2)

    arc_font = _load_font(13, bold=True)
    _draw_arc_text(
        img,
        "DEWATERING & SPECIALIZED EQUIP.",
        center=(cx, cy),
        radius=78,
        start_angle_deg=-162,
        end_angle_deg=-18,
        font=arc_font,
        color=seal_blue,
        bottom=False,
    )
    _draw_arc_text(
        img,
        "PO BOX 20634 • DUBAI, UAE",
        center=(cx, cy),
        radius=78,
        start_angle_deg=155,
        end_angle_deg=25,
        font=arc_font,
        color=seal_blue,
        bottom=True,
    )

    brand_font = _load_font(28, bold=True)
    sub_font = _load_font(12, bold=True)
    small_font = _load_font(11, bold=False)

    brand_box = draw.textbbox((0, 0), "DWEX", font=brand_font)
    draw.text(
        (cx - (brand_box[2] - brand_box[0]) / 2, cy - 26),
        "DWEX",
        font=brand_font,
        fill=seal_blue,
    )
    draw.line((cx - 46, cy + 8, cx + 46, cy + 8), fill=seal_light, width=2)
    est_box = draw.textbbox((0, 0), "ESTIMATION", font=sub_font)
    draw.text(
        (cx - (est_box[2] - est_box[0]) / 2, cy + 14),
        "ESTIMATION",
        font=sub_font,
        fill=seal_blue,
    )

    # Right: Authorized Geotechnical Engineer Signature Block
    sig_left = 272
    sig_right = 612
    draw.rounded_rectangle(
        (sig_left, 28, sig_right, 232),
        radius=8,
        outline=(23, 55, 117, 130),
        width=2,
        fill=(248, 250, 254, 210),
    )

    header_font = _load_font(13, bold=True)
    draw.text((sig_left + 16, 44), "AUTHORIZED SIGNATORY", font=header_font, fill=seal_blue)
    draw.line((sig_left + 16, 66, sig_right - 16, 66), fill=seal_light, width=1)

    # Vector-style cursive engineer signature stroke
    sig_points = [
        (sig_left + 32, 136),
        (sig_left + 58, 92),
        (sig_left + 74, 140),
        (sig_left + 102, 108),
        (sig_left + 124, 138),
        (sig_left + 158, 104),
        (sig_left + 188, 132),
        (sig_left + 225, 114),
        (sig_left + 266, 126),
        (sig_left + 306, 116),
    ]
    draw.line(sig_points, fill=ink_dark, width=3, joint="curve")
    draw.line(
        [(sig_left + 44, 148), (sig_left + 294, 140)],
        fill=ink_dark,
        width=2,
    )

    draw.line((sig_left + 16, 168, sig_right - 16, 168), fill=seal_light, width=1)
    draw.text(
        (sig_left + 16, 178),
        "Geotechnical & Estimation Department",
        font=sub_font,
        fill=ink_dark,
    )
    draw.text(
        (sig_left + 16, 198),
        "DWEX — Dubai, United Arab Emirates",
        font=small_font,
        fill=(71, 85, 105, 255),
    )

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    asset_path.write_bytes(buffer.getvalue())
    return asset_path

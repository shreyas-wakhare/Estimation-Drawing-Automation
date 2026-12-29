"""Automatic Zero-Mutation `.dwg` -> `.dxf` Converter Bridge & DXF Block (`INSERT`) Expander.

Provides two core CAD utilities for Trials 1 (`.dwg`) and 2 (`.dxf`):
1. `convert_dwg_to_working_dxf()`: Copies an immutable original `.dwg` (never modifying
   `documents/originals/`) into an isolated working folder and converts it to AutoCAD 2018
   ASCII `.dxf` using ODA File Converter (`ODAFileConverter.exe`), AutoCAD Core Console
   (`accoreconsole.exe`), or LibreDWG (`dwg2dxf`) whenever installed on the host. When no
   external converter binary is detected, returns a clear, actionable Stage 3 advisory.
2. `iter_expanded_dxf_entities()`: Safely traverses modelspace entities AND expands
   AutoCAD Block References (`INSERT`) via `virtual_entities()` + `attribs` (`ATTRIB`)
   up to `max_depth=3`, so excavation levels and footing polylines inside CAD blocks are
   never missed.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator
from uuid import uuid4

import ezdxf

from app.core.config import get_settings

DWG_CONVERTER_MISSING_WARNING = (
    "ODA File Converter / LibreDWG (dwg2dxf) was not detected on this Windows machine — "
    "your original .DWG is preserved untouched in documents/originals/. "
    "Install ODA File Converter (or set ODA_FILE_CONVERTER_PATH) for direct .DWG vector extraction, "
    "or export the drawing as ASCII .DXF and upload it directly."
)


@dataclass
class DwgConversionResult:
    """Outcome of automatic working `.dwg` -> `.dxf` conversion."""

    success: bool
    working_dxf_path: Path | None = None
    converter_engine: str = "NONE_DETECTED"
    warning_message: str | None = None


def find_oda_file_converter() -> Path | None:
    """Auto-detect ODA File Converter (`ODAFileConverter.exe`) via central config, PATH, or Windows install paths."""
    settings = get_settings()
    if settings.oda_file_converter_path and settings.oda_file_converter_path.is_file():
        return settings.oda_file_converter_path

    which_path = shutil.which("ODAFileConverter.exe") or shutil.which("ODAFileConverter")
    if which_path:
        return Path(which_path)

    search_roots = [
        Path("C:/Program Files/ODA"),
        Path("C:/Program Files (x86)/ODA"),
        Path("C:/ODA"),
    ]
    if settings.windows_local_appdata_dir is not None:
        search_roots.append(settings.windows_local_appdata_dir / "ODA")

    for root in search_roots:
        if not root.exists():
            continue
        matches = sorted(root.glob("**/ODAFileConverter.exe"), reverse=True)
        if matches:
            return matches[0]
        matches_unix = sorted(root.glob("**/ODAFileConverter"), reverse=True)
        if matches_unix:
            return matches_unix[0]
    return None


def find_accoreconsole() -> Path | None:
    """Auto-detect AutoCAD Core Console (`accoreconsole.exe`) if installed."""
    settings = get_settings()
    if settings.accoreconsole_path and settings.accoreconsole_path.is_file():
        return settings.accoreconsole_path

    which_path = shutil.which("accoreconsole.exe") or shutil.which("accoreconsole")
    if which_path:
        return Path(which_path)

    autodesk_dir = Path("C:/Program Files/Autodesk")
    if autodesk_dir.exists():
        matches = sorted(autodesk_dir.glob("AutoCAD */accoreconsole.exe"), reverse=True)
        if matches:
            return matches[0]
    return None


def find_libredwg_converter() -> Path | None:
    """Auto-detect LibreDWG `dwg2dxf` binary via central config or PATH."""
    settings = get_settings()
    if settings.libredwg_dwg2dxf_path and settings.libredwg_dwg2dxf_path.is_file():
        return settings.libredwg_dwg2dxf_path

    which_path = shutil.which("dwg2dxf.exe") or shutil.which("dwg2dxf")
    if which_path:
        return Path(which_path)
    return None


def _resolve_working_converted_dir(original_dwg_path: Path, working_dir: Path | None) -> Path:
    """Determine isolated working directory without ever writing inside `documents/originals/`."""
    if working_dir is not None:
        working_dir.mkdir(parents=True, exist_ok=True)
        return working_dir
    if original_dwg_path.parent.name.lower() == "originals":
        target = original_dwg_path.parent.parent / "working_converted"
    else:
        target = original_dwg_path.parent / "working_converted"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _is_readable_dxf(dxf_path: Path) -> bool:
    """Verify the converted working `.dxf` parses cleanly via `ezdxf` and has entities."""
    if not dxf_path.exists() or dxf_path.stat().st_size == 0:
        return False
    try:
        doc = ezdxf.readfile(str(dxf_path))
        return len(doc.modelspace()) > 0
    except Exception:  # noqa: BLE001
        return False


def _run_oda_conversion(oda_bin: Path, in_dir: Path, out_dir: Path, stem: str) -> Path | None:
    try:
        completed = subprocess.run(
            [
                str(oda_bin),
                str(in_dir),
                str(out_dir),
                "ACAD2018",
                "DXF",
                "0",  # non-recursive
                "1",  # audit enabled
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
        out_dxf = out_dir / f"{stem}.dxf"
        if completed.returncode == 0 and _is_readable_dxf(out_dxf):
            return out_dxf
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _run_accore_conversion(accore_bin: Path, isolated_dwg: Path, out_dir: Path) -> Path | None:
    out_dxf = out_dir / f"{isolated_dwg.stem}.dxf"
    script_path = out_dir / "export_working.scr"
    script_content = (
        f"_FILEDIA\n0\n"
        f'_DXFOUT\n"{out_dxf.as_posix()}"\n_V\n2018\n16\n'
        f"_QUIT\n_N\n"
    )
    try:
        script_path.write_text(script_content, encoding="ascii")
        completed = subprocess.run(
            [str(accore_bin), "/i", str(isolated_dwg), "/s", str(script_path)],
            capture_output=True,
            timeout=90,
            check=False,
        )
        if completed.returncode == 0 and _is_readable_dxf(out_dxf):
            return out_dxf
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _run_libredwg_conversion(dwg2dxf_bin: Path, isolated_dwg: Path, out_dir: Path) -> Path | None:
    out_dxf = out_dir / f"{isolated_dwg.stem}.dxf"
    try:
        completed = subprocess.run(
            [str(dwg2dxf_bin), "-o", str(out_dxf), str(isolated_dwg)],
            capture_output=True,
            timeout=90,
            check=False,
        )
        if completed.returncode == 0 and _is_readable_dxf(out_dxf):
            return out_dxf
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def convert_dwg_to_working_dxf(
    original_dwg_path: Path,
    working_dir: Path | None = None,
) -> DwgConversionResult:
    """Convert an immutable `.dwg` into an isolated AutoCAD 2018 ASCII `.dxf` working copy.

    Never alters `original_dwg_path`. Reuses an already-converted valid `.dxf` in `working_dir`
    if present; otherwise invokes ODA File Converter, AutoCAD Core Console, or LibreDWG.
    """
    if not original_dwg_path.exists():
        return DwgConversionResult(
            success=False,
            warning_message=f"DWG file not found: {original_dwg_path.name}",
        )

    if original_dwg_path.suffix.lower() == ".dxf":
        return DwgConversionResult(
            success=True,
            working_dxf_path=original_dwg_path,
            converter_engine="NATIVE_DXF",
        )

    target_dir = _resolve_working_converted_dir(original_dwg_path, working_dir)
    # Reuse any previously converted lossless DXF in working_converted/
    for cached_name in (
        f"{original_dwg_path.stem}_lossless.dxf",
        f"{original_dwg_path.stem}_working.dxf",
        f"{original_dwg_path.stem}.dxf",
    ):
        cached_path = target_dir / cached_name
        if _is_readable_dxf(cached_path):
            return DwgConversionResult(
                success=True,
                working_dxf_path=cached_path,
                converter_engine="CACHED_WORKING_DXF",
            )

    oda_bin = find_oda_file_converter()
    accore_bin = find_accoreconsole()
    libredwg_bin = find_libredwg_converter()

    if oda_bin is None and accore_bin is None and libredwg_bin is None:
        return DwgConversionResult(
            success=False,
            working_dxf_path=None,
            converter_engine="NONE_DETECTED",
            warning_message=DWG_CONVERTER_MISSING_WARNING,
        )

    # Isolate a fresh copy of the original .dwg in a clean system temp directory (free of spaces or
    # parentheses that can trip AutoCAD Core Console scripts) so originals/ is never touched.
    job_dir = Path(tempfile.mkdtemp(prefix="dwex_dwg_"))
    in_dir = job_dir / "in"
    out_dir = job_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    isolated_copy = in_dir / "source.dwg"

    try:
        shutil.copy2(original_dwg_path, isolated_copy)
        converted_dxf: Path | None = None
        engine_used = "NONE_DETECTED"

        # Priority 1: ODA File Converter (ACAD2018 ASCII DXF, 1:1 WCS)
        if oda_bin is not None:
            converted_dxf = _run_oda_conversion(oda_bin, in_dir, out_dir, isolated_copy.stem)
            if converted_dxf is not None:
                engine_used = "ODA_LOSSLESS_DXF"

        # Priority 2: AutoCAD Core Console
        if converted_dxf is None and accore_bin is not None:
            converted_dxf = _run_accore_conversion(accore_bin, isolated_copy, out_dir)
            if converted_dxf is not None:
                engine_used = "AUTOCAD_CORE_LOSSLESS_DXF"

        # Priority 3: LibreDWG (dwg2dxf)
        if converted_dxf is None and libredwg_bin is not None:
            converted_dxf = _run_libredwg_conversion(libredwg_bin, isolated_copy, out_dir)
            if converted_dxf is not None:
                engine_used = "LIBREDWG_DXF"

        if converted_dxf is not None:
            final_dxf = target_dir / f"{original_dwg_path.stem}_working.dxf"
            shutil.copy2(converted_dxf, final_dxf)
            return DwgConversionResult(
                success=True,
                working_dxf_path=final_dxf,
                converter_engine=engine_used,
            )

        return DwgConversionResult(
            success=False,
            working_dxf_path=None,
            converter_engine="CONVERSION_FAILED",
            warning_message=(
                "External CAD converter was detected but could not convert this .DWG file to ASCII .DXF — "
                "your original .DWG remains untouched in documents/originals/. "
                "Please export the drawing as AutoCAD 2018 ASCII .DXF and upload it directly."
            ),
        )
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


def iter_expanded_dxf_entities(
    entities: Iterable[Any],
    *,
    max_depth: int = 3,
    max_entities: int = 60_000,
) -> Iterator[Any]:
    """Yield top-level DXF entities plus expanded `INSERT` block `virtual_entities()` and `ATTRIB`s.

    Guarded with `try/except`, `max_depth`, and `max_entities` so malformed CAD blocks or
    recursive/heavy hatch blocks never crash or stall extraction.
    """
    emitted = 0

    def _walk(items: Iterable[Any], depth: int) -> Iterator[Any]:
        nonlocal emitted
        for entity in items:
            if emitted >= max_entities:
                return
            try:
                kind = entity.dxftype()
            except Exception:  # noqa: BLE001
                continue

            if kind == "INSERT":
                # 1. Yield block ATTRIB entities (exact WCS positions)
                try:
                    for attrib in entity.attribs:
                        if emitted >= max_entities:
                            return
                        emitted += 1
                        yield attrib
                except Exception:  # noqa: BLE001
                    pass

                # 2. Expand block geometry & text into exact 1:1 WCS via virtual_entities()
                if depth < max_depth:
                    try:
                        virtuals = list(entity.virtual_entities())
                    except Exception:  # noqa: BLE001
                        virtuals = []
                    yield from _walk(virtuals, depth + 1)
            else:
                emitted += 1
                yield entity

    yield from _walk(entities, 0)

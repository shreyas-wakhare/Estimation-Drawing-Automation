"""High-contrast engineering hex color palette for DWEX excavation level overlays.

Colors are selected for strong visual separation over monochrome CAD linework,
readable transparency blending on Stage 4 plots, and print contrast in Stage 5 PDFs.
"""

from __future__ import annotations

ENGINEERING_PALETTE: tuple[str, ...] = (
    "#2563EB",  # Level 01: Royal Blue
    "#059669",  # Level 02: Emerald Green
    "#D97706",  # Level 03: Amber Gold
    "#DC2626",  # Level 04: Crimson Red
    "#7C3AED",  # Level 05: Vivid Violet
    "#0891B2",  # Level 06: Cyan Teal
    "#DB2777",  # Level 07: Magenta Rose
    "#4F46E5",  # Level 08: Indigo
    "#65A30D",  # Level 09: Lime Olive
    "#EA580C",  # Level 10: Deep Orange
    "#0D9488",  # Level 11: Dark Teal
    "#9333EA",  # Level 12: Bright Purple
    "#B91C1C",  # Level 13: Brick Red
    "#0284C7",  # Level 14: Cerulean Sky
    "#CA8A04",  # Level 15: Ochre Yellow
    "#BE185D",  # Level 16: Deep Raspberry
    "#15803D",  # Level 17: Forest Green
    "#1D4ED8",  # Level 18: Cobalt Navy
    "#7E22CE",  # Level 19: Royal Plum
    "#C2410C",  # Level 20: Rust Terracotta
    "#0F766E",  # Level 21: Pine Teal
    "#A21CAF",  # Level 22: Fuchsia Plum
    "#4D7C0F",  # Level 23: Moss Green
    "#0369A1",  # Level 24: Ocean Steel
)


def assign_level_color(index: int, used_colors: set[str] | None = None) -> str:
    """Return a high-contrast hex color for a zero-based excavation level index."""
    palette_len = len(ENGINEERING_PALETTE)
    if used_colors:
        for offset in range(palette_len):
            candidate = ENGINEERING_PALETTE[(index + offset) % palette_len]
            if candidate.upper() not in used_colors:
                return candidate
    return ENGINEERING_PALETTE[index % palette_len]

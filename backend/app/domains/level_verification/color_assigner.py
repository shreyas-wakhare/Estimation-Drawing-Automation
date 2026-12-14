"""High-contrast engineering hex color palette for DWEX excavation level overlays.

Colors are selected for strong visual separation over monochrome CAD linework,
readable transparency blending on Stage 4 plots, and print contrast in Stage 5 PDFs.
"""

from __future__ import annotations

ENGINEERING_PALETTE: tuple[str, ...] = (
    "#2563EB",  # Level 01: Royal Cobalt Blue
    "#16A34A",  # Level 02: Deep Emerald Green
    "#C2410C",  # Level 03: Terracotta Burnt Orange
    "#7C3AED",  # Level 04: Royal Purple
    "#0D9488",  # Level 05: Deep Teal
    "#DC2626",  # Level 06: Crimson Red
    "#EAB308",  # Level 07: Amber Gold
    "#1D4ED8",  # Level 08: Navy Indigo
    "#DB2777",  # Level 09: Vivid Magenta
    "#4D7C0F",  # Level 10: Forest Olive
    "#991B1B",  # Level 11: Brick Maroon
    "#0284C7",  # Level 12: Cyan Blue
    "#B45309",  # Level 13: Warm Ochre
    "#9333EA",  # Level 14: Plum Violet
    "#15803D",  # Level 15: Pine Forest Green
    "#BE123C",  # Level 16: Rose Carmine
    "#4338CA",  # Level 17: Slate Indigo
    "#EA580C",  # Level 18: Vivid Tangelo Orange
    "#0F766E",  # Level 19: Petrol Dark Teal
    "#A21CAF",  # Level 20: Deep Fuchsia
    "#854D0E",  # Level 21: Bronze Sienna
    "#1E40AF",  # Level 22: Deep Sapphire Navy
    "#65A30D",  # Level 23: Chartreuse Olive
    "#701A75",  # Level 24: Imperial Burgundy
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

"""Visual Fill, Color & Hatch Pattern Signature Extractor and Matcher (Condition 1.2).

100% deterministic, offline OpenCV + NumPy descriptor capable of distinguishing and matching:
- Solid fills across saturated, dark, neutral-gray, and light-pastel colors (CIE Lab),
- Colored vs. monochrome hatches and textured fills,
- Directional hatches (`0°`, `90°`, `+45°`, `-45°`, arbitrary angles) via 12-bin gradient
  and 2D FFT angular orientation spectra,
- Single-direction stripes vs. cross-hatch vs. orthogonal grids vs. dots/stipples,
- Dense vs. sparse pattern spacing via native-scale 2D FFT radial power spectrum,
- Solid fill vs. hatched fill of the exact same base color.

Includes border erosion, nested-child hole exclusion, and multi-tile median aggregation so
crossing CAD gridlines, deepwell icons, or text callouts inside a polygon do not corrupt its
fill signature.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.schemas.canonical import ConfidenceLevel

logger = logging.getLogger(__name__)

# Matching thresholds (calibrated on CIE Lab perceptual delta-E & normalized spectral cosine)
MIN_MATCH_SCORE = 0.52
HIGH_CONFIDENCE_SCORE = 0.78
HIGH_CONFIDENCE_MARGIN = 0.08
MEDIUM_CONFIDENCE_SCORE = 0.62
MEDIUM_CONFIDENCE_MARGIN = 0.04
BLANK_WHITE_INK_THRESHOLD = 0.045

_NUM_ORI_BINS = 12
_NUM_RADIAL_BINS = 8
_FFT_SIZE = 64


@dataclass(frozen=True)
class FillPatternSignature:
    """Compact, deterministic visual signature of a legend swatch or plot polygon interior."""

    is_blank_white: bool
    is_solid: bool
    is_chromatic: bool
    ink_ratio: float
    fill_uniformity: float
    edge_density: float
    dot_score: float
    hole_ratio: float
    dominant_lab: tuple[float, float, float]   # OpenCV Lab scale: L in [0,255], a/b in [0,255] (128=neutral)
    dominant_bgr: tuple[int, int, int]
    dominant_hex: str
    ink_chroma: float                          # Euclidean distance in (a-128, b-128)
    ori_hist: tuple[float, ...]                # 12-bin L1-normalized gradient orientation histogram
    fft_angular: tuple[float, ...]             # 12-bin L1-normalized 2D FFT angular power spectrum
    fft_radial: tuple[float, ...]              # 8-bin L1-normalized 2D FFT radial frequency spectrum
    lab_hist: tuple[float, ...]                # Compact 6x6x6 L1-normalized CIE Lab color histogram
    sample_pixel_count: int


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = (
        max(0, min(255, int(bgr[0]))),
        max(0, min(255, int(bgr[1]))),
        max(0, min(255, int(bgr[2]))),
    )
    return f"#{r:02X}{g:02X}{b:02X}"


def _lab_delta_e(lab_a: tuple[float, float, float], lab_b: tuple[float, float, float]) -> float:
    """Compute perceptual CIE76 Delta-E from OpenCV 8-bit Lab tuples `(L_cv, a_cv, b_cv)`.

    OpenCV scales CIE L* [0..100] -> [0..255] (* 2.55) and a*, b* [-128..127] -> [0..255] (+ 128).
    """
    dl = (lab_a[0] - lab_b[0]) / 2.55
    da = lab_a[1] - lab_b[1]
    db = lab_a[2] - lab_b[2]
    return math.sqrt(dl * dl + da * da + db * db)


def _cosine_similarity(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _hist_intersection(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    return float(np.clip(np.sum(np.minimum(a, b)), 0.0, 1.0))


def _empty_signature(sample_count: int = 0) -> FillPatternSignature:
    return FillPatternSignature(
        is_blank_white=True,
        is_solid=False,
        is_chromatic=False,
        ink_ratio=0.0,
        fill_uniformity=1.0,
        edge_density=0.0,
        dot_score=0.0,
        hole_ratio=0.0,
        dominant_lab=(255.0, 128.0, 128.0),
        dominant_bgr=(255, 255, 255),
        dominant_hex="#FFFFFF",
        ink_chroma=0.0,
        ori_hist=tuple(0.0 for _ in range(_NUM_ORI_BINS)),
        fft_angular=tuple(0.0 for _ in range(_NUM_ORI_BINS)),
        fft_radial=tuple(0.0 for _ in range(_NUM_RADIAL_BINS)),
        lab_hist=tuple(0.0 for _ in range(216)),
        sample_pixel_count=sample_count,
    )


def _compute_fft_descriptors(
    gray_patches: list[np.ndarray],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute scale-preserving 12-bin angular & 8-bin radial 2D FFT power spectra."""
    if not gray_patches:
        return (
            tuple(0.0 for _ in range(_NUM_ORI_BINS)),
            tuple(0.0 for _ in range(_NUM_RADIAL_BINS)),
        )

    size = _FFT_SIZE
    half = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    dy = (yy - half).astype(np.float32)
    dx = (xx - half).astype(np.float32)
    radius = np.hypot(dx, dy)
    # Frequency angles in [0, 180)
    angles_deg = (np.degrees(np.arctan2(dy, dx)) % 180.0).astype(np.float32)

    valid_ring = (radius >= 2.0) & (radius <= half - 1.0)
    # Logarithmic radial bin edges spanning [2.0, half-1.0] pixels/cycle
    radial_edges = np.geomspace(2.0, float(half), _NUM_RADIAL_BINS + 1)

    ang_acc = np.zeros(_NUM_ORI_BINS, dtype=np.float64)
    rad_acc = np.zeros(_NUM_RADIAL_BINS, dtype=np.float64)
    valid_patches = 0

    for patch in gray_patches:
        ph, pw = patch.shape[:2]
        if ph < 8 or pw < 8:
            continue
        p = patch.astype(np.float32)
        if ph > size or pw > size:
            y0 = max(0, (ph - size) // 2)
            x0 = max(0, (pw - size) // 2)
            p = p[y0 : y0 + min(ph, size), x0 : x0 + min(pw, size)]
            ph, pw = p.shape[:2]

        std_p = float(np.std(p))
        if std_p < 2.0:
            continue

        # Zero-mean with 2D Hann window placed cleanly inside `size x size` at native 1:1 pixel scale
        p_norm = (p - float(np.mean(p))) / max(std_p, 1e-4)
        win = np.outer(np.hanning(ph), np.hanning(pw)).astype(np.float32)
        buf = np.zeros((size, size), dtype=np.float32)
        oy = (size - ph) // 2
        ox = (size - pw) // 2
        buf[oy : oy + ph, ox : ox + pw] = p_norm * win

        mag = np.abs(np.fft.fftshift(np.fft.fft2(buf))) ** 2
        mag[~valid_ring] = 0.0
        total_power = float(np.sum(mag))
        if total_power <= 1e-6:
            continue

        # Angular histogram (12 bins across [0, 180))
        ang_bins = np.clip((angles_deg / (180.0 / _NUM_ORI_BINS)).astype(np.int32), 0, _NUM_ORI_BINS - 1)
        patch_ang = np.bincount(ang_bins[valid_ring], weights=mag[valid_ring], minlength=_NUM_ORI_BINS)
        patch_ang /= max(float(np.sum(patch_ang)), 1e-8)

        # Radial spatial-frequency histogram (8 log rings)
        patch_rad = np.zeros(_NUM_RADIAL_BINS, dtype=np.float64)
        for rb in range(_NUM_RADIAL_BINS):
            rmask = (radius >= radial_edges[rb]) & (radius < radial_edges[rb + 1])
            patch_rad[rb] = float(np.sum(mag[rmask]))
        patch_rad /= max(float(np.sum(patch_rad)), 1e-8)

        ang_acc += patch_ang
        rad_acc += patch_rad
        valid_patches += 1

    if valid_patches == 0:
        return (
            tuple(0.0 for _ in range(_NUM_ORI_BINS)),
            tuple(0.0 for _ in range(_NUM_RADIAL_BINS)),
        )

    ang_acc /= valid_patches
    rad_acc /= valid_patches
    return tuple(float(v) for v in ang_acc), tuple(float(v) for v in rad_acc)


def _compute_dot_and_hole_scores(
    ink_mask_u8: np.ndarray,
    interior_mask_u8: np.ndarray,
) -> tuple[float, float]:
    """Quantify stipple/dot compactness (`dot_score`) and enclosed grid/cross-hatch cells (`hole_ratio`)."""
    interior_px = int(np.count_nonzero(interior_mask_u8))
    if interior_px < 40:
        return 0.0, 0.0

    masked_ink = cv2.bitwise_and(ink_mask_u8, interior_mask_u8)
    ink_px = int(np.count_nonzero(masked_ink))
    if ink_px < 12:
        return 0.0, 0.0

    # 1. Dot/stipple score from small compact foreground components
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(masked_ink, connectivity=8)
    dot_px = 0
    dot_count = 0
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 2 or area > 140:
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        fill_rect = area / max(float(w * h), 1.0)
        if aspect <= 1.85 and fill_rect >= 0.45:
            dot_px += area
            dot_count += 1
    dot_score = float(min(1.0, dot_px / max(float(ink_px), 1.0))) if dot_count >= 3 else 0.0

    # 2. Enclosed white cell ratio (cross-hatch / brick / grid patterns enclose many small white cells)
    inv_white = cv2.bitwise_and(cv2.bitwise_not(masked_ink), interior_mask_u8)
    w_labels, _wlbl, wstats, _wcent = cv2.connectedComponentsWithStats(inv_white, connectivity=4)
    img_h, img_w = interior_mask_u8.shape[:2]
    enclosed_cells = 0
    enclosed_px = 0
    for lbl in range(1, w_labels):
        x = int(wstats[lbl, cv2.CC_STAT_LEFT])
        y = int(wstats[lbl, cv2.CC_STAT_TOP])
        w = int(wstats[lbl, cv2.CC_STAT_WIDTH])
        h = int(wstats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(wstats[lbl, cv2.CC_STAT_AREA])
        # Skip components touching the crop border or huge open areas
        if x <= 1 or y <= 1 or (x + w) >= img_w - 1 or (y + h) >= img_h - 1:
            continue
        if 6 <= area <= interior_px * 0.15:
            enclosed_cells += 1
            enclosed_px += area
    hole_ratio = (
        float(min(1.0, enclosed_px / max(float(interior_px), 1.0)))
        if enclosed_cells >= 2
        else 0.0
    )
    return dot_score, hole_ratio


def _extract_clean_interior_patches(
    gray: np.ndarray,
    interior_mask: np.ndarray,
    max_patches: int = 9,
) -> list[np.ndarray]:
    """Sample up to `max_patches` clean square interior patches fully inside `interior_mask`."""
    ys, xs = np.nonzero(interior_mask)
    if ys.size < 36:
        return []
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0

    # Small swatch / narrow polygon: return the bounding interior crop directly
    if bh <= _FFT_SIZE + 8 or bw <= _FFT_SIZE + 8:
        return [gray[y0:y1, x0:x1]]

    # Use distance transform to find well-centered interior windows (avoids polygon boundaries)
    dist = cv2.distanceTransform(interior_mask, cv2.DIST_L2, 3)
    max_d = float(dist.max())
    half_win = min(_FFT_SIZE // 2, max(10, int(max_d * 0.85)))
    if half_win < 8:
        return [gray[y0:y1, x0:x1]]

    # Sample a regular grid of candidate patch centers whose distance-to-border >= half_win * 0.75
    step = max(half_win, min(bh, bw) // 3)
    candidates: list[tuple[float, int, int]] = []
    for cy in range(y0 + half_win, y1 - half_win + 1, step):
        for cx in range(x0 + half_win, x1 - half_win + 1, step):
            d_val = float(dist[cy, cx])
            if d_val >= half_win * 0.72:
                candidates.append((d_val, cy, cx))

    if not candidates:
        max_idx = int(np.argmax(dist))
        cy, cx = divmod(max_idx, interior_mask.shape[1])
        r = max(8, min(half_win, cy, cx, gray.shape[0] - 1 - cy, gray.shape[1] - 1 - cx))
        return [gray[cy - r : cy + r, cx - r : cx + r]]

    candidates.sort(key=lambda item: item[0], reverse=True)
    patches: list[np.ndarray] = []
    for _d, cy, cx in candidates[:max_patches]:
        py0 = max(0, cy - half_win)
        py1 = min(gray.shape[0], cy + half_win)
        px0 = max(0, cx - half_win)
        px1 = min(gray.shape[1], cx + half_win)
        patches.append(gray[py0:py1, px0:px1])
    return patches


def extract_fill_signature_from_masked_region(
    bgr_image: np.ndarray,
    interior_mask: np.ndarray,
) -> FillPatternSignature:
    """Compute a complete `FillPatternSignature` over `interior_mask > 0` in `bgr_image`."""
    if bgr_image is None or bgr_image.size == 0 or interior_mask is None:
        return _empty_signature(0)

    mask_bool = interior_mask > 0
    sample_count = int(np.count_nonzero(mask_bool))
    if sample_count < 24:
        return _empty_signature(sample_count)

    # Crop tightly around the mask bbox for fast local OpenCV ops
    ys, xs = np.nonzero(mask_bool)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_bgr = bgr_image[y0:y1, x0:x1]
    sub_mask_u8 = (mask_bool[y0:y1, x0:x1]).astype(np.uint8) * 255
    sub_mask = sub_mask_u8 > 0

    sub_lab = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB)
    sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)

    lab_pixels = sub_lab[sub_mask].astype(np.float32)
    bgr_pixels = sub_bgr[sub_mask].astype(np.float32)

    l_ch = lab_pixels[:, 0]
    a_ch = lab_pixels[:, 1]
    b_ch = lab_pixels[:, 2]
    chroma = np.hypot(a_ch - 128.0, b_ch - 128.0)

    # Non-white foreground pixels: anything darker than pure white paper OR carrying real color chroma
    non_white = (l_ch < 242.0) | (chroma > 10.0)
    ink_ratio = float(np.mean(non_white))
    if ink_ratio < BLANK_WHITE_INK_THRESHOLD:
        return _empty_signature(sample_count)

    # Dominant fill color: prefer chromatic fill pixels when chromatic ink is substantial
    # (prevents thin black crossing CAD gridlines or text strokes from shifting a colored slab!)
    chromatic_ink = non_white & (chroma > 12.0)
    chroma_frac = float(np.mean(chromatic_ink))
    if chroma_frac >= max(0.03, ink_ratio * 0.25):
        ref_lab_px = lab_pixels[chromatic_ink]
        ref_bgr_px = bgr_pixels[chromatic_ink]
        is_chromatic = True
    else:
        ref_lab_px = lab_pixels[non_white]
        ref_bgr_px = bgr_pixels[non_white]
        is_chromatic = False

    dom_l = float(np.median(ref_lab_px[:, 0]))
    dom_a = float(np.median(ref_lab_px[:, 1]))
    dom_b = float(np.median(ref_lab_px[:, 2]))
    dominant_lab = (dom_l, dom_a, dom_b)
    ink_chroma = float(math.hypot(dom_a - 128.0, dom_b - 128.0))
    if ink_chroma < 10.0:
        is_chromatic = False

    dom_bgr = (
        int(round(float(np.median(ref_bgr_px[:, 0])))),
        int(round(float(np.median(ref_bgr_px[:, 1])))),
        int(round(float(np.median(ref_bgr_px[:, 2])))),
    )
    dominant_hex = _bgr_to_hex(dom_bgr)

    # Fill uniformity: fraction of ALL interior pixels perceptually close (Delta-E <= 18) to dominant color
    dl_all = (l_ch - dom_l) / 2.55
    da_all = a_ch - dom_a
    db_all = b_ch - dom_b
    de_all = np.sqrt(dl_all * dl_all + da_all * da_all + db_all * db_all)
    fill_uniformity = float(np.mean(de_all <= 18.0))

    # Compact 6x6x6 CIE Lab histogram over interior pixels
    h_l = np.clip((l_ch / 256.0 * 6.0).astype(np.int32), 0, 5)
    h_a = np.clip(((a_ch - 64.0) / 128.0 * 6.0).astype(np.int32), 0, 5)
    h_b = np.clip(((b_ch - 64.0) / 128.0 * 6.0).astype(np.int32), 0, 5)
    flat_bins = h_l * 36 + h_a * 6 + h_b
    lab_hist_arr = np.bincount(flat_bins, minlength=216).astype(np.float64)
    lab_hist_arr /= max(float(np.sum(lab_hist_arr)), 1.0)

    # Gradient orientation histogram (12 bins across 0..180 deg) on strictly interior pixels
    # Erode 1px so boundary transitions at the mask edge never leak into Sobel gradients
    inner_edge_mask_u8 = cv2.erode(sub_mask_u8, np.ones((3, 3), np.uint8), iterations=1)
    if int(np.count_nonzero(inner_edge_mask_u8)) < 16:
        inner_edge_mask_u8 = sub_mask_u8
    inner_edge_mask = inner_edge_mask_u8 > 0

    gx = cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sub_gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    gang = (np.degrees(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    gmag_in = gmag[inner_edge_mask]
    gang_in = gang[inner_edge_mask]
    strong_edges = gmag_in > 24.0
    edge_density = float(np.mean(strong_edges)) if gmag_in.size > 0 else 0.0

    ori_arr = np.zeros(_NUM_ORI_BINS, dtype=np.float64)
    if np.any(strong_edges):
        bins = np.clip((gang_in[strong_edges] / (180.0 / _NUM_ORI_BINS)).astype(np.int32), 0, _NUM_ORI_BINS - 1)
        ori_arr = np.bincount(bins, weights=gmag_in[strong_edges], minlength=_NUM_ORI_BINS).astype(np.float64)
        ori_arr /= max(float(np.sum(ori_arr)), 1e-8)

    # Solid vs patterned classification (calibrated so solid polygons with thin crossing CAD lines
    # stay solid while hatched fills over tinted backgrounds have edge_density >= 0.22)
    is_solid = (ink_ratio >= 0.72) and (fill_uniformity >= 0.72) and (edge_density < 0.22)

    # Multi-patch native-scale 2D FFT angular + radial spectra
    patches = _extract_clean_interior_patches(sub_gray, sub_mask_u8, max_patches=9)
    fft_angular, fft_radial = _compute_fft_descriptors(patches)

    # Dot/stipple & enclosed-cell metrics on non-white ink mask
    sub_l = sub_lab[:, :, 0].astype(np.float32)
    sub_ch = np.hypot(sub_lab[:, :, 1].astype(np.float32) - 128.0, sub_lab[:, :, 2].astype(np.float32) - 128.0)
    ink_mask_2d = (((sub_l < 242.0) | (sub_ch > 10.0)) & sub_mask).astype(np.uint8) * 255
    dot_score, hole_ratio = _compute_dot_and_hole_scores(ink_mask_2d, sub_mask_u8)

    return FillPatternSignature(
        is_blank_white=False,
        is_solid=is_solid,
        is_chromatic=is_chromatic,
        ink_ratio=round(ink_ratio, 4),
        fill_uniformity=round(fill_uniformity, 4),
        edge_density=round(edge_density, 4),
        dot_score=round(dot_score, 4),
        hole_ratio=round(hole_ratio, 4),
        dominant_lab=dominant_lab,
        dominant_bgr=dom_bgr,
        dominant_hex=dominant_hex,
        ink_chroma=round(ink_chroma, 2),
        ori_hist=tuple(float(v) for v in ori_arr),
        fft_angular=fft_angular,
        fft_radial=fft_radial,
        lab_hist=tuple(float(v) for v in lab_hist_arr),
        sample_pixel_count=sample_count,
    )


def extract_swatch_signature(
    swatch_bgr: np.ndarray,
    border_trim_ratio: float = 0.14,
    scale_to_plot_factor: float = 1.0,
) -> FillPatternSignature:
    """Extract a clean `FillPatternSignature` from a cropped legend swatch rectangle.

    Trims the outer `14%` frame border (minimum `2px`) so black box outlines never contaminate
    swatch colors or hatch orientations, and optionally rescales to match the plot's exact
    pixels-per-sheet-unit scale so hatch frequencies align 1:1.
    """
    if swatch_bgr is None or swatch_bgr.size == 0:
        return _empty_signature(0)

    sh, sw = swatch_bgr.shape[:2]
    if sh < 8 or sw < 8:
        return _empty_signature(0)

    trim_y = max(2, min(sh // 4, int(round(sh * border_trim_ratio))))
    trim_x = max(2, min(sw // 4, int(round(sw * border_trim_ratio))))
    inner = swatch_bgr[trim_y : sh - trim_y, trim_x : sw - trim_x]
    if inner.size == 0 or inner.shape[0] < 4 or inner.shape[1] < 4:
        inner = swatch_bgr

    # Scale swatch to match plot pixels-per-sheet-unit for exact hatch frequency parity
    if abs(scale_to_plot_factor - 1.0) > 0.06 and 0.25 <= scale_to_plot_factor <= 4.0:
        interp = cv2.INTER_CUBIC if scale_to_plot_factor > 1.0 else cv2.INTER_AREA
        inner = cv2.resize(
            inner,
            None,
            fx=scale_to_plot_factor,
            fy=scale_to_plot_factor,
            interpolation=interp,
        )

    mask = np.full(inner.shape[:2], 255, dtype=np.uint8)
    return extract_fill_signature_from_masked_region(inner, mask)


def compute_pattern_similarity(
    poly_sig: FillPatternSignature,
    swatch_sig: FillPatternSignature,
) -> tuple[float, dict[str, float]]:
    """Compare a plot polygon's fill signature against a legend swatch signature.

    Returns:
        `(overall_score in [0.0, 1.0], component_breakdown)`
    """
    if poly_sig.is_blank_white or swatch_sig.is_blank_white:
        return 0.0, {"reason": 0.0}

    # 1. Perceptual Lab color similarity (calibrated smooth exponential decay on CIE76 Delta-E)
    de = _lab_delta_e(poly_sig.dominant_lab, swatch_sig.dominant_lab)
    color_sim = math.exp(-(de / 22.0) ** 1.65)
    # Penalize mismatch between clearly chromatic fill vs neutral achromatic gray/black
    if poly_sig.is_chromatic != swatch_sig.is_chromatic:
        chroma_gap = abs(poly_sig.ink_chroma - swatch_sig.ink_chroma)
        if chroma_gap > 14.0:
            color_sim *= 0.45

    # 2. Lab histogram intersection
    hist_sim = _hist_intersection(poly_sig.lab_hist, swatch_sig.lab_hist)

    # 3. Orientation similarity (best of gradient histogram cosine & 2D FFT angular cosine, blended)
    ori_grad_sim = _cosine_similarity(poly_sig.ori_hist, swatch_sig.ori_hist)
    ori_fft_sim = _cosine_similarity(poly_sig.fft_angular, swatch_sig.fft_angular)
    if sum(poly_sig.fft_angular) > 0.5 and sum(swatch_sig.fft_angular) > 0.5:
        ori_sim = 0.65 * ori_grad_sim + 0.35 * ori_fft_sim
    else:
        ori_sim = ori_grad_sim

    # 4. Spatial frequency & fill-density / texture structure similarity
    freq_sim = _cosine_similarity(poly_sig.fft_radial, swatch_sig.fft_radial)
    ink_sim = max(0.0, 1.0 - abs(poly_sig.ink_ratio - swatch_sig.ink_ratio) * 2.2)
    edge_sim = max(0.0, 1.0 - abs(poly_sig.edge_density - swatch_sig.edge_density) * 2.5)
    dot_sim = max(0.0, 1.0 - abs(poly_sig.dot_score - swatch_sig.dot_score) * 1.6)
    hole_sim = max(0.0, 1.0 - abs(poly_sig.hole_ratio - swatch_sig.hole_ratio) * 2.2)
    struct_sim = 0.35 * freq_sim + 0.25 * ink_sim + 0.15 * edge_sim + 0.15 * dot_sim + 0.10 * hole_sim

    # Case A: Both Solid Fills -> perceptual color + histogram dominate
    if poly_sig.is_solid and swatch_sig.is_solid:
        score = 0.80 * color_sim + 0.20 * hist_sim
        return float(np.clip(score, 0.0, 1.0)), {
            "mode": 1.0,
            "color_sim": round(color_sim, 4),
            "hist_sim": round(hist_sim, 4),
            "delta_e": round(de, 2),
        }

    # Case B: One Solid vs One Patterned -> strong structural penalty (prevents solid blue matching blue stripes)
    if poly_sig.is_solid != swatch_sig.is_solid:
        base = 0.45 * color_sim + 0.25 * hist_sim + 0.30 * ink_sim
        score = min(0.44, base * 0.52)
        return float(np.clip(score, 0.0, 1.0)), {
            "mode": 2.0,
            "color_sim": round(color_sim, 4),
            "ink_sim": round(ink_sim, 4),
            "delta_e": round(de, 2),
        }

    # Case C: Both Patterned / Hatched / Textured
    if poly_sig.is_chromatic or swatch_sig.is_chromatic:
        score = 0.34 * color_sim + 0.36 * ori_sim + 0.20 * struct_sim + 0.10 * hist_sim
        # Hard guard: distinct colored hatches (e.g., red +45° vs blue +45°) must not falsely match
        if de > 32.0:
            score *= 0.55
    else:
        # Both monochrome black/gray hatches -> orientation, spacing, dot/hole structure dominate
        score = 0.48 * ori_sim + 0.32 * struct_sim + 0.12 * color_sim + 0.08 * hist_sim

    # Penalize severe orientation disagreement between strong directional hatches
    poly_max_ori = max(poly_sig.ori_hist, default=0.0)
    sw_max_ori = max(swatch_sig.ori_hist, default=0.0)
    if poly_max_ori >= 0.30 and sw_max_ori >= 0.30 and ori_sim < 0.45:
        score *= 0.50

    # Penalize dot/stipple vs line-hatch mismatch
    if abs(poly_sig.dot_score - swatch_sig.dot_score) >= 0.45:
        score *= 0.62

    return float(np.clip(score, 0.0, 1.0)), {
        "mode": 3.0,
        "color_sim": round(color_sim, 4),
        "ori_sim": round(ori_sim, 4),
        "struct_sim": round(struct_sim, 4),
        "hist_sim": round(hist_sim, 4),
        "delta_e": round(de, 2),
    }


def grade_match_confidence(best_score: float, second_best_score: float) -> ConfidenceLevel | None:
    """Map `(best_score, second_best_score)` to `ConfidenceLevel`, or `None` if unmatched."""
    if best_score < MIN_MATCH_SCORE:
        return None
    margin = best_score - max(second_best_score, 0.0)
    if best_score >= HIGH_CONFIDENCE_SCORE and margin >= HIGH_CONFIDENCE_MARGIN:
        return ConfidenceLevel.HIGH
    if best_score >= MEDIUM_CONFIDENCE_SCORE and margin >= MEDIUM_CONFIDENCE_MARGIN:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW

"""Stage 1: reduce noise, tidy transparency and remove a solid background.

Colors are smoothed only where neighbors already look alike, so edges stay sharp.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from vectorizer.color import oklab_to_srgb, srgb_to_oklab
from vectorizer.image_io import SourceImage
from vectorizer.pipeline.params import choice, slider
from vectorizer.pipeline.stage import StageOutput

# Lossy files need less smoothing, not more: it smears similar dark colors into each other.
_LOSSY_DENOISE = 0.01
_FILTER_DIAMETER = 7
_FILTER_SIGMA_SPACE = 2.5
_FILTER_PASSES = 2

# A solid background covers at least this share of the image's outermost pixels.
_MIN_BORDER_SHARE = 0.8
# A sticker border is light, and its pixels are at most this far from its main color.
_LIGHT_BORDER_LIGHTNESS = 0.85
_BORDER_TOLERANCE = 0.06
# A gap keeps at least this share of the border's width between itself and the character.
_MIN_GAP_DISTANCE = 0.6
# Closer to the hole than this share, off-color pixels are compression smudges or blends.
_SMUDGE_DISTANCE = 0.3
_MIN_GAP_AREA = 12
# Width in pixels of the blended rim between background and drawing.
_RIM_WIDTH = 2
# Colors under an alpha below this are unreliable.
_SOLID_ALPHA = 250


@dataclass(frozen=True)
class CleanupParams:
    """Settings of the clean-up stage. Color distances are in OKLab units."""

    denoise: float = slider(
        0.015,
        low=0.0,
        high=0.08,
        step=0.005,
        label="Noise reduction",
        help_text="Smooths color differences up to about this size. Too high blurs faint edges.",
    )
    alpha_cutoff: int = slider(
        24,
        low=0,
        high=128,
        step=1,
        label="Alpha cleanup",
        help_text="Pixels with an alpha at or below this become fully transparent.",
    )
    min_island: int = slider(
        64,
        low=0,
        high=1000,
        step=8,
        label="Remove loose specks",
        help_text="Removes separate visible islands smaller than this many pixels.",
    )
    background: str = choice(
        "auto",
        options={"auto": "Auto", "keep": "Keep", "remove": "Remove"},
        label="Background",
        help_text="Auto removes a solid background when the image has no transparency.",
    )
    background_tolerance: float = slider(
        0.06,
        low=0.01,
        high=0.2,
        step=0.005,
        label="Background tolerance",
        help_text="How far a pixel may differ from the background color and still be removed.",
    )


@dataclass(frozen=True)
class CleanupData:
    """Cleaned image for later stages.

    Attributes:
        lab: Denoised OKLab colors. Transparent pixels hold the nearest visible color.
        alpha: uint8 opacity after clean-up.
        background_removed: Whether a solid background was removed.
    """

    lab: np.ndarray
    alpha: np.ndarray
    background_removed: bool


def suggest_params(source: SourceImage) -> dict[str, Any]:
    """Use gentler noise reduction for lossy formats; the palette stage tolerates more there."""
    return {"denoise": _LOSSY_DENOISE} if source.is_lossy else {}


def run(source: SourceImage, _earlier: Mapping[str, Any], params: CleanupParams) -> StageOutput:
    """Clean the source image. See the module description."""
    lab = srgb_to_oklab(source.rgba[..., :3])
    alpha = source.rgba[..., 3].copy()

    removed = False
    if params.background == "remove" or (
        params.background == "auto" and not source.has_transparency
    ):
        lab, alpha, removed = _remove_background(lab, alpha, params.background_tolerance)

    alpha[alpha <= params.alpha_cutoff] = 0
    _remove_islands(alpha, params.min_island)
    lab = _extend_visible_colors(lab, alpha)
    if params.denoise > 0:
        for _ in range(_FILTER_PASSES):
            lab = cv2.bilateralFilter(lab, _FILTER_DIAMETER, params.denoise, _FILTER_SIGMA_SPACE)

    preview = np.dstack([oklab_to_srgb(lab), alpha])
    return StageOutput(
        CleanupData(lab, alpha, removed),
        preview,
        {
            "Background removed": "yes" if removed else "no",
            "Visible pixels": f"{(alpha > 0).mean():.1%}",
        },
    )


def _remove_background(
    lab: np.ndarray, alpha: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Make a solid background transparent; return the inputs if there is none."""
    outline = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    background = np.median(outline, axis=0)
    if (np.linalg.norm(outline - background, axis=1) < tolerance).mean() < _MIN_BORDER_SHARE:
        return lab, alpha, False

    similar = np.linalg.norm(lab - background, axis=2) < tolerance
    mask = _connected_to_border(similar)
    mask |= _enclosed_gaps(similar & ~mask, mask, lab)
    lab, coverage = _unmix_rim(lab, mask, background)
    return lab, np.round(alpha * coverage).astype(np.uint8), True


def _connected_to_border(mask: np.ndarray) -> np.ndarray:
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    on_border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, on_border[on_border > 0])


def _enclosed_gaps(candidates: np.ndarray, outside: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Find holes in the sticker border, such as between an arm and the body.

    Lines can have the background's color too. But the border surrounds the character with an even
    width, so a real hole is about that far from the character, while lines are part of it.
    """
    gaps = np.zeros_like(candidates)
    border = _sticker_border(outside, lab)
    if border is None:
        return gaps
    is_border, border_width = border
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8), connectivity=4
    )
    margin = int(np.ceil(border_width)) + _RIM_WIDTH + 1
    smudge = max(_RIM_WIDTH + 1, _SMUDGE_DISTANCE * border_width)
    for index in range(1, count):
        left, top, width, height, area = stats[index]
        if area < _MIN_GAP_AREA:
            continue
        window = (
            slice(max(top - margin, 0), top + height + margin),
            slice(max(left - margin, 0), left + width + margin),
        )
        hole = labels[window] == index
        from_hole = ndimage.distance_transform_edt(~hole)
        character = ~is_border[window] & ~outside[window] & (from_hole > smudge)
        if from_hole[character].min(initial=np.inf) >= _MIN_GAP_DISTANCE * border_width:
            gaps[window] |= hole
    return gaps


def _sticker_border(outside: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Return which pixels have the sticker border's color and its width, or None without one."""
    from_outside = ndimage.distance_transform_edt(~outside)
    # Skip the blended rim and look at the first solid pixels.
    ring = (from_outside > _RIM_WIDTH) & (from_outside <= _RIM_WIDTH + 2)
    if not ring.any():
        return None
    color = np.median(lab[ring], axis=0)
    is_border = np.linalg.norm(lab - color, axis=2) < _BORDER_TOLERANCE
    character = ~is_border & (from_outside > _RIM_WIDTH + 1)
    if color[0] < _LIGHT_BORDER_LIGHTNESS or not character.any():
        return None
    edge = (from_outside > 0) & (from_outside <= 1)
    return is_border, float(np.median(ndimage.distance_transform_edt(~character)[edge]))


def _unmix_rim(
    lab: np.ndarray, background_mask: np.ndarray, background: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Turn background blended into the drawing's rim into partial transparency.

    Returns:
        The colors with the background taken out, and the coverage from 0 to 1.
    """
    distance = cv2.distanceTransform((~background_mask).astype(np.uint8), cv2.DIST_L2, 5)
    rim = (distance > 0) & (distance <= _RIM_WIDTH)
    solid = distance > _RIM_WIDTH
    coverage = solid.astype(np.float32)
    if not solid.any():
        return lab, coverage

    rows, cols = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    foreground = lab[rows[rim], cols[rim]]
    # Position of the pixel on the line from background color to foreground color.
    direction = foreground - background
    length = np.maximum((direction**2).sum(axis=1), 1e-6)
    coverage[rim] = np.clip(((lab[rim] - background) * direction).sum(axis=1) / length, 0, 1)
    result = lab.copy()
    result[rim] = foreground
    return result, coverage


def _remove_islands(alpha: np.ndarray, min_area: int) -> None:
    """Clear small separate visible islands in place."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 0).astype(np.uint8), connectivity=8
    )
    too_small = stats[:, cv2.CC_STAT_AREA] < min_area
    too_small[0] = False
    alpha[too_small[labels]] = 0


def _extend_visible_colors(lab: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace unreliable colors under low alpha with the nearest solid color."""
    solid = alpha >= _SOLID_ALPHA
    if solid.all() or not solid.any():
        return lab
    rows, cols = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return lab[rows, cols]

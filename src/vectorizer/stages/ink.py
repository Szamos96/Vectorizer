"""Stage 3: separate the dark line art as filled shapes.

A kept image background is never
ink. Outlines touch nearly everything, so the ink color is the dark palette color that borders the
most areas. Every area close to that color is ink, including solid shapes such as legs.
Marks set by hand override the automatic choice.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from vectorizer.color import oklab_to_srgb, to_hex
from vectorizer.pipeline.params import Mark, marks, slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages.cleanup import CleanupData
from vectorizer.stages.palette import PaletteData

# Values of the index map.
_OTHER = 1
_INK = 2
# How much of the other colors is replaced by white in the preview.
_FADE = 0.75
# An area covering at least this share of the image's outermost pixels is background.
_MIN_BACKGROUND_SHARE = 0.5
# Thin lone strokes are tinted by the colors around them. They get a tolerance this many times
# larger if all their neighbors are lighter by at least the given amount.
_LONE_STROKE_TOLERANCE = 3
_LONE_STROKE_CONTRAST = 0.2


@dataclass(frozen=True)
class InkParams:
    """Settings of the ink stage. Color distances are in OKLab units."""

    tolerance: float = slider(
        0.03,
        low=0.0,
        high=0.15,
        step=0.0025,
        label="Ink tolerance",
        help_text="How far an area's color may differ from the ink color and still be ink.",
    )
    max_lightness: float = slider(
        0.45,
        low=0.1,
        high=1.0,
        step=0.01,
        label="Darkest-color limit",
        help_text="Only colors darker than this can be the ink color (0 is black, 1 is white).",
    )
    manual: tuple[Mark, ...] = marks(
        label="Manual fixes",
        help_text="Click an area in the viewer to switch it between ink and not ink.",
    )


@dataclass(frozen=True)
class InkData:
    """The line art.

    Attributes:
        mask: True where a pixel is ink.
        is_ink: Whether an area is ink, by area number.
        color: OKLab ink color, or None if the image has no ink.
    """

    mask: np.ndarray
    is_ink: np.ndarray
    color: np.ndarray | None


def run(_source: object, earlier: Mapping[str, Any], params: InkParams) -> StageOutput:
    """Decide which areas are ink. See the module description."""
    cleaned: CleanupData = earlier["cleanup"]
    palette: PaletteData = earlier["palette"]

    touching = _touching_areas(palette.areas)
    ink_index = _find_ink_color(palette, touching, params.max_lightness)
    color = None if ink_index is None else palette.colors[ink_index]
    is_ink = np.zeros(palette.area_colors.size, bool)
    if color is not None:
        distance = np.linalg.norm(palette.colors - color, axis=1)[palette.area_colors]
        is_ink = distance <= params.tolerance
        is_ink |= (distance <= params.tolerance * _LONE_STROKE_TOLERANCE) & _stands_alone(
            palette, touching
        )
        is_ink[0] = False
        background = find_background(palette.areas)
        is_ink[background] = False
        # Gaps showing the background share its color, unless it is exactly the ink color.
        if background and palette.area_colors[background] != ink_index:
            is_ink[palette.area_colors == palette.area_colors[background]] = False
    _apply_marks(is_ink, palette.areas, params.manual)

    mask = is_ink[palette.areas]
    index_map = np.where(mask, _INK, np.where(palette.areas > 0, _OTHER, 0)).astype(np.uint8)
    shapes = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
    visible = max(int((palette.areas > 0).sum()), 1)
    info = {
        "Ink color": "none found" if color is None else to_hex(oklab_to_srgb(color)),
        "Ink shapes": shapes,
        "Share of drawing": f"{mask.sum() / visible:.1%}",
    }
    preview = _draw_preview(palette, mask, cleaned.alpha)
    return StageOutput(InkData(mask, is_ink, color), preview, info, index_map)


def _touching_areas(areas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """List all pairs of touching areas, in both directions."""
    base = int(areas.max()) + 1
    found = []
    for near, far in ((areas[:, :-1], areas[:, 1:]), (areas[:-1], areas[1:])):
        contact = (near != far) & (near > 0) & (far > 0)
        a, b = near[contact].astype(np.int64), far[contact].astype(np.int64)
        found += [a * base + b, b * base + a]
    pairs = np.unique(np.concatenate(found))
    return pairs // base, pairs % base


def _stands_alone(palette: PaletteData, touching: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Whether an area has neighbors and all of them are much lighter, by area number."""
    area, neighbor = touching
    lightness = palette.colors[palette.area_colors, 0]
    darkest_neighbor = np.full(lightness.size, np.inf)
    np.minimum.at(darkest_neighbor, area, lightness[neighbor])
    return np.isfinite(darkest_neighbor) & (darkest_neighbor - lightness >= _LONE_STROKE_CONTRAST)


def _find_ink_color(
    palette: PaletteData, touching: tuple[np.ndarray, np.ndarray], max_lightness: float
) -> int | None:
    """Return the dark palette color whose areas touch the most other areas."""
    dark = palette.colors[:, 0] < max_lightness
    if not dark.any():
        return None
    area, neighbor = touching
    base = palette.area_colors.size
    # Count each touched area once per color, however many areas of that color touch it.
    touched = np.unique(palette.area_colors[area].astype(np.int64) * base + neighbor)
    counts = np.bincount(touched // base, minlength=len(palette.colors))
    # The palette is sorted by share, so the larger color wins a tie.
    return int(np.where(dark, counts, -1).argmax())


def find_background(areas: np.ndarray) -> int:
    """Return the area that surrounds the drawing, or 0 if there is none."""
    outline = np.concatenate([areas[0], areas[-1], areas[:, 0], areas[:, -1]])
    counts = np.bincount(outline)
    largest = int(counts.argmax())
    return largest if counts[largest] >= _MIN_BACKGROUND_SHARE * outline.size else 0


def _apply_marks(is_ink: np.ndarray, areas: np.ndarray, manual: tuple[Mark, ...]) -> None:
    """Override areas in place; the last mark in an area wins."""
    height, width = areas.shape
    for x, y, value in manual:
        if x < width and y < height and areas[y, x] > 0:
            is_ink[areas[y, x]] = bool(value)


def _draw_preview(palette: PaletteData, mask: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    rgb = np.vstack([np.zeros((1, 3), np.uint8), oklab_to_srgb(palette.colors)])
    faded = np.round(rgb * (1 - _FADE) + 255 * _FADE).astype(np.uint8)
    index = np.where(palette.areas > 0, palette.area_colors[palette.areas] + 1, 0)
    pixels = np.where(mask[..., None], rgb[index], faded[index])
    return np.dstack([pixels, np.where(index > 0, alpha, 0).astype(np.uint8)])

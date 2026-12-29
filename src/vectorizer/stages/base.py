"""Stage 4: fill every area enclosed by ink with one flat color.

Each connected patch without ink is a cell, like a cell in a coloring book. It gets the color that
covers most of it and continues a little under the ink, so no gaps show. The light cell between
drawing and transparency is the sticker border.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from vectorizer.color import oklab_to_srgb
from vectorizer.pipeline.params import Mark, marks, slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages.cleanup import CleanupData
from vectorizer.stages.ink import InkData, find_background
from vectorizer.stages.palette import PaletteData

_MIN_BORDER_LIGHTNESS = 0.85
# Values of the index map.
_CHARACTER = 1
_BORDER = 2


@dataclass(frozen=True)
class BaseParams:
    """Settings of the base fill stage."""

    overlap: int = slider(
        4,
        low=1,
        high=20,
        step=1,
        label="Extend under ink",
        help_text="How many pixels fills continue under the ink. They stop at half its width.",
    )
    manual: tuple[Mark, ...] = marks(
        label="Border fixes",
        help_text="Click an area to switch it between character and sticker border, for example "
        "white enclosed between an arm and a wing.",
    )


@dataclass(frozen=True)
class BaseData:
    """Cells and their colors.

    Attributes:
        cells: int32 map of cell numbers; 0 is ink, background or transparent.
        cell_colors: Palette index by cell number; entry 0 is unused.
        is_border: Whether a cell belongs to the sticker border, by cell number.
        background: Mask of a background that was kept in the image.
        background_color: Palette index of that background, or None.
        source: For every pixel the flat index of the pixel whose fill it shows. Ink pixels refer
            to the nearest pixel without ink; -1 means nothing continues there.
    """

    cells: np.ndarray
    cell_colors: np.ndarray
    is_border: np.ndarray
    background: np.ndarray
    background_color: int | None
    source: np.ndarray

    def extend(self, values: np.ndarray) -> np.ndarray:
        """Continue a map of numbers under the ink."""
        return np.where(self.source >= 0, values.ravel()[self.source], 0)


def run(_source: object, earlier: Mapping[str, Any], params: BaseParams) -> StageOutput:
    """Find and fill the cells. See the module description."""
    cleaned: CleanupData = earlier["cleanup"]
    palette: PaletteData = earlier["palette"]
    ink: InkData = earlier["ink"]

    background, background_color = _kept_background(palette, ink)
    free = (palette.areas > 0) & ~ink.mask & ~background
    count, cells = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    cell_colors = _dominant_colors(cells, count, palette)
    is_border = _find_border(cells, cell_colors, free | ink.mask, palette)
    _apply_marks(is_border, cells, params.manual)
    data = BaseData(
        cells,
        cell_colors,
        is_border,
        background,
        background_color,
        _nearest_fill(ink.mask, params.overlap),
    )
    index_map = np.where(is_border[cells], _BORDER, _CHARACTER).astype(np.uint8)
    index_map[cells == 0] = 0
    info = {
        "Cells": int((~is_border[1:]).sum()),
        "Border areas": int(is_border[1:].sum()),
        "Kept background": "no" if background_color is None else "yes",
    }
    with_ink, without_ink = _draw_previews(data, palette, ink, cleaned.alpha)
    views = {"With ink": with_ink, "Without ink": without_ink}
    return StageOutput(data, with_ink, info, index_map, views)


def _kept_background(palette: PaletteData, ink: InkData) -> tuple[np.ndarray, int | None]:
    """Find a background that was not removed, including gaps that show it."""
    area = find_background(palette.areas)
    if area == 0 or ink.is_ink[area]:
        return np.zeros(palette.areas.shape, bool), None
    color = int(palette.area_colors[area])
    same = (palette.area_colors == color) & ~ink.is_ink
    same[0] = False
    return same[palette.areas], color


def _dominant_colors(cells: np.ndarray, count: int, palette: PaletteData) -> np.ndarray:
    colors = max(len(palette.colors), 1)
    inside = cells > 0
    keys = cells[inside].astype(np.int64) * colors + palette.area_colors[palette.areas[inside]]
    return np.bincount(keys, minlength=count * colors).reshape(count, colors).argmax(axis=1)


def _find_border(
    cells: np.ndarray, cell_colors: np.ndarray, drawing: np.ndarray, palette: PaletteData
) -> np.ndarray:
    """Mark light cells that touch the outside of the drawing."""
    result = np.zeros(cell_colors.size, bool)
    if not len(palette.colors):
        return result
    outside = cv2.dilate((~drawing).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    result[np.unique(cells[outside])] = True
    result &= palette.colors[cell_colors, 0] >= _MIN_BORDER_LIGHTNESS
    result[0] = False
    return result


def _apply_marks(is_border: np.ndarray, cells: np.ndarray, manual: tuple[Mark, ...]) -> None:
    height, width = cells.shape
    for x, y, value in manual:
        if x < width and y < height and cells[y, x] > 0:
            is_border[cells[y, x]] = bool(value)


def _nearest_fill(ink: np.ndarray, overlap: int) -> np.ndarray:
    source = np.arange(ink.size, dtype=np.int64).reshape(ink.shape)
    if ink.all():
        return np.full(ink.shape, -1, np.int64)
    distance, (rows, cols) = ndimage.distance_transform_edt(ink, return_indices=True)
    nearest = rows.astype(np.int64) * ink.shape[1] + cols
    source = np.where(ink, nearest, source)
    source[distance > overlap] = -1
    return source


def _draw_previews(
    data: BaseData, palette: PaletteData, ink: InkData, alpha: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.vstack([np.zeros((1, 3), np.uint8), oklab_to_srgb(palette.colors)])
    index = np.where(data.cells > 0, data.cell_colors[data.cells] + 1, 0)
    if data.background_color is not None:
        index[data.background] = data.background_color + 1
    extended = data.extend(index)
    without_ink = np.dstack([rgb[extended], np.where(extended > 0, alpha, 0).astype(np.uint8)])
    with_ink = without_ink.copy()
    if ink.color is not None:
        with_ink[ink.mask, :3] = oklab_to_srgb(ink.color)
        with_ink[ink.mask, 3] = alpha[ink.mask]
    return with_ink, without_ink

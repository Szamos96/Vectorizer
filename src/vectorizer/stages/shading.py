"""Stage 5: color areas inside a cell with no ink between them.

Everything in a cell that differs from its base color is shading: highlights, blush, stripes.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from vectorizer.color import oklab_to_srgb
from vectorizer.pipeline.params import slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages.base import BaseData
from vectorizer.stages.cleanup import CleanupData
from vectorizer.stages.ink import InkData
from vectorizer.stages.palette import PaletteData


@dataclass(frozen=True)
class ShadingParams:
    """Settings of the shading stage."""

    min_area: int = slider(
        6,
        low=1,
        high=300,
        step=1,
        label="Smallest shading",
        help_text="Shading with fewer pixels than this takes the base color.",
    )
    min_contrast: float = slider(
        0.015,
        low=0.0,
        high=0.15,
        step=0.005,
        label="Faintest shading",
        help_text="Shading that differs less than this from the base color is left out.",
    )


@dataclass(frozen=True)
class ShadingData:
    """Shading shapes.

    Attributes:
        shapes: int32 map of shape numbers; 0 is none. Larger shapes have lower numbers and are
            painted first.
        colors: Palette index by shape number; entry 0 is unused.
        in_border: Whether a shape lies in the sticker border, by shape number.
    """

    shapes: np.ndarray
    colors: np.ndarray
    in_border: np.ndarray


def run(_source: object, earlier: Mapping[str, Any], params: ShadingParams) -> StageOutput:
    """Find the shading shapes. See the module description."""
    cleaned: CleanupData = earlier["cleanup"]
    palette: PaletteData = earlier["palette"]
    ink: InkData = earlier["ink"]
    base: BaseData = earlier["base"]

    data = _find_shapes(palette, base, params)
    without_ink, with_ink = _draw_previews(data, palette, base, ink, cleaned.alpha)
    info = {"Shading shapes": data.colors.size - 1}
    return StageOutput(
        data, with_ink, info, views={"With ink": with_ink, "Without ink": without_ink}
    )


def _find_shapes(palette: PaletteData, base: BaseData, params: ShadingParams) -> ShadingData:
    labels = np.zeros(base.cells.shape, np.int32)
    colors, cells, sizes = [0], [0], [0]
    if len(palette.colors):
        color_map = palette.area_colors[palette.areas]
        base_map = base.cell_colors[base.cells]
        contrast = np.linalg.norm(palette.colors[:, None] - palette.colors[None], axis=2)
        candidate = (base.cells > 0) & (contrast[color_map, base_map] >= params.min_contrast)
        candidate &= color_map != base_map
        for color in np.unique(color_map[candidate]).tolist():
            mask = (candidate & (color_map == color)).astype(np.uint8)
            count, parts, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
            inside = parts > 0
            labels[inside] = parts[inside] + len(colors) - 1
            for part in range(1, count):
                left, top, width, _, area = stats[part]
                first = left + int((parts[top, left : left + width] == part).argmax())
                colors.append(color)
                cells.append(int(base.cells[top, first]))
                sizes.append(int(area))

    area = np.array(sizes)
    order = [n for n in np.argsort(-area, kind="stable").tolist() if area[n] >= params.min_area]
    order = [number for number in order if number > 0]
    renumber = np.zeros(area.size, np.int32)
    renumber[order] = np.arange(1, len(order) + 1)
    kept = [0, *order]
    return ShadingData(
        renumber[labels], np.array(colors)[kept], base.is_border[np.array(cells)[kept]]
    )


def _draw_previews(
    data: ShadingData, palette: PaletteData, base: BaseData, ink: InkData, alpha: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.vstack([np.zeros((1, 3), np.uint8), oklab_to_srgb(palette.colors)])
    index = np.where(base.cells > 0, base.cell_colors[base.cells] + 1, 0)
    if base.background_color is not None:
        index[base.background] = base.background_color + 1
    index = np.where(data.shapes > 0, data.colors[data.shapes] + 1, index)
    extended = base.extend(index)
    without_ink = np.dstack([rgb[extended], np.where(extended > 0, alpha, 0).astype(np.uint8)])
    with_ink = without_ink.copy()
    if ink.color is not None:
        with_ink[ink.mask, :3] = oklab_to_srgb(ink.color)
        with_ink[ink.mask, 3] = alpha[ink.mask]
    return without_ink, with_ink

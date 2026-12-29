"""Stage 6: place boundaries with sub-pixel precision.

A pixel on an edge is a blend of the colors on both sides. How far it is towards one of them tells
how much of the pixel that side covers. The outline runs where the coverage is exactly one half.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from vectorizer.color import oklab_to_srgb
from vectorizer.geometry import raster, svg
from vectorizer.geometry.contours import signed_area, trace
from vectorizer.image_io import SourceImage
from vectorizer.pipeline.params import slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages import layers
from vectorizer.stages.base import BaseData
from vectorizer.stages.cleanup import CleanupData
from vectorizer.stages.ink import InkData
from vectorizer.stages.layers import Shape
from vectorizer.stages.palette import PaletteData, mean_colors
from vectorizer.stages.shading import ShadingData

_MARGIN = 4
# Only pixels this close to a boundary can be blends.
_BAND = 2.0
# Shapes thicker than this can lose a wrongly assigned edge pixel without breaking apart.
_THICK = 2.0
# Shading continues this many pixels under shading painted later.
_SHADING_OVERLAP = 2.0
_MIN_COVER = 1.5
_JUST_INSIDE = 0.51
_JUST_OUTSIDE = 0.49
_OUTLINE_WIDTH = 0.3
_HIDDEN_SMOOTHING = 1.5
_FIRM = 0.9


@dataclass(frozen=True)
class EdgeParams:
    """Settings of the edge stage."""

    blend_tolerance: float = slider(
        0.1,
        low=0.0,
        high=0.5,
        step=0.01,
        label="Blend tolerance",
        help_text="How far an edge pixel may be off a clean blend of its two sides and still be "
        "used. At 0 the edges follow the pixel grid.",
    )
    min_area: float = slider(
        2.0,
        low=0.0,
        high=50.0,
        step=0.5,
        label="Smallest outline",
        help_text="Outlines and holes enclosing less than this many pixels are dropped.",
    )


@dataclass(frozen=True)
class EdgeData:
    """Shapes with precise polygon outlines, in painting order."""

    shapes: list[Shape[np.ndarray]]


@dataclass(frozen=True)
class _Region:
    """A shape before tracing, cropped to its surroundings.

    Attributes:
        mask: All pixels of the shape, including those continuing under later shapes.
        hidden: Pixels that a later shape covers, where precision does not matter.
    """

    layer: str
    color: int | None
    window: tuple[slice, slice]
    mask: np.ndarray
    hidden: np.ndarray


def run(source: SourceImage, earlier: Mapping[str, Any], params: EdgeParams) -> StageOutput:
    """Trace all shapes. See the module description."""
    cleaned: CleanupData = earlier["cleanup"]
    palette: PaletteData = earlier["palette"]
    ink: InkData = earlier["ink"]

    colors = [tuple(color) for color in oklab_to_srgb(palette.colors).tolist()]
    ink_color = (0, 0, 0) if ink.color is None else tuple(oklab_to_srgb(ink.color).tolist())
    pixels = _original_colors(source, cleaned)
    measured = mean_colors(pixels, palette.areas)
    measured[ink.is_ink] = np.array(ink_color) / 255
    blends = _BlendReader(pixels, cleaned.alpha, palette.areas, measured, params.blend_tolerance)

    shapes = []
    for region in _list_regions(palette, ink, earlier["base"], earlier["shading"]):
        rows, cols = region.window
        loops = [
            loop + np.array([cols.start, rows.start])
            for loop in trace(blends.coverage(region))
            if abs(signed_area(loop)) >= params.min_area
        ]
        if loops:
            color = ink_color if region.color is None else colors[region.color]
            shapes.append(Shape(region.layer, color, loops))

    height, width = palette.areas.shape
    info = {
        "Shapes": len(shapes),
        "Outlines": sum(len(shape.loops) for shape in shapes),
        "Points": sum(len(loop) for shape in shapes for loop in shape.loops),
    }
    views = {
        "Filled": layers.to_svg(shapes, height, width, svg.polygon_path),
        "Outlines": _draw_outlines(shapes, height, width),
    }
    preview = raster.to_rgba8(layers.draw_shapes(shapes, height, width))
    return StageOutput(EdgeData(shapes), preview, info, views=views)


def _original_colors(source: SourceImage, cleaned: CleanupData) -> np.ndarray:
    """Return the original as sRGB from 0 to 1, with cleaned colors where it is see-through."""
    pixels = source.rgba[..., :3].astype(np.float32) / 255
    unreliable = cleaned.alpha < 255
    pixels[unreliable] = oklab_to_srgb(cleaned.lab[unreliable]).astype(np.float32) / 255
    return pixels


def _draw_outlines(shapes: list[Shape[np.ndarray]], height: int, width: int) -> str:
    paths = [
        svg.outline(svg.polygon_path(shape.loops), "#d0006f", _OUTLINE_WIDTH) for shape in shapes
    ]
    return svg.document(width, height, {"outlines": paths})


# --- Regions -------------------------------------------------------------------------------


def _list_regions(
    palette: PaletteData, ink: InkData, base: BaseData, shading: ShadingData
) -> Iterator[_Region]:
    """Yield all shapes in painting order."""
    nothing = np.zeros(ink.mask.shape, bool)
    everything = tuple(slice(0, size) for size in ink.mask.shape)
    if base.background_color is not None:
        whole = np.ones(ink.mask.shape, bool)
        yield _Region(layers.BACKGROUND, base.background_color, everything, whole, whole)
    if base.is_border.any():
        # One solid silhouette behind everything cannot leave gaps.
        silhouette = (palette.areas > 0) & ~base.background
        sizes = np.bincount(base.cells.ravel(), minlength=base.is_border.size)
        largest = int(np.where(base.is_border, sizes, -1).argmax())
        color = int(base.cell_colors[largest])
        for window in _windows(silhouette.astype(np.int32)).values():
            yield _Region(layers.BORDER, color, window, silhouette[window], nothing[window])

    shapes = base.extend(shading.shapes)
    windows = _windows(shapes)
    border_shading = [number for number in windows if shading.in_border[number]]
    for number in border_shading:
        yield _shading_region(layers.BORDER, number, windows[number], shapes, ink, shading)
    cells = base.extend(base.cells)
    for number, window in _windows(cells).items():
        if not base.is_border[number]:
            mask = cells[window] == number
            yield _Region(
                layers.BASE, int(base.cell_colors[number]), window, mask, ink.mask[window]
            )
    for number, window in windows.items():
        if not shading.in_border[number]:
            yield _shading_region(layers.SHADING, number, window, shapes, ink, shading)

    _, parts = cv2.connectedComponents(ink.mask.astype(np.uint8), connectivity=8)
    for number, window in _windows(parts).items():
        yield _Region(layers.INK, None, window, parts[window] == number, nothing[window])


def _windows(labels: np.ndarray) -> dict[int, tuple[slice, slice]]:
    """Return the surroundings of every label."""
    result = {}
    for number, found in enumerate(ndimage.find_objects(labels), start=1):
        if found is not None:
            result[number] = tuple(
                slice(max(part.start - _MARGIN, 0), min(part.stop + _MARGIN, size))
                for part, size in zip(found, labels.shape, strict=True)
            )
    return result


def _shading_region(
    layer: str,
    number: int,
    window: tuple[slice, slice],
    shapes: np.ndarray,
    ink: InkData,
    shading: ShadingData,
) -> _Region:
    """Continue a shading shape under its neighbors that are painted later."""
    nearby = shapes[window]
    own = nearby == number
    later = nearby > number
    distance = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 5)
    # Stay clear of the far side of a thin neighbor.
    inner = cv2.distanceTransform((own | later).astype(np.uint8), cv2.DIST_L2, 5)
    under = later & (distance <= _SHADING_OVERLAP) & (inner > _MIN_COVER)
    return _Region(
        layer, int(shading.colors[number]), window, own | under, ink.mask[window] | later
    )


# --- Coverage ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlendReader:
    """Reads from blended pixels how much of them a region covers.

    Attributes:
        pixels: Original colors, sRGB from 0 to 1. Images are blended in this space.
        measured: Average original color by area number.
    """

    pixels: np.ndarray
    alpha: np.ndarray
    areas: np.ndarray
    measured: np.ndarray
    tolerance: float

    def coverage(self, region: _Region) -> np.ndarray:
        """Return the coverage field of a region."""
        mask = region.mask
        field = mask.astype(np.float32)
        if mask.all():
            return field
        areas, alpha = self.areas[region.window], self.alpha[region.window]
        for side in (mask, ~mask):
            distance, (rows, cols) = ndimage.distance_transform_edt(side, return_indices=True)
            band = side & (distance <= _BAND) & ~region.hidden
            band &= ~region.hidden[rows, cols]
            here = np.nonzero(band)
            there = rows[here], cols[here]
            inner, outer = (here, there) if side is mask else (there, here)
            see_through = (areas[outer] == 0) | (areas[inner] == 0)
            value = self._read(
                self.pixels[region.window][here],
                self.measured[areas[inner]],
                self.measured[areas[outer]],
                field[here],
            )
            field[here] = np.where(see_through, alpha[here] / 255, value)
        field = _keep_thin_parts(field, mask)
        # Nobody sees edges under later shapes, so smooth away their pixel steps.
        smooth = cv2.GaussianBlur(
            mask.astype(np.float32), (0, 0), _HIDDEN_SMOOTHING, borderType=cv2.BORDER_REPLICATE
        )
        # Always reach at least one pixel below the later shape, or tiny shapes could show gaps.
        visible = (mask & ~region.hidden).astype(np.uint8)
        beside = mask & (cv2.dilate(visible, np.ones((3, 3), np.uint8)) > 0)
        smooth = np.where(beside, np.maximum(smooth, _FIRM), smooth)
        return np.where(region.hidden, smooth, field)

    def _read(
        self, color: np.ndarray, inner: np.ndarray, outer: np.ndarray, fallback: np.ndarray
    ) -> np.ndarray:
        direction = inner - outer
        length = np.maximum((direction**2).sum(axis=1), 1e-6)
        position = ((color - outer) * direction).sum(axis=1) / length
        off_line = np.linalg.norm(color - outer - position[:, None] * direction, axis=1)
        return np.where(off_line <= self.tolerance, np.clip(position, 0, 1), fallback)


def _keep_thin_parts(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Let edges move across a pixel only where both sides are thick enough to take it."""
    kernel = np.ones((5, 5), np.uint8)
    padded = np.pad(mask, 1, mode="edge").astype(np.uint8)
    thick_inside = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1] > _THICK
    thick_outside = cv2.distanceTransform(1 - padded, cv2.DIST_L2, 5)[1:-1, 1:-1] > _THICK
    near_inside = cv2.dilate(thick_inside.astype(np.uint8), kernel) > 0
    near_outside = cv2.dilate(thick_outside.astype(np.uint8), kernel) > 0
    field = np.where(mask & ~near_inside, np.maximum(field, _JUST_INSIDE), field)
    return np.where(~mask & ~near_outside, np.minimum(field, _JUST_OUTSIDE), field)

"""The painted layers shared by the stages that work with shapes."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from vectorizer.geometry import raster, svg
from vectorizer.geometry.curves import CurveLoop

BACKGROUND = "background"
BORDER = "border"
BASE = "base"
SHADING = "shading"
INK = "ink"
# Painting order from bottom to top.
LAYERS = (BACKGROUND, BORDER, BASE, SHADING, INK)

type Color = tuple[int, int, int]


@dataclass(frozen=True)
class Shape[LoopType: (np.ndarray, CurveLoop)]:
    """A filled shape: an outline with optional holes, all in one color."""

    layer: str
    color: Color
    loops: list[LoopType]


def draw_shapes(shapes: Iterable[Shape], height: int, width: int) -> np.ndarray:
    """Paint shapes in order; return a premultiplied float RGBA canvas."""
    canvas = np.zeros((height, width, 4), np.float32)
    for shape in shapes:
        loops = [loop.flatten() if isinstance(loop, CurveLoop) else loop for loop in shape.loops]
        raster.draw(canvas, loops, shape.color)
    return canvas


def to_svg[LoopType: (np.ndarray, CurveLoop)](
    shapes: Sequence[Shape[LoopType]],
    height: int,
    width: int,
    write_path: Callable[[list[LoopType]], str],
) -> str:
    """Write shapes as an SVG document with one named group per layer."""
    groups: dict[str, list[str]] = {layer: [] for layer in LAYERS}
    for shape in shapes:
        groups[shape.layer].append(svg.path(write_path(shape.loops), shape.color))
    return svg.document(width, height, groups)

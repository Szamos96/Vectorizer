"""Stage 7: replace the many outline points by few smooth curves and sharp corners."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from vectorizer.geometry import raster, svg
from vectorizer.geometry.curves import CurveLoop, fit_loop
from vectorizer.pipeline.params import slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages import layers
from vectorizer.stages.edges import EdgeData
from vectorizer.stages.layers import Shape
from vectorizer.stages.palette import PaletteData

_POINT_RADIUS = 0.9
_LINE_WIDTH = 0.4


@dataclass(frozen=True)
class CurveParams:
    """Settings of the curve stage."""

    tolerance: float = slider(
        0.35,
        low=0.05,
        high=3.0,
        step=0.05,
        label="Curve tolerance",
        help_text="How many pixels a curve may stray from the edge. Higher is smoother and "
        "needs fewer points.",
    )
    corner_angle: float = slider(
        35.0,
        low=10.0,
        high=120.0,
        step=1.0,
        label="Corner angle",
        help_text="Direction changes sharper than this many degrees stay corners.",
    )


@dataclass(frozen=True)
class CurveData:
    """Shapes with curved outlines, in painting order."""

    shapes: list[Shape[CurveLoop]]


def run(_source: object, earlier: Mapping[str, Any], params: CurveParams) -> StageOutput:
    """Fit curves to all outlines. See the module description."""
    palette: PaletteData = earlier["palette"]
    edges: EdgeData = earlier["edges"]
    shapes = [
        Shape(
            shape.layer,
            shape.color,
            [fit_loop(loop, params.tolerance, params.corner_angle) for loop in shape.loops],
        )
        for shape in edges.shapes
    ]
    height, width = palette.areas.shape
    loops = [loop for shape in shapes for loop in shape.loops]
    info = {
        "Points": sum(len(loop.segments) for loop in loops),
        "Points before": sum(len(loop) for shape in edges.shapes for loop in shape.loops),
        "Corners": sum(loop.corners for loop in loops),
    }
    views = {
        "Filled": layers.to_svg(shapes, height, width, svg.curve_path),
        "Points": _draw_points(loops, height, width),
    }
    preview = raster.to_rgba8(layers.draw_shapes(shapes, height, width))
    return StageOutput(CurveData(shapes), preview, info, views=views)


def _draw_points(loops: list[CurveLoop], height: int, width: int) -> str:
    lines = [svg.outline(svg.curve_path([loop]), "#d0006f", _LINE_WIDTH) for loop in loops]
    points = np.concatenate([loop.segments[:, 0] for loop in loops]) if loops else []
    dots = [
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{_POINT_RADIUS}" fill="#0a58ca"/>' for x, y in points
    ]
    return svg.document(width, height, {"outlines": lines, "points": dots})

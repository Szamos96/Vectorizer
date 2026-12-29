"""Stage 8: write the layered SVG and compare it with the original."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from vectorizer.color import oklab_to_srgb, srgb_to_oklab
from vectorizer.geometry import raster, svg
from vectorizer.image_io import SourceImage
from vectorizer.pipeline.params import choice, slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages import layers
from vectorizer.stages.cleanup import CleanupData
from vectorizer.stages.curves import CurveData

# OKLab difference from which a pixel counts as visibly different.
_VISIBLE_DIFFERENCE = 0.05
# Difference shown at full strength in the difference map.
_FULL_DIFFERENCE = 0.25
_SVG_VIEW = "SVG"


@dataclass(frozen=True)
class ExportParams:
    """Settings of the export stage."""

    border: str = choice(
        "keep",
        options={"keep": "Keep", "remove": "Remove"},
        label="Sticker border",
        help_text="Remove leaves out the white border around the character.",
    )
    digits: int = slider(
        2,
        low=1,
        high=4,
        step=1,
        label="Decimal places",
        help_text="Precision of the coordinates. Fewer places make a smaller file.",
    )


@dataclass(frozen=True)
class ExportData:
    """The finished document."""

    svg: str


def run(source: SourceImage, earlier: Mapping[str, Any], params: ExportParams) -> StageOutput:
    """Write the SVG and the difference map. See the module description."""
    cleaned: CleanupData = earlier["cleanup"]
    curves: CurveData = earlier["curves"]
    height, width = cleaned.alpha.shape
    everything = layers.draw_shapes(curves.shapes, height, width)
    shapes = curves.shapes
    canvas = everything
    if params.border == "remove":
        shapes = [shape for shape in shapes if shape.layer != layers.BORDER]
        canvas = layers.draw_shapes(shapes, height, width)
    text = layers.to_svg(shapes, height, width, partial(svg.curve_path, digits=params.digits))

    # The comparison always includes the border, so that leaving it out is not counted as an error.
    difference = _compare(source, cleaned, everything)
    drawing = (cleaned.alpha > 0) | (everything[..., 3] > 0)
    visible = difference[drawing]
    info = {
        "File size": f"{len(text.encode()) / 1024:.0f} KB",
        "Paths": len(shapes),
        "Average difference": f"{visible.mean() if visible.size else 0:.4f}",
        "Visibly different": f"{(visible > _VISIBLE_DIFFERENCE).mean() if visible.size else 0:.2%}",
    }
    return StageOutput(
        ExportData(text),
        raster.to_rgba8(canvas),
        info,
        views={_SVG_VIEW: text, "Difference": _draw_difference(difference, drawing)},
        download=_SVG_VIEW,
    )


def _compare(source: SourceImage, cleaned: CleanupData, canvas: np.ndarray) -> np.ndarray:
    """Return the OKLab distance per pixel between original and result, both on white."""
    rgb = source.rgba[..., :3].astype(np.float32) / 255
    see_through = cleaned.alpha < 255
    rgb[see_through] = oklab_to_srgb(cleaned.lab[see_through]).astype(np.float32) / 255
    alpha = cleaned.alpha[..., None].astype(np.float32) / 255
    expected = rgb * alpha + 1 - alpha
    actual = canvas[..., :3] + 1 - canvas[..., 3:]
    expected, actual = (
        np.round(np.clip(image, 0, 1) * 255).astype(np.uint8) for image in (expected, actual)
    )
    return np.linalg.norm(srgb_to_oklab(expected) - srgb_to_oklab(actual), axis=2)


def _draw_difference(difference: np.ndarray, drawing: np.ndarray) -> np.ndarray:
    """Draw equal pixels black and large differences bright yellow."""
    strength = np.clip(difference / _FULL_DIFFERENCE, 0, 1)
    stops = np.array([0, 0.35, 0.7, 1])
    colors = np.array([[16, 16, 20], [150, 20, 90], [250, 110, 30], [255, 245, 120]])
    pixels = np.stack([np.interp(strength, stops, colors[:, axis]) for axis in range(3)], axis=2)
    return np.dstack([np.round(pixels), drawing * 255]).astype(np.uint8)

"""Tests for stages 4 to 8 on a generated sticker with known parts."""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np
import pytest

from vectorizer.image_io import SourceImage
from vectorizer.pipeline.runner import Pipeline
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages.registry import STAGES

WHITE = (255, 255, 255)
INK = (38, 19, 59)
SKIN = (232, 180, 215)
BLUSH = (239, 150, 179)
SCALE = 8
SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    """An outlined face with blush and an eye, inside a white border on transparency."""
    size = 160 * SCALE
    rgb = np.full((size, size, 3), WHITE, np.uint8)
    alpha = np.zeros((size, size), np.uint8)
    cv2.circle(alpha, (640, 640), 560, 255, -1)
    cv2.circle(rgb, (640, 640), 440, INK, -1)
    cv2.circle(rgb, (640, 640), 392, SKIN, -1)
    cv2.circle(rgb, (480, 720), 90, BLUSH, -1)
    cv2.circle(rgb, (760, 540), 120, INK, -1)
    cv2.circle(rgb, (760, 540), 76, WHITE, -1)
    small = cv2.resize(np.dstack([rgb, alpha]), (160, 160), interpolation=cv2.INTER_AREA)
    return Pipeline(SourceImage("id", "test", small, is_lossy=False), STAGES)


def run(pipeline: Pipeline, stage: str, values: Mapping[str, Any] | None = None) -> StageOutput:
    return pipeline.run(stage, values)[-1].output


def groups(output: StageOutput) -> dict[str, int]:
    root = ET.fromstring(output.data.svg)
    return {group.get("id"): len(group) for group in root.iter(f"{SVG}g")}


def test_cells_and_border_are_found(pipeline: Pipeline) -> None:
    data = run(pipeline, "base").data
    border, face, eye = data.cells[80, 18], data.cells[110, 80], data.cells[67, 95]
    assert data.is_border[border]
    assert not data.is_border[face]
    assert not data.is_border[eye]
    assert len({border, face, eye}) == 3


def test_fill_continues_under_ink_but_not_past_its_middle(pipeline: Pipeline) -> None:
    output = run(pipeline, "base", {"base": {"overlap": 20}})
    cells = output.data.extend(output.data.cells)
    row = cells[80]
    # The outline covers x = 25 to 31.
    assert row[29] == output.data.cells[80, 35]
    assert row[26] == output.data.cells[80, 18]


def test_click_turns_enclosed_white_into_border(pipeline: Pipeline) -> None:
    data = run(pipeline, "base", {"base": {"manual": [[95, 67, 1]]}}).data
    assert data.is_border[data.cells[67, 95]]


def test_blush_is_shading(pipeline: Pipeline) -> None:
    data = run(pipeline, "shading").data
    assert data.colors.size == 2
    assert data.shapes[90, 60] == 1
    assert data.shapes[110, 80] == 0


def test_edges_have_subpixel_precision(pipeline: Pipeline) -> None:
    shapes = run(pipeline, "edges").data.shapes
    ink = max((s for s in shapes if s.layer == "ink"), key=lambda s: len(s.loops[0]))
    outer = max(ink.loops, key=len)
    radius = np.linalg.norm(outer - (80.0625, 80.0625), axis=1)
    assert np.abs(radius - 55).max() < 0.25


def test_curves_need_few_points(pipeline: Pipeline) -> None:
    output = run(pipeline, "curves")
    visible = [shape for shape in output.data.shapes if shape.layer != "base"]
    assert all(loop.corners == 0 for shape in visible for loop in shape.loops)
    info = output.info
    assert info["Points"] < info["Points before"] / 20


def test_svg_has_named_groups_and_matches_the_original(pipeline: Pipeline) -> None:
    output = run(pipeline, "export")
    assert list(groups(output)) == ["border", "base", "shading", "ink"]
    assert float(output.info["Average difference"]) < 0.01


def test_border_can_be_left_out(pipeline: Pipeline) -> None:
    output = run(pipeline, "export", {"export": {"border": "remove"}})
    assert "border" not in groups(output)
    assert output.preview[80, 15, 3] == 0
    assert output.preview[110, 80, 3] == 255


def test_layers_leave_no_gaps(pipeline: Pipeline) -> None:
    preview = run(pipeline, "export", {"export": {"border": "remove"}}).preview
    y, x = np.mgrid[:160, :160] + 0.5
    inside = np.hypot(x - 80, y - 80) < 53
    assert (preview[inside][:, 3] == 255).all()


def test_fully_transparent_image_gives_an_empty_svg() -> None:
    source = SourceImage("id", "empty", np.zeros((30, 30, 4), np.uint8), is_lossy=False)
    output = Pipeline(source, STAGES).run("export")[-1].output
    assert groups(output) == {}


def test_image_without_ink_still_exports() -> None:
    pixels = np.full((40, 40, 4), 255, np.uint8)
    pixels[10:30, 10:30, :3] = SKIN
    source = SourceImage("id", "plain", pixels, is_lossy=False)
    output = Pipeline(source, STAGES).run("export", {"cleanup": {"background": "keep"}})[-1].output
    assert "ink" not in groups(output)
    assert float(output.info["Average difference"]) < 0.02

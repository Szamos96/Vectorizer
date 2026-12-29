"""Tests for tracing, rendering and curve fitting on shapes with known geometry."""

import numpy as np
import pytest

from vectorizer.geometry import raster, svg
from vectorizer.geometry.contours import signed_area, trace
from vectorizer.geometry.curves import fit_loop

SIZE = (60, 60)


def circle(radius: float, center: float = 30.3, count: int = 400) -> np.ndarray:
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack([center + radius * np.cos(angle), center + radius * np.sin(angle)], axis=1)


def render(*loops: np.ndarray) -> np.ndarray:
    return raster.coverage(loops, (0, 0), SIZE)


def test_rendered_area_is_exact() -> None:
    square = np.array([[10.25, 10.5], [30.75, 10.5], [30.75, 20.25], [10.25, 20.25]])
    covered = render(square)
    assert covered.sum() == pytest.approx(20.5 * 9.75, abs=1e-3)
    assert covered[10, 15] == pytest.approx(0.5)
    assert covered[15, 10] == pytest.approx(0.75)


def test_rendered_hole_is_empty() -> None:
    covered = render(circle(20), circle(10)[::-1])
    assert covered.sum() == pytest.approx(np.pi * (400 - 100), rel=1e-3)
    assert covered[30, 30] == pytest.approx(0, abs=1e-6)


def test_trace_finds_subpixel_edge() -> None:
    loops = trace(render(circle(15)))
    assert len(loops) == 1
    radius = np.linalg.norm(loops[0] - 30.3, axis=1)
    assert np.abs(radius - 15).max() < 0.2


def test_trace_separates_outline_and_hole() -> None:
    areas = sorted(signed_area(loop) for loop in trace(render(circle(20), circle(8)[::-1])))
    assert len(areas) == 2
    assert areas[0] < 0 < areas[1]


@pytest.mark.parametrize("radius", [3.0, 6.0, 20.0])
def test_circle_has_no_corners_and_few_segments(radius: float) -> None:
    fitted = fit_loop(trace(render(circle(radius)))[0], tolerance=0.3, corner_angle=35)
    assert fitted.corners == 0
    assert len(fitted.segments) <= 5
    error = np.abs(np.linalg.norm(fitted.flatten() - 30.3, axis=1) - radius)
    assert error.max() < 0.45


@pytest.mark.parametrize("angle", [0.0, 0.3, 0.7])
def test_square_keeps_four_sharp_corners(angle: float) -> None:
    corners = np.array([[-14, -9], [14, -9], [14, 9], [-14, 9]], np.float64)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = corners @ turn.T + 30.2
    fitted = fit_loop(trace(render(corners))[0], tolerance=0.3, corner_angle=35)
    assert fitted.corners == 4
    assert fitted.is_line.all()
    ends = fitted.segments[:, 0]
    distance = np.linalg.norm(corners[:, None] - ends[None], axis=2).min(axis=1)
    assert distance.max() < 0.35


def test_svg_path_is_compact() -> None:
    corners = np.array([[10.0, 10], [40, 10], [40, 30], [10, 30]])
    data = svg.curve_path([fit_loop(corners, 0.3, 35)])
    assert data.startswith("M")
    assert data.endswith("Z")
    assert data.count("L") == 3
    assert "C" not in data

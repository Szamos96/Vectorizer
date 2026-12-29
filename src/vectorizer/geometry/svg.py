"""Write shapes as SVG text."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from vectorizer.color import to_hex
from vectorizer.geometry.curves import CurveLoop


def curve_path(loops: Iterable[CurveLoop], digits: int = 2) -> str:
    """Return SVG path data for curve loops."""
    parts = []
    for loop in loops:
        points = np.round(loop.segments, digits)
        parts.append("M" + _pair(points[0, 0], digits))
        for index, (segment, is_line) in enumerate(zip(points, loop.is_line, strict=True)):
            if not is_line:
                parts.append("C" + " ".join(_pair(point, digits) for point in segment[1:]))
            elif index < len(points) - 1:
                parts.append("L" + _pair(segment[3], digits))
        parts.append("Z")
    return "".join(parts)


def polygon_path(loops: Iterable[np.ndarray], digits: int = 2) -> str:
    """Return SVG path data for closed polylines."""
    return "".join(
        "M" + "L".join(_pair(point, digits) for point in np.round(loop, digits)) + "Z"
        for loop in loops
    )


def path(data: str, color: Sequence[int]) -> str:
    """Return a filled path element."""
    return f'<path fill="{to_hex(np.array(color))}" fill-rule="evenodd" d="{data}"/>'


def outline(data: str, color: str, width: float) -> str:
    """Return an unfilled path element."""
    return f'<path fill="none" stroke="{color}" stroke-width="{width}" d="{data}"/>'


def document(width: int, height: int, groups: Mapping[str, Sequence[str]]) -> str:
    """Return a complete SVG document with one named group per entry; empty ones are left out."""
    body = "\n".join(
        f'<g id="{name}">\n' + "\n".join(elements) + "\n</g>"
        for name, elements in groups.items()
        if elements
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n{body}\n</svg>\n'
    )


def _pair(point: np.ndarray, digits: int) -> str:
    return " ".join(_number(value, digits) for value in point)


def _number(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text

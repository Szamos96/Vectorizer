"""Turn traced outlines into few smooth cubic Bezier curves with real corners."""

from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import pairwise

import numpy as np

# Outlines are resampled to this spacing in pixels.
_SPACING = 0.5
# Each side of a possible corner is judged on this range of samples. The nearest samples are
# skipped because antialiasing rounds them off.
_ARM_START = 2
_ARM_END = 12
_MIN_ARM_END = 5
# Corners closer together than this many samples compete; the clearest one wins.
_CORNER_SPACING = 5
# Typical misfit in pixels of a clean corner side; worse fits count less.
_ARM_MISFIT = 0.25
# Full-length arms this close to a line, in pixels, count as straight.
_STRAIGHT_MISFIT = 0.06
# A corner may move at most this far to where its two sides meet.
_MAX_CORNER_SHIFT = 1.5
_TANGENT_REACH = 6
_REFINEMENTS = 4
# Handles longer than this multiple of the chord make loops.
_MAX_HANDLE = 1.5


@dataclass(frozen=True)
class CurveLoop:
    """A closed chain of cubic Bezier segments.

    Attributes:
        segments: Control points, shape (n, 4, 2). Each segment starts where the last one ends.
        is_line: Whether a segment is straight, shape (n,).
        corners: Number of sharp corners.
    """

    segments: np.ndarray
    is_line: np.ndarray
    corners: int

    def flatten(self, steps: int = 16) -> np.ndarray:
        """Return the loop as a polyline with ``steps`` points per segment."""
        t = np.arange(steps) / steps
        return np.einsum("tk,nkd->ntd", _bernstein(t), self.segments).reshape(-1, 2)


def fit_loop(loop: np.ndarray, tolerance: float, corner_angle: float) -> CurveLoop:
    """Fit a closed outline.

    Args:
        loop: Closed polyline of shape (n, 2).
        tolerance: Largest allowed distance in pixels between outline and curve.
        corner_angle: Direction change in degrees from which a point is a sharp corner.
    """
    points = _resample(loop)
    corners, places = _find_corners(points, np.radians(corner_angle))
    if corners.size:
        _sharpen(points, corners, places)
        points = np.roll(points, -corners[0], axis=0)
        bounds = [*(corners - corners[0]).tolist(), len(points)]
    else:
        bounds = [0, len(points)]
    closed = np.vstack([points, points[:1]])

    seam = None
    if not corners.size:
        around = np.vstack([points[-_TANGENT_REACH:], points[: _TANGENT_REACH + 1]])
        seam = _unit(_slope(around, _TANGENT_REACH))
    segments, lines = [], []
    for start, end in pairwise(bounds):
        section = closed[start : end + 1]
        if corners.size and _distance_to_chord(section) <= tolerance / 2:
            segments.append(_straight(section[0], section[-1]))
            lines.append(True)
            continue
        fitted = _fit_section(section, tolerance, seam)
        segments += fitted
        lines += [False] * len(fitted)
    return CurveLoop(np.array(segments), np.array(lines), int(corners.size))


def _resample(loop: np.ndarray) -> np.ndarray:
    closed = np.vstack([loop, loop[:1]])
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    count = max(round(length[-1] / _SPACING), 8)
    wanted = np.arange(count) * length[-1] / count
    return np.stack([np.interp(wanted, length, closed[:, axis]) for axis in range(2)], axis=1)


# --- Corners -------------------------------------------------------------------------------


@lru_cache
def _arm_filters(end: int, degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares filters that fit a line or parabola to samples ``_ARM_START..end``.

    Returns:
        Weights for the position and the slope at sample 0, and the matrix giving the misfit.
    """
    offsets = np.arange(_ARM_START, end + 1, dtype=np.float64)
    basis = np.stack([offsets**power for power in range(degree + 1)], axis=1)
    solve = np.linalg.pinv(basis)
    return solve[0], solve[1], np.eye(offsets.size) - basis @ solve


def _fit_arms(arms: np.ndarray, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend each arm back to its sample; return position, slope and misfit there.

    Straight arms use a line, which is much less sensitive to noise than a parabola.
    """
    results = []
    for degree in (1, 2):
        position, slope, misfit = _arm_filters(end, degree)
        rest = np.einsum("jk,nkd->njd", misfit, arms)
        results.append(
            (
                np.einsum("k,nkd->nd", position, arms),
                np.einsum("k,nkd->nd", slope, arms),
                np.sqrt((rest**2).sum(axis=2).mean(axis=1)),
            )
        )
    line, parabola = results
    straight = line[2] <= _STRAIGHT_MISFIT * end / _ARM_END
    return (
        np.where(straight[:, None], line[0], parabola[0]),
        np.where(straight[:, None], line[1], parabola[1]),
        np.where(straight, line[2], parabola[2]),
    )


def _find_corners(points: np.ndarray, min_angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the sample numbers of sharp corners and their exact positions.

    The direction just before and just after every sample is estimated from each side. On a tight
    but smooth bend both agree; at a corner they do not.
    """
    count = len(points)
    end = min(_ARM_END, count // 6)
    if end < _MIN_ARM_END:
        return np.zeros(0, np.int64), np.zeros((0, 2))
    offsets = np.arange(_ARM_START, end + 1)
    index = np.arange(count)[:, None]
    after_point, out, after_error = _fit_arms(points[(index + offsets) % count], end)
    before_point, back, before_error = _fit_arms(points[(index - offsets) % count], end)

    angle = np.abs(_turn(-back, out))
    error = after_error + before_error
    # Short arms are less reliable, so small shapes need a clearer corner.
    required = min_angle * _ARM_END / end
    score = np.where(angle >= required, angle * np.exp(-error / _ARM_MISFIT), 0)
    # Beside a corner one arm still reaches across it, so keep only local peaks.
    reach = np.arange(-_CORNER_SPACING, _CORNER_SPACING + 1)
    score[score < score[(index + reach) % count].max(axis=1)] = 0
    chosen: list[int] = []
    for sample in np.argsort(-score, kind="stable").tolist():
        if score[sample] <= 0:
            break
        gaps = [abs(sample - other) for other in chosen]
        if all(min(gap, count - gap) >= _CORNER_SPACING for gap in gaps):
            chosen.append(sample)

    corners: dict[int, np.ndarray] = {}
    for sample in chosen:
        meeting = _meeting_point(
            before_point[sample], back[sample], after_point[sample], out[sample]
        )
        if meeting is None or np.linalg.norm(meeting - points[sample]) > _MAX_CORNER_SHIFT:
            meeting = points[sample]
        near = np.arange(sample - _ARM_START, sample + _ARM_START + 1) % count
        closest = int(near[np.linalg.norm(points[near] - meeting, axis=1).argmin()])
        corners[closest] = meeting
    order = sorted(corners)
    places = np.array([corners[sample] for sample in order]).reshape(-1, 2)
    return np.array(order, np.int64), places


def _sharpen(points: np.ndarray, corners: np.ndarray, places: np.ndarray) -> None:
    """Move corners to their exact place and straighten the rounded samples beside them."""
    count = len(points)
    points[corners] = places
    for corner in corners.tolist():
        for side in (-1, 1):
            anchor = points[(corner + side * (_ARM_START + 1)) % count]
            for step in range(1, _ARM_START + 1):
                sample = (corner + side * step) % count
                if sample in corners:
                    break
                share = step / (_ARM_START + 1)
                points[sample] = points[corner] * (1 - share) + anchor * share


def _turn(into: np.ndarray, out: np.ndarray) -> np.ndarray:
    cross = into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0]
    return np.arctan2(cross, (into * out).sum(axis=1))


def _meeting_point(p: np.ndarray, a: np.ndarray, q: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Return where the lines p + s*a and q + s*b meet, or None if they are parallel."""
    determinant = a[0] * b[1] - a[1] * b[0]
    if abs(determinant) < 1e-9:
        return None
    return p + a * (((q - p)[0] * b[1] - (q - p)[1] * b[0]) / determinant)


# --- Curve fitting -------------------------------------------------------------------------


def _fit_section(points: np.ndarray, tolerance: float, seam: np.ndarray | None) -> list[np.ndarray]:
    """Fit a smooth section: split where the fit is poor, then join again where possible."""
    last = len(points) - 1
    start = seam if seam is not None else _direction(points, 0)
    end = seam if seam is not None else _direction(points, last)

    @cache
    def tangent(sample: int) -> np.ndarray:
        if sample == 0:
            return start
        return end if sample == last else _direction(points, sample)

    def attempt(first: int, final: int) -> tuple[np.ndarray, float, int]:
        curve, error, worst = _fit_cubic(points[first : final + 1], tangent(first), tangent(final))
        return curve, error, first + worst

    pieces: list[tuple[int, int, np.ndarray]] = []
    pending = [(0, last)]
    while pending:
        first, final = pending.pop()
        curve, error, worst = attempt(first, final)
        if error <= tolerance or final - first < 4:
            pieces.append((first, final, curve))
            continue
        worst = min(max(worst, first + 2), final - 2)
        pending += [(worst, final), (first, worst)]

    position = 0
    while position + 1 < len(pieces):
        curve, error, _ = attempt(pieces[position][0], pieces[position + 1][1])
        # A closed smooth loop needs at least two segments.
        if error <= tolerance and not (seam is not None and len(pieces) == 2):
            merged = (pieces[position][0], pieces[position + 1][1], curve)
            pieces[position : position + 2] = [merged]
            position = max(position - 1, 0)
        else:
            position += 1
    return [curve for _, _, curve in pieces]


def _direction(points: np.ndarray, sample: int) -> np.ndarray:
    """Estimate the unit tangent at a sample from its neighbors in the same section."""
    first = max(sample - _TANGENT_REACH, 0)
    near = points[first : sample + _TANGENT_REACH + 1]
    return _unit(_slope(near, sample - first))


def _slope(points: np.ndarray, sample: int) -> np.ndarray:
    if len(points) < 4:
        return points[-1] - points[0]
    return _slope_weights(len(points), sample) @ points


@lru_cache
def _slope_weights(count: int, sample: int) -> np.ndarray:
    offsets = np.arange(count, dtype=np.float64) - sample
    basis = np.stack([np.ones_like(offsets), offsets, offsets**2], axis=1)
    return np.linalg.pinv(basis)[1]


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.hypot(vector[0], vector[1]))
    return vector / length if length > 1e-12 else np.array([1.0, 0.0])


def _bernstein(t: np.ndarray) -> np.ndarray:
    s = 1 - t
    return np.stack([s**3, 3 * s * s * t, 3 * s * t * t, t**3], axis=-1)


def _straight(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    return np.stack([start, start + (end - start) / 3, start + (end - start) * 2 / 3, end])


def _distance_to_chord(points: np.ndarray) -> float:
    chord = points[-1] - points[0]
    length = float(np.hypot(chord[0], chord[1]))
    if length < 1e-9:
        return np.inf
    offset = points - points[0]
    return float(np.abs(offset[:, 0] * chord[1] - offset[:, 1] * chord[0]).max() / length)


def _fit_cubic(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, float, int]:
    """Fit one cubic with fixed end points and end directions (Schneider's method).

    Returns:
        The control points, the largest distance to the samples and the worst sample.
    """
    first, last = points[0], points[-1]
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if length[-1] < 1e-9:
        return _straight(first, last), 0.0, 0
    t = length / length[-1]
    chord = float(np.linalg.norm(last - first))
    limit = _MAX_HANDLE * max(chord, float(length[-1]) / 2)
    best: tuple[np.ndarray, float, int] | None = None
    for _ in range(_REFINEMENTS):
        weights = _bernstein(t)
        rest = points - np.outer(weights[:, 0] + weights[:, 1], first)
        rest -= np.outer(weights[:, 2] + weights[:, 3], last)
        # Solve for the two handle lengths by least squares.
        c00 = weights[:, 1] @ weights[:, 1]
        c11 = weights[:, 2] @ weights[:, 2]
        c01 = -(weights[:, 1] @ weights[:, 2]) * (start @ end)
        x0 = (weights[:, 1] @ rest) @ start
        x1 = -(weights[:, 2] @ rest) @ end
        determinant = c00 * c11 - c01 * c01
        handles = (length[-1] / 3, length[-1] / 3)
        if abs(determinant) > 1e-12:
            solved = (
                (x0 * c11 - x1 * c01) / determinant,
                (c00 * x1 - c01 * x0) / determinant,
            )
            if 1e-3 * chord < min(solved) and max(solved) < limit:
                handles = solved
        curve = np.stack([first, first + handles[0] * start, last - handles[1] * end, last])
        offset = weights @ curve - points
        distance = np.hypot(offset[:, 0], offset[:, 1])
        worst = int(distance.argmax())
        if best is None or distance[worst] < best[1]:
            best = (curve, float(distance[worst]), worst)
        t = _closer_parameters(curve, offset, t)
    return best


def _closer_parameters(curve: np.ndarray, offset: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Move each parameter towards the curve point closest to its sample (one Newton step)."""
    s = 1 - t
    d = 3 * np.diff(curve, axis=0)
    dd = 2 * np.diff(d, axis=0)
    velocity = np.stack([s * s, 2 * s * t, t * t], axis=1) @ d
    acceleration = np.stack([s, t], axis=1) @ dd
    top = (offset * velocity).sum(axis=1)
    bottom = (velocity**2).sum(axis=1) + (offset * acceleration).sum(axis=1)
    moved = np.where(np.abs(bottom) > 1e-9, t - top / np.where(bottom == 0, 1, bottom), t)
    return np.maximum.accumulate(np.clip(moved, 0, 1))

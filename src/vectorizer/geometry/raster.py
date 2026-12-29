"""Render closed paths with exact area coverage, as a check that needs no browser."""

from collections.abc import Sequence

import numpy as np

# Pieces must be shorter than a pixel, so that each crosses at most one grid line per axis.
_MAX_PIECE = 0.9
# Smaller coverage is only rounding error.
_MIN_COVERAGE = 1e-4


def draw(
    canvas: np.ndarray, loops: Sequence[np.ndarray], color: Sequence[int], opacity: float = 1.0
) -> None:
    """Paint closed loops onto a premultiplied float RGBA canvas (0 to 1) in place.

    Holes must run in the opposite direction of the outline around them.
    """
    if not loops:
        return
    height, width = canvas.shape[:2]
    points = np.concatenate(loops)
    left, top = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + 1
    right, bottom = min(right, width), min(bottom, height)
    if left >= right or top >= bottom:
        return
    alpha = coverage(loops, (left, top), (bottom - top, right - left))[..., None] * opacity
    paint = np.array([*(channel / 255 for channel in color), 1.0], np.float32)
    window = canvas[top:bottom, left:right]
    window *= 1 - alpha
    window += alpha * paint


def coverage(
    loops: Sequence[np.ndarray], origin: tuple[int, int], shape: tuple[int, int]
) -> np.ndarray:
    """Return how much of each pixel the loops cover, from 0 to 1."""
    starts = np.concatenate(loops) - origin
    ends = np.concatenate([np.roll(loop, -1, axis=0) for loop in loops]) - origin
    height, width = shape
    limits = np.array([width, height], np.float64)
    starts, ends = np.clip(starts, 0, limits), np.clip(ends, 0, limits)

    counts = np.maximum(np.ceil(np.abs(ends - starts).max(axis=1) / _MAX_PIECE), 1).astype(int)
    index = np.repeat(np.arange(counts.size), counts)
    step = np.arange(index.size) - np.repeat(np.cumsum(counts) - counts, counts)
    delta = (ends - starts)[index] / counts[index][:, None]
    a = starts[index] + delta * step[:, None]
    b = a + delta

    cuts = np.sort(np.stack([_grid_crossing(a, b, 0), _grid_crossing(a, b, 1)], axis=1), axis=1)
    times = np.concatenate([np.zeros((len(a), 1)), cuts, np.ones((len(a), 1))], axis=1)
    p = (a[:, None] + (b - a)[:, None] * times[:, :-1, None]).reshape(-1, 2)
    q = (a[:, None] + (b - a)[:, None] * times[:, 1:, None]).reshape(-1, 2)

    # Each piece now lies in one pixel. It adds its height there, and to all pixels to the right.
    middle = (p + q) / 2
    col = np.clip(np.floor(middle[:, 0]).astype(int), 0, width)
    row = np.clip(np.floor(middle[:, 1]).astype(int), 0, height - 1)
    rise = q[:, 1] - p[:, 1]
    share = middle[:, 0] - col
    stride = width + 2
    size = height * stride
    total = np.bincount(row * stride + col, rise * (1 - share), size)
    total += np.bincount(row * stride + col + 1, rise * share, size)
    covered = np.abs(np.cumsum(total.reshape(height, stride), axis=1))[:, :width]
    covered[covered < _MIN_COVERAGE] = 0
    return np.minimum(covered, 1).astype(np.float32)


def to_rgba8(canvas: np.ndarray) -> np.ndarray:
    """Convert a premultiplied float canvas to normal uint8 RGBA."""
    alpha = canvas[..., 3:]
    rgb = canvas[..., :3] / np.maximum(alpha, 1e-6)
    return np.round(np.clip(np.dstack([rgb, alpha]), 0, 1) * 255).astype(np.uint8)


def _grid_crossing(a: np.ndarray, b: np.ndarray, axis: int) -> np.ndarray:
    """Return where between a and b a grid line is crossed, or 0 if none is."""
    start, end = a[:, axis], b[:, axis]
    line = np.floor(np.maximum(start, end))
    crossed = line > np.minimum(start, end)
    span = np.where(crossed, end - start, 1.0)
    return np.where(crossed, (line - start) / span, 0.0)

"""Trace sub-pixel outlines from a coverage field with marching squares."""

import numpy as np

_LEVEL = 0.5
# Sides of a square between four pixel centers.
_TOP, _RIGHT, _BOTTOM, _LEFT = range(4)
# Directed steps by case, with the inside always on the right-hand side.
# Bits: 1 top left, 2 top right, 4 bottom right, 8 bottom left.
_STEPS = {
    1: ((_TOP, _LEFT),),
    2: ((_RIGHT, _TOP),),
    3: ((_RIGHT, _LEFT),),
    4: ((_BOTTOM, _RIGHT),),
    6: ((_BOTTOM, _TOP),),
    7: ((_BOTTOM, _LEFT),),
    8: ((_LEFT, _BOTTOM),),
    9: ((_TOP, _BOTTOM),),
    11: ((_RIGHT, _BOTTOM),),
    12: ((_LEFT, _RIGHT),),
    13: ((_TOP, _RIGHT),),
    14: ((_LEFT, _TOP),),
}
# Diagonal cases, depending on whether the center is inside.
_SPLIT_STEPS = {5: ((_TOP, _LEFT), (_BOTTOM, _RIGHT)), 10: ((_RIGHT, _TOP), (_LEFT, _BOTTOM))}
_JOINED_STEPS = {5: ((_TOP, _RIGHT), (_BOTTOM, _LEFT)), 10: ((_LEFT, _TOP), (_RIGHT, _BOTTOM))}


def trace(field: np.ndarray) -> list[np.ndarray]:
    """Return the closed outlines where a coverage field crosses one half.

    Args:
        field: Coverage from 0 to 1 per pixel, valid at the pixel centers.

    Returns:
        Loops of shape (n, 2) holding x, y in pixel units, where the top left pixel covers 0 to 1.
        Outer outlines and holes run in opposite directions.
    """
    padded = np.pad(field.astype(np.float64), 1)
    inside = padded > _LEVEL
    case = (
        inside[:-1, :-1] * 1 + inside[:-1, 1:] * 2 + inside[1:, 1:] * 4 + inside[1:, :-1] * 8
    ).astype(np.uint8)
    starts, ends = _collect_steps(padded, case)
    if not starts.size:
        return []
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    points = _crossings(padded, starts)
    following = np.searchsorted(starts, ends).tolist()

    loops = []
    used = bytearray(len(following))
    for first in range(len(following)):
        if used[first]:
            continue
        loop = []
        current = first
        while not used[current]:
            used[current] = 1
            loop.append(current)
            current = following[current]
        loops.append(points[loop])
    return loops


def signed_area(loop: np.ndarray) -> float:
    """Return the enclosed area of a closed loop; the sign tells its direction."""
    x, y = loop[:, 0], loop[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _collect_steps(padded: np.ndarray, case: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = padded.shape[1]
    starts, ends = [], []

    def add(rows: np.ndarray, cols: np.ndarray, steps: tuple[tuple[int, int], ...]) -> None:
        for start, end in steps:
            starts.append(_side_id(rows, cols, start, width))
            ends.append(_side_id(rows, cols, end, width))

    rows, cols = np.nonzero((case > 0) & (case < 15))
    cases = case[rows, cols]
    for number, steps in _STEPS.items():
        chosen = cases == number
        add(rows[chosen], cols[chosen], steps)
    for number in _SPLIT_STEPS:
        chosen = cases == number
        r, c = rows[chosen], cols[chosen]
        center = padded[r, c] + padded[r, c + 1] + padded[r + 1, c + 1] + padded[r + 1, c]
        joined = center > 4 * _LEVEL
        add(r[joined], c[joined], _JOINED_STEPS[number])
        add(r[~joined], c[~joined], _SPLIT_STEPS[number])
    return np.concatenate(starts), np.concatenate(ends)


def _side_id(rows: np.ndarray, cols: np.ndarray, side: int, width: int) -> np.ndarray:
    """Number each side by its first pixel: even for horizontal, odd for vertical sides."""
    rows = rows + (side == _BOTTOM)
    cols = cols + (side == _RIGHT)
    return (rows.astype(np.int64) * width + cols) * 2 + (side in (_LEFT, _RIGHT))


def _crossings(padded: np.ndarray, sides: np.ndarray) -> np.ndarray:
    vertical = sides % 2
    rows, cols = np.divmod(sides // 2, padded.shape[1])
    first = padded[rows, cols]
    second = padded[rows + vertical, cols + 1 - vertical]
    position = (_LEVEL - first) / (second - first)
    # Minus one for the padding, plus one half because values belong to pixel centers.
    x = cols - 0.5 + position * (1 - vertical)
    y = rows - 0.5 + position * vertical
    return np.stack([x, y], axis=1)

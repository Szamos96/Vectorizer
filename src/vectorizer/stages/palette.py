"""Stage 2: find the flat areas and the real colors of the drawing.

1. Find flat cores: pixels whose surroundings have (almost) one color. Antialiased pixels
   are never flat, so they cannot become colors.
2. Grow the cores over the remaining edge pixels, best color match first.
3. Rescue thin details that have no flat core but are not a blend of their neighbors.
4. Join neighboring areas where the image shows no real edge between them.
5. Group the areas into palette colors. Areas that touch with a real edge between them
   never share a color, which keeps e.g. a dark dress apart from the ink.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph

from vectorizer.color import oklab_to_srgb, to_hex
from vectorizer.image_io import SourceImage
from vectorizer.pipeline.params import slider
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages.cleanup import CleanupData

MAX_COLORS = 254

_LOSSY_FLATNESS = 0.025

_VISIBLE_ALPHA = 128
_MIN_CORE_AREA = 4
_NEIGHBOR_STEPS = ((0, 1), (0, -1), (1, 0), (-1, 0))
# Growth passes: each allows a larger color difference than the one before.
_GROWTH_LIMITS = (0.03, 0.08, 0.16, np.inf)
# A detail must differ this much from every blend of the colors around it.
_DETAIL_CONTRAST = 0.05
# Sharpening halos overshoot the blend of two colors by up to this fraction.
_HALO_OVERSHOOT = 0.1
_DETAIL_SEARCH_RADIUS = 4
# Neighboring pixels with a larger color step belong to different details.
_DETAIL_STEP = 0.08
# Lossy formats store color more coarsely than lightness, so color bleeds over thin edges.
_LOSSY_DETAIL_WEIGHTS = np.array([1.0, 0.5, 0.5], np.float32)
# Contrast at which a spot of exactly "smallest detail" pixels survives.
_FULL_CONTRAST = 0.15
_MAX_SLIVER_RADIUS = 1.5
_SLIVER_TOLERANCE = 0.04
# A blend lies along both of its colors, so each must share this much of the sliver's border.
_MIN_SLIVER_CONTACT = 0.2
# Color groups below this many pixels cannot veto a merge.
_MIN_VETO_AREA = 200
_MIN_VETO_DIFFERENCE = 0.025
# Hue shifts are more visible than equal lightness shifts, so they count more in grouping.
_GROUPING_WEIGHTS = np.array([1.0, 2.0, 2.0])
_MAX_REFINEMENTS = 10


@dataclass(frozen=True)
class PaletteParams:
    """Settings of the palette stage. Color distances are in OKLab units."""

    flatness: float = slider(
        0.02,
        low=0.005,
        high=0.06,
        step=0.0025,
        label="Flatness",
        help_text="Color variation still counted as flat. Raise it for noisy images.",
    )
    edge_contrast: float = slider(
        0.025,
        low=0.005,
        high=0.1,
        step=0.0025,
        label="Edge contrast",
        help_text="Neighboring areas join when the step between them is smaller than this.",
    )
    color_merge: float = slider(
        0.03,
        low=0.0,
        high=0.12,
        step=0.0025,
        label="Merge similar colors",
        help_text="Areas anywhere in the image share a color when they differ less than this.",
    )
    min_detail: int = slider(
        12,
        low=1,
        high=200,
        step=1,
        label="Smallest detail",
        help_text="Size in pixels of the smallest strong spot to keep. Faint ones must be larger.",
    )


@dataclass(frozen=True)
class PaletteData:
    """Flat areas and their colors.

    Attributes:
        colors: OKLab palette, shape (n, 3), largest share first.
        areas: int32 map of area numbers; 0 is transparent.
        area_colors: Palette index by area number; entry 0 is unused.
    """

    colors: np.ndarray
    areas: np.ndarray
    area_colors: np.ndarray


def suggest_params(source: SourceImage) -> dict[str, Any]:
    """Accept more variation as flat in formats with compression noise."""
    return {"flatness": _LOSSY_FLATNESS} if source.is_lossy else {}


def run(source: SourceImage, earlier: Mapping[str, Any], params: PaletteParams) -> StageOutput:
    """Find areas and palette of the cleaned image. See the module description."""
    cleaned: CleanupData = earlier["cleanup"]
    visible = cleaned.alpha >= _VISIBLE_ALPHA
    full_areas = np.zeros(visible.shape, np.int32)
    if not visible.any():
        data = PaletteData(np.zeros((0, 3), np.float32), full_areas, np.zeros(1, np.int32))
        return _build_output(data, cleaned.alpha)

    window = ndimage.find_objects(visible.astype(np.uint8))[0]
    areas = _find_areas(cleaned.lab[window], visible[window], params, is_lossy=source.is_lossy)
    full_areas[window] = areas
    colors, area_colors = _group_colors(cleaned.lab[window], areas, params.color_merge)
    return _build_output(PaletteData(colors, full_areas, area_colors), cleaned.alpha)


def _build_output(data: PaletteData, alpha: np.ndarray) -> StageOutput:
    index_map = np.where(data.areas > 0, data.area_colors[data.areas] + 1, 0).astype(np.uint8)
    rgb = oklab_to_srgb(data.colors)
    lookup = np.vstack([np.zeros((1, 3), np.uint8), rgb])
    preview = np.dstack([lookup[index_map], np.where(index_map > 0, alpha, 0).astype(np.uint8)])
    counts = np.bincount(index_map.ravel(), minlength=len(rgb) + 1)[1:]
    total = max(int(counts.sum()), 1)
    swatches = [
        {"hex": to_hex(color), "share": int(count) / total, "pixels": int(count)}
        for color, count in zip(rgb, counts, strict=True)
    ]
    info = {"Colors": len(rgb), "Flat areas": int(data.areas.max()), "swatches": swatches}
    return StageOutput(data, preview, info, index_map)


# --- Areas ---------------------------------------------------------------------------------


def _find_areas(
    lab: np.ndarray, visible: np.ndarray, params: PaletteParams, *, is_lossy: bool
) -> np.ndarray:
    cores = _flat_cores(lab, visible, params.flatness)
    areas, reference = _grow(lab, visible, cores)
    weights = _LOSSY_DETAIL_WEIGHTS if is_lossy else np.ones(3, np.float32)
    details = _missed_details(lab * weights, areas, reference * weights, cores, params.min_detail)
    if details.any():
        cores = np.where(details > 0, details + cores.max(), cores)
        areas, reference = _grow(lab, visible, cores)
    areas = _join_without_edge(areas, reference, params.edge_contrast)
    areas = _dissolve_specks(lab, areas, params.min_detail)
    return _renumber(areas)


def _flat_cores(lab: np.ndarray, visible: np.ndarray, flatness: float) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    spread = np.linalg.norm(cv2.dilate(lab, kernel) - cv2.erode(lab, kernel), axis=2)
    flat = ((spread < flatness) & visible).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    labels[stats[labels, cv2.CC_STAT_AREA] < _MIN_CORE_AREA] = 0
    return labels


def _shifted(array: np.ndarray, step: tuple[int, int]) -> np.ndarray:
    """Return the neighbor's value for every pixel; zero outside the image."""
    result = np.zeros_like(array)
    dy, dx = step
    height, width = array.shape[:2]
    target = (slice(max(-dy, 0), height - max(dy, 0)), slice(max(-dx, 0), width - max(dx, 0)))
    origin = (slice(max(dy, 0), height - max(-dy, 0)), slice(max(dx, 0), width - max(-dx, 0)))
    result[target] = array[origin]
    return result


def _grow(lab: np.ndarray, visible: np.ndarray, cores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spread the cores over all visible pixels, best color match first.

    Returns:
        The area map, and for each pixel the core color it was reached from.
    """
    areas = cores.astype(np.int32)
    reference = np.where(areas[..., None] > 0, lab, 0).astype(np.float32)
    for limit in _GROWTH_LIMITS:
        while True:
            touching = cv2.dilate((areas > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            rows, cols = np.nonzero(touching & visible & (areas == 0))
            if not _grow_once(lab, areas, reference, rows, cols, limit):
                break
    # Visible islands without any core become areas of their own.
    leftover = visible & (areas == 0)
    if leftover.any():
        _, labels = cv2.connectedComponents(leftover.astype(np.uint8), connectivity=8)
        areas[leftover] = labels[leftover] + areas.max()
        reference[leftover] = lab[leftover]
    return areas, reference


def _grow_once(
    lab: np.ndarray,
    areas: np.ndarray,
    reference: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    limit: float,
) -> bool:
    """Assign the given pixels to their best matching neighbor; return whether any changed."""
    if not rows.size:
        return False
    height, width = areas.shape
    best = np.full(rows.size, np.inf, np.float32)
    best_area = np.zeros(rows.size, np.int32)
    best_reference = np.zeros((rows.size, 3), np.float32)
    colors = lab[rows, cols]
    for dy, dx in _NEIGHBOR_STEPS:
        near_rows, near_cols = rows + dy, cols + dx
        inside = (near_rows >= 0) & (near_rows < height) & (near_cols >= 0) & (near_cols < width)
        near_rows, near_cols = near_rows.clip(0, height - 1), near_cols.clip(0, width - 1)
        near_area = areas[near_rows, near_cols]
        near_reference = reference[near_rows, near_cols]
        distance = np.linalg.norm(colors - near_reference, axis=1)
        better = inside & (near_area > 0) & (distance < best)
        best[better] = distance[better]
        best_area[better] = near_area[better]
        best_reference[better] = near_reference[better]
    accepted = (best_area > 0) & (best <= limit)
    areas[rows[accepted], cols[accepted]] = best_area[accepted]
    reference[rows[accepted], cols[accepted]] = best_reference[accepted]
    return bool(accepted.any())


def _missed_details(
    lab: np.ndarray, areas: np.ndarray, reference: np.ndarray, cores: np.ndarray, min_area: int
) -> np.ndarray:
    """Label thin shapes that no blend of the surrounding colors can explain."""
    error = np.linalg.norm(lab - reference, axis=2)
    rows, cols = np.nonzero((error > _DETAIL_CONTRAST) & (areas > 0) & (cores == 0))
    details = np.zeros(areas.shape, np.int32)
    if not rows.size:
        return details

    height, width = areas.shape
    colors, own = lab[rows, cols], reference[rows, cols]
    unexplained = error[rows, cols]
    for distance in range(1, _DETAIL_SEARCH_RADIUS + 1):
        for dy in (-distance, 0, distance):
            for dx in (-distance, 0, distance):
                other = reference[(rows + dy).clip(0, height - 1), (cols + dx).clip(0, width - 1)]
                unexplained = np.minimum(
                    unexplained, _distance_to_blend(colors, own, other, _HALO_OVERSHOOT)
                )

    is_detail = unexplained > _DETAIL_CONTRAST
    rows, cols = rows[is_detail], cols[is_detail]
    labels = _connect_similar(lab, rows, cols)
    keep = np.bincount(labels) >= max(min_area // 2, 1)
    details[rows, cols] = np.where(keep[labels], labels + 1, 0)
    return details


def _connect_similar(lab: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Number the connected groups of the given pixels, separating where the color jumps."""
    height, width = lab.shape[:2]
    index = np.full((height + 2, width + 2), -1, np.int64)
    index[rows + 1, cols + 1] = np.arange(rows.size)
    starts, ends = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        neighbor = index[rows + 1 + dy, cols + 1 + dx]
        pixel = np.nonzero(neighbor >= 0)[0]
        neighbor = neighbor[pixel]
        step = lab[rows[pixel], cols[pixel]] - lab[rows[neighbor], cols[neighbor]]
        close = np.linalg.norm(step, axis=1) < _DETAIL_STEP
        starts.append(pixel[close])
        ends.append(neighbor[close])
    start, end = np.concatenate(starts), np.concatenate(ends)
    links = sparse.coo_matrix((np.ones(start.size), (start, end)), (rows.size, rows.size))
    return csgraph.connected_components(links, directed=False)[1]


def _distance_to_blend(
    colors: np.ndarray, first: np.ndarray, second: np.ndarray, overshoot: float = 0.0
) -> np.ndarray:
    """Distance of each color to the straight line between two other colors.

    ``overshoot`` lengthens the line at both ends by that fraction.
    """
    direction = second - first
    length = np.maximum((direction**2).sum(axis=-1), 1e-9)
    position = np.clip(
        ((colors - first) * direction).sum(axis=-1) / length, -overshoot, 1 + overshoot
    )
    return np.linalg.norm(colors - first - position[..., None] * direction, axis=-1)


def _borders(
    areas: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Describe where areas touch: lower id, higher id, contact length, summed color step."""
    firsts, seconds, steps = [], [], []
    for near, far in (
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        a, b = areas[near], areas[far]
        contact = (a != b) & (a > 0) & (b > 0)
        a, b = a[contact], b[contact]
        step = reference[far][contact] - reference[near][contact]
        firsts.append(np.minimum(a, b))
        seconds.append(np.maximum(a, b))
        steps.append(np.where((a < b)[:, None], step, -step))
    first, second = np.concatenate(firsts), np.concatenate(seconds)
    return _sum_by_pair(first, second, np.ones(first.size), np.concatenate(steps))


def _sum_by_pair(
    first: np.ndarray, second: np.ndarray, length: np.ndarray, step: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = int(second.max(initial=0)) + 1
    pairs, inverse = np.unique(first.astype(np.int64) * base + second, return_inverse=True)
    total_length = np.bincount(inverse, length, pairs.size)
    total_step = np.stack(
        [np.bincount(inverse, step[:, axis], pairs.size) for axis in range(3)], axis=1
    )
    return pairs // base, pairs % base, total_length, total_step


def _join_without_edge(areas: np.ndarray, reference: np.ndarray, contrast: float) -> np.ndarray:
    """Join areas whose average color step along their shared border is small.

    Averaging the signed step cancels noise. Each round joins only pairs that are each other's
    closest neighbor, then measures again, so errors cannot chain through a weak spot.
    """
    count = int(areas.max()) + 1
    mapping = np.arange(count)
    first, second, length, step = _borders(areas, reference)
    while first.size:
        difference = np.linalg.norm(step, axis=1) / length
        closest = np.full(count, np.inf)
        np.minimum.at(closest, first, difference)
        np.minimum.at(closest, second, difference)
        join = (
            (difference < contrast)
            & (difference <= closest[first])
            & (difference <= closest[second])
        )
        if not join.any():
            break
        links = sparse.coo_matrix(
            (np.ones(int(join.sum())), (first[join], second[join])), (count, count)
        )
        _, merged = csgraph.connected_components(links, directed=False)
        mapping = merged[mapping]
        first, second = merged[first], merged[second]
        keep = first != second
        first, second, length, step = first[keep], second[keep], length[keep], step[keep]
        swap = first > second
        first, second = np.where(swap, second, first), np.where(swap, first, second)
        step = np.where(swap[:, None], -step, step)
        first, second, length, step = _sum_by_pair(first, second, length, step)
    # Id 0 has no borders, so it stays alone; shift the others to keep 0 for transparent.
    return np.where(areas > 0, mapping[areas] + 1, 0).astype(np.int32)


def _dissolve_specks(lab: np.ndarray, areas: np.ndarray, min_detail: int) -> np.ndarray:
    """Give noise specks and thin blend slivers back to the areas around them."""
    areas = _renumber(areas)
    sizes = np.bincount(areas.ravel())
    means = mean_colors(lab, areas)
    first, second, length, _ = _borders(areas, means[areas])
    radius = ndimage.maximum(
        cv2.distanceTransform(_interior(areas), cv2.DIST_L2, 3), areas, np.arange(sizes.size)
    )
    weak = np.zeros(sizes.size, bool)
    largest_candidate = min_detail * _FULL_CONTRAST / 0.02
    for area in range(1, sizes.size):
        thin = radius[area] <= _MAX_SLIVER_RADIUS
        if not thin and sizes[area] > largest_candidate:
            continue
        neighbors = np.concatenate([second[first == area], first[second == area]])
        contact = np.concatenate([length[first == area], length[second == area]])
        if not neighbors.size:
            continue
        near = means[neighbors]
        contrast = np.linalg.norm(near - means[area], axis=1).min()
        required = min_detail * max(_FULL_CONTRAST / max(contrast, 1e-6), 1.0)
        beside = near[contact >= _MIN_SLIVER_CONTACT * contact.sum()]
        weak[area] = sizes[area] < required or (thin and _is_blend(means[area], beside))
    if not weak.any() or weak[1:].all():
        return areas
    grown, _ = _grow(lab, areas > 0, np.where(weak[areas], 0, areas))
    return grown


def _interior(areas: np.ndarray) -> np.ndarray:
    """Mark pixels whose four neighbors all belong to the same area."""
    same = np.ones(areas.shape, bool)
    for step in _NEIGHBOR_STEPS:
        same &= _shifted(areas, step) == areas
    return same.astype(np.uint8)


def _is_blend(color: np.ndarray, neighbors: np.ndarray) -> bool:
    """Whether the color lies between two of the neighboring colors."""
    if len(neighbors) < 2:
        return False
    distance = _distance_to_blend(color, neighbors[:, None], neighbors[None, :])
    return bool(distance.min() < _SLIVER_TOLERANCE)


def mean_colors(lab: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Average color by area, using interior pixels where the area has any."""
    count = int(areas.max()) + 1
    flat_areas = areas.ravel()
    inside = _interior(areas).ravel().astype(np.float64)
    inside_count = np.bincount(flat_areas, inside, count)
    weights = np.where(inside_count[flat_areas] > 0, inside, 1.0)
    total = np.maximum(np.bincount(flat_areas, weights, count), 1.0)
    channels = [
        np.bincount(flat_areas, weights * lab[..., axis].ravel(), count) / total
        for axis in range(3)
    ]
    return np.stack(channels, axis=1).astype(np.float32)


def _renumber(areas: np.ndarray) -> np.ndarray:
    """Number the areas 1..n without holes, keeping 0 for transparent."""
    used = np.unique(areas)
    lookup = np.zeros(int(areas.max()) + 1, np.int32)
    used = used[used > 0]
    lookup[used] = np.arange(1, used.size + 1)
    return lookup[areas]


# --- Colors --------------------------------------------------------------------------------


def _group_colors(
    lab: np.ndarray, areas: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Group area colors into a palette.

    Returns:
        The palette, and the palette index by area number.
    """
    means = mean_colors(lab, areas).astype(np.float64)[1:]
    sizes = np.bincount(areas.ravel(), minlength=len(means) + 1)[1:].astype(np.float64)
    veto = _visible_differences(areas, means, sizes)
    weighted = means * _GROUPING_WEIGHTS
    group = _merge_closest(weighted, sizes, veto, threshold)
    group = _move_to_best_group(weighted, sizes, veto, group)

    totals = np.bincount(group, sizes)
    order = np.argsort(-totals, kind="stable")
    position = np.empty(order.size, np.int32)
    position[order] = np.arange(order.size)
    colors = _group_means(means, sizes, group)[order]
    return colors.astype(np.float32), np.concatenate([[0], position[group]])


def _visible_differences(areas: np.ndarray, means: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Mark pairs of touching areas that must not share a color."""
    first, second, _, _ = _borders(areas, means[np.maximum(areas - 1, 0)])
    first, second = first - 1, second - 1
    difference = np.linalg.norm(means[first] - means[second], axis=1)
    strong = (np.minimum(sizes[first], sizes[second]) >= _MIN_VETO_AREA) & (
        difference >= _MIN_VETO_DIFFERENCE
    )
    veto = np.zeros((len(means), len(means)), bool)
    veto[first[strong], second[strong]] = True
    return veto | veto.T


def _merge_closest(
    colors: np.ndarray, sizes: np.ndarray, veto: np.ndarray, threshold: float
) -> np.ndarray:
    """Merge the closest pair of groups until all differ enough; return group numbers."""
    colors, sizes, veto = colors.copy(), sizes.copy(), veto.copy()
    count = len(colors)
    distance = np.linalg.norm(colors[:, None] - colors[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    group = np.arange(count)
    for alive in range(count, 1, -1):
        too_many = alive > MAX_COLORS
        allowed = np.where(veto, np.inf, distance)
        if too_many and np.isinf(allowed.min()):
            allowed = distance
        keep, drop = np.unravel_index(int(allowed.argmin()), allowed.shape)
        closest = allowed[keep, drop]
        if np.isinf(closest) or (closest >= threshold and not too_many):
            break
        weight = sizes[keep] + sizes[drop]
        colors[keep] = (colors[keep] * sizes[keep] + colors[drop] * sizes[drop]) / weight
        sizes[keep], sizes[drop] = weight, 0
        veto[keep] |= veto[drop]
        veto[:, keep] |= veto[:, drop]
        group[group == drop] = keep
        to_keep = np.where(sizes > 0, np.linalg.norm(colors - colors[keep], axis=1), np.inf)
        to_keep[keep] = np.inf
        distance[keep] = distance[:, keep] = to_keep
        distance[drop] = distance[:, drop] = np.inf
    return np.unique(group, return_inverse=True)[1]


def _move_to_best_group(
    colors: np.ndarray, sizes: np.ndarray, veto: np.ndarray, group: np.ndarray
) -> np.ndarray:
    """Move each area to the closest group it may join, since early merges shift colors."""
    group = group.copy()
    for _ in range(_MAX_REFINEMENTS):
        centers = _group_means(colors, sizes, group)
        distance = np.linalg.norm(colors[:, None] - centers[None], axis=2)
        moved = False
        for area in np.nonzero(distance.argmin(axis=1) != group)[0]:
            options = distance[area].copy()
            options[group[veto[area]]] = np.inf
            best = int(options.argmin())
            if options[best] < distance[area, group[area]]:
                group[area] = best
                moved = True
        group = np.unique(group, return_inverse=True)[1]
        if not moved:
            break
    return group


def _group_means(colors: np.ndarray, sizes: np.ndarray, group: np.ndarray) -> np.ndarray:
    totals = np.bincount(group, sizes)
    return np.stack(
        [np.bincount(group, sizes * colors[:, axis]) / totals for axis in range(3)], axis=1
    )

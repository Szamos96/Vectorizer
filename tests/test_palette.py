"""Palette stage tests on generated images with known colors."""

import cv2
import numpy as np
import pytest

from vectorizer.color import srgb_to_oklab
from vectorizer.image_io import SourceImage
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages import cleanup, palette

WHITE = (255, 255, 255)
SKIN = (232, 180, 215)
INK = (0x26, 0x13, 0x3B)
DRESS = (0x3A, 0x2C, 0x47)
CLOSE = 0.015
SCALE = 8


def run_palette(
    rgb: np.ndarray, alpha: np.ndarray | None = None, *, is_lossy: bool = False, **settings: float
) -> StageOutput:
    if alpha is None:
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
    cleaned = cleanup.CleanupData(srgb_to_oklab(rgb), alpha, background_removed=False)
    source = SourceImage("id", "test", np.dstack([rgb, alpha]), is_lossy)
    return palette.run(source, {"cleanup": cleaned}, palette.PaletteParams(**settings))


def canvas(color: tuple[int, int, int], size: int = 120) -> np.ndarray:
    return np.full((size * SCALE, size * SCALE, 3), color, np.uint8)


def antialias(large: np.ndarray) -> np.ndarray:
    size = large.shape[0] // SCALE
    return cv2.resize(large, (size, size), interpolation=cv2.INTER_AREA)


def assert_colors(output: StageOutput, expected: list[tuple[int, int, int]]) -> None:
    found = output.data.colors
    assert len(found) == len(expected)
    for color in expected:
        target = srgb_to_oklab(np.array(color, np.uint8))
        assert np.linalg.norm(found - target, axis=1).min() < CLOSE


def test_antialiased_edges_do_not_become_colors() -> None:
    image = canvas(WHITE)
    cv2.circle(image, (480, 480), 330, INK, -1)
    cv2.circle(image, (480, 480), 270, SKIN, -1)
    assert_colors(run_palette(antialias(image)), [WHITE, INK, SKIN])


def test_noise_does_not_add_colors() -> None:
    image = canvas(SKIN)
    cv2.rectangle(image, (200, 200), (700, 700), DRESS, -1)
    noise = np.random.default_rng(1).normal(0, 1.0, (120, 120, 3))
    noisy = np.clip(antialias(image) + noise, 0, 255).astype(np.uint8)
    assert_colors(run_palette(noisy), [SKIN, DRESS])


def test_dress_and_ink_stay_separate_even_with_strong_merging() -> None:
    image = canvas(WHITE)
    cv2.rectangle(image, (160, 160), (800, 800), INK, -1)
    cv2.rectangle(image, (240, 240), (720, 720), DRESS, -1)
    assert_colors(run_palette(antialias(image), color_merge=0.12), [WHITE, INK, DRESS])


def test_soft_gradient_stays_one_area() -> None:
    ramp = np.linspace(0, 12, 120)[None, :, None]
    image = np.broadcast_to(np.array(SKIN) - ramp, (120, 120, 3)).round().astype(np.uint8)
    assert run_palette(image).info["Flat areas"] == 1


def test_small_strong_detail_survives() -> None:
    image = canvas(INK)
    fang = np.array([[440, 440], [500, 440], [470, 510]])
    cv2.fillPoly(image, [fang], WHITE)
    output = run_palette(antialias(image))
    assert_colors(output, [INK, WHITE])


def test_thin_line_without_flat_core_survives() -> None:
    image = canvas(SKIN)
    cv2.rectangle(image, (200, 472), (760, 487), INK, -1)
    assert len(run_palette(antialias(image)).data.colors) == 2


def test_specks_are_removed() -> None:
    image = np.full((60, 60, 3), SKIN, np.uint8)
    image[30, 30] = INK
    assert_colors(run_palette(image), [SKIN])


def test_shares_ignore_transparent_pixels() -> None:
    image = np.full((60, 60, 3), SKIN, np.uint8)
    image[:, 15:30] = INK
    alpha = np.full((60, 60), 255, np.uint8)
    alpha[:, 30:] = 0
    output = run_palette(image, alpha)
    shares = [swatch["share"] for swatch in output.info["swatches"]]
    assert shares == pytest.approx([0.5, 0.5], abs=0.04)
    assert (output.index_map[:, 30:] == 0).all()


def test_fully_transparent_image_has_no_colors() -> None:
    output = run_palette(np.zeros((20, 20, 3), np.uint8), np.zeros((20, 20), np.uint8))
    assert output.info["swatches"] == []


def test_color_bleeding_over_a_thin_outline_adds_no_colors() -> None:
    gold = (246, 192, 74)
    image = np.full((80, 80, 3), WHITE, np.uint8)
    cv2.rectangle(image, (15, 15), (65, 65), INK, -1)
    cv2.rectangle(image, (19, 19), (61, 61), (0x30, 0x18, 0x1C), -1)
    cv2.rectangle(image, (20, 20), (60, 60), gold, -1)
    assert_colors(run_palette(image, is_lossy=True), [WHITE, INK, gold])

"""Ink stage tests on generated drawings."""

import cv2
import numpy as np

from vectorizer.color import srgb_to_oklab
from vectorizer.image_io import SourceImage
from vectorizer.pipeline.stage import StageOutput
from vectorizer.stages import cleanup, ink, palette

WHITE = (255, 255, 255)
SKIN = (232, 180, 215)
INK = (0x26, 0x13, 0x3B)
DRESS = (0x3A, 0x2C, 0x47)
BACKGROUND = (41, 17, 73)
SOURCE = SourceImage("id", "test", np.zeros((1, 1, 4), np.uint8), is_lossy=False)


def drawing() -> np.ndarray:
    """An outlined face, an outlined dress larger than all ink, and a solid ink leg."""
    rgb = np.full((200, 200, 3), WHITE, np.uint8)
    cv2.rectangle(rgb, (60, 10), (140, 60), INK, -1)
    cv2.rectangle(rgb, (65, 15), (135, 55), SKIN, -1)
    cv2.rectangle(rgb, (30, 56), (170, 150), INK, -1)
    cv2.rectangle(rgb, (35, 61), (165, 145), DRESS, -1)
    cv2.rectangle(rgb, (90, 150), (105, 190), INK, -1)
    return rgb


def find_ink(rgb: np.ndarray, **settings: object) -> StageOutput:
    alpha = np.full(rgb.shape[:2], 255, np.uint8)
    earlier = {"cleanup": cleanup.CleanupData(srgb_to_oklab(rgb), alpha, False)}
    earlier["palette"] = palette.run(SOURCE, earlier, palette.PaletteParams()).data
    return ink.run(None, earlier, ink.InkParams(**settings))


def test_outline_and_solid_leg_are_ink_but_dress_is_not() -> None:
    output = find_ink(drawing())
    mask = output.data.mask
    assert mask[12, 100]
    assert mask[175, 97]
    assert not mask[100, 100]
    assert not mask[30, 100]
    assert output.info["Ink shapes"] == 1


def test_marks_override_and_the_last_one_wins() -> None:
    assert find_ink(drawing(), manual=((100, 100, 1),)).data.mask[100, 100]
    marks = ((100, 100, 1), (110, 110, 0))
    assert not find_ink(drawing(), manual=marks).data.mask[100, 100]


def test_marks_outside_the_image_are_ignored() -> None:
    find_ink(drawing(), manual=((5000, 5000, 1),))


def test_image_without_dark_colors_has_no_ink() -> None:
    output = find_ink(np.full((50, 50, 3), SKIN, np.uint8))
    assert output.data.color is None
    assert not output.data.mask.any()


def test_kept_dark_background_is_not_ink() -> None:
    rgb = np.full((240, 240, 3), BACKGROUND, np.uint8)
    rgb[20:220, 20:220] = drawing()
    mask = find_ink(rgb).data.mask
    assert not mask[5, 5]
    assert mask[32, 120]


def test_tinted_lone_stroke_is_ink_but_outlined_area_of_that_color_is_not() -> None:
    tinted = (0x35, 0x1B, 0x43)
    rgb = drawing()
    cv2.rectangle(rgb, (90, 30), (110, 34), tinted, -1)
    cv2.rectangle(rgb, (35, 61), (165, 145), tinted, -1)
    mask = find_ink(rgb).data.mask
    assert mask[32, 100]
    assert not mask[100, 100]

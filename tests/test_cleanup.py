"""Clean-up stage tests: background removal and transparency."""

import cv2
import numpy as np

from vectorizer.image_io import SourceImage
from vectorizer.stages import cleanup

BACKGROUND = (41, 17, 73)
INK = (38, 19, 59)


def sticker() -> np.ndarray:
    """Ink square inside a white border with an enclosed background gap."""
    rgb = np.full((120, 120, 3), BACKGROUND, np.uint8)
    cv2.rectangle(rgb, (15, 15), (105, 105), (255, 255, 255), -1)
    cv2.rectangle(rgb, (25, 25), (60, 95), INK, -1)
    cv2.rectangle(rgb, (32, 32), (53, 88), (232, 180, 215), -1)
    cv2.rectangle(rgb, (75, 45), (92, 75), BACKGROUND, -1)
    return rgb


def clean(rgb: np.ndarray, alpha: int = 255, **settings: object) -> cleanup.CleanupData:
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], alpha, np.uint8)])
    source = SourceImage("id", "test", rgba, is_lossy=False)
    return cleanup.run(source, {}, cleanup.CleanupParams(**settings)).data


def test_background_and_gap_are_removed_but_similar_ink_stays() -> None:
    result = clean(sticker())
    assert result.background_removed
    assert result.alpha[5, 5] == 0
    assert result.alpha[60, 83] == 0
    assert result.alpha[60, 28] == 255


def test_background_can_be_kept() -> None:
    result = clean(sticker(), background="keep")
    assert not result.background_removed
    assert (result.alpha == 255).all()


def test_faint_leftovers_become_transparent() -> None:
    assert (clean(sticker(), alpha=10).alpha == 0).all()


def test_background_colored_lines_on_light_skin_stay() -> None:
    rgb = sticker()
    cv2.rectangle(rgb, (32, 32), (53, 88), (254, 219, 190), -1)
    cv2.rectangle(rgb, (38, 45), (47, 52), BACKGROUND, -1)
    cv2.rectangle(rgb, (36, 65), (49, 78), (255, 255, 255), -1)
    cv2.rectangle(rgb, (40, 69), (45, 74), BACKGROUND, -1)
    result = clean(rgb)
    assert result.alpha[48, 42] == 255
    assert result.alpha[71, 42] == 255
    assert result.alpha[60, 83] == 0

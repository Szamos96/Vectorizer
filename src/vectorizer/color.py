"""Conversions between 8-bit sRGB and the perceptual OKLab color space.

In OKLab, straight-line distance roughly matches how different two colors look.
"""

import numpy as np

_RGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float32,
)
_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
_LMS_TO_RGB = np.linalg.inv(_RGB_TO_LMS)
_OKLAB_TO_LMS = np.linalg.inv(_LMS_TO_OKLAB)


def _build_linear_table() -> np.ndarray:
    srgb = np.arange(256, dtype=np.float32) / 255.0
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


_SRGB_TO_LINEAR = _build_linear_table()


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB values of shape (..., 3) to float32 OKLab."""
    lms = _SRGB_TO_LINEAR[rgb] @ _RGB_TO_LMS.T
    return np.cbrt(lms) @ _LMS_TO_OKLAB.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab values of shape (..., 3) to uint8 sRGB, clipping to gamut."""
    lms = (np.asarray(lab, dtype=np.float32) @ _OKLAB_TO_LMS.T) ** 3
    linear = np.clip(lms @ _LMS_TO_RGB.T, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.round(srgb * 255.0).astype(np.uint8)


def to_hex(rgb: np.ndarray) -> str:
    """Format one uint8 RGB color as a lowercase hex string."""
    return "#{:02x}{:02x}{:02x}".format(*(int(channel) for channel in rgb))

"""Loading source images and encoding PNG output."""

import hashlib
import io
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 4096 * 4096
_ACCEPTED_FORMATS = ("PNG", "JPEG", "WEBP", "BMP")
_FAST_COMPRESSION = 1


class ImageLoadError(ValueError):
    """The given bytes are not an image this program can use."""


@dataclass(frozen=True)
class SourceImage:
    """The untouched original, available to every stage.

    Attributes:
        id: Hash of the file content, used as cache key.
        name: Display name.
        rgba: Read-only uint8 array of shape (height, width, 4).
        is_lossy: Whether the file format adds compression noise.
    """

    id: str
    name: str
    rgba: np.ndarray
    is_lossy: bool

    @property
    def has_transparency(self) -> bool:
        """Whether any pixel is not fully opaque."""
        return bool((self.rgba[..., 3] < 255).any())


def load_image(data: bytes, name: str) -> SourceImage:
    """Decode image bytes.

    Raises:
        ImageLoadError: If the data is not a supported image or is too large.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=_ACCEPTED_FORMATS) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ImageLoadError(f"Image is larger than {MAX_PIXELS:,} pixels")
                is_lossy = image.format in ("JPEG", "WEBP")
                rgba = np.array(ImageOps.exif_transpose(image).convert("RGBA"))
    except ImageLoadError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ImageLoadError("Not a readable PNG, JPEG, WebP or BMP image") from error
    rgba.flags.writeable = False
    return SourceImage(hashlib.sha256(data).hexdigest()[:16], name, rgba, is_lossy)


def encode_png(pixels: np.ndarray) -> bytes:
    """Encode a uint8 grayscale, RGB or RGBA array as PNG."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=_FAST_COMPRESSION)
    return buffer.getvalue()

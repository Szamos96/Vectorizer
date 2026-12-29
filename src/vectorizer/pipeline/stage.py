"""What a pipeline stage is and what it returns."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vectorizer.image_io import SourceImage

# Pixels, or the text of an SVG document.
type Picture = np.ndarray | str


@dataclass(frozen=True)
class StageOutput:
    """Result of one stage.

    Attributes:
        data: Typed result for later stages.
        preview: uint8 RGBA picture of the result.
        info: Small JSON-ready facts for the UI.
        index_map: Optional uint8 map; the UI uses it to highlight a swatch's pixels.
        views: Named pictures to choose from in the UI; without any it shows the preview.
        download: Name of the view the user can save as a file.
    """

    data: Any
    preview: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)
    index_map: np.ndarray | None = None
    views: dict[str, Picture] = field(default_factory=dict)
    download: str | None = None


type StageFunction = Callable[[SourceImage, Mapping[str, Any], Any], StageOutput]


def _no_suggestions(_source: SourceImage) -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class Stage:
    """A pipeline step. ``run`` is None while the stage is not built yet.

    Attributes:
        run: Takes the source, the data of earlier stages by id, and the parameters.
        suggest: Default overrides that depend on the image, such as JPEG noise.
    """

    id: str
    title: str
    summary: str
    params_type: type | None = None
    run: StageFunction | None = None
    suggest: Callable[[SourceImage], dict[str, Any]] = _no_suggestions

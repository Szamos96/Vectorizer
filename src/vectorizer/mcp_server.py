"""MCP server: lets AI agents on this computer vectorize images through stdio."""

import io
import threading
from pathlib import Path
from typing import Any

import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from PIL import Image as PillowImage

from vectorizer.image_io import ImageLoadError, load_image
from vectorizer.pipeline import params
from vectorizer.pipeline.params import ParameterError
from vectorizer.pipeline.runner import Pipeline
from vectorizer.stages.registry import STAGES

_PREVIEW_SIZE = 1024
_INSTRUCTIONS = (
    "Turns flat, clean-outlined character art into layered SVG. Not suited to photos or "
    "painterly images. Call vectorize_image with default settings first and look at the "
    "preview. Only if something is wrong, call list_settings and try again with changes."
)


def create_server() -> MCPServer:
    """Create the server with its tools."""
    server = MCPServer("vectorizer", instructions=_INSTRUCTIONS)
    worker = _Worker()

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, open_world_hint=False
        ),
        structured_output=False,
    )
    def vectorize_image(
        image_path: str,
        output_path: str | None = None,
        settings: dict[str, dict[str, Any]] | None = None,
        overwrite: bool = False,
    ) -> list[Any]:
        """Convert a PNG, JPEG, WebP or BMP file to a layered SVG file.

        Returns the SVG's path, quality figures and a preview picture. Takes about 5 to 15
        seconds. Trying other settings on the same image is faster.

        Args:
            image_path: Absolute path of the image.
            output_path: Absolute path of the SVG to write. Default: next to the image, with
                the extension .svg.
            settings: Changes to the defaults by stage, for example
                {"cleanup": {"background": "keep"}, "export": {"border": "remove"}}.
                See list_settings.
            overwrite: Whether an existing SVG may be replaced.
        """
        return worker.vectorize(image_path, output_path, settings or {}, overwrite=overwrite)

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def list_settings() -> dict[str, Any]:
        """List every setting of vectorize_image by stage, with its default and range.

        Some defaults differ for JPEG and WebP. A setting of kind "marks" is a list of
        [x, y, 1 or 0] points in image pixels that correct the result by hand.
        """
        return {
            stage.id: {"summary": stage.summary, "settings": params.describe(stage.params_type)}
            for stage in STAGES
        }

    return server


class _Worker:
    """Processes one image at a time and keeps the last one, so that new settings are fast."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipeline: Pipeline | None = None

    def vectorize(
        self,
        image_path: str,
        output_path: str | None,
        settings: dict[str, dict[str, Any]],
        *,
        overwrite: bool,
    ) -> list[Any]:
        image = _absolute(image_path)
        target = _absolute(output_path) if output_path else image.with_suffix(".svg")
        if target.suffix.lower() != ".svg":
            raise ToolError("output_path must end in .svg")
        if target.exists() and not overwrite:
            raise ToolError(f"{target} already exists. Choose another path or set overwrite.")
        if unknown := settings.keys() - {stage.id for stage in STAGES}:
            raise ToolError(f"Unknown stages: {', '.join(sorted(unknown))}. See list_settings.")
        try:
            with self._lock:
                output = self._open(image).run(STAGES[-1].id, settings)[-1].output
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w" if overwrite else "x", encoding="utf-8") as file:
                file.write(output.data.svg)
        except (OSError, ImageLoadError, ParameterError) as error:
            raise ToolError(str(error)) from error
        height, width = output.preview.shape[:2]
        facts = {"svg_path": str(target), "width": width, "height": height, **output.info}
        return [facts, _preview(output.preview)]

    def _open(self, path: Path) -> Pipeline:
        source = load_image(path.read_bytes(), path.name)
        if self._pipeline is None or self._pipeline.source.id != source.id:
            self._pipeline = Pipeline(source, STAGES)
        return self._pipeline


def _absolute(text: str) -> Path:
    path = Path(text)
    if not path.is_absolute():
        raise ToolError(f"Use an absolute path instead of {text!r}")
    return path


def _preview(pixels: np.ndarray) -> Image:
    picture = PillowImage.fromarray(pixels)
    picture.thumbnail((_PREVIEW_SIZE, _PREVIEW_SIZE))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return Image(data=buffer.getvalue(), format="png")

"""Tests for the MCP server, called through a real client."""

import asyncio
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from mcp import Client

from vectorizer.mcp_server import create_server


def call(tool: str, **arguments: Any) -> Any:  # noqa: ANN401
    async def run() -> Any:  # noqa: ANN401
        async with Client(create_server()) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


@pytest.fixture
def image(tmp_path: Path) -> Path:
    pixels = np.full((80, 80, 3), 255, np.uint8)
    cv2.circle(pixels, (40, 40), 30, (59, 19, 38), -1)
    cv2.circle(pixels, (40, 40), 24, (215, 180, 232), -1)
    path = tmp_path / "face.png"
    path.write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
    return path


def test_writes_svg_and_returns_facts_and_preview(image: Path) -> None:
    result = call("vectorize_image", image_path=str(image))
    assert not result.is_error
    facts, preview = result.content
    target = Path(json.loads(facts.text)["svg_path"])
    assert target == image.with_suffix(".svg")
    assert ET.parse(target).getroot().get("width") == "80"
    assert preview.mime_type == "image/png"


def test_existing_file_is_kept_unless_overwrite_is_set(image: Path) -> None:
    target = image.with_suffix(".svg")
    target.write_text("mine")
    assert call("vectorize_image", image_path=str(image)).is_error
    assert target.read_text() == "mine"
    assert not call("vectorize_image", image_path=str(image), overwrite=True).is_error
    assert target.read_text().startswith("<svg")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"image_path": "face.png"}, "absolute"),
        ({"output_path": str(Path.cwd() / "face.png")}, ".svg"),
        ({"settings": {"nope": {}}}, "Unknown stages"),
        ({"settings": {"export": {"digits": 99}}}, "between"),
    ],
)
def test_mistakes_are_explained(image: Path, changes: dict[str, Any], message: str) -> None:
    result = call("vectorize_image", **{"image_path": str(image), **changes})
    assert result.is_error
    assert message in result.content[0].text
    assert not image.with_suffix(".svg").exists()


def test_unreadable_image_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "text.png"
    path.write_text("not an image")
    result = call("vectorize_image", image_path=str(path))
    assert result.is_error
    assert "Not a readable" in result.content[0].text


def test_settings_are_listed_for_every_stage() -> None:
    stages = call("list_settings").structured_content
    assert len(stages) == 8
    assert stages["export"]["settings"][0]["name"] == "border"

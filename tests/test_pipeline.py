"""Pipeline framework and web API tests."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vectorizer.image_io import ImageLoadError, SourceImage, encode_png, load_image
from vectorizer.pipeline.params import ParameterError
from vectorizer.pipeline.runner import OutdatedRequestError, Pipeline
from vectorizer.stages.registry import STAGES
from vectorizer.web.app import create_app


@pytest.fixture
def pixels() -> np.ndarray:
    image = np.full((40, 40, 4), 255, np.uint8)
    image[10:30, 10:30, :3] = (38, 19, 59)
    return image


@pytest.fixture
def pipeline(pixels: np.ndarray) -> Pipeline:
    return Pipeline(SourceImage("id", "test", pixels, is_lossy=False), STAGES)


def test_changed_parameter_reruns_only_that_stage_and_later(pipeline: Pipeline) -> None:
    before = pipeline.run("palette")
    after = pipeline.run("palette", {"palette": {"min_detail": 20}})
    assert after[0] is before[0]
    assert after[1] is not before[1]
    changed = pipeline.run("palette", {"cleanup": {"denoise": 0.0}})
    assert changed[0] is not before[0]
    assert changed[1] is not before[1]


def test_outdated_request_stops(pipeline: Pipeline) -> None:
    with pytest.raises(OutdatedRequestError):
        pipeline.run("palette", is_current=lambda: False)


@pytest.mark.parametrize("values", [{"denoise": 9}, {"denoise": "x"}, {"unknown": 1}])
def test_invalid_parameters_are_rejected(pipeline: Pipeline, values: dict) -> None:
    with pytest.raises(ParameterError):
        pipeline.run("cleanup", {"cleanup": values})


@pytest.mark.parametrize("mark", [[1, 2], [1, 2, 3], [-1, 2, 1], [1.5, 2, 1], "abc", 5])
def test_invalid_marks_are_rejected(pipeline: Pipeline, mark: object) -> None:
    with pytest.raises(ParameterError):
        pipeline.run("ink", {"ink": {"manual": [mark]}})


def test_mark_reruns_only_ink(pipeline: Pipeline) -> None:
    before = pipeline.run("ink")
    after = pipeline.run("ink", {"ink": {"manual": [[20, 20, 0]]}})
    assert after[1] is before[1]
    assert before[2].output.data.mask[20, 20]
    assert not after[2].output.data.mask[20, 20]


def test_unreadable_image_is_rejected() -> None:
    with pytest.raises(ImageLoadError):
        load_image(b"not an image", "x.png")


def test_web_api_round_trip(pixels: np.ndarray) -> None:
    client = TestClient(create_app())
    image = client.post("/api/images", files={"file": ("a.png", encode_png(pixels))}).json()
    url = f"/api/images/{image['id']}"
    results = client.post(f"{url}/run", json={"stage": "palette", "revision": 2}).json()
    assert [result["stage"] for result in results] == ["cleanup", "palette"]
    index = client.get(f"{url}/palette/{results[1]['key']}/index.png")
    assert index.headers["content-type"] == "image/png"
    outdated = client.post(f"{url}/run", json={"stage": "palette", "revision": 1})
    assert outdated.status_code == 409
    missing = client.post(f"{url}/run", json={"stage": "unknown", "revision": 3})
    assert missing.status_code == 404


def test_web_api_rejects_bad_file() -> None:
    response = TestClient(create_app()).post("/api/images", files={"file": ("a.png", b"nope")})
    assert response.status_code == 400

"""HTTP interface between the browser UI and the pipeline."""

import mimetypes
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from vectorizer.image_io import ImageLoadError, encode_png, load_image
from vectorizer.pipeline.params import ParameterError, describe
from vectorizer.pipeline.runner import OutdatedRequestError, Pipeline, StageResult
from vectorizer.stages.registry import STAGES

_STATIC_FOLDER = Path(__file__).parent / "static"
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024
_MAX_OPEN_IMAGES = 2
# Result URLs contain the cache key, so their content never changes.
_CACHE_FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}
# An SVG opened on its own must not be able to load or run anything.
_SVG_HEADERS = {**_CACHE_FOREVER, "Content-Security-Policy": "default-src 'none'"}


class RunRequest(BaseModel):
    """Ask for all stages up to ``stage``. A higher revision replaces older requests."""

    stage: str
    revision: int
    params: dict[str, dict[str, Any]] = {}


class Session:
    """One open image and the newest request made for it."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self._revision = 0
        self._lock = threading.Lock()

    def announce(self, revision: int) -> None:
        """Remember the newest revision seen so far."""
        with self._lock:
            self._revision = max(self._revision, revision)

    def is_current(self, revision: int) -> bool:
        """Whether no newer revision has been announced."""
        return revision >= self._revision


class SessionStore:
    """Keeps the most recently opened images."""

    def __init__(self) -> None:
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, session: Session) -> str:
        """Store a session and return its new id."""
        session_id = uuid.uuid4().hex
        with self._lock:
            self._sessions[session_id] = session
            if len(self._sessions) > _MAX_OPEN_IMAGES:
                self._sessions.popitem(last=False)
        return session_id

    def get(self, session_id: str) -> Session:
        """Return a session or answer with 404."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise HTTPException(404, "This image is no longer open. Load it again.")
            self._sessions.move_to_end(session_id)
            return session


def create_app() -> FastAPI:
    """Create the web application."""
    # Windows may map .js to text/plain, which browsers refuse for modules.
    mimetypes.add_type("text/javascript", ".js")
    app = FastAPI(title="Vectorizer")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    store = SessionStore()

    @app.get("/api/stages")
    def list_stages() -> list[dict[str, Any]]:
        return [
            {
                "id": stage.id,
                "title": stage.title,
                "summary": stage.summary,
                "built": stage.run is not None,
                "params": describe(stage.params_type) if stage.params_type else [],
            }
            for stage in STAGES
        ]

    # Plain functions run in a thread pool, so long stages do not block the server.
    @app.post("/api/images")
    def open_image(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        data = file.file.read(_MAX_UPLOAD_BYTES + 1)
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 64 MB.")
        try:
            source = load_image(data, file.filename or "image")
        except ImageLoadError as error:
            raise HTTPException(400, str(error)) from error
        pipeline = Pipeline(source, STAGES)
        height, width = source.rgba.shape[:2]
        return {
            "id": store.add(Session(pipeline)),
            "name": source.name,
            "width": width,
            "height": height,
            "defaults": pipeline.default_params(),
        }

    @app.post("/api/images/{image_id}/run")
    def run_stages(image_id: str, request: RunRequest) -> list[dict[str, Any]]:
        session = store.get(image_id)
        session.announce(request.revision)
        try:
            results = session.pipeline.run(
                request.stage, request.params, lambda: session.is_current(request.revision)
            )
        except OutdatedRequestError as error:
            raise HTTPException(409, "Replaced by a newer request") from error
        except ParameterError as error:
            raise HTTPException(422, str(error)) from error
        except KeyError as error:
            raise HTTPException(404, "There is no such stage") from error
        return [_describe_result(result) for result in results]

    @app.get("/api/images/{image_id}/original.png")
    def original(image_id: str) -> Response:
        pixels = store.get(image_id).pipeline.source.rgba
        return Response(encode_png(pixels), media_type="image/png", headers=_CACHE_FOREVER)

    @app.get("/api/images/{image_id}/{stage_id}/{key}/{kind}.png")
    def picture(image_id: str, stage_id: str, key: str, kind: str) -> Response:
        result = store.get(image_id).pipeline.find(stage_id, key)
        pixels = None
        if result is not None:
            pixels = {"preview": result.output.preview, "index": result.output.index_map}.get(kind)
        if pixels is None:
            raise HTTPException(404, "This result is no longer available")
        return Response(encode_png(pixels), media_type="image/png", headers=_CACHE_FOREVER)

    @app.get("/api/images/{image_id}/{stage_id}/{key}/view/{number}")
    def view(image_id: str, stage_id: str, key: str, number: int) -> Response:
        result = store.get(image_id).pipeline.find(stage_id, key)
        views = [] if result is None else list(result.output.views.values())
        if not 0 <= number < len(views):
            raise HTTPException(404, "This result is no longer available")
        if isinstance(views[number], str):
            return Response(views[number], media_type="image/svg+xml", headers=_SVG_HEADERS)
        return Response(encode_png(views[number]), media_type="image/png", headers=_CACHE_FOREVER)

    app.mount("/", StaticFiles(directory=_STATIC_FOLDER, html=True))
    return app


def _describe_result(result: StageResult) -> dict[str, Any]:
    return {
        "stage": result.stage_id,
        "key": result.key,
        "seconds": result.seconds,
        "info": result.output.info,
        "views": [
            {"name": name, "vector": isinstance(view, str)}
            for name, view in result.output.views.items()
        ],
        "download": result.output.download,
    }

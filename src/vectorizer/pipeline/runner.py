"""Runs stages in order and caches their results."""

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from vectorizer.image_io import SourceImage
from vectorizer.pipeline import params
from vectorizer.pipeline.stage import Stage, StageOutput

logger = logging.getLogger(__name__)

_CACHED_RESULTS_PER_STAGE = 3


class OutdatedRequestError(RuntimeError):
    """A newer request replaced this one before it finished."""


@dataclass(frozen=True)
class StageResult:
    """A stage output with its cache key and timing."""

    stage_id: str
    key: str
    seconds: float
    output: StageOutput


class Pipeline:
    """Processes one image.

    A result's key is a hash of the image, its own parameters and the previous stage's key.
    Changing a parameter therefore invalidates that stage and all later ones, nothing else.
    """

    def __init__(self, source: SourceImage, stages: Sequence[Stage]) -> None:
        self.source = source
        self._stages = [stage for stage in stages if stage.run is not None]
        self._cache: dict[str, OrderedDict[str, StageResult]] = {
            stage.id: OrderedDict() for stage in self._stages
        }
        self._lock = threading.Lock()

    def default_params(self) -> dict[str, dict[str, Any]]:
        """Return the default parameters for this image, by stage id."""
        return {
            stage.id: asdict(params.build(stage.params_type, stage.suggest(self.source)))
            for stage in self._stages
        }

    def run(
        self,
        until: str,
        values: Mapping[str, Mapping[str, Any]] | None = None,
        is_current: Callable[[], bool] = lambda: True,
    ) -> list[StageResult]:
        """Run all stages up to and including ``until``.

        Args:
            until: Id of the last stage to run.
            values: Parameter values by stage id; missing ones use the image's defaults.
            is_current: Checked before each stage, so outdated work stops early.

        Raises:
            KeyError: If ``until`` is unknown or not built yet.
            ParameterError: If a parameter is invalid.
            OutdatedRequestError: If ``is_current`` turned false.
        """
        if until not in self._cache:
            raise KeyError(until)
        values = values or {}
        results: list[StageResult] = []
        earlier: dict[str, Any] = {}
        key = self.source.id
        with self._lock:
            for stage in self._stages:
                if not is_current():
                    raise OutdatedRequestError(stage.id)
                overrides = {**stage.suggest(self.source), **values.get(stage.id, {})}
                stage_params = params.build(stage.params_type, overrides)
                key = _next_key(key, stage.id, asdict(stage_params))
                result = self._cached(stage.id, key)
                if result is None:
                    result = self._execute(stage, key, earlier, stage_params)
                results.append(result)
                earlier[stage.id] = result.output.data
                if stage.id == until:
                    break
        return results

    def find(self, stage_id: str, key: str) -> StageResult | None:
        """Return a cached result, or None if it is gone."""
        return self._cache.get(stage_id, {}).get(key)

    def _cached(self, stage_id: str, key: str) -> StageResult | None:
        entries = self._cache[stage_id]
        if key in entries:
            entries.move_to_end(key)
        return entries.get(key)

    def _execute(
        self,
        stage: Stage,
        key: str,
        earlier: Mapping[str, Any],
        stage_params: Any,  # noqa: ANN401 - each stage has its own type
    ) -> StageResult:
        started = time.perf_counter()
        output = stage.run(self.source, dict(earlier), stage_params)
        result = StageResult(stage.id, key, time.perf_counter() - started, output)
        logger.info("%s finished in %.2f s", stage.title, result.seconds)
        entries = self._cache[stage.id]
        entries[key] = result
        if len(entries) > _CACHED_RESULTS_PER_STAGE:
            entries.popitem(last=False)
        return result


def _next_key(previous: str, stage_id: str, values: dict[str, Any]) -> str:
    text = json.dumps([previous, stage_id, values], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]

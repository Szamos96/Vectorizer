"""Stage parameters: dataclasses whose fields also describe their UI control."""

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

MAX_MARKS = 1000

# A point set by hand: x, y in image pixels, and 1 for "yes" or 0 for "no".
type Mark = tuple[int, int, int]


class ParameterError(ValueError):
    """A parameter name or value is not valid for its stage."""


def slider(
    default: float, *, low: float, high: float, step: float, label: str, help_text: str
) -> Any:  # noqa: ANN401 - mirrors dataclasses.field
    """Declare a numeric parameter shown as a slider."""
    control = {"kind": "slider", "min": low, "max": high, "step": step}
    return dataclasses.field(
        default=default, metadata={**control, "label": label, "help": help_text}
    )


def choice(default: str, *, options: Mapping[str, str], label: str, help_text: str) -> Any:  # noqa: ANN401
    """Declare a parameter picked from ``options`` (value to display text)."""
    return dataclasses.field(
        default=default,
        metadata={"kind": "choice", "options": dict(options), "label": label, "help": help_text},
    )


def marks(*, label: str, help_text: str) -> Any:  # noqa: ANN401
    """Declare a list of points the user sets by clicking in the viewer.

    Points refer to positions, not area numbers, so they survive changes in earlier stages.
    """
    return dataclasses.field(
        default=(), metadata={"kind": "marks", "label": label, "help": help_text}
    )


def describe(params_type: type) -> list[dict[str, Any]]:
    """Return JSON-ready descriptions from which the UI builds its controls."""
    return [
        {"name": field.name, "default": field.default, **field.metadata}
        for field in dataclasses.fields(params_type)
    ]


def build[P](params_type: type[P], values: Mapping[str, Any]) -> P:
    """Create a parameters object from untrusted values, using defaults for the rest.

    Raises:
        ParameterError: If a name is unknown or a value is out of range.
    """
    fields = {field.name: field for field in dataclasses.fields(params_type)}
    if unknown := values.keys() - fields.keys():
        raise ParameterError(f"Unknown parameters: {', '.join(sorted(unknown))}")
    return params_type(**{name: _checked(fields[name], value) for name, value in values.items()})


def _checked(field: dataclasses.Field, value: object) -> object:
    meta = field.metadata
    if meta["kind"] == "choice":
        if not isinstance(value, str) or value not in meta["options"]:
            raise ParameterError(f"{field.name} must be one of {', '.join(meta['options'])}")
        return value
    if meta["kind"] == "marks":
        return _checked_marks(field.name, value)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ParameterError(f"{field.name} must be a number")
    if not meta["min"] <= value <= meta["max"]:
        raise ParameterError(f"{field.name} must be between {meta['min']} and {meta['max']}")
    return type(field.default)(value)


def _checked_marks(name: str, value: object) -> tuple[Mark, ...]:
    if not isinstance(value, list | tuple) or len(value) > MAX_MARKS:
        raise ParameterError(f"{name} must be a list of at most {MAX_MARKS} marks")
    for mark in value:
        valid = (
            isinstance(mark, list | tuple)
            and len(mark) == 3
            and all(type(number) is int and number >= 0 for number in mark)
            and mark[2] <= 1
        )
        if not valid:
            raise ParameterError(f"{name} must contain marks of the form [x, y, 0 or 1]")
    return tuple(tuple(mark) for mark in value)

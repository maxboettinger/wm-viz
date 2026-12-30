"""Turns the tables of a figure file into typed options.
An unknown, missing or ill-typed entry is an error."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin, get_type_hints

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class FigureError(ValueError):
    """The figure file is wrong."""


@dataclass(frozen=True, kw_only=True)
class StyleEntry:
    label: str | None = None
    colour: str | None = None
    # The error message prints this hint, and `_value` takes any list.
    line: str | list | None = None  # ty: ignore[missing-type-argument]
    marker: str | None = None


@dataclass(frozen=True, kw_only=True)
class StyleFile:
    """What a `style.toml` may hold."""

    styles: dict[str, StyleEntry] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Options(StyleFile):
    """The options of every kind. A kind adds its own in a subclass."""

    kind: str
    data: str | list[str]
    where: dict[str, str | float | list[str | float]] = field(default_factory=dict)
    title: str | None = None
    footer: str | None = None


def parse[T: DataclassInstance](cls: type[T], entries: dict[str, Any], place: str = "") -> T:
    """Build the dataclass `cls` from a TOML table. `place` is the table's name in messages."""
    known = {f.name: f for f in fields(cls)}
    where = f" in [{place}]" if place else ""
    if unknown := entries.keys() - known.keys():
        raise FigureError(
            f"unknown option {', '.join(sorted(unknown))}{where}, known are {', '.join(known)}"
        )
    missing = [
        f.name
        for f in known.values()
        if f.name not in entries and f.default is MISSING and f.default_factory is MISSING
    ]
    if missing:
        raise FigureError(f"missing option {', '.join(missing)}{where}")
    hints = get_type_hints(cls)
    prefix = f"{place}." if place else ""
    return cls(
        **{name: _value(value, hints[name], prefix + name) for name, value in entries.items()}
    )


def _value(value: Any, hint: Any, place: str) -> Any:  # noqa: ANN401  # any TOML value and hint
    origin, args = get_origin(hint), get_args(hint)
    if origin in (UnionType, Union):
        for arg in args:
            try:
                return _value(value, arg, place)
            except FigureError:
                if args[1:] == (NoneType,):  # TOML has no null: report what `X` allows
                    raise
    elif origin is Literal:
        if value in args:
            return value
    elif origin is list and isinstance(value, list):
        return [_value(item, args[0], place) for item in value]
    elif origin is dict and isinstance(value, dict):
        return {name: _value(item, args[1], f"{place}.{name}") for name, item in value.items()}
    elif is_dataclass(hint) and isinstance(value, dict):
        return parse(hint, value, place)
    elif type(value) is hint or (hint is float and type(value) is int):  # `true` is not a number
        return value
    expected = (
        " or ".join(map(repr, args)) if origin is Literal else getattr(hint, "__name__", str(hint))
    )
    raise FigureError(f"option {place} must be {expected}, got {value!r}")

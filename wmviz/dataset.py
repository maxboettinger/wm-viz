"""Reads datasets: a folder with `datapackage.json`, one CSV table and an optional `cells` table.
docs/format.md describes the format. This module holds the only statistics: mean and band over
seeds."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from .jsonline import line_of

HEADER = "datapackage.json"
VERSION = 1
MEAN = "mean"  # seed of a row that the writer already averaged
CELL_KINDS = ("floor", "door", "start", "goal")
RESERVED = {
    "seed": ("string",),
    "step": ("number", "integer"),
    "x": ("number", "integer"),
    "y": ("number", "integer"),
}
PATTERNS = {"integer": r"[+-]?\d+", "number": r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?"}
type Cells = dict[tuple[int, int], str]  # one maze: (x, y) -> kind


class Row(dict[str, Any]):
    """Column -> str, int, float, or None for a missing value.
    `maze` is the maze that the row belongs to."""

    maze: Cells | None = None


class DatasetError(ValueError):
    """The dataset is broken or does not hold what a figure asks for."""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    unit: str | None = None
    title: str | None = None

    @property
    def label(self) -> str:
        """Text for an axis: the title, or else the name with its unit."""
        return self.title or (f"{self.name} ({self.unit})" if self.unit else self.name)


@dataclass(frozen=True)
class Point:
    """The value of every seed at one position. The key None is a number without a seed."""

    seeds: dict[str | None, float]
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Table:
    columns: dict[str, Column]
    rows: list[Row]
    mazes: list[Cells]  # all mazes of the datasets, also those without rows

    def column(self, name: str) -> Column:
        if name not in self.columns:
            raise DatasetError(f"no column {name!r}, the data has {', '.join(self.columns)}")
        return self.columns[name]

    def distinct(self, name: str) -> list[Any]:
        """The values of a column in order of appearance, without missing ones."""
        self.column(name)
        return list(dict.fromkeys(row[name] for row in self.rows if row.get(name) is not None))

    def where(self, conditions: dict[str, Any]) -> Table:
        """Keep rows whose column has the given value or one of the listed ones. A stacked dataset
        without the column keeps all its rows."""
        wanted = {
            name: value if isinstance(value, list) else [value]
            for name, value in conditions.items()
        }
        for name, values in wanted.items():
            known = self.distinct(name)
            for value in values:
                if value not in known:
                    raise DatasetError(
                        f"where: {name} is never {value!r}, it has {_shorten(known)}"
                    )

        def keep(row: Row) -> bool:
            return all(name not in row or row[name] in values for name, values in wanted.items())

        return replace(self, rows=list(filter(keep, self.rows)))

    def with_seeds(self, wanted: bool) -> Table:
        """Only measured rows, or only the numbers of datasets without a seed column."""
        return replace(self, rows=[row for row in self.rows if ("seed" in row) == wanted])

    def values(self, by: tuple[str, ...], value: str) -> Iterator[tuple[tuple[Any, ...], Row]]:
        """Every row that has a `value`, with its position: the entries of the columns `by`."""
        for name in by:
            self.column(name)
        if self.column(value).type == "string":
            raise DatasetError(f"{value} is text, a figure needs a number column")
        for row in self.rows:
            if row.get(value) is None:
                continue
            key = tuple(row.get(name) for name in by)
            if None in key:
                raise DatasetError(
                    f"a row with {value} {row[value]} has no {by[key.index(None)]} "
                    f"({_position(by, key)})"
                )
            yield key, row

    def reduce(
        self, by: tuple[str, ...], value: str, band: str = "range"
    ) -> dict[tuple[Any, ...], Point]:
        """Mean and band over seeds at each distinct `by`. The band is min to max (`range`) or one
        population standard deviation around the mean (`std`)."""
        groups: dict[tuple[Any, ...], dict[str | None, float]] = {}
        for key, row in self.values(by, value):
            seeds, seed = groups.setdefault(key, {}), row.get("seed")
            if seeds and (seed in seeds or seed is None or None in seeds):
                raise DatasetError(
                    f"{value} has more than one row for {_position(by, key)}, seed {seed}. "
                    "Choose one with `where`, or remove the dataset that repeats it"
                )
            seeds[seed] = row[value]
        return {key: _point(seeds, band) for key, seeds in groups.items()}


def _position(by: Iterable[str], key: tuple[Any, ...]) -> str:
    return ", ".join(f"{name} {part}" for name, part in zip(by, key, strict=False))


def _point(seeds: dict[str | None, float], band: str) -> Point:
    values = np.array(list(seeds.values()), dtype=float)  # (seeds,)
    mean, spread = float(values.mean()), float(values.std())
    low, high = (
        (mean - spread, mean + spread)
        if band == "std"
        else (float(values.min()), float(values.max()))
    )
    return Point(seeds, mean, low, high)


def _shorten(values: list[Any]) -> str:
    return ", ".join(map(str, values[:12])) + (
        f" and {len(values) - 12} more" if len(values) > 12 else ""
    )


def stack(tables: list[Table]) -> Table:
    """One table with the rows of all.
    A column that two datasets share needs the same type and unit."""
    columns: dict[str, Column] = {}
    for table in tables:
        for name, new in table.columns.items():
            old = columns.setdefault(name, new)
            if (old.type, old.unit) != (new.type, new.unit):
                raise DatasetError(
                    f"datasets disagree on column {name}: "
                    f"{old.type} in {old.unit} and {new.type} in {new.unit}"
                )
    return Table(
        columns, [row for t in tables for row in t.rows], [maze for t in tables for maze in t.mazes]
    )


class _Header:
    """The parsed `datapackage.json`. It can find the line of an entry, so an error names one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._text = _read(path)
        try:
            self.root = json.loads(self._text)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{path}:{error.lineno}: {error.msg}") from None
        if not isinstance(self.root, dict):
            raise DatasetError(f"{path}:1: expected an object")

    def fail(self, node: dict[str, Any], key: str, message: str) -> NoReturn:
        """Raise with the line of `key` in `node`, or the line where `node` starts."""
        raise DatasetError(f"{self.path}:{line_of(self._text, self.root, node, key)}: {message}")

    def get(self, node: dict[str, Any], key: str, kind: type, what: str) -> Any:  # noqa: ANN401  # kind says which
        if not isinstance(node.get(key), kind) or not node[key]:
            self.fail(
                node, key, f"{what} needs {key!r}, a {'text' if kind is str else kind.__name__}"
            )
        return node[key]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise DatasetError(
            f"{path}: {getattr(error, 'strerror', None) or 'not UTF-8 text'}"
        ) from None


def _columns(header: _Header, schema: dict[str, Any]) -> dict[str, Column]:
    columns: dict[str, Column] = {}
    for field in header.get(schema, "fields", list, "schema"):
        if not isinstance(field, dict):
            header.fail(schema, "fields", f"expected an object per field, got {field!r}")
        name = header.get(field, "name", str, "a field")
        kind, unit, title = field.get("type"), field.get("unit"), field.get("title")
        if kind not in ("string", *PATTERNS):
            header.fail(
                field, "type", f"field {name}: type {kind!r} is not string, number or integer"
            )
        if kind != "string" and (not isinstance(unit, str) or not unit):
            header.fail(field, "name", f"field {name} is a number and needs a unit")
        if kind not in RESERVED.get(name, (kind,)):
            header.fail(
                field, "type", f"field {name} is reserved and must be a {RESERVED[name][0]}"
            )
        if name in columns:
            header.fail(field, "name", f"field {name} is declared twice")
        if title is not None and not isinstance(title, str):
            header.fail(field, "title", f"field {name}: title must be text")
        columns[name] = Column(name, kind, unit, title)
    return columns


def _constants(header: _Header, taken: dict[str, Column]) -> dict[str, Any]:
    constants = header.root.get("constants", {})
    if not isinstance(constants, dict):
        header.fail(header.root, "constants", "constants must be an object")
    for name, value in constants.items():
        if (
            type(value) not in (str, int, float)
            or value == ""
            or value in (math.inf, -math.inf)
            or value != value
        ):
            header.fail(
                constants, name, f"constant {name} must be text or a finite number, got {value!r}"
            )
        if name in taken:
            header.fail(constants, name, f"constant {name} is also a column")
        if (kind := _constant(name, value).type) not in RESERVED.get(name, (kind,)):
            header.fail(
                constants, name, f"constant {name} is reserved and must be a {RESERVED[name][0]}"
            )
    return constants


def _constant(name: str, value: object) -> Column:
    return Column(name, "string" if isinstance(value, str) else "number")


def _value(text: str, column: Column, place: str) -> str | int | float | None:
    if text == "":
        return None
    if column.type == "string":
        return text
    if not re.fullmatch(PATTERNS[column.type], text) or not math.isfinite(float(text)):
        raise DatasetError(f"{place}: {column.name} {text!r} is not a finite {column.type}")
    if column.type == "integer":
        return int(text)  # a float would round large ones
    number = float(text)
    if number.is_integer():
        return int(number)  # a method 100 is not labelled 100.0
    if column.name in ("x", "y"):
        raise DatasetError(f"{place}: {column.name} {text!r} is not a whole number")
    return number


def _rows(
    path: Path, columns: dict[str, Column], key: list[str]
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each row with its `file:line`, checked against the declared columns and the primary key."""
    reader = csv.reader(io.StringIO(_read(path), newline=""), strict=True)
    try:
        names = next(reader, [])
        if sorted(names) != sorted(columns):
            raise DatasetError(
                f"{path}:1: the file has the columns {', '.join(names)}, "
                f"the header declares {', '.join(columns)}"
            )
        seen: dict[tuple[Any, ...], int] = {}
        for cells in reader:
            if not cells:
                continue
            place = f"{path}:{reader.line_num}"
            if len(cells) != len(names):
                raise DatasetError(f"{place}: {len(cells)} values for {len(names)} columns")
            row = {
                name: _value(text, columns[name], place)
                for name, text in zip(names, cells, strict=False)
            }
            identity = tuple(row[name] for name in key)
            if None in identity:
                raise DatasetError(
                    f"{place}: {key[identity.index(None)]} is empty and belongs to the primaryKey"
                )
            if identity in seen:
                raise DatasetError(
                    f"{place}: repeats the primaryKey of line {seen[identity]} "
                    f"({_position(key, identity)})"
                )
            seen[identity] = reader.line_num
            yield place, row
        if not seen:
            raise DatasetError(f"{path}:{reader.line_num}: the table has no rows")
    except csv.Error as error:
        raise DatasetError(f"{path}:{reader.line_num}: {error}") from None


def _table(
    header: _Header, resource: dict[str, Any]
) -> tuple[dict[str, Column], list[str], Iterator[Any]]:
    """The columns, the primary key and the rows of a table."""
    name = header.get(resource, "name", str, "a resource")
    path = Path(header.get(resource, "path", str, f"resource {name}"))
    if path.is_absolute() or ".." in path.parts:
        header.fail(resource, "path", f"path {str(path)!r} leaves the dataset folder")
    schema = header.get(resource, "schema", dict, f"resource {name}")
    columns = _columns(header, schema)
    key = list(map(str, header.get(schema, "primaryKey", list, "schema")))
    needed = {"x", "y", "kind"} if name == "cells" else {"seed"} & columns.keys()
    if not needed <= columns.keys():
        header.fail(
            schema, "fields", f"the cells table needs the columns {', '.join(sorted(needed))}"
        )
    if not set(key) <= columns.keys() or not needed - {"kind"} <= set(key):
        header.fail(
            schema,
            "primaryKey",
            f"primaryKey {key} must name declared columns"
            + "".join(f", {column} among them" for column in sorted(needed - {"kind"})),
        )
    return columns, key, _rows(header.path.parent / path, columns, key)


def load(folder: Path) -> Table:
    """Read and check one dataset.
    Rows that the writer averaged itself (seed `mean`) are left out."""
    header = _Header(Path(folder) / HEADER)
    root = header.root
    if root.get("format_version") != VERSION:
        header.fail(
            root,
            "format_version",
            f"format_version {root.get('format_version')} is unknown, "
            f"this version of wmviz reads {VERSION}",
        )
    tables = {}
    for resource in header.get(root, "resources", list, "a dataset"):
        if not isinstance(resource, dict):
            header.fail(root, "resources", f"expected an object per resource, got {resource!r}")
        if "schema" in resource:  # other resources are attachments
            table = _table(header, resource)
            if resource["name"] in tables:
                header.fail(resource, "name", f"resource {resource['name']} is declared twice")
            tables[resource["name"]] = table
    cell_columns, cell_key, cell_rows = tables.pop("cells", ({}, [], iter(())))
    if len(tables) != 1:
        header.fail(root, "resources", f"expected one table besides cells, got {len(tables)}")
    ((columns, _, data_rows),) = tables.values()
    layout = [name for name in cell_key if name not in ("x", "y")]  # tells mazes apart
    if absent := set(layout) - columns.keys():
        header.fail(
            root,
            "resources",
            f"the key of cells has {', '.join(sorted(absent))}, which the data table lacks",
        )
    constants = _constants(header, columns | cell_columns)
    mazes: dict[tuple[Any, ...], Cells] = {}
    for place, row in cell_rows:
        if row["kind"] not in CELL_KINDS:
            raise DatasetError(
                f"{place}: kind {row['kind']!r} is not one of {', '.join(CELL_KINDS)}"
            )
        mazes.setdefault(tuple(row[name] for name in layout), {})[row["x"], row["y"]] = row["kind"]
    rows = []
    for place, values in data_rows:
        key = tuple(values[name] for name in layout)
        if mazes and key not in mazes:
            raise DatasetError(f"{place}: cells has no maze for {_position(layout, key)}")
        if values.get("seed") != MEAN:
            rows.append(Row(values | constants))
            rows[-1].maze = mazes.get(key)
    if not rows:
        header.fail(root, "resources", f"no rows, not counting those with the seed {MEAN!r}")
    columns |= {name: _constant(name, value) for name, value in constants.items()}
    return Table(columns, rows, list(mazes.values()))


def describe(folder: Path) -> dict[str, Any]:
    """What `wmviz check` prints: the columns with their values, and where the numbers come from."""
    table = load(folder)
    columns: dict[str, dict[str, Any]] = {}
    for name, column in table.columns.items():
        values = table.distinct(name)
        entry = {"type": column.type, "unit": column.unit, "title": column.title}
        columns[name] = {key: text for key, text in entry.items() if text}
        if column.type == "string" or len(values) <= 12:
            columns[name]["values"] = values
        else:
            columns[name] |= {"min": min(values), "max": max(values), "distinct": len(values)}
    kinds = [kind for maze in table.mazes for kind in maze.values()]
    root = json.loads(_read(Path(folder) / HEADER))
    return {
        "dataset": str(folder),
        "rows": len(table.rows),
        "cells": {k: kinds.count(k) for k in dict.fromkeys(kinds)},
        "columns": columns,
        "provenance": root.get("provenance", {}),
        "sources": root.get("sources", []),
    }

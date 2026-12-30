"""Values per cell of a maze: a row per method, a map per step, rooms as outlines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

from .. import options as base
from ..dataset import Cells, Column, DatasetError, Table
from ..style import Style, wrap

# All lengths are inches.
MAP = 1.6  # longer side of a maze
PAD = 0.1  # space around a maze and between tiles
TITLE = 0.24  # strip above a maze for its step
NOTE = 0.15  # one line of a note
HEAD = 1.15  # tile with the name of the method
ARROW = 0.72  # strip of a time arrow with its labels
TIP = 1.0  # room for the arrow tip and the axis label
BAR = 0.85  # colour bar with its labels
TINT = "#f6f5f3"
ARROW_COLOUR = "#e9b18a"


@dataclass(frozen=True, kw_only=True)
class Note:
    row: str
    step: float | str
    text: str


@dataclass(frozen=True, kw_only=True)
class Options(base.Options):
    value: str
    row: str
    column: str = "step"
    steps: dict[str, list[float | str]] = field(default_factory=dict)
    scale: Literal["shared", "row"] = "shared"
    arrow: bool = False
    maze: bool = False
    colormap: str = "Reds"
    notes: list[Note] = field(default_factory=list)


class _Sheet:
    """A figure whose axes are placed in inches from the top left corner."""

    def __init__(self, width: float, height: float) -> None:
        self.width, self.height = width, height
        self.figure = Figure(figsize=(width, height))

    def axes(self, x: float, y: float, width: float, height: float, name: str) -> Axes:
        box = (
            x / self.width,
            1 - (y + height) / self.height,
            width / self.width,
            height / self.height,
        )
        axis = self.figure.add_axes(box, label=name, xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
        return axis


def draw(table: Table, options: Options, style: Style) -> Figure:
    cells = _cells(table)
    looks = style.looks(table.distinct(options.row))
    means = _means(table, options, cells)
    steps = _steps(table, options, list(looks))
    column = table.columns[options.column]
    colours = _colours(options.colormap)
    norms = _norms(means, steps, options.scale)
    columns = _positions(steps, options.arrow)

    x0, y0, across, down = _extent(cells)
    size = MAP / max(across, down)  # one cell
    tile = max(size * across, 1.2) + 2 * PAD  # width of the tile that holds a maze
    notes = _notes(options, steps, tile)
    top = PAD if options.arrow else TITLE
    note = NOTE * max((text.count("\n") + 1 for text in notes.values()), default=0)
    height = top + size * down + note + PAD
    tops = [
        i * (height + PAD) + ((i + 1) // 2 * ARROW if options.arrow else 0)
        for i in range(len(looks))
    ]
    total = tops[-1] + height + (ARROW if options.arrow and len(looks) % 2 else 0)
    picture = 1.5 * MAP if options.maze else 0
    head = picture + (2 * PAD if options.maze else 0)
    left = head + HEAD + PAD
    right = left + max(columns.values()) * (tile + PAD) + tile + (TIP if options.arrow else 0)
    sheet = _Sheet(right + PAD + BAR, max(total, picture))

    if options.maze:
        _maze(
            sheet.axes(0, max(0, (total - picture) / 2), picture, picture, "maze"),
            cells,
            72 * picture,
        )
    for name, y in zip(looks, tops, strict=False):
        label = sheet.axes(head, y, HEAD, height, f"{name} label")
        label.set_facecolor(TINT)
        label.text(
            0.5,
            0.5,
            wrap(looks[name].label, HEAD - PAD, 11.5),
            size=10,
            weight="bold",
            ha="center",
            va="center",
        )
        for step in steps[name]:
            axis = sheet.axes(
                left + columns[name, step] * (tile + PAD), y, tile, height, f"{name} {step}"
            )
            axis.set_facecolor(TINT)
            left_edge = x0 - 0.5 - (tile / size - across) / 2
            axis.set(
                xlim=(left_edge, left_edge + tile / size),
                ylim=(y0 - 0.5 + (height - top) / size, y0 - 0.5 - top / size),
            )
            _map(axis, cells, means.get((name, step), {}), colours, norms[name], 72 * size)
            if not options.arrow:
                axis.text(
                    0.5,
                    1 - TITLE / 2 / height,
                    _step(step, steps, column),
                    size=8.5,
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                )
            if (name, step) in notes:
                axis.text(
                    0.5,
                    (PAD / 2 + note) / height,
                    notes[name, step],
                    size=8,
                    ha="center",
                    va="top",
                    transform=axis.transAxes,
                )
    if options.arrow:
        for above in range(
            0, len(looks), 2
        ):  # one arrow serves the row above it and the row below it
            pair = list(looks)[above : above + 2]
            ticks = [
                [
                    (columns[name, step] * (tile + PAD) + tile / 2, _short(step, steps))
                    for step in steps[name]
                ]
                for name in pair
            ]
            _arrow(
                sheet.axes(
                    left, tops[above] + height, right - left, ARROW + PAD, f"arrow {above // 2}"
                ),
                ticks,
                right - left,
                column.label,
            )
    bars = (
        [(None, 0.0, min(total, 2.6))]
        if options.scale == "shared"
        else [(name, y, height) for name, y in zip(looks, tops, strict=False)]
    )
    for name, y, length in bars:
        norm = norms[name or next(iter(looks))]
        if norm is not None:
            axis = sheet.axes(
                right + PAD, y + 0.06, 0.12, length - 0.12, f"{name or 'shared'} scale"
            )
            bar = sheet.figure.colorbar(ScalarMappable(norm, colours), cax=axis)
            bar.ax.tick_params(labelsize=7.5)
            bar.set_label(wrap(table.columns[options.value].label, length, 8), size=8)
    return sheet.figure


def _extent(cells: Cells) -> tuple[int, int, int, int]:
    """Smallest x, smallest y, width and height in cells."""
    xs, ys = [x for x, _ in cells], [y for _, y in cells]
    return min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1


def _cells(table: Table) -> Cells:
    """The one maze that the rows belong to. Two datasets may each describe the same one."""
    mazes = list({id(row.maze): row.maze for row in table.rows if row.maze}.values())
    different = [maze for i, maze in enumerate(mazes) if maze not in mazes[:i]]
    if not different:
        raise DatasetError("maps needs a table `cells`, and this data has no cells")
    if len(different) > 1:
        raise DatasetError(f"the data has {len(different)} mazes, choose one with `where`")
    return different[0]


def _means(
    table: Table, options: Options, cells: Cells
) -> dict[tuple[str, Any], dict[tuple[int, int], float]]:
    """(method, step) -> cell -> mean over seeds."""
    means: dict[tuple[str, Any], dict[tuple[int, int], float]] = {}
    for (name, step, x, y), point in table.reduce(
        (options.row, options.column, "x", "y"), options.value
    ).items():
        if point.mean and (x, y) not in cells:
            raise DatasetError(
                f"{options.value} is {point.mean:g} at x {x}, y {y}, which `cells` does not list"
            )
        means.setdefault((str(name), step), {})[x, y] = point.mean
    return means


def _steps(table: Table, options: Options, names: list[str]) -> dict[str, list[Any]]:
    """The steps to show per method. A method without rows gets the steps of all others."""
    if unknown := options.steps.keys() - set(names):
        raise DatasetError(f"steps: no {options.row} is {', '.join(sorted(unknown))}")
    every = sorted(table.distinct(options.column))
    pairs = {(str(row.get(options.row)), row.get(options.column)) for row in table.rows}
    recorded = {name: [step for step in every if (name, step) in pairs] for name in names}
    for name, wanted in options.steps.items():
        if absent := [step for step in wanted if recorded[name] and step not in recorded[name]]:
            raise DatasetError(
                f"steps: {name} has no {options.column} {absent[0]}, "
                f"it has {', '.join(map(str, recorded[name]))}"
            )
    return {name: sorted(options.steps.get(name) or recorded[name] or every) for name in names}


def _positions(steps: dict[str, list[Any]], arrow: bool) -> dict[tuple[str, Any], float]:
    """The place of each map in its row, counted in tiles. Along an arrow a later step is always
    further right, also between rows, and maps of one row never overlap."""
    if not arrow:
        return {(name, step): float(i) for name, row in steps.items() for i, step in enumerate(row)}
    places: dict[tuple[str, Any], float] = {}
    last = dict.fromkeys(steps, -1.0)
    place = -0.35
    for step in sorted({step for row in steps.values() for step in row}):
        here = [name for name, row in steps.items() if step in row]
        place = max(place + 0.35, *(last[name] + 1 for name in here))
        for name in here:
            places[name, step] = last[name] = place
    return places


def _norms(
    means: dict[tuple[str, Any], dict[tuple[int, int], float]],
    steps: dict[str, list[Any]],
    scale: str,
) -> dict[str, Normalize | None]:
    """The colour scale of each method over the maps it shows.
    None if there is nothing to colour."""
    shown = {
        name: [value for step in row for value in means.get((name, step), {}).values() if value]
        for name, row in steps.items()
    }
    if scale == "shared":
        every = [v for values in shown.values() for v in values]
        shown = {name: every for name in shown}
    return {
        name: Normalize(min(0, *values), max(0, *values)) if values else None
        for name, values in shown.items()
    }


def _colours(name: str) -> ListedColormap:
    """The colour map without its palest part, so the smallest value still differs from a blank
    cell."""
    if name not in colormaps:
        raise base.FigureError(f"colormap {name!r} is not a matplotlib colour map")
    return ListedColormap(colormaps[name](np.linspace(0.15, 1, 256)))


def _map(
    axis: Axes,
    cells: Cells,
    values: dict[tuple[int, int], float],
    colours: ListedColormap,
    norm: Normalize | None,
    points: float,
) -> None:
    """One maze in cell coordinates. `points` is the size of a cell in points."""
    left, top, width, height = _extent(cells)
    image = np.full((height, width), np.nan)  # (H, W), y down the page
    for (x, y), value in values.items():
        if value:
            image[y - top, x - left] = value
    limits = {"xlim": axis.get_xlim(), "ylim": axis.get_ylim()}
    axis.imshow(
        np.ma.masked_invalid(image),
        cmap=colours,
        norm=norm,
        interpolation="nearest",
        aspect="auto",
        extent=(left - 0.5, left + width - 0.5, top + height - 0.5, top - 0.5),
    )
    axis.set(**limits)  # imshow has cropped the tile to the maze
    axis.add_collection(
        LineCollection(_outline(cells), colors="black", linewidths=0.7, capstyle="projecting")
    )
    _ends(axis, cells, points, "white", "black")


def _ends(axis: Axes, cells: Cells, points: float, face: str, edge: str) -> None:
    for (x, y), kind in cells.items():
        if kind in ("start", "goal"):
            axis.plot(
                [x],
                [y],
                ls="",
                marker="^" if kind == "start" else "s",
                ms=0.6 * points,
                mfc=face,
                mec=edge,
                mew=0.7,
                label=kind,
            )


def _outline(cells: Cells) -> list[list[tuple[float, float]]]:
    """The sides where a listed cell meets an unlisted one or a door."""
    sides = set()
    for (x, y), kind in cells.items():
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if "door" in (kind, cells.get((x + dx, y + dy), "door")):
                mx, my = x + dx / 2, y + dy / 2  # middle of the side
                sides.add(
                    ((mx - abs(dy) / 2, my - abs(dx) / 2), (mx + abs(dy) / 2, my + abs(dx) / 2))
                )
    return [list(side) for side in sorted(sides)]


def _maze(axis: Axes, cells: Cells, points: float) -> None:
    """The maze as a picture of `points` size: black floor, grey walls, coloured doors."""
    left, top, width, height = _extent(
        {(x + d, y + d): "" for x, y in cells for d in (-1, 1)}
    )  # with walls
    picture = np.ones((height, width, 3))  # (H, W, RGB)
    for x, y in cells:  # every neighbour is a wall unless it is a cell itself
        picture[y - 1 - top : y + 2 - top, x - 1 - left : x + 2 - left] = 0.45
    for (x, y), kind in cells.items():
        picture[y - top, x - left] = (0.9, 0.62, 0.0) if kind == "door" else 0.0
    axis.imshow(
        picture,
        interpolation="nearest",
        extent=(left - 0.5, left + width - 0.5, top + height - 0.5, top - 0.5),
    )
    _ends(axis, cells, points / max(width, height), "#4ddb4d", "white")


def _arrow(axis: Axes, ticks: list[list[tuple[float, str]]], width: float, label: str) -> None:
    """A time arrow with the steps of the row above on its upper side and of the row below on its
    lower side."""
    height = ARROW + PAD
    middle, half = height / 2, 0.08
    axis.set(xlim=(0, width), ylim=(0, height))
    axis.patch.set_visible(False)
    tip = width - 0.05
    upper = [(0, half), (tip - 0.2, half), (tip - 0.2, 2 * half), (tip, 0)]
    axis.add_patch(
        Polygon(
            [(x, middle + y) for x, y in upper] + [(x, middle - y) for x, y in reversed(upper)],
            color=ARROW_COLOUR,
            lw=0,
        )
    )
    for side, row in zip((1, -1), ticks, strict=False):  # the last arrow may have one row
        for x, text in row:
            axis.plot(
                [x, x], [middle + side * half, middle + side * (half + 0.05)], color="black", lw=0.8
            )
            axis.text(
                x,
                middle + side * (half + 0.07),
                text,
                size=8.5,
                ha="center",
                va="bottom" if side > 0 else "top",
            )
    axis.text(
        tip, middle - 2 * half - 0.03, wrap(label, TIP - 0.1, 8), size=8, ha="right", va="top"
    )


def _notes(
    options: Options, steps: dict[str, list[Any]], tile: float
) -> dict[tuple[str, Any], str]:
    for note in options.notes:
        if note.step not in steps.get(note.row, []):
            raise DatasetError(
                f"notes: no map for {options.row} {note.row} at {options.column} {note.step}"
            )
    return {(note.row, note.step): wrap(note.text, tile, 8) for note in options.notes}


def _step(step: float | str, steps: dict[str, list[Any]], column: Column) -> str:
    return f"{_short(step, steps)} {column.unit}" if column.unit else str(step)


def _short(step: float | str, steps: dict[str, list[Any]]) -> str:
    """1007616 as `1.01M`, with as many digits as it takes to tell all shown steps apart."""

    def text(value: float | str, digits: int) -> str:
        if isinstance(value, str):
            return value
        value = float(f"{value:.{digits}g}")  # before the choice of the letter: 999999 is 1M
        size, letter = next(
            ((s, name) for s, name in ((1e9, "B"), (1e6, "M"), (1e3, "K")) if abs(value) >= s),
            (1, ""),
        )
        return f"{value / size:.{digits}g}{letter}"

    every = {step for row in steps.values() for step in row}
    digits = next(
        (d for d in range(3, 12) if len({text(value, d) for value in every}) == len(every)), 12
    )
    return text(step, digits)

"""Learning curves: a grid of panels, one line per method, a band over seeds, one shared legend."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine

from .. import options as base
from ..dataset import DatasetError, Point, Table
from ..style import Look, Style, wrap

PANEL = (3.3, 2.45)  # inches
type Number = tuple[str, float, float]  # method, x and y of a number from a publication
type Series = dict[str, list[tuple[float, Point]]]  # method -> its points in order of x


@dataclass(frozen=True, kw_only=True)
class Options(base.Options):
    y: str | list[str]
    line: str
    x: str = "step"
    panel: str | None = None
    columns: int = 4
    band: Literal["range", "std"] = "range"
    seeds: bool = False


def draw(table: Table, options: Options, style: Style) -> Figure:
    metrics = [options.y] if isinstance(options.y, str) else options.y
    parts = table.distinct(options.panel) if options.panel else [None]
    if options.columns < 1 or not metrics:
        raise base.FigureError("columns must be at least 1 and y must name a column")
    # Several metrics with several panels each: every metric starts a new row of the grid.
    columns = min(options.columns, len(parts) if len(parts) > 1 else len(metrics))
    stride = math.ceil(len(parts) / columns) * columns if len(parts) > 1 else 1
    rows = math.ceil((stride * (len(metrics) - 1) + len(parts)) / columns)
    looks = style.looks(table.distinct(options.line))
    table.distinct(options.x)
    if table.columns[options.x].type == "string":
        raise DatasetError(f"{options.x} is text, the horizontal axis needs a number column")
    figure = Figure(layout=(engine := ConstrainedLayoutEngine()))
    legend = _legend(figure, looks, table, options, PANEL[0] * columns)
    height = PANEL[1] * rows + legend
    figure.set_size_inches(PANEL[0] * columns, height)
    engine.set(rect=(0, 0, 1, 1 - legend / height))
    label = table.columns[options.x].label
    for m, metric in enumerate(metrics):
        by = (options.line, options.x) + ((options.panel,) if options.panel else ())
        measured = _series(table.with_seeds(True).reduce(by, metric, options.band))
        quoted: dict[object, list[Number]] = {}
        for (method, x, *part), row in table.with_seeds(False).values(by, metric):
            quoted.setdefault(part[0] if part else None, []).append((str(method), x, row[metric]))
        if not measured and not quoted:
            raise DatasetError(f"{metric} has no values")
        for p, part in enumerate(parts):
            axis = figure.add_subplot(rows, columns, m * stride + p + 1)
            axis.set_ylabel(wrap(table.columns[metric].label, PANEL[1] - 0.5, 10))
            axis.set_title(wrap("" if part is None else str(part), PANEL[0] - 0.6, 10), size=10)
            if table.columns[metric].unit == "fraction":
                axis.set_ylim(-0.04, 1.04)
            _panel(axis, measured.get(part, {}), quoted.get(part, []), looks, options.seeds, label)
    return figure


def _legend(
    figure: Figure, looks: dict[str, Look], table: Table, options: Options, width: float
) -> float:
    """One legend above all panels.
    A method that only has quoted numbers is labelled at its points instead.
    Returns the height of the legend in inches."""
    seeded = set(map(str, table.with_seeds(True).distinct(options.line)))
    labelled = set(map(str, table.with_seeds(False).distinct(options.line))) - seeded
    handles = [look.line2d() for name, look in looks.items() if name not in labelled]
    if not handles:
        return 0
    entries = [0.65 + 0.08 * len(str(handle.get_label())) for handle in handles]  # inches
    columns = next(
        (
            n
            for n in range(len(entries), 1, -1)
            if sum(max(part) for part in np.array_split(entries, n)) <= width
        ),
        1,
    )
    # `loc="outside ..."` would reserve the space, but it moves when `savefig` widens the page for a
    # title.
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0, 0, 1, 1),
        ncols=columns,
        fontsize="small",
    )
    return 0.18 * math.ceil(len(handles) / columns) + 0.2


def _series(points: dict[tuple[Any, ...], Point]) -> dict[object, Series]:
    """Panel value -> method -> points. Without a panel column the only panel value is None."""
    panels: dict[object, Series] = {}
    for (method, x, *part), point in sorted(points.items(), key=lambda item: item[0][1]):
        panels.setdefault(part[0] if part else None, {}).setdefault(str(method), []).append(
            (x, point)
        )
    return panels


def _panel(
    axis: Axes,
    measured: Series,
    quoted: list[Number],
    looks: dict[str, Look],
    thin: bool,
    label: str,
) -> None:
    axis.grid(ls=":", color="0.75")
    axis.set_axisbelow(True)
    axis.set_xlabel(label)
    axis.ticklabel_format(axis="x", scilimits=(-4, 5))
    steps = {x for points in measured.values() for x, _ in points} | {x for _, x, _ in quoted}
    if measured and len(steps) == 1:
        # One step: no line to draw, so the methods stand side by side.
        axis.set(xlim=(-0.6, len(looks) - 0.4), xticks=[], xlabel=f"{label}: {steps.pop():,.10g}")
        slots = {name: float(slot) for slot, name in enumerate(looks)}
        measured = {
            name: [(slots[name], point) for _, point in points] for name, points in measured.items()
        }
        quoted = [(name, slots[name], y) for name, _, y in quoted]
    for name, look in looks.items():
        if len(points := measured.get(name, [])) == 1:
            _mark(axis, *points[0], look)
        elif points:
            _line(axis, points, look, thin)
    for name, x, y in quoted:
        axis.plot(
            [x],
            [y],
            ls="",
            marker=looks[name].marker or "o",
            ms=9,
            color=looks[name].colour,
            zorder=4,
        )
    for name, x, y in quoted:  # after all points, which move the axis limits
        _annotate(axis, x, y, looks[name].label)


def _line(axis: Axes, points: list[tuple[float, Point]], look: Look, thin: bool) -> None:
    xs = [x for x, _ in points]
    axis.fill_between(
        xs,
        [p.low for _, p in points],
        [p.high for _, p in points],
        color=look.colour,
        alpha=0.25,
        lw=0,
    )
    if thin:
        for seed in dict.fromkeys(seed for _, point in points for seed in point.seeds):
            own = [(x, point.seeds[seed]) for x, point in points if seed in point.seeds]
            axis.plot(*zip(*own, strict=False), color=look.colour, ls=look.line, lw=0.8, alpha=0.65)
    axis.plot(
        xs,
        [p.mean for _, p in points],
        color=look.colour,
        ls=look.line,
        lw=2,
        marker=look.marker,
        ms=6,
        mec=look.edge,
        markevery=math.ceil(len(points) / 12),
        label=look.label,
        zorder=3,
    )


def _mark(axis: Axes, x: float, point: Point, look: Look) -> None:
    axis.vlines(x, point.low, point.high, color=look.colour, lw=2, alpha=0.6)
    axis.plot(
        [x] * len(point.seeds),
        list(point.seeds.values()),
        ls="",
        marker="o",
        ms=4.5,
        color=look.colour,
        mec="white",
        mew=0.6,
        zorder=4,
    )
    axis.plot(
        [x],
        [point.mean],
        ls="",
        marker=look.marker or "o",
        ms=10,
        color=look.colour,
        mec=look.edge,
        label=look.label,
        zorder=3,
    )


def _annotate(axis: Axes, x: float, y: float, label: str) -> None:
    """Write below the point, or above it near the lower edge, and away from the left and right
    edge."""
    across, up = axis.transAxes.inverted().transform(axis.transData.transform((x, y)))
    align = "right" if across > 0.8 else "left" if across < 0.2 else "center"
    shift = {"right": 6, "left": -6, "center": 0}[align]
    axis.annotate(
        label,
        (x, y),
        (shift, 8 if up < 0.25 else -8),
        textcoords="offset points",
        ha=align,
        va="bottom" if up < 0.25 else "top",
        size="small",
        zorder=4,
    )

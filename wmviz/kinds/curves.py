"""Learning curves with a band over seeds and a shared or local legend."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine

from .. import options as base
from ..dataset import DatasetError, Point, Table
from ..style import Look, Style, wrap

PANEL = (3.3, 2.45)  # inches
type Number = tuple[str, float, float]  # method, x and y of a number from a publication
type Series = dict[str, list[tuple[float, Point]]]  # method -> its points in order of x


@dataclass(frozen=True, kw_only=True)
class Settings:
    xscale: Literal["linear", "log"] | None = None
    yscale: Literal["linear", "log"] | None = None
    xlim: list[float] | None = None
    ylim: list[float] | None = None
    hlines: list[float] | None = None
    xlabel: str | None = None
    ylabel: str | None = None

    def __post_init__(self) -> None:
        for name in ("xlim", "ylim", "hlines"):
            values = getattr(self, name) or []
            if not all(map(math.isfinite, values)):
                raise base.FigureError(f"{name} needs finite numbers")
            if name != "hlines" and values and (len(values) != 2 or values[0] >= values[1]):
                raise base.FigureError(f"{name} needs two increasing limits")


@dataclass(frozen=True, kw_only=True)
class Panel(Settings):
    metric: str | None = None
    value: str | float | None = None


@dataclass(frozen=True, kw_only=True)
class Options(base.Options):
    y: str | list[str]
    line: str
    x: str = "step"
    panel: str | None = None
    columns: int = 4
    band: Literal["range", "std"] = "range"
    seeds: bool = False
    legend: Literal["figure", "panel"] = "figure"
    axes: Settings = field(default_factory=Settings)
    panels: list[Panel] = field(default_factory=list)


type Key = tuple[str, Any]


def _target(metric: str, part: object) -> str:
    return metric if part is None else f"{metric}, panel {part}"


def _panels(options: Options, metrics: list[str], parts: list[Any]) -> list[tuple[Key, Settings]]:
    """Every metric uses the same value order. Exact settings override metric defaults."""
    overrides: dict[Key, dict[str, Any]] = {}
    rank: dict[Any, int] = {}
    for panel in options.panels:
        metric, value = panel.metric, panel.value
        if metric is None and len(metrics) == 1 and value is not None:
            metric = metrics[0]
        if metric is None or metric not in metrics or (value is not None and not options.panel):
            raise base.FigureError(f"panels: select a metric in {metrics}, value needs panel")
        if (metric, value) in overrides:
            raise base.FigureError(f"panels: repeated target {_target(metric, value)}")
        if value is not None and value not in parts:
            raise DatasetError(f"panels: no {options.panel} {value!r}, available {parts}")
        overrides[metric, value] = {
            k: v for k, v in vars(panel).items() if k in vars(options.axes) and v is not None
        }
        if value is not None:
            rank.setdefault(value, len(rank))
    order = sorted(parts, key=lambda part: rank.get(part, len(rank)))
    result = []
    for key in product(metrics, order):
        defaults = vars(options.axes) | overrides.get((key[0], None), {})
        result.append((key, Settings(**(defaults | overrides.get(key, {})))))
    return result


def draw(table: Table, options: Options, style: Style) -> Figure:
    metrics = [options.y] if isinstance(options.y, str) else options.y
    parts = table.distinct(options.panel) if options.panel else [None]
    if options.columns < 1 or not metrics:
        raise base.FigureError("columns must be at least 1 and y must name a column")
    # Preserve the grid dimensions when panels change places.
    columns = min(options.columns, len(parts) if len(parts) > 1 else len(metrics))
    stride = math.ceil(len(parts) / columns) * columns if len(parts) > 1 else 1
    rows = math.ceil((stride * (len(metrics) - 1) + len(parts)) / columns)
    looks = style.looks(table.distinct(options.line))
    x_column = table.column(options.x)
    if x_column.type == "string":
        raise DatasetError(f"{options.x} is text, the horizontal axis needs a number column")
    figure = Figure(layout=(engine := ConstrainedLayoutEngine()))
    local = options.legend == "panel"
    width = 3.8 if local else PANEL[0]
    legend = 0.0
    if not local:
        seeded = set(map(str, table.with_seeds(True).distinct(options.line)))
        labelled = set(map(str, table.with_seeds(False).distinct(options.line))) - seeded
        visible = [look for name, look in looks.items() if name not in labelled]
        legend = _legend(figure, visible, width * columns)
    height = PANEL[1] * rows + legend
    figure.set_size_inches(width * columns, height)
    engine.set(rect=(0, 0, 1, 1 - legend / height))
    extra = [0.0] * rows
    clipped = False
    by = (options.line, options.x) + ((options.panel,) if options.panel else ())
    data = {}
    for metric in metrics:
        measured = _series(table.with_seeds(True).reduce(by, metric, options.band))
        quoted: dict[object, list[Number]] = {}
        for (method, x, *part), row in table.with_seeds(False).values(by, metric):
            quoted.setdefault(part[0] if part else None, []).append((str(method), x, row[metric]))
        if not measured and not quoted:
            raise DatasetError(f"{metric} has no values")
        data[metric] = measured, quoted
    for i, (key, settings) in enumerate(_panels(options, metrics, parts)):
        metric, part = key
        where = _target(metric, part)
        m, p = divmod(i, len(parts))
        slot = m * stride + p
        axis = figure.add_subplot(rows, columns, slot + 1)
        measured, quoted = data[metric]
        series = measured.get(part, {})
        title = wrap("" if part is None else str(part), width - 0.6, 10)
        if local and series:
            visible = [look for name, look in looks.items() if name in series]
            row_index = slot // columns
            extra[row_index] = max(extra[row_index], _legend(axis, visible, width, title))
        else:
            axis.set_title(title, size=10)
            if local:  # as bold as the legend titles beside it
                axis.title.set_fontweight("bold")
        column = table.columns[metric]
        if column.unit == "fraction" and settings.yscale != "log":
            axis.set_ylim(-0.04, 1.04)
        ylabel = column.label if settings.ylabel is None else settings.ylabel
        axis.set_ylabel(wrap(ylabel, PANEL[1] - (0.25 if local else 0.5), 10))
        xlabel = x_column.label if settings.xlabel is None else settings.xlabel
        clipped |= _panel(
            axis, series, quoted.get(part, []), looks, options.seeds, xlabel, settings, where
        )
        if local or settings.xlabel is not None:
            # The exponent shares the first line below the ticks with the x label.
            axis.get_xticklabels()
            offset = axis.xaxis.get_major_formatter().get_offset()
            axis.set_xlabel(wrap(axis.get_xlabel(), width - 0.9, 10), labelpad=16 if offset else 4)
    if local:
        figure.set_figheight(height + sum(extra))
    if clipped:
        print("Log axis: nonpositive band edges extend to the lower limit.", file=sys.stderr)
    return figure


def _legend(owner: Figure | Axes, looks: list[Look], width: float, title: str = "") -> float:
    """Pack legend columns into the available width. Return the reserved height in inches."""
    if not looks:
        return 0
    handles = [look.line2d() for look in looks]
    local = isinstance(owner, Axes)
    key, letter = (0.45, 0.065) if local else (0.65, 0.08)
    entries = [key + letter * len(look.label) for look in looks]
    columns = len(entries)
    while columns > 1 and sum(map(max, np.array_split(entries, columns))) > width:
        columns -= 1
    if isinstance(owner, Axes):
        for handle in handles:
            handle.set_label(wrap(str(handle.get_label()), width - 1, 10))
        box = owner.legend(
            handles=handles,
            title=title,
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=columns,
            fontsize=8,
            frameon=False,
            columnspacing=0.9,
            handlelength=1.7,
            title_fontproperties={"weight": "bold", "size": 10},
        )
        return box.get_window_extent().height / owner.figure.dpi
    # Keep a fixed anchor when savefig widens the page for a title.
    owner.legend(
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
    settings: Settings,
    where: str,
) -> bool:
    axis.grid(ls=":", color="0.75")
    axis.set_axisbelow(True)
    axis.set_xlabel(label)
    logx, logy = settings.xscale == "log", settings.yscale == "log"
    clipped = False
    if logx or logy:
        for option in ("xlim", "ylim", "hlines"):
            values = getattr(settings, option)
            if (logx if option == "xlim" else logy) and values and min(values) <= 0:
                raise base.FigureError(f"{where}: {option} must be positive on a log axis")

        def check(name: str, x: float, component: str, y: float) -> None:
            if logx and x <= 0:
                component, y = "x", x
            elif not logy or 0 < y < math.inf:
                return
            raise DatasetError(
                f"{where}, {name} at x {x}: log axis needs positive {component}, got {y}"
            )

        for name, points in measured.items():
            for x, point in points:
                check(name, x, "mean", point.mean)
                if thin or len(points) == 1:
                    for seed, value in point.seeds.items():
                        check(name, x, f"seed {seed}", value)
                clipped |= logy and point.low <= 0
        for name, x, y in quoted:
            check(name, x, "quote", y)
    if not logx:
        axis.ticklabel_format(axis="x", scilimits=(-4, 5))
    steps = {x for points in measured.values() for x, _ in points} | {x for _, x, _ in quoted}
    if measured and len(steps) == 1 and not logx and not settings.xlim:
        # Use method slots only when the figure leaves the x coordinates unrestricted.
        label = f"{label}: {steps.pop():,.10g}" if label else ""
        axis.set(xlim=(-0.6, len(looks) - 0.4), xticks=[], xlabel=label)
        slots = {name: float(slot) for slot, name in enumerate(looks)}
        measured = {
            name: [(slots[name], point) for _, point in points] for name, points in measured.items()
        }
        quoted = [(name, slots[name], y) for name, _, y in quoted]
    for name, look in looks.items():
        if points := measured.get(name):
            _line(axis, points, look, thin)
    for name, x, y in quoted:
        look = looks[name]
        axis.plot([x], [y], ls="", marker=look.marker or "o", ms=9, color=look.colour, zorder=4)
    # Apply log transforms after recording the original bounds, even for one-point bands.
    for option in ("xscale", "yscale", "xlim", "ylim"):
        if (setting := getattr(settings, option)) and setting != "linear":
            axis.set(**{option: setting})
    for value in settings.hlines or []:
        axis.axhline(value, ls="--", color="0.35", lw=1, zorder=1.8)
    if clipped:
        # Log transforms send zero far below the plot. Interpolating there would fill
        # the entire interval on either side of a single low point.
        floor = axis.get_ylim()[0]
        for band in axis.collections:
            if isinstance(band, (LineCollection, PolyCollection)):
                edges = [np.array(path.vertices) for path in band.get_paths()]
                for edge in edges:
                    edge[edge[:, 1] <= 0, 1] = floor
                band.set_verts(edges)
    if quoted and (logx or logy or settings.hlines or settings.xlim or settings.ylim):
        axis.get_xlim()  # resolve deferred autoscaling before transforming points
    for name, x, y in quoted:  # after all points, which move the axis limits
        _annotate(axis, x, y, looks[name].label)
    return clipped


def _line(axis: Axes, points: list[tuple[float, Point]], look: Look, thin: bool) -> None:
    xs = [x for x, _ in points]
    means = [p.mean for _, p in points]
    style: dict[str, Any] = dict(color=look.colour, mec=look.edge, label=look.label, zorder=3)
    if len(points) == 1:
        x, point = points[0]
        axis.vlines(x, point.low, point.high, color=look.colour, lw=2, alpha=0.6)
        dots = list(point.seeds.values())
        axis.plot([x] * len(dots), dots, "o", ms=4.5, c=look.colour, mec="white", mew=0.6, zorder=4)
        axis.plot(xs, means, ls="", marker=look.marker or "o", ms=10, **style)
        return
    low, high = [p.low for _, p in points], [p.high for _, p in points]
    axis.fill_between(xs, low, high, color=look.colour, alpha=0.25, lw=0)
    if thin:
        for seed in dict.fromkeys(seed for _, point in points for seed in point.seeds):
            own = [(x, point.seeds[seed]) for x, point in points if seed in point.seeds]
            axis.plot(*zip(*own, strict=False), color=look.colour, ls=look.line, lw=0.8, alpha=0.65)
    every = math.ceil(len(points) / 12)
    axis.plot(xs, means, ls=look.line, lw=2, marker=look.marker, ms=6, markevery=every, **style)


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

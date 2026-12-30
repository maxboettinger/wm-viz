"""matplotlib drawing of one episode: layout, trail, agent."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Collection, Mapping

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle

from .grid import COLOR_RGB, DIR_VEC, Cell
from .trace.keys import KEY
from .trace.reader import Layout


def _layout_bounds(layout: Layout) -> tuple[int, int, int, int]:
    objects = layout.grid[:, :, 0]
    occupied = objects != 0  # MiniGrid's unseen tile.
    if layout.rooms:
        # MultiRoom uses the empty tile both inside and outside rooms.
        occupied &= objects != 1
        for x, y, w, h in layout.rooms:
            occupied[x : x + w, y : y + h] = True
    xs, ys = np.nonzero(occupied)
    if not len(xs):
        return 0, layout.width, 0, layout.height
    return (
        max(0, int(xs.min()) - 1),
        min(layout.width, int(xs.max()) + 2),
        max(0, int(ys.min()) - 1),
        min(layout.height, int(ys.max()) + 2),
    )


def new_axes(layout: Layout, cell_px: int = 32) -> tuple[Figure, Axes, float]:
    left, right, top, bottom = _layout_bounds(layout)
    width = layout.width * cell_px
    scaled_cell_px = width / (right - left)
    height = (bottom - top) * scaled_cell_px
    fig = Figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_subplot()
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax, scaled_cell_px


def draw_title(fig: Figure, ax: Axes, lines: list[tuple[str, str]], *, cell_px: float) -> None:
    # Leave room for raster font hinting after resizing the title.
    width = fig.bbox.width * 0.96
    size = cell_px * 10 / 32
    font = FontProperties(size=size)
    renderer = RendererAgg(1, 1, fig.dpi)

    def text_width(line: str) -> float:
        return renderer.get_text_width_height_descent(line, font, False)[0]

    title = []
    for label, detail in lines:
        combined = f"{label} {detail}"
        if text_width(combined) <= width * 1.12:
            title.append(combined)
        else:
            title.extend((label, detail))
    font.set_size(size * min(1, width / max(map(text_width, title))))
    ax.set_title("\n".join(title), fontproperties=font)


def draw_layout(
    ax: Axes,
    layout: Layout,
    *,
    cell_px: float,
    open_doors: Collection[Cell],
    keys: Mapping[Cell, str],
    occupied: Cell,
) -> None:
    for x, y in layout.walls:
        ax.add_patch(Rectangle((x, y), 1, 1, color=(0.35, 0.35, 0.35)))
    for (x, y), col in layout.doors.items():
        if (x, y) in open_doors:
            patch = Rectangle(
                (x + 0.04, y + 0.04),
                0.92,
                0.92,
                fill=False,
                edgecolor=COLOR_RGB[col],
                linewidth=cell_px * 0.06,
            )
        else:
            patch = Rectangle((x, y), 1, 1, color=COLOR_RGB[col])
        ax.add_patch(patch)
    for (x, y), col in keys.items():
        offset, scale = (0.2, 0.18) if (x, y) == occupied else (0.5, 0.28)
        ax.plot(
            x + offset,
            y + offset,
            marker="P",
            ms=cell_px * scale,
            color=COLOR_RGB[col],
            mec="#222222",
            mew=cell_px * 0.023,
            zorder=4,
        )
    for x, y in layout.goals:
        ax.add_patch(Rectangle((x, y), 1, 1, color=(0.3, 0.85, 0.4)))
    for x, y in layout.lava:
        ax.add_patch(Rectangle((x, y), 1, 1, color=(0.95, 0.4, 0.1)))


def draw_trail(ax: Axes, pos: np.ndarray, lw: float) -> None:
    pts = np.asarray(pos, dtype=float) + 0.5
    if len(pts) > 1:
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(list(segs), cmap="viridis", linewidths=lw)
        lc.set_array(np.linspace(0, 1, len(segs)))
        ax.add_collection(lc)
    if not np.array_equal(pts[0], pts[-1]):
        ax.plot(*pts[0], "o", color="white", mec="k", ms=lw * 2)


def draw_agent(
    ax: Axes,
    pos: Cell,
    direction: int,
    *,
    cell_px: float,
    carrying: int,
    carried_color: str | None,
) -> None:
    x, y = pos[0] + 0.5, pos[1] + 0.5
    dx, dy = DIR_VEC[direction]
    corners = ((0.35, 0), (-0.19, 0.25), (-0.19, -0.25))
    points = [(x + a * dx - b * dy, y + a * dy + b * dx) for a, b in corners]
    ax.add_patch(
        Polygon(
            points,
            facecolor="#171717",
            edgecolor="white",
            linewidth=cell_px * 0.048,
            zorder=5,
            joinstyle="round",
        )
    )
    if carrying != -1:
        ax.plot(
            x + 0.3,
            y - 0.3,
            marker="P" if carrying == KEY else "o",
            ms=cell_px * 0.18,
            color=COLOR_RGB[carried_color or "grey"],
            mec="#222222",
            mew=cell_px * 0.023,
            zorder=6,
        )


_DWELL_BANDS = (
    (4, "4-11", 0.045),
    (12, "12-23", 0.072),
    (24, "24-47", 0.104),
    (48, "48+", 0.14),
)
_DWELL_COLOR = (0.25, 0.25, 0.25, 0.74)


def draw_dwell(ax: Axes, stops: Mapping[Cell, int], *, cell_px: float) -> None:
    minimums = [lower for lower, _, _ in _DWELL_BANDS]
    visible = {cell: count for cell, count in stops.items() if count >= minimums[0]}
    if not visible:
        return
    for (x, y), count in visible.items():
        band = bisect_right(minimums, count) - 1
        ax.add_patch(
            Circle(
                (x + 0.5, y + 0.5),
                0.39,
                fill=False,
                edgecolor=_DWELL_COLOR,
                linewidth=cell_px * _DWELL_BANDS[band][2],
                zorder=1.5,
            )
        )
    fig = ax.get_figure()
    assert fig is not None
    width_pt = ax.bbox.width * 72 / fig.dpi
    font_size = min(cell_px * 8 / 32, width_pt / 18)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=_DWELL_COLOR,
            markeredgewidth=font_size * 2.25 * width,
            markersize=font_size * 0.75,
            label=label,
        )
        for _, label, width in _DWELL_BANDS
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncols=4 if width_pt / font_size >= 28 else 2,
        fontsize=font_size,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.9,
        title="Actions per uninterrupted stop",
        title_fontsize=font_size,
    )

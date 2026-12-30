"""matplotlib drawing of one episode: layout, trail, agent."""

from __future__ import annotations

from collections.abc import Collection, Mapping

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from .grid import COLOR_RGB, DIR_VEC, Cell
from .trace.keys import KEY
from .trace.reader import Layout


def new_axes(layout: Layout, cell_px: int = 32) -> tuple[Figure, Axes]:
    W, H = layout.width, layout.height
    fig = Figure(figsize=(W * cell_px / 100, H * cell_px / 100), dpi=100)
    ax = fig.add_subplot()
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def draw_layout(
    ax: Axes,
    layout: Layout,
    *,
    cell_px: int,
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
    cell_px: int,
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

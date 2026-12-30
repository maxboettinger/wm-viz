"""matplotlib drawing of one episode: layout, trail, agent."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .grid import COLOR_RGB, DIR_VEC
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


def draw_layout(ax: Axes, layout: Layout) -> None:
    for x, y in layout.walls:
        ax.add_patch(Rectangle((x, y), 1, 1, color=(0.35, 0.35, 0.35)))
    for (x, y), col in layout.doors.items():
        ax.add_patch(Rectangle((x, y), 1, 1, color=COLOR_RGB[col]))
    for (x, y), col in layout.keys.items():
        ax.plot(x + 0.5, y + 0.5, marker="P", ms=12, color=COLOR_RGB[col], mec="k")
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
    ax.plot(*pts[0], "o", color="white", mec="k", ms=8)


def draw_agent(ax: Axes, pos: np.ndarray, direction: int) -> None:
    x, y = float(pos[0]) + 0.5, float(pos[1]) + 0.5
    dx, dy = DIR_VEC[int(direction)]
    ax.plot(x, y, "s", color="black", mec="w", ms=9)
    ax.annotate(
        "",
        xy=(x + 0.4 * dx, y + 0.4 * dy),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="->", color="w", lw=2),
    )

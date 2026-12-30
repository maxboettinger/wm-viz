"""Quick looks at one episode without Blender: ASCII map and a matplotlib PNG."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .grid import COLOR_RGB  # noqa: F401  (re-exported)
from .trace.keys import replay_keys
from .trace.reader import Episode


def ascii_map(ep: Episode) -> str:
    lay = ep.layout
    visits = Counter((int(x), int(y)) for x, y in ep.agent_pos)
    start = (int(ep.agent_pos[0, 0]), int(ep.agent_pos[0, 1]))
    end = (int(ep.agent_pos[-1, 0]), int(ep.agent_pos[-1, 1]))
    rows = []
    for y in range(lay.height):
        line = []
        for x in range(lay.width):
            c = (x, y)
            if c in lay.walls:
                ch = "#"
            elif c in lay.doors:
                ch = "D"
            elif c in lay.keys:
                ch = "K"
            elif c in lay.goals:
                ch = "G"
            elif c in lay.lava:
                ch = "~"
            else:
                n = visits.get(c, 0)
                ch = "." if n == 0 else (str(n) if n < 10 else "*")
            if c == end:
                ch = "E"
            elif c == start:
                ch = "S"
            line.append(ch)
        rows.append("".join(line))
    return "\n".join(rows)


def save_png(ep: Episode, out: Path | str, cell_px: int = 32) -> Path:
    from .mpl import draw_agent, draw_layout, draw_trail, new_axes  # loads matplotlib

    end = ep.length
    pos = (int(ep.agent_pos[end, 0]), int(ep.agent_pos[end, 1]))
    open_doors = {(int(x), int(y)) for x, y in ep.door_pos[ep.door_open[end]]}
    replay = replay_keys(ep, end)
    fig, ax = new_axes(ep.layout, cell_px)
    draw_layout(
        ax,
        ep.layout,
        cell_px=cell_px,
        open_doors=open_doors,
        keys=replay.floor_colors,
        occupied=pos,
    )
    draw_trail(ax, ep.agent_pos, lw=cell_px * 0.12)
    draw_agent(
        ax,
        pos,
        int(ep.agent_dir[end]),
        cell_px=cell_px,
        carrying=int(ep.carrying[end]),
        carried_color=replay.carried_color,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    return out

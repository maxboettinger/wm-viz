"""Quick looks at one episode without Blender: ASCII map and a matplotlib PNG."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .aggregate import dwell_counts, longest_stop
from .grid import COLOR_RGB  # noqa: F401  (re-exported)
from .trace.keys import replay_keys
from .trace.reader import Episode

StepBounds = tuple[int | None, int | None]


def _check_step_order(steps: StepBounds) -> None:
    start, end = steps
    if start is not None and end is not None and start > end:
        raise ValueError("START must be less than or equal to END")


def parse_steps(value: str) -> StepBounds:
    message = "expects START:END with integer or empty bounds"
    match = re.fullmatch(r"([+-]?[0-9]+)?:([+-]?[0-9]+)?", value)
    if match is None:
        raise ValueError(message)
    start, end = match.groups()
    try:
        steps = (None if start is None else int(start), None if end is None else int(end))
    except ValueError as e:
        raise ValueError(message) from e
    _check_step_order(steps)
    return steps


def resolve_steps(length: int, steps: StepBounds | None) -> tuple[int, int]:
    if steps is None:
        return 0, length
    _check_step_order(steps)
    start, end = steps
    return (
        0 if start is None else min(max(start, 0), length),
        length if end is None else min(max(end, 0), length),
    )


def ascii_map(ep: Episode, *, steps: StepBounds | None = None) -> str:
    lay = ep.layout
    first, last = resolve_steps(ep.length, steps)
    pos = ep.agent_pos[first : last + 1]
    visits = Counter((int(x), int(y)) for x, y in pos)
    start = (int(pos[0, 0]), int(pos[0, 1]))
    end = (int(pos[-1, 0]), int(pos[-1, 1]))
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


def save_png(
    ep: Episode,
    out: Path | str,
    cell_px: int = 32,
    *,
    steps: StepBounds | None = None,
    dwell: bool = False,
) -> Path:
    from .mpl import draw_agent, draw_dwell, draw_layout, draw_title, draw_trail, new_axes

    start, end = resolve_steps(ep.length, steps)
    pos = (int(ep.agent_pos[end, 0]), int(ep.agent_pos[end, 1]))
    open_doors = {(int(x), int(y)) for x, y in ep.door_pos[ep.door_open[end]]}
    replay = replay_keys(ep, end)
    fig, ax, scaled_cell_px = new_axes(ep.layout, cell_px)
    draw_layout(
        ax,
        ep.layout,
        cell_px=scaled_cell_px,
        open_doors=open_doors,
        keys=replay.floor_colors,
        occupied=pos,
    )
    trail = ep.agent_pos[start : end + 1]
    title = []
    if steps is not None:
        title.append((f"Episode steps {start}:{end}", f"({end - start} actions)"))
    if dwell:
        stops = dwell_counts(trail)
        draw_dwell(ax, stops, cell_px=scaled_cell_px)
        stop = longest_stop(stops)
        description = "none"
        if stop is not None:
            cell, actions = stop
            unit = "action" if actions == 1 else "actions"
            description = f"{actions} {unit} at {cell}"
        title.append(("Longest uninterrupted stop:", description))
    draw_trail(ax, trail, lw=scaled_cell_px * 0.12)
    draw_agent(
        ax,
        pos,
        int(ep.agent_dir[end]),
        cell_px=scaled_cell_px,
        carrying=int(ep.carrying[end]),
        carried_color=replay.carried_color,
    )
    if title:
        draw_title(fig, ax, title, cell_px=scaled_cell_px)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    return out

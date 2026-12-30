"""Replay key locations from the layout and the trace's carried object class."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..grid import Cell, front_cell
from .reader import Episode

KEY = 5  # MiniGrid's object class in the trace.


@dataclass(frozen=True)
class KeyMove:
    step: int
    home: Cell  # Reset cell identifies the key even after it moves.
    cell: Cell | None  # None means carried.


@dataclass(frozen=True)
class KeyReplay:
    floor_colors: dict[Cell, str]
    carried_color: str | None
    moves: list[KeyMove]


def replay_keys(ep: Episode, end: int) -> KeyReplay:
    """Replay through pose end. An unmatched pickup leaves the floor keys alone."""
    colors = ep.layout.keys
    floor = {cell: cell for cell in colors}  # current cell -> home
    held = None
    moves: list[KeyMove] = []
    carrying_key = ep.carrying[: end + 1] == KEY
    for step in np.flatnonzero(carrying_key[:-1] != carrying_key[1:]) + 1:
        t = int(step)
        if carrying_key[t]:
            front = front_cell(ep.agent_pos[t - 1], ep.agent_dir[t - 1])
            held = floor.pop(front, None)
            if held is not None:
                moves.append(KeyMove(t, held, None))
        elif held is not None:
            drop = front_cell(ep.agent_pos[t], ep.agent_dir[t])
            floor[drop] = held
            moves.append(KeyMove(t, held, drop))
            held = None
    return KeyReplay(
        {cell: colors[home] for cell, home in floor.items()},
        None if held is None else colors[held],
        moves,
    )

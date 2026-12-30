"""Visit and stationary-action counts. No bpy."""

from __future__ import annotations

from itertools import groupby
from operator import itemgetter

import numpy as np

from .grid import Cell


def cumulative_visit_counts(pos: np.ndarray, W: int, H: int) -> np.ndarray:
    p = np.asarray(pos, dtype=np.int64).reshape(-1, 2)
    out = np.zeros((len(p), W, H), dtype=np.int64)
    cur = np.zeros((W, H), dtype=np.int64)
    for t, (x, y) in enumerate(p):
        cur[x, y] += 1
        out[t] = cur
    return out


def dwell_counts(pos: np.ndarray) -> dict[Cell, int]:
    """The longest uninterrupted stop at each cell, counted in actions."""
    cells = ((int(x), int(y)) for x, y in pos)
    stops: dict[Cell, int] = {}
    for cell, poses in groupby(cells):
        actions = sum(1 for _ in poses) - 1
        if actions > stops.get(cell, 0):
            stops[cell] = actions
    return stops


def longest_stop(stops: dict[Cell, int]) -> tuple[Cell, int] | None:
    return max(stops.items(), key=itemgetter(1), default=None)

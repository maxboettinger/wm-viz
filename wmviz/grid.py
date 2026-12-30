"""MiniGrid palette and heading vectors shared by the bpy layer and the matplotlib backend."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

Cell = tuple[int, int]

COLOR_RGB = {
    "red": (0.85, 0.2, 0.2),
    "green": (0.2, 0.7, 0.3),
    "blue": (0.25, 0.4, 0.9),
    "purple": (0.6, 0.3, 0.8),
    "yellow": (0.95, 0.8, 0.2),
    "grey": (0.5, 0.5, 0.5),
}
DIR_VEC = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}


def front_cell(pos: np.ndarray | Sequence[int], d: int) -> Cell:
    dx, dy = DIR_VEC[int(d)]
    return int(pos[0]) + dx, int(pos[1]) + dy

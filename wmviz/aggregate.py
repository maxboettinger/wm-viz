"""Visit counts per cell for the heatmap overlay. No bpy."""

from __future__ import annotations

import numpy as np


def cumulative_visit_counts(pos: np.ndarray, W: int, H: int) -> np.ndarray:
    p = np.asarray(pos, dtype=np.int64).reshape(-1, 2)
    out = np.zeros((len(p), W, H), dtype=np.int64)
    cur = np.zeros((W, H), dtype=np.int64)
    for t, (x, y) in enumerate(p):
        cur[x, y] += 1
        out[t] = cur
    return out

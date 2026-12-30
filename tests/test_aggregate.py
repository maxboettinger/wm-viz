"""wmviz/aggregate.py: visit counts (no bpy)."""

import numpy as np

from wmviz.aggregate import cumulative_visit_counts


def test_cumulative_visit_counts():
    counts = cumulative_visit_counts(np.array([[1, 1], [2, 1], [2, 1], [2, 2]]), 4, 4)
    assert counts.shape == (4, 4, 4) and [int(c.sum()) for c in counts] == [1, 2, 3, 4]
    assert counts[2, 2, 1] == 2 and counts[-1, 1, 1] == 1 and counts[-1, 2, 2] == 1

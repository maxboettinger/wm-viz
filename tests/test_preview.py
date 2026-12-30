from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wmviz.preview import ascii_map, save_png
from wmviz.trace import Episode, Index
from wmviz.trace.reader import Layout


def _ep(run_dir, i):
    idx = Index.load(run_dir)
    return Episode.load(idx.path_of(idx.by_id(i)))


def test_ascii_map_shape_and_symbols(run_dir):
    ep = _ep(run_dir, 3)  # success, T=8 → ends on the goal (5,5)
    txt = ascii_map(ep)
    lines = txt.splitlines()
    assert len(lines) == 7 and all(len(line) == 7 for line in lines)
    assert lines[0] == "#######" and lines[6] == "#######"
    assert lines[3][3] == "D"  # row y=3, col x=3
    assert lines[1][1] == "S"
    assert lines[5][5] == "E"
    assert "K" in txt
    assert "G" not in txt  # goal cell overwritten by the end marker


def test_ascii_map_visit_counts(run_dir):
    ep = _ep(run_dir, 0)  # never moves past (5,3), no success
    txt = ascii_map(ep)
    assert txt.splitlines()[5][5] == "G"
    assert any(ch.isdigit() for ch in txt)


def test_save_png(run_dir, tmp_path):
    out = save_png(_ep(run_dir, 3), tmp_path / "ep.png")
    assert out.exists() and out.stat().st_size > 1000


def test_reset_only_range(tmp_path):
    from conftest import TraceBuilder

    TraceBuilder(tmp_path).add(T=0)
    ep = _ep(tmp_path, 0)
    lines = ascii_map(ep, steps=(None, None)).splitlines()
    assert lines[1][1] == "E"
    assert sum(line.count("E") + line.count("S") for line in lines) == 1
    assert save_png(ep, tmp_path / "reset.png", steps=(None, None)).is_file()


def test_png_crops_only_outside_the_layout_and_preserves_width(run_dir, tmp_path):
    ep = _ep(run_dir, 0)
    # MiniGrid uses the same empty tile for room floors and the space outside rooms.
    grid = np.zeros((25, 20, 3), dtype=np.uint8)
    grid[:, :, 0] = 1
    grid[8:15, 5:12] = ep.layout.grid
    layout = Layout.from_grid(grid, np.array([[8, 5, 7, 7]]))
    offset = np.array([8, 5])
    ep = replace(
        ep,
        layout=layout,
        agent_pos=ep.agent_pos + offset,
        door_pos=ep.door_pos + offset,
    )
    wall_rows = []
    for steps in (None, (0, 0), (ep.length, ep.length)):
        path = save_png(ep, tmp_path / "cropped.png", steps=steps, dwell=True)
        with Image.open(path) as image:
            assert image.width == 810
            wall = np.all(np.asarray(image.convert("RGB")) == 89, axis=-1)
        columns = np.flatnonzero(wall.sum(axis=0) > 40)
        # 800 map pixels span seven wall-to-wall cells and one empty cell on each side.
        assert columns[0] == pytest.approx(5 + 800 / 9, abs=1)
        assert columns[-1] == pytest.approx(804 - 800 / 9, abs=1)
        wall_rows.append(np.flatnonzero(wall.sum(axis=1) > 40))
    assert all(np.array_equal(wall_rows[1] - wall_rows[1][0], rows - rows[0]) for rows in wall_rows)
    ascii_lines = ascii_map(ep, steps=(0, 0)).splitlines()
    assert len(ascii_lines) == 20 and all(len(line) == 25 for line in ascii_lines)
    assert ascii_lines[6][9] == "E"


def test_png_labels_keep_original_width_on_small_mazes(tmp_path):
    ep = _ep(Path(__file__).parent / "fixtures" / "doorkey6x6", 0)
    out = save_png(ep, tmp_path / "small.png", dwell=True)
    with Image.open(out) as image:
        assert image.width == ep.layout.width * 32 + 10

"""Public preview behavior through the installed command and Blender scene."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import conftest
from conftest import TraceBuilder

FIXTURES = Path(__file__).parent / "fixtures"
RUN = "p2e-doorkey6x6-s0"


def _show(logs, ref, *options):
    return subprocess.run(
        [str(Path(sys.executable).with_name("wmviz")), "--logs", str(logs), "show", ref, *options],
        capture_output=True,
        text=True,
        check=False,
    )


def _rewrite(trace, **changes):
    with np.load(trace) as data:
        arrays = dict(data)
    np.savez_compressed(trace, **(arrays | changes))


def _preview(logs, ref, out, *options):
    result = _show(logs, ref, "--png", str(out), *options)
    assert result.returncode == 0, result.stderr
    with Image.open(out) as image:
        assert image.format == "PNG"
        rgb = np.asarray(image.convert("RGB"))
    wall = np.all(rgb == 89, axis=-1)
    y = np.flatnonzero(wall.sum(axis=1) > 32)[0]
    x = np.flatnonzero(wall.sum(axis=0) > 32)[0]
    return json.loads(result.stdout), rgb[y:, x:]


def test_show_png_points_in_all_four_directions(run_dir, tmp_path):
    trace = run_dir / "trace/episodes/ep_000000.npz"
    bounds = []
    for direction in range(4):
        _rewrite(trace, agent_pos=np.array([[4, 4]] * 7), agent_dir=np.full(7, direction))
        _, rgb = _preview(run_dir.parent, f"{RUN}/ep000000", tmp_path / "heading.png")
        cell = rgb[130:158, 130:158]
        y, x = np.where(cell.sum(axis=-1) < 700)
        bounds.append((x.min() + x.max(), y.min() + y.max()))

    east, south, west, north = bounds
    assert east[0] > south[0] == north[0] > west[0]
    assert south[1] > east[1] == west[1] > north[1]


def test_show_range_limits_both_maps_and_keeps_episode_stats(logs_dir, tmp_path):
    ref = f"{RUN}/ep000003"
    out = tmp_path / "range.png"
    ranged, image = _preview(logs_dir, ref, out, "--steps", "1:3")
    assert ranged["steps"] == {"start": 1, "end": 3}
    assert (ranged["length"], ranged["start_step"], ranged["end_step"]) == (8, 100, 100)
    assert ranged["map"][1] == "#.S#E.#"
    assert ranged["map"][5][5] == "G"
    assert np.all(image[45:51, 45:51] == 255)  # Reset cell lies outside the range.
    assert np.any(image[44:52, 140:148] < 30)  # Heading appears at END.

    for value, expected in ((":-2", (0, 0)), ("130:", (8, 8)), ("-10:999", (0, 8)), (":", (0, 8))):
        result = _show(logs_dir, ref, f"--steps={value}")
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["steps"] == dict(
            zip(("start", "end"), expected, strict=True)
        )
    text = _show(logs_dir, ref, "--steps=1:3", "--no-json")
    assert text.returncode == 0, text.stderr
    assert "episode steps 1:3 (2 actions)" in text.stdout


@pytest.mark.parametrize("value", ["", "2", "1:2:3", "x:2", "9:8", "-1:-2"])
def test_show_rejects_bad_range_before_writing(logs_dir, tmp_path, value):
    out = tmp_path / "bad.png"
    result = _show(logs_dir, f"{RUN}/ep000003", f"--steps={value}", "--png", str(out))
    assert result.returncode == 2
    assert "--steps" in result.stderr and "START" in result.stderr
    assert result.stdout == ""
    assert not out.exists()


def test_show_requires_png_for_dwell(logs_dir):
    result = _show(logs_dir, f"{RUN}/ep000003", "--dwell")
    assert result.returncode == 2
    assert "--dwell requires --png" in result.stderr
    assert result.stdout == ""


def test_show_png_uses_key_and_door_state_at_end(tmp_path):
    pixels = []
    for end in (0, 1, 93, 94):
        _, rgb = _preview(
            FIXTURES, "doorkey6x6/ep000009", tmp_path / "end.png", f"--steps={end}:{end}"
        )
        pixels.append(rgb)

    yellow = [242, 204, 51]
    assert np.all(pixels[0][80, 48] == yellow)  # Floor key before pickup.
    assert np.all(pixels[1][80, 48] == 255)
    assert np.all(pixels[2][48, 80] == yellow)  # Door immediately before and after the toggle.
    assert np.all(pixels[3][48, 80] == 255)


def test_show_dwell_marks_longest_uninterrupted_stop_in_range(tmp_path, monkeypatch):
    run = tmp_path / "dwell"
    layout = np.zeros((25, 25, 3), dtype=np.uint8)
    layout[:, :, 0] = 1
    layout[[0, -1], :, 0] = layout[:, [0, -1], 0] = 2
    pos = np.array([(1, 1)] * 4 + [(2, 1)] * 57 + [(3, 1)] + [(2, 1)] * 5)
    make_episode = conftest.make_episode

    def episode_with_stops(**options):
        arrays, meta = make_episode(**options)
        return arrays | {"agent_pos": pos}, meta

    monkeypatch.setattr(conftest, "make_episode", episode_with_stops)
    TraceBuilder(run).add(layout=layout, T=len(pos) - 1)
    out = tmp_path / "dwell.png"
    plain, no_rings = _preview(tmp_path, "dwell/ep000000", out)
    shown, rings = _preview(tmp_path, "dwell/ep000000", out, "--dwell")
    cropped, short = _preview(tmp_path, "dwell/ep000000", out, "--dwell", "--steps=0:3")
    single, no_actions = _preview(tmp_path, "dwell/ep000000", out, "--dwell", "--steps=4:4")
    assert "longest_stop" not in plain
    assert shown["longest_stop"] == {"actions": 56, "cell": [2, 1]}
    assert cropped["longest_stop"] == {"actions": 3, "cell": [1, 1]}
    assert single["longest_stop"] is None
    assert np.all(no_rings[34:38, 78:82] == 255)
    assert np.any(rings[34:38, 78:82] < 200)
    assert np.all(short[34:38, 46:50] == 255)
    assert np.all(no_actions[34:38, 78:82] == 255)


@pytest.mark.slow
def test_blender_carried_key_uses_each_pickups_color(tmp_path):
    bpy = pytest.importorskip("bpy")

    from conftest import doorkey_layout
    from wmviz.animate import AnimConfig, animate, step_frame
    from wmviz.scene.base import reset_scene
    from wmviz.scene.minigrid import build_scene
    from wmviz.trace.reader import Episode

    layout = doorkey_layout()
    layout[5, 2] = (5, 2, 0)  # Blue key, in addition to the yellow key at (1, 3).
    TraceBuilder(tmp_path).add(layout=layout, T=8)
    trace = tmp_path / "trace/episodes/ep_000000.npz"
    _rewrite(
        trace,
        agent_pos=np.array(
            [[1, 2], [1, 2], [2, 2], [2, 2], [5, 1], [5, 1], [1, 1], [1, 1], [1, 1]]
        ),
        agent_dir=np.ones(9, dtype=np.int8),
        carrying=np.array([-1, 5, 5, -1, -1, 5, 5, -1, 5]),
    )
    ep = Episode.load(trace)
    reset_scene()
    scene_objects = build_scene(ep.layout)
    cfg = AnimConfig()
    animate(scene_objects, ep, cfg)

    for step, color in ((1, "yellow"), (5, "blue"), (8, "blue")):
        bpy.context.scene.frame_set(step_frame(step, cfg))
        (held,) = [
            obj
            for obj in scene_objects.agent.children
            if obj.name.startswith("CarriedKey") and not obj.hide_render
        ]
        assert held.data.materials[0].name == f"Key-{color}"
    bpy.context.scene.frame_set(step_frame(7, cfg))
    assert not scene_objects.keys[(5, 2)].hide_render
    assert tuple(scene_objects.keys[(5, 2)].location) == (1.5, -2.5, 0.25)

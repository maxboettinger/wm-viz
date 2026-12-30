"""Acceptance tests of the renderer: reuse of frames, videos, scene building and option checks.

They go through the command line or the public functions. Tests that build a scene need bpy."""

from dataclasses import replace
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from typer.testing import CliRunner

import wmviz.cli
import wmviz.render
from wmviz.cli import app
from wmviz.render import RenderConfig, compose_frame, write_mp4
from wmviz.trace import Episode, Index

FIX = Path(__file__).parent / "fixtures"
SMALL = ("--res", "160x90", "--samples", "2")


def _render(*args):
    return CliRunner().invoke(app, ["--logs", str(FIX), "render", *map(str, args)])


def _still(ref, out, *args):
    r = _render(ref, "--still", "10", *SMALL, "--out", out, *args)
    assert r.exit_code == 0, r.output
    return iio.imread(out)


# ── Reuse of frames ───────────────────────────────────────────────────────────


@pytest.mark.slow
def test_two_episodes_with_one_out_give_their_own_images(tmp_path):
    pytest.importorskip("bpy")
    first = _still("doorkey6x6/ep000004", tmp_path / "same.png")
    second = _still("doorkey6x6/ep000005", tmp_path / "same.png")
    fresh = _still("doorkey6x6/ep000005", tmp_path / "fresh.png")
    assert not np.array_equal(first, second)
    assert np.array_equal(second, fresh)


@pytest.mark.slow
def test_frames_without_a_fingerprint_are_rendered_again_and_other_files_stay(tmp_path):
    pytest.importorskip("bpy")
    out = tmp_path / "same.png"
    _still("doorkey6x6/ep000004", out)
    root = tmp_path / "same_frames"
    (root / "render.json").unlink()
    others = [root / "notes.txt", root / "topdown" / "final.png", root / "mine" / "f00001.png"]
    for p in others:
        p.parent.mkdir(exist_ok=True)
        p.write_text("not from wmviz")
    second = _still("doorkey6x6/ep000005", out)
    assert np.array_equal(second, _still("doorkey6x6/ep000005", tmp_path / "fresh.png"))
    assert [p.read_text() for p in others] == ["not from wmviz"] * 3


@pytest.mark.slow
def test_a_second_run_of_the_same_episode_reuses_its_frames(tmp_path):
    pytest.importorskip("bpy")
    _still("doorkey6x6/ep000004", tmp_path / "a.png")
    (frame,) = (tmp_path / "a_frames" / "topdown").glob("f*.png")
    before = frame.stat().st_mtime_ns
    _still("doorkey6x6/ep000004", tmp_path / "a.png")
    assert frame.stat().st_mtime_ns == before


# ── Videos ────────────────────────────────────────────────────────────────────


def test_a_split_video_of_frames_with_an_odd_width_plays(tmp_path):
    idx = Index.load(FIX / "dream-doorkey6x6")
    row = idx.rows[0]
    ep = Episode.load(idx.path_of(row))
    # 64x48 pixels beside a view of height 100 are 75 pixels wide
    ep = replace(
        ep,
        obs=np.full((ep.length + 1, 64, 48, 3), 90, np.uint8),
        dream={"dream_start": 0, "dream_frames": np.full((ep.length + 1, 64, 48, 3), 200, "uint8")},
    )
    cfg = RenderConfig(out=tmp_path / "x.mp4", dream_layout="split")
    view = np.zeros((100, 100, 3), np.uint8)
    frames = [compose_frame([view], ep, row, t, cfg) for t in range(4)]
    out = write_mp4(iter(frames), tmp_path / "x.mp4", fps=4)
    played = iio.imread(out)
    assert played.shape == (4, *frames[0].shape)
    assert abs(int(played[0, 50, 150, 0]) - 200) < 12


def test_a_video_that_ffmpeg_cannot_write_is_an_error(tmp_path):
    with pytest.raises(RuntimeError):  # libx264 refuses an odd width
        write_mp4(iter([np.zeros((100, 181, 3), np.uint8)]), tmp_path / "x.mp4", fps=4)
    assert not (tmp_path / "x.mp4").exists()


# ── Scene building ────────────────────────────────────────────────────────────


@pytest.fixture
def ops(monkeypatch):
    """The names of all bpy.ops calls. Each one updates the whole scene."""
    bpy = pytest.importorskip("bpy")
    calls = []
    create = bpy.ops._op_create_function

    def counted(module, func):
        op = create(module, func)

        def call(*args, **kw):
            calls.append(f"{module}.{func}")
            return op(*args, **kw)

        return call

    monkeypatch.setattr(bpy.ops, "_op_create_function", counted)
    return calls


@pytest.mark.slow
def test_the_25x25_maze_builds_without_an_operator_call_per_cell(ops):
    pytest.importorskip("bpy")
    from wmviz.scene.base import reset_scene
    from wmviz.scene.minigrid import build_scene

    idx = Index.load(FIX / "multiroom-n4s5")
    layout = Episode.load(idx.path_of(idx.rows[0])).layout
    assert (layout.width, layout.height) == (25, 25)
    reset_scene()
    assert ops == ["wm.read_factory_settings"]  # the counter works
    ops.clear()
    sc = build_scene(layout)
    assert len(sc.walls) + len(sc.floor) > 600
    assert len(ops) <= 20, ops


@pytest.mark.slow
def test_the_trail_makes_no_operator_call_per_step(ops):
    pytest.importorskip("bpy")
    from wmviz.animate import AnimConfig
    from wmviz.overlays import add_trail
    from wmviz.scene.base import reset_scene
    from wmviz.scene.minigrid import build_scene

    idx = Index.load(FIX / "doorkey6x6")
    ep = Episode.load(idx.path_of(idx.by_id(4)))
    reset_scene()
    sc = build_scene(ep.layout)
    ops.clear()
    assert len(add_trail(sc, ep, AnimConfig())) > 20
    assert len(ops) <= 1, ops


# ── Options ───────────────────────────────────────────────────────────────────


@pytest.fixture
def builds(monkeypatch):
    """Record every scene that `render` starts to build, and build none."""
    seen = []

    def build(ep, cfg):
        seen.append(cfg)
        raise AssertionError("the scene was built")

    monkeypatch.setattr(wmviz.cli, "_need_bpy", lambda: None)
    monkeypatch.setattr(wmviz.render, "build", build)
    return seen


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--frames-per-step", "0"),
        ("--frames-per-step", "-1"),
        ("--fps", "0"),
        ("--samples", "0"),
        ("--dream-layout", "bogus"),
        ("--engine", "bogus"),
        ("--camera", "bogus"),
        ("--camera", "topdown,bogus"),
        ("--assets", "missing.blend"),
    ],
)
def test_a_wrong_option_exits_2_before_the_scene_is_built(builds, tmp_path, option, value):
    if option == "--assets":
        value = str(tmp_path / value)
    r = _render("doorkey6x6/ep000004", "--out", tmp_path / "x.mp4", option, value)
    assert r.exit_code == 2, r.output
    assert builds == []
    assert list(tmp_path.iterdir()) == []
    field = option.lstrip("-").replace("-", "_")
    assert field in r.output.replace("-", "_")
    assert value in r.output.replace("\n", "")

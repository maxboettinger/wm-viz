import json
import os
import re

import numpy as np
import pytest
from typer.testing import CliRunner

import wmviz.cli
import wmviz.render
from conftest import TraceBuilder
from wmviz.cli import app

runner = CliRunner()


def _inv(logs_dir, *args):
    return runner.invoke(app, ["--logs", str(logs_dir), *args])


def test_runs(logs_dir):
    r = _inv(logs_dir, "runs", "--no-json")
    assert r.exit_code == 0 and "p2e-doorkey6x6-s0" in r.stdout
    assert re.search(r"│\s*7\s*│", r.stdout)


def test_runs_survives_a_degraded_run(logs_dir):
    """A run whose index.csv references an npz that isn't on disk must not
    take down the whole `runs` table — it gets '?' cells and a note."""
    broken = logs_dir / "broken" / "trace"
    broken.mkdir(parents=True)
    (broken / "index.csv").write_text(
        (logs_dir / "p2e-doorkey6x6-s0" / "trace" / "index.csv").read_text()
    )
    r = _inv(logs_dir, "runs", "--no-json")
    assert r.exit_code == 0
    assert "p2e-doorkey6x6-s0" in r.stdout and "broken" in r.stdout
    assert re.search(r"│\s*\?\s*│", r.stdout)
    assert "run broken:" in r.stderr


def test_list_filters_and_sort(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--phase", "eval", "--sort", "return")
    assert r.exit_code == 0
    assert "ep000003" in r.stdout and "ep000000" not in r.stdout
    assert r.stdout.index("ep000003") < r.stdout.index("ep000002")


def test_list_unknown_run(logs_dir):
    r = _inv(logs_dir, "list", "nope")
    assert r.exit_code == 1 and "trace/index.csv" in r.stderr


def test_list_full_ref_not_truncated_when_piped(logs_dir, monkeypatch):
    """Without the tests' COLUMNS override, Rich would fall back to an 80-col
    table when stdout isn't a tty (as under CliRunner); the CLI passes its own
    width so refs aren't cut off even then."""
    monkeypatch.delenv("COLUMNS", raising=False)
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--no-json")
    assert r.exit_code == 0
    assert "ep000003" in r.stdout


def test_list_unknown_sort_key_exits_2(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--sort", "bogus")
    assert r.exit_code == 2 and "unknown sort key" in r.stderr


def test_list_layout_seed_bad_int_exits_2(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--layout", "seed:abc")
    assert r.exit_code == 2
    assert "--layout seed:<n> needs an integer, got 'abc'" in r.stderr


def test_pick_prints_ref_only(logs_dir):
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0", "--best-return")
    assert r.exit_code == 0 and r.stdout.strip() == "p2e-doorkey6x6-s0/ep000003"
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0", "--phase", "eval", "--at-step", "290")
    assert r.stdout.strip() == "p2e-doorkey6x6-s0/ep000005"
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0", "--phase", "coverage_eval", "--first-success")
    assert r.exit_code == 1 and "no successful episode" in r.stderr and "candidates:" in r.stderr


def test_pick_no_match_with_empty_filter_describes_run(logs_dir):
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0", "--phase", "nope", "--latest")
    assert r.exit_code == 1
    assert "no episodes match the filters" in r.stderr and "phases" in r.stderr


def test_pick_requires_exactly_one_selector(logs_dir):
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0")
    assert r.exit_code == 2 and "exactly one selector" in r.stderr
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0", "--latest", "--best-return")
    assert r.exit_code == 2


def test_show_ascii_and_png(logs_dir, tmp_path):
    r = _inv(logs_dir, "show", "p2e-doorkey6x6-s0/ep000003", "--png", str(tmp_path / "e.png"))
    assert r.exit_code == 0
    assert "#######" in r.stdout and "return" in r.stdout and "eval" in r.stdout
    assert (tmp_path / "e.png").exists()
    r = _inv(logs_dir, "show", "p2e-doorkey6x6-s0/42")
    assert r.exit_code == 1 and "no episode 42" in r.stderr


def test_list_actor_filter(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--actor", "explorer")
    assert r.exit_code == 0
    assert "ep000000" in r.stdout and "ep000004" in r.stdout
    for absent in ("ep000001", "ep000002", "ep000003", "ep000005"):
        assert absent not in r.stdout


def test_list_step_range_filters(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--after-step", "150")
    assert r.exit_code == 0
    assert "ep000004" in r.stdout and "ep000005" in r.stdout
    for absent in ("ep000000", "ep000001", "ep000002", "ep000003"):
        assert absent not in r.stdout

    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--before-step", "50")
    assert r.exit_code == 0
    assert "ep000000" in r.stdout and "ep000001" in r.stdout
    for absent in ("ep000002", "ep000003", "ep000004", "ep000005"):
        assert absent not in r.stdout


def test_list_success_filter(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--success")
    assert r.exit_code == 0
    assert "ep000003" in r.stdout
    for absent in ("ep000000", "ep000001", "ep000002", "ep000004", "ep000005"):
        assert absent not in r.stdout

    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--no-success")
    assert r.exit_code == 0
    assert "ep000003" not in r.stdout
    for present in ("ep000000", "ep000001", "ep000002", "ep000004", "ep000005"):
        assert present in r.stdout


def test_list_min_cells_filter(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--min-cells", "9")
    assert r.exit_code == 0
    assert "ep000003" in r.stdout
    for absent in ("ep000000", "ep000001", "ep000002", "ep000004", "ep000005"):
        assert absent not in r.stdout


def test_list_layout_seed_filter(logs_dir):
    r = _inv(logs_dir, "list", "p2e-doorkey6x6-s0", "--layout", "seed:1000")
    assert r.exit_code == 0
    assert "ep000002" in r.stdout and "ep000005" in r.stdout
    for absent in ("ep000000", "ep000001", "ep000003", "ep000004"):
        assert absent not in r.stdout


def test_pick_actor_latest(logs_dir):
    r = _inv(logs_dir, "pick", "p2e-doorkey6x6-s0", "--actor", "explorer", "--latest")
    assert r.exit_code == 0 and r.stdout.strip() == "p2e-doorkey6x6-s0/ep000004"


def test_render_target_resolution_errors(logs_dir, monkeypatch):
    monkeypatch.setattr(
        wmviz.cli, "_need_bpy", lambda: None
    )  # `render` checks bpy first; not under test here
    stop = ("--save-blend", "x.blend", "--no-render")  # never reached: TARGET errors fire first
    r = _inv(logs_dir, "render", "p2e-doorkey6x6-s0", *stop)
    assert r.exit_code == 2 and "selector" in r.stderr
    r = _inv(logs_dir, "render", "p2e-doorkey6x6-s0", "--best-return", "--most-cells", *stop)
    assert r.exit_code == 2
    r = _inv(logs_dir, "render", "p2e-doorkey6x6-s0/ep000099", *stop)
    assert r.exit_code == 1 and "no episode 99" in r.stderr


def test_render_default_camera_is_fpv_for_dream_episodes(logs_dir, monkeypatch):
    import typer

    import wmviz.cli

    seen = []

    def spy(idx, row, out, **kw):
        seen.append(kw["camera"])
        raise typer.Exit(0)

    monkeypatch.setattr(
        wmviz.cli, "_need_bpy", lambda: None
    )  # the spy stops before anything renders
    monkeypatch.setattr(wmviz.cli, "_render_options", spy)
    for args in (
        ("p2e-doorkey6x6-s0/ep000001",),
        ("p2e-doorkey6x6-s0/ep000006",),
        ("p2e-doorkey6x6-s0/ep000006", "--camera", "iso"),
    ):
        assert _inv(logs_dir, "render", *args).exit_code == 0
    assert seen == ["topdown", "fpv", "iso"]


def test_render_option_validation_exits_2(logs_dir, tmp_path, monkeypatch):
    """Argument errors exit 2 and never write anything.
    bpy itself is checked first and is stubbed out here."""
    monkeypatch.setattr(wmviz.cli, "_need_bpy", lambda: None)
    ref = "p2e-doorkey6x6-s0/ep000001"
    blend = str(tmp_path / "x.blend")
    r = _inv(logs_dir, "render", ref, "--no-render")
    assert r.exit_code == 2 and "--save-blend" in r.stderr
    r = _inv(logs_dir, "render", ref, "--camera", " , ", "--save-blend", blend, "--no-render")
    assert r.exit_code == 2 and "--camera" in r.stderr
    for bad in ("961x540", "960x541", "0x540", "1920", "wxh"):
        r = _inv(logs_dir, "render", ref, "--res", bad, "--save-blend", blend, "--no-render")
        assert r.exit_code == 2 and "--res" in r.stderr, bad
    assert not (tmp_path / "x.blend").exists()


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError])
def test_a_failed_render_exits_1(logs_dir, tmp_path, monkeypatch, error):
    """Exit 2 is for a wrong option. ffmpeg, bpy and a full disk are not one."""

    def fail(ep, row, cfg):
        raise error("no video")

    monkeypatch.setattr(wmviz.cli, "_need_bpy", lambda: None)
    monkeypatch.setattr(wmviz.render, "render_episode", fail)
    r = _inv(logs_dir, "render", "p2e-doorkey6x6-s0/ep000001", "--out", str(tmp_path / "x.mp4"))
    assert r.exit_code == 1 and "no video" in r.stderr


def test_render_reports_missing_bpy_or_runs(logs_dir, tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "bpy" or name.startswith("wmviz.render") or name.startswith("wmviz.scene"):
            raise ImportError("No module named 'bpy'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    r = _inv(logs_dir, "render", "p2e-doorkey6x6-s0/ep000001", "--out", str(tmp_path / "x.mp4"))
    assert r.exit_code == 2 and "uv sync --extra blender" in r.stderr and "3.13" in r.stderr


def test_render_module_imports_without_bpy():
    """`wmviz.render` (RenderConfig, hud_lines, compose_frame, write_mp4) must import on a machine
    without Blender. Checked in a subprocess so the
    blocked `bpy` doesn't leak into this process's module cache."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['bpy'] = None; sys.modules['mathutils'] = None; "
        "import wmviz.cli, wmviz.render; print(wmviz.render.RenderConfig(out='x.mp4').resolution)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "(1920, 1080)"


@pytest.mark.skipif(os.geteuid() == 0, reason="root may list every folder")
@pytest.mark.parametrize("given_by", ["--logs", "WMVIZ_LOGS"])
def test_runs_exits_1_when_the_logs_folder_cannot_be_listed(logs_dir, monkeypatch, given_by):
    monkeypatch.setenv("WMVIZ_LOGS", str(logs_dir))
    option = ["--logs", str(logs_dir)] if given_by == "--logs" else []
    logs_dir.chmod(0o300)  # entered, but not listed
    try:
        r = runner.invoke(app, [*option, "runs"])
    finally:
        logs_dir.chmod(0o700)
    assert r.exit_code == 1 and r.stdout == "" and str(logs_dir) in r.stderr, r.exception


def _change_arrays(episode, **changed):
    with np.load(episode) as z:
        arrays = {name: z[name] for name in z.files}
    np.savez(episode, **(arrays | changed))


@pytest.mark.parametrize("shape", [(0, 2), (7, 3), (7,)])
def test_show_names_an_episode_without_agent_positions(logs_dir, run_dir, shape):
    episode = run_dir / "trace" / "episodes" / "ep_000003.npz"
    _change_arrays(episode, agent_pos=np.zeros(shape, np.int16))
    r = _inv(logs_dir, "show", "p2e-doorkey6x6-s0/ep000003")
    assert r.exit_code == 1 and r.stdout == "" and str(episode) in r.stderr, r.exception


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("agent_pos", np.zeros((2, 2), np.int16)),
        ("agent_dir", np.zeros(0, np.int8)),
        ("agent_dir", np.zeros((7, 2), np.int8)),
        ("agent_dir", np.full(7, 7, np.int8)),
        ("layout", np.zeros((5, 0, 3), np.uint8)),
        ("meta", '{"format_version": 1, "env_family": "minigrid", "env_id": "\\ud800"}'),
    ],
    ids=["short positions", "no heading", "two headings", "heading 7", "no cells", "surrogate"],
)
def test_show_names_an_episode_that_cannot_be_right(logs_dir, run_dir, tmp_path, name, value):
    episode = run_dir / "trace" / "episodes" / "ep_000003.npz"
    _change_arrays(episode, **{name: value})
    r = _inv(logs_dir, "show", "p2e-doorkey6x6-s0/ep000003", "--png", str(tmp_path / "e.png"))
    assert r.exit_code == 1 and r.stdout == "" and str(episode) in r.stderr, r.exception


@pytest.mark.skipif(os.geteuid() == 0, reason="root may enter every folder")
def test_runs_lists_the_others_beside_a_run_folder_that_cannot_be_entered(logs_dir):
    locked = logs_dir / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        r = _inv(logs_dir, "runs", "--no-json")
        listed = _inv(logs_dir, "list", "locked")
    finally:
        locked.chmod(0o700)
    assert r.exit_code == 0, r.exception
    assert "p2e-doorkey6x6-s0" in r.stdout and "locked" in r.stdout
    assert "run locked:" in r.stderr
    assert listed.exit_code == 1 and "Permission denied" in listed.stderr


@pytest.mark.skipif(os.geteuid() == 0, reason="root may enter every folder")
def test_runs_says_why_the_logs_folder_cannot_be_reached(tmp_path):
    parent = tmp_path / "parent"
    (parent / "logs").mkdir(parents=True)
    parent.chmod(0)
    try:
        r = _inv(parent / "logs", "runs")
    finally:
        parent.chmod(0o700)
    assert r.exit_code == 1 and "Permission denied" in r.stderr, r.stderr


@pytest.mark.parametrize(
    "args", [("runs",), ("list", "r"), ("show", "r/ep000000")], ids=["runs", "list", "show"]
)
def test_the_text_forms_print_recorded_text_as_it_is(tmp_path, args):
    """A recorded value in square brackets is data, no rich markup."""
    builder = TraceBuilder(tmp_path / "logs" / "r")
    builder.add(phase="[/a]", actor=":smile:")
    episode = builder.run_dir / "trace" / "episodes" / "ep_000000.npz"
    with np.load(episode) as z:
        meta = json.loads(str(z["meta"]))
    _change_arrays(episode, meta=json.dumps(meta | {"env_id": "[/e]", "exploration": "[/x]"}))
    r = _inv(tmp_path / "logs", *args, "--no-json")
    assert r.exit_code == 0, r.exception
    shown = {"runs": ["[/e]", "[/x]"], "list": ["[/a]", ":smile:"], "show": ["[/a]", "[/e]"]}
    assert all(text in r.stdout for text in shown[args[0]])


def test_show_rejects_reversed_range_before_resolving_episode(logs_dir, tmp_path):
    out = tmp_path / "preview.png"
    result = _inv(logs_dir, "show", "missing/ep000000", "--steps=2:1", "--png", str(out))
    assert result.exit_code == 2 and "--steps: START" in result.stderr
    assert result.stdout == "" and not out.exists()

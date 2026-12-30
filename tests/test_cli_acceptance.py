"""Acceptance tests of the trace commands: streams, exit codes, JSON and damaged traces.

They go through the command line only. Tests that need a real pipe or terminal start a process."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

import wmviz.cli
import wmviz.render
from conftest import COLUMNS, TraceBuilder
from wmviz.cli import app

RUN = "p2e-doorkey6x6-s0"
EPISODE = {"ref", *COLUMNS}
# the argv of the installed `wmviz` script, without a lookup on PATH
WMVIZ = (sys.executable, "-c", "from wmviz.cli import app; app()")


def run(logs, *args):
    result = CliRunner().invoke(app, ["--logs", str(logs), *map(str, args)])
    crash = None if isinstance(result.exception, SystemExit) else result.exception
    assert crash is None, f"traceback: {crash!r}"
    return result


def document(logs, *args):
    result = run(logs, *args)
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def refused(code, logs, *args):
    result = run(logs, *args)
    assert result.exit_code == code, result.output
    assert result.stdout == ""
    assert result.stderr
    return result.stderr


def process(logs, *args):
    return subprocess.run(
        [*WMVIZ, "--logs", str(logs), *map(str, args)], capture_output=True, text=True
    )


def on_a_terminal(logs, *args):
    """What the command writes when stdout is a terminal."""
    master, slave = os.openpty()
    with subprocess.Popen([*WMVIZ, "--logs", str(logs), *args], stdout=slave) as child:
        os.close(slave)
        chunks = []
        try:
            while chunk := os.read(master, 4096):
                chunks.append(chunk)
        except OSError:  # Linux reports the closed terminal as an error
            pass
    os.close(master)
    assert child.returncode == 0
    return b"".join(chunks).decode()


def plain(text):
    assert "\x1b" not in text and not set("│┃┏┓└┘━─") & set(text), text


@pytest.fixture
def no_bpy_check(monkeypatch):
    monkeypatch.setattr(wmviz.cli, "_need_bpy", lambda: None)


# ── JSON and the text forms ───────────────────────────────────────────────────


def test_a_piped_list_is_one_json_document(logs_dir):
    r = process(logs_dir, "list", RUN)
    assert r.returncode == 0 and r.stderr == ""
    plain(r.stdout)
    report = json.loads(r.stdout)
    assert report["run"] == RUN and report["total"] == 7
    assert [e["episode_id"] for e in report["episodes"]] == [6, 5, 4, 3, 2, 1, 0]
    episode = report["episodes"][3]
    assert set(episode) == EPISODE
    assert episode["ref"] == f"{RUN}/ep000003"
    assert episode["success"] is True and episode["seed"] == 1001
    assert episode["return"] == pytest.approx(0.9) and episode["rooms_visited"] is None


def test_runs_show_and_pick_give_json(logs_dir):
    assert document(logs_dir, "runs") == {
        "runs": [
            {
                "run": RUN,
                "env_id": "MiniGrid-DoorKey-6x6-v0",
                "exploration": "none",
                "episodes": 7,
                "last_step": 300,
                "error": None,
            }
        ]
    }
    shown = document(logs_dir, "show", f"{RUN}/ep000003")
    assert set(shown) == EPISODE | {"env_id", "map", "png"}
    assert shown["map"][0] == "#######" and len(shown["map"]) == 7
    assert shown["png"] is None
    picked = document(logs_dir, "pick", RUN, "--best-return", "--json")
    assert set(picked) == EPISODE and picked["ref"] == f"{RUN}/ep000003"


def test_pick_prints_the_bare_reference_in_a_pipe(logs_dir):
    r = process(logs_dir, "pick", RUN, "--best-return")
    assert (r.returncode, r.stdout, r.stderr) == (0, f"{RUN}/ep000003\n", "")


@pytest.mark.parametrize(
    "args", [("runs",), ("list", RUN), ("show", f"{RUN}/ep000003")], ids=["runs", "list", "show"]
)
def test_no_json_gives_the_text_form_in_a_pipe(logs_dir, args):
    r = run(logs_dir, *args, "--no-json")
    assert r.exit_code == 0, r.output
    assert RUN in r.stdout and not r.stdout.startswith("{")


def test_a_terminal_gets_text_and_json_only_on_request(logs_dir):
    assert "┃" in on_a_terminal(logs_dir, "list", RUN, "--limit", "2")
    asked = on_a_terminal(logs_dir, "show", f"{RUN}/ep000003", "--json")
    assert json.loads(asked)["ref"] == f"{RUN}/ep000003"


def test_notices_go_to_stderr(logs_dir, tmp_path):
    for form in ("--json", "--no-json"):
        r = run(logs_dir, "list", RUN, "--limit", "2", form)
        assert r.exit_code == 0 and "5 more" in r.stderr and "more" not in r.stdout
    png = tmp_path / "e.png"
    r = run(logs_dir, "show", f"{RUN}/ep000003", "--png", png, "--no-json")
    assert f"wrote {png}" in r.stderr and "wrote" not in r.stdout


def test_render_reports_the_path_it_wrote(logs_dir, tmp_path, monkeypatch, no_bpy_check):
    monkeypatch.setattr(wmviz.render, "render_episode", lambda ep, row, cfg: cfg.out)
    out = tmp_path / "x.mp4"
    args = ("render", f"{RUN}/ep000001", "--out", out)
    assert document(logs_dir, *args) == {"ref": f"{RUN}/ep000001", "path": str(out)}
    r = run(logs_dir, *args, "--no-json")
    assert r.exit_code == 0 and r.stdout == "" and f"wrote {out}" in r.stderr


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["still", "blend"])
def test_blender_prints_nothing_on_stdout(logs_dir, tmp_path, kind):
    pytest.importorskip("bpy")
    out = tmp_path / ("x.png" if kind == "still" else "x.blend")
    options = (
        ("--still", "0", "--res", "64x64", "--samples", "1", "--out", out)
        if kind == "still"
        else ("--save-blend", out, "--no-render")
    )
    r = process(logs_dir, "render", f"{RUN}/ep000001", *options)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"ref": f"{RUN}/ep000001", "path": str(out)}
    assert out.exists()


# ── PNG preview ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["x", "x.gif.txt"])
def test_show_refuses_a_png_path_that_draw_would_refuse(logs_dir, tmp_path, name):
    out = tmp_path / "out"
    refused(2, logs_dir, "show", f"{RUN}/ep000003", "--png", out / name)
    assert not out.exists()


def test_show_reports_the_png_it_wrote(logs_dir, tmp_path):
    out = tmp_path / "e.pdf"
    assert document(logs_dir, "show", f"{RUN}/ep000003", "--png", out)["png"] == str(out)
    assert out.stat().st_size > 1000


# ── Exit codes ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("code", "args"),
    [
        (2, ("show", "bad-ref")),
        (2, ("show", "")),
        (2, ("show", f"{RUN}/epabc")),
        (2, ("render", f"{RUN}/epabc")),
        (2, ("list", RUN, "--limit", "0")),
        (2, ("list", RUN, "--limit", "-1")),
        (2, ("list", RUN, "--sort", "bogus")),
        (2, ("pick", RUN)),
        (1, ("list", "nope")),
        (1, ("list", RUN, "--phase", "nope")),
        (1, ("pick", RUN, "--phase", "nope", "--latest")),
        (1, ("show", f"{RUN}/ep000099")),
        (1, ("show", "nope/ep000001")),
        (1, ("render", "nope", "--latest")),
    ],
)
def test_a_refused_call_leaves_stdout_empty(logs_dir, no_bpy_check, code, args):
    refused(code, logs_dir, *args)


def test_a_missing_bpy_exits_2(logs_dir, monkeypatch):
    monkeypatch.setitem(sys.modules, "bpy", None)  # `import bpy` raises ImportError
    assert "bpy" in refused(2, logs_dir, "render", f"{RUN}/ep000001")


def test_no_run_to_read_exits_1(tmp_path):
    (tmp_path / "file").write_text("not a folder")
    for logs in (tmp_path, tmp_path / "missing", tmp_path / "file"):
        refused(1, logs, "runs")


# ── Damaged index.csv ─────────────────────────────────────────────────────────


def index_of(run_dir):
    return run_dir / "trace" / "index.csv"


@pytest.mark.parametrize("cut", [12, 2], ids=["inside the last field", "only the line end"])
def test_an_incomplete_last_line_is_skipped_with_a_warning(logs_dir, run_dir, cut):
    index = index_of(run_dir)
    index.write_bytes(index.read_bytes()[:-cut])
    r = run(logs_dir, "list", RUN)
    assert r.exit_code == 0, r.output
    assert [e["episode_id"] for e in json.loads(r.stdout)["episodes"]] == [5, 4, 3, 2, 1, 0]
    assert f"{index}:8" in r.stderr and "incomplete" in r.stderr
    assert document(logs_dir, "runs")["runs"][0]["episodes"] == 6
    assert run(logs_dir, "pick", RUN, "--latest").stdout.strip() == f"{RUN}/ep000005"
    assert document(logs_dir, "show", f"{RUN}/ep000003")["episode_id"] == 3


def _append(line):
    return lambda index: index.write_bytes(index.read_bytes() + line)


BAD_INDEX = {
    "bad number": (
        _append(b"9,eval,task,0,1,800,850,50,notfloat,0,5,0.2,,,,1,abc,x.npz\r\n"),
        9,
    ),
    "too few fields": (_append(b"9,eval,task,0,1000\r\n"), 9),
    "too many fields": (
        _append(b"9,eval,task,0,1,800,850,50,0,0,5,0.2,,,,1,abc,x.npz,more\r\n"),
        9,
    ),
    "no utf-8": (_append(b"9,\xff\xfe,task,0,1,800,850,50,0,0,5,0.2,,,,1,abc,x.npz\r\n"), 9),
    "missing columns": (lambda index: index.write_text("episode_id,phase,actor\n0,eval,task\n"), 2),
}


@pytest.mark.parametrize("damage", BAD_INDEX)
def test_a_damaged_line_names_file_and_line(logs_dir, run_dir, no_bpy_check, damage):
    break_it, line = BAD_INDEX[damage]
    index = index_of(run_dir)
    break_it(index)
    for args in (
        ("list", RUN),
        ("pick", RUN, "--latest"),
        ("show", f"{RUN}/ep000001"),
        ("render", RUN, "--latest"),
    ):
        assert f"{index}:{line}:" in refused(1, logs_dir, *args), args


@pytest.mark.parametrize("content", ["", "episode_id,phas"], ids=["empty", "cut header"])
def test_an_index_without_episodes_matches_nothing(logs_dir, run_dir, content):
    index_of(run_dir).write_text(content)
    refused(1, logs_dir, "list", RUN)
    refused(1, logs_dir, "pick", RUN, "--latest")


# ── Damaged episode files ─────────────────────────────────────────────────────


def _overwrite_the_middle(path):
    data = bytearray(path.read_bytes())
    data[60:200] = b"\xff" * 140  # the compressed bytes of `meta`, the zip directory stays
    path.write_bytes(bytes(data))


def _without_arrays(path):
    np.savez(path, meta=json.dumps({"format_version": 1, "env_family": "minigrid"}))


def _meta_is_no_table(path):
    np.savez(path, meta=json.dumps([1, 2]))


# every one of these also damages `meta`, which `runs` reads
UNREADABLE = {
    "truncated": lambda p: p.write_bytes(p.read_bytes()[: p.stat().st_size // 2]),
    "no zip": lambda p: p.write_bytes(b"not a zip file at all"),
    "empty": lambda p: p.write_bytes(b""),
    "bad bytes": _overwrite_the_middle,
    "meta is a list": _meta_is_no_table,
    "missing": lambda p: p.unlink(),
}
DAMAGED = UNREADABLE | {"missing arrays": _without_arrays}
LAST = "ep_000006.npz"  # the episode of the last index row


@pytest.mark.parametrize("damage", DAMAGED)
def test_a_damaged_episode_names_the_file(logs_dir, run_dir, no_bpy_check, damage):
    episode = run_dir / "trace" / "episodes" / LAST
    DAMAGED[damage](episode)
    for args in (
        ("show", f"{RUN}/ep000006"),
        ("render", f"{RUN}/ep000006"),
        ("render", RUN, "--at-step", "250"),
    ):
        assert str(episode) in refused(1, logs_dir, *args), args


@pytest.mark.parametrize("damage", [*UNREADABLE, "bad index"])
def test_one_broken_run_does_not_hide_the_others(logs_dir, run_dir, damage):
    broken = logs_dir / "broken"
    shutil.copytree(run_dir, broken)
    if damage == "bad index":
        index_of(broken).write_text("bad,header\r\n1,2\r\n")
    else:
        UNREADABLE[damage](broken / "trace" / "episodes" / LAST)
    r = run(logs_dir, "runs")
    assert r.exit_code == 0, r.output
    entries = {e["run"]: e for e in json.loads(r.stdout)["runs"]}
    assert entries[RUN]["episodes"] == 7 and entries[RUN]["error"] is None
    assert entries["broken"]["episodes"] is None and str(broken) in entries["broken"]["error"]
    assert str(broken) in r.stderr
    table = run(logs_dir, "runs", "--no-json")
    assert table.exit_code == 0 and RUN in table.stdout and "broken" in table.stdout

    shutil.rmtree(run_dir)
    assert str(broken) in refused(1, logs_dir, "runs")


# ── Start-up ──────────────────────────────────────────────────────────────────


def modules_of(*args):
    """The modules that are loaded after `wmviz ARGS`."""
    code = (
        "import json, sys\n"
        "from wmviz.cli import app\n"
        "try:\n"
        "    app()\n"
        "except SystemExit as e:\n"
        "    assert not e.code, e.code\n"
        "print(json.dumps(sorted(sys.modules)), file=sys.stderr)\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    return set(json.loads(r.stderr.splitlines()[-1]))


@pytest.mark.parametrize(
    "args",
    [("--help",), ("list", RUN), ("list", RUN, "--no-json"), ("pick", RUN, "--latest")],
    ids=["help", "list", "list as table", "pick"],
)
def test_the_index_commands_start_without_numpy(logs_dir, args):
    assert not {"numpy", "matplotlib"} & modules_of("--logs", logs_dir, *args)


def test_show_loads_matplotlib_only_for_a_png(logs_dir, tmp_path):
    show = ("--logs", logs_dir, "show", f"{RUN}/ep000003")
    assert "matplotlib" not in modules_of(*show)
    assert "matplotlib" not in modules_of(*show, "--no-json")
    assert "matplotlib" in modules_of(*show, "--png", tmp_path / "e.png")


# ── What --before-step and --latest select ────────────────────────────────────


def test_before_step_reads_the_start_and_latest_reads_the_end(tmp_path):
    episodes = TraceBuilder(tmp_path / "logs" / "r")
    episodes.add(start_step=100, end_step=500)
    episodes.add(start_step=200, end_step=300)
    logs = tmp_path / "logs"
    before = document(logs, "list", "r", "--before-step", "150")
    assert [e["episode_id"] for e in before["episodes"]] == [0]  # it ends at 500
    assert run(logs, "pick", "r", "--latest").stdout.strip() == "r/ep000000"  # it starts first

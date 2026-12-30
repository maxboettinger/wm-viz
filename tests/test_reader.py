import csv
import json
import re

import numpy as np
import pytest

from wmviz.trace import Episode, Index, Layout, TraceError, find_runs, parse_ref, read_meta


def test_index_loads_rows_and_types(run_dir):
    idx = Index.load(run_dir)
    assert idx.run_name == "p2e-doorkey6x6-s0" and len(idx.rows) == 7
    r = idx.rows[3]
    assert r.episode_id == 3 and r.phase == "eval" and r.seed == 1001
    assert r.success is True and r.ret == pytest.approx(0.9)
    assert r.first_door_step == 2 and r.first_key_step == 2 and r.rooms_visited is None
    assert idx.rows[0].seed is None and idx.rows[0].first_door_step is None
    assert r.ref(idx.run_name) == "p2e-doorkey6x6-s0/ep000003"
    assert idx.by_id(5).start_step == 300
    assert idx.path_of(r).name == "ep_000003.npz"


def test_index_missing_trace_dir_has_clear_error(tmp_path):
    (tmp_path / "norun").mkdir()
    with pytest.raises(FileNotFoundError, match=r"trace/index.csv"):
        Index.load(tmp_path / "norun")


def test_index_by_id_error_reports_id_range(run_dir):
    idx = Index.load(run_dir)
    with pytest.raises(KeyError, match=re.escape("no episode 42 (7 episodes, ids 0..6)")):
        idx.by_id(42)


def test_index_load_bad_row_reports_path_and_line_number(run_dir, tmp_path):
    src = run_dir / "trace" / "index.csv"
    dst_dir = tmp_path / "badrun" / "trace"
    dst_dir.mkdir(parents=True)
    dst = dst_dir / "index.csv"
    lines = src.read_text().splitlines(keepends=True)
    fieldnames = lines[0].strip().split(",")
    with open(dst, "w", newline="") as fh:
        fh.writelines(lines)
        bad = {c: "" for c in fieldnames}
        bad["episode_id"] = "not-an-int"
        csv.DictWriter(fh, fieldnames=fieldnames).writerow(bad)
    with pytest.raises(ValueError, match=re.escape(str(dst)) + r":\d+:"):
        Index.load(dst.parent.parent)


def test_episode_load_and_layout(run_dir):
    idx = Index.load(run_dir)
    ep = Episode.load(idx.path_of(idx.by_id(1)))
    assert ep.meta["phase"] == "train_task" and ep.length == 6
    assert ep.agent_pos.shape == (7, 2) and ep.actions.shape == (6,)
    lay = ep.layout
    assert isinstance(lay, Layout) and (lay.width, lay.height) == (7, 7)
    assert (3, 3) in lay.doors and lay.doors[(3, 3)] == "yellow"
    assert lay.keys == {(1, 3): "yellow"} and lay.goals == {(5, 5)}
    assert (3, 1) in lay.walls and (1, 1) not in lay.walls
    assert lay.rooms == []
    assert ep.obs is None and ep.dream is None


def test_episode_with_obs(run_dir):
    idx = Index.load(run_dir)
    ep = Episode.load(idx.path_of(idx.by_id(5)))
    assert ep.obs.shape == (7, 8, 8, 3)


def test_episode_rejects_wrong_format_version(run_dir, tmp_path):
    idx = Index.load(run_dir)
    src = idx.path_of(idx.by_id(0))
    with np.load(src) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data["meta"]))
    meta["format_version"] = 2
    data["meta"] = json.dumps(meta)
    bad = tmp_path / "bad.npz"
    np.savez(bad, **data)
    with pytest.raises(ValueError, match="format 2"):
        Episode.load(bad)


def test_parse_ref_forms():
    assert parse_ref("run-a/ep000012") == ("run-a", 12)
    assert parse_ref("run-a/12") == ("run-a", 12)
    with pytest.raises(ValueError):
        parse_ref("run-a")


def test_find_runs(logs_dir):
    (logs_dir / "no-trace-run").mkdir()
    assert [p.name for p in find_runs(logs_dir)] == ["p2e-doorkey6x6-s0"]


@pytest.mark.parametrize("ending", [b"\r\n", b"\n"])
def test_index_keeps_every_line_with_a_line_end(run_dir, ending):
    index = run_dir / "trace" / "index.csv"
    index.write_bytes(index.read_bytes().replace(b"\r\n", ending))
    idx = Index.load(run_dir)
    assert len(idx.rows) == 7 and idx.incomplete_line is None
    index.write_bytes(index.read_bytes() + b"7,eval,task")
    idx = Index.load(run_dir)
    assert len(idx.rows) == 7 and idx.incomplete_line == 9


def test_damaged_episode_raises_trace_error_with_the_path(run_dir, tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, meta=json.dumps({"format_version": 1, "env_family": "minigrid"}))
    assert read_meta(bad)["env_family"] == "minigrid"
    with pytest.raises(TraceError, match=re.escape(str(bad))):
        Episode.load(bad)
    bad.write_bytes(b"not a zip file")
    with pytest.raises(TraceError, match=re.escape(f"{bad}: damaged episode file, not a complete")):
        read_meta(bad)
    with pytest.raises(FileNotFoundError):
        Episode.load(tmp_path / "missing.npz")


def _changed_episode(run_dir, out, meta_extra=None, episode=6, **changed):
    """By default the dream episode, which holds every array but `rooms`, with some replaced."""
    idx = Index.load(run_dir)
    with np.load(idx.path_of(idx.by_id(episode))) as z:
        arrays = {name: z[name] for name in z.files}
    meta = json.loads(str(arrays["meta"])) | (meta_extra or {})
    np.savez(out, **arrays | {"meta": json.dumps(meta)} | changed)
    return out


# 6 actions, so 7 states, one door and `dream_start` 2
@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("layout", (7, 7)),
        ("rooms", (4,)),
        ("rooms", (2, 3)),
        ("actions", ()),
        ("actions", (6, 1)),
        ("rewards", (5,)),
        ("agent_pos", (2, 2)),
        ("agent_dir", (5,)),
        ("carrying", (8,)),
        ("door_pos", (2,)),
        ("door_open", (5, 1)),
        ("door_open", (7, 3)),
        ("door_open", (7,)),
        ("obs", (6, 8, 8, 3)),
        ("obs", (7, 192)),
        ("dream_start", (1,)),
        ("recon_frames", (2, 8, 8)),
        ("dream_frames", (8, 8, 3)),
    ],
    ids=str,
)
def test_episode_rejects_an_array_that_does_not_fit(run_dir, tmp_path, name, shape):
    bad = _changed_episode(run_dir, tmp_path / "bad.npz", **{name: np.zeros(shape, np.uint8)})
    match = re.escape(f"{bad}: damaged episode file, {name} has shape {shape}")
    with pytest.raises(TraceError, match=match):
        Episode.load(bad)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("actions", np.full(6, "2")),
        ("rewards", np.full(6, "0")),
        ("rewards", np.full(6, 1j)),
        ("rewards", np.full(6, 1, "timedelta64[s]")),
        ("terminated", np.array("no")),
        ("obs", np.full((7, 8, 8, 3), "a")),
        ("obs", np.zeros((7, 0, 8, 3), np.uint8)),
        ("recon_frames", np.zeros((2, 8, 0, 3), np.uint8)),
        ("dream_frames", np.zeros((8, 8, 8, 0), np.uint8)),
        ("agent_pos", np.full((7, 2), 7, np.int16)),
        ("agent_pos", np.full((7, 2), -1, np.int16)),
        ("agent_pos", np.full((7, 2), np.nan)),
    ],
    ids=[
        "text actions",
        "text rewards",
        "complex rewards",
        "time rewards",
        "text flag",
        "text images",
        "no height",
        "no width",
        "no channels",
        "position outside",
        "position negative",
        "position nan",
    ],
)
def test_episode_rejects_values_that_cannot_be_drawn(run_dir, tmp_path, name, value):
    bad = _changed_episode(run_dir, tmp_path / "bad.npz", **{name: value})
    with pytest.raises(TraceError, match=re.escape(f"{bad}: damaged episode file, {name} ")):
        Episode.load(bad)


def test_a_dream_needs_observations_that_are_images(run_dir, tmp_path):
    bad = _changed_episode(
        run_dir, tmp_path / "bad.npz", meta_extra={"obs_layout": "native"}, obs=np.zeros((7, 147))
    )
    with pytest.raises(TraceError, match=re.escape(f"{bad}: damaged episode file, obs has shape")):
        Episode.load(bad)


@pytest.mark.parametrize(
    "changed",
    [
        {"terminated": np.zeros(1), "truncated": np.zeros(1)},
        {"recon_frames": np.zeros((1, 8, 8, 3), np.uint8)},
        {"recon_frames": np.zeros((5, 8, 8, 3), np.uint8)},
        {"dream_frames": np.zeros((0, 8, 8, 3), np.uint8)},
    ],
    ids=["flags in a list", "few reconstructions", "many reconstructions", "no dream frames"],
)
def test_episode_accepts_what_the_renderer_can_already_draw(run_dir, tmp_path, changed):
    Episode.load(_changed_episode(run_dir, tmp_path / "good.npz", **changed))


def test_episode_accepts_no_doors_and_observations_that_are_not_images(run_dir, tmp_path):
    good = _changed_episode(
        run_dir,
        tmp_path / "good.npz",
        episode=5,  # not a dream, so nothing draws its observations
        meta_extra={"obs_layout": "native"},  # the writer's mark for observations stored as is
        obs=np.zeros((7, 147), np.float32),
        door_pos=np.zeros((0, 2), np.int16),
        door_open=np.zeros((7, 0), np.uint8),
        rooms=np.zeros((2, 4), np.int16),
    )
    ep = Episode.load(good)
    assert ep.obs.shape == (7, 147) and ep.door_open.shape == (7, 0) and len(ep.layout.rooms) == 2


def _append_row(index, **changed):
    """Append a copy of the last row with some fields replaced, with its line end."""
    lines = index.read_bytes().splitlines(keepends=True)
    names = lines[0].decode().strip().split(",")
    fields = dict(zip(names, lines[-1].decode().strip().split(","), strict=True)) | changed
    index.write_bytes(b"".join(lines) + (",".join(fields.values()) + "\r\n").encode())


@pytest.mark.parametrize("line", [8, 9], ids=["in the middle", "at the end"])
def test_index_rejects_an_unclosed_quote_and_names_its_line(run_dir, line):
    index = run_dir / "trace" / "index.csv"
    _append_row(index, file='"episodes/ep_000006.npz')
    if line == 8:  # a sound row follows the damaged one
        lines = index.read_bytes().splitlines(keepends=True)
        index.write_bytes(b"".join([*lines[:7], lines[8], lines[7]]))
    with pytest.raises(TraceError, match=re.escape(f"{index}:{line}:")):
        Index.load(run_dir)


@pytest.mark.parametrize("value", ["nan", "inf", "-Infinity"])
@pytest.mark.parametrize("column", ["return", "coverage_pct"])
def test_index_rejects_numbers_that_are_not_finite(run_dir, column, value):
    index = run_dir / "trace" / "index.csv"
    _append_row(index, **{column: value})
    with pytest.raises(TraceError, match=re.escape(f"{index}:9:")):
        Index.load(run_dir)


def test_index_rejects_a_file_name_with_a_nul_byte(run_dir):
    index = run_dir / "trace" / "index.csv"
    _append_row(index, file="episodes/ep\0.npz")
    with pytest.raises(TraceError, match=re.escape(f"{index}:9:")):
        Index.load(run_dir)


@pytest.mark.parametrize("line_end", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_index_without_rows_still_needs_its_columns(run_dir, line_end):
    index = run_dir / "trace" / "index.csv"
    header = index.read_bytes().splitlines()[0]
    index.write_bytes(("foo,bar,baz" + line_end).encode())
    with pytest.raises(TraceError, match=re.escape(f"{index}:1: no column 'episode_id'")):
        Index.load(run_dir)
    index.write_bytes(header + line_end.encode())
    assert Index.load(run_dir).rows == []


def test_index_names_the_damaged_line_behind_a_blank_one(run_dir):
    index = run_dir / "trace" / "index.csv"
    header, row = index.read_bytes().splitlines(keepends=True)[:2]
    index.write_bytes(header + row + b"\r\n" + b"1,eval,task\r\n")
    with pytest.raises(TraceError, match=re.escape(f"{index}:4:")):
        Index.load(run_dir)

"""Read wm episode traces (format_version 1).

Contract: wm/docs/superpowers/specs/2026-09-09-run-visualization-design.md §1.
logs/<run>/trace/index.csv + logs/<run>/trace/episodes/ep_NNNNNN.npz.
"""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

# numpy is imported where an episode is read: listing the index must start without it
if TYPE_CHECKING:
    import numpy as np
    from numpy.lib.npyio import NpzFile

FORMAT_VERSION = 1

# minigrid.core.constants (copied: wmviz does not depend on minigrid)
IDX_TO_OBJECT = {
    0: "unseen",
    1: "empty",
    2: "wall",
    3: "floor",
    4: "door",
    5: "key",
    6: "ball",
    7: "box",
    8: "goal",
    9: "lava",
    10: "agent",
}
IDX_TO_COLOR = {0: "red", 1: "green", 2: "blue", 3: "purple", 4: "yellow", 5: "grey"}

_REF = re.compile(r"^(?P<run>[^/]+)/(?:ep)?(?P<id>\d+)$")


class TraceError(ValueError):
    """A trace file that cannot be read. The message names the file."""


def parse_ref(ref: str) -> tuple[str, int]:
    m = _REF.match(ref.strip())
    if not m:
        raise ValueError(
            f"episode reference must look like <run>/ep000123 or <run>/123, got {ref!r}"
        )
    return str(m.group("run")), int(m.group("id"))


def _opt_int(s: str) -> int | None:
    return int(s) if s not in ("", None) else None


def _float(s: str) -> float:
    value = float(s)
    if not math.isfinite(value):  # JSON has no nan or inf
        raise ValueError(f"not a finite number: {s!r}")
    return value


def _opt_float(s: str) -> float | None:
    return _float(s) if s not in ("", None) else None


def _file_name(s: str) -> str:
    if "\0" in s:  # no file system takes it
        raise ValueError(f"NUL byte in the file name {s!r}")
    return s


@dataclass(frozen=True)
class IndexRow:
    episode_id: int
    phase: str
    actor: str
    env_slot: int
    seed: int | None
    start_step: int
    end_step: int
    length: int
    ret: float
    success: bool
    unique_cells: int
    coverage_pct: float | None
    first_key_step: int | None
    first_door_step: int | None
    first_goal_step: int | None
    rooms_visited: int | None
    layout_hash: str
    file: str

    @classmethod
    def from_csv(cls, d: dict[str, str]) -> IndexRow:
        return cls(
            episode_id=int(d["episode_id"]),
            phase=d["phase"],
            actor=d["actor"],
            env_slot=int(d["env_slot"]),
            seed=_opt_int(d["seed"]),
            start_step=int(d["start_step"]),
            end_step=int(d["end_step"]),
            length=int(d["length"]),
            ret=_float(d["return"]),
            success=d["success"] in ("1", "True", "true"),
            unique_cells=int(d["unique_cells"]),
            coverage_pct=_opt_float(d["coverage_pct"]),
            first_key_step=_opt_int(d["first_key_step"]),
            first_door_step=_opt_int(d["first_door_step"]),
            first_goal_step=_opt_int(d["first_goal_step"]),
            rooms_visited=_opt_int(d["rooms_visited"]),
            layout_hash=d["layout_hash"],
            file=_file_name(d["file"]),
        )

    def ref(self, run_name: str) -> str:
        return f"{run_name}/ep{self.episode_id:06d}"


def _index_rows(path: Path, data: bytes) -> list[IndexRow]:
    """The rows of complete CSV lines, one record per line as `wm` writes them. A line that does
    not parse raises with its number."""
    names: list[str] = []
    header = 0  # its line number
    rows = []
    for number, line in enumerate(data.splitlines(), start=1):
        try:
            values = next(csv.reader([line.decode("utf-8")], strict=True))
            if not values:  # a blank line
                continue
            if not names:
                names, header = values, number
                continue
            if len(values) != len(names):
                raise ValueError("not as many fields as the header")
            rows.append(IndexRow.from_csv(dict(zip(names, values, strict=True))))
        except KeyError as e:
            raise TraceError(f"{path}:{number}: no column {e}") from e
        except (csv.Error, ValueError) as e:  # a decoding error is a ValueError
            raise TraceError(f"{path}:{number}: {e}") from e
    if names and not rows:  # no row has asked for the columns
        columns = ("return" if f.name == "ret" else f.name for f in fields(IndexRow))
        if missing := [name for name in columns if name not in names]:
            raise TraceError(f"{path}:{header}: no column {', '.join(map(repr, missing))}")
    return rows


@dataclass
class Index:
    run_dir: Path
    rows: list[IndexRow]
    incomplete_line: int | None = None  # number of a last line that was skipped

    @property
    def run_name(self) -> str:
        return self.run_dir.name

    @classmethod
    def load(cls, run_dir: Path | str) -> Index:
        run_dir = Path(run_dir)
        path = run_dir / "trace" / "index.csv"
        try:
            data = path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            raise FileNotFoundError(
                f"no trace/index.csv under {run_dir} — was the run recorded with --trace auto?"
            ) from None
        # `wm` appends one line per episode, so a last line without a line end may still grow
        end = max(data.rfind(b"\n"), data.rfind(b"\r")) + 1
        incomplete = len(data[:end].splitlines()) + 1 if end < len(data) else None
        return cls(run_dir, _index_rows(path, data[:end]), incomplete)

    def by_id(self, episode_id: int) -> IndexRow:
        for r in self.rows:
            if r.episode_id == episode_id:
                return r
        if self.rows:
            ids = [r.episode_id for r in self.rows]
            id_range = f"ids {min(ids)}..{max(ids)}"
        else:
            id_range = "ids none"
        raise KeyError(
            f"{self.run_name} has no episode {episode_id} ({len(self.rows)} episodes, {id_range})"
        )

    def path_of(self, row: IndexRow) -> Path:
        return self.run_dir / "trace" / row.file


def _may_be_a_run(path: Path) -> bool:
    try:  # not `exists`: from Python 3.14 on it is False for a folder that may not be entered
        (path / "trace" / "index.csv").stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        pass  # listed, so that loading it says why
    return True


def find_runs(logs_dir: Path | str) -> list[Path]:
    return sorted(p for p in Path(logs_dir).iterdir() if _may_be_a_run(p))


@dataclass
class Layout:
    grid: np.ndarray  # (W, H, 3) uint8: object, colour, state
    rooms: list[tuple[int, int, int, int]] = field(default_factory=list)
    walls: set[tuple[int, int]] = field(default_factory=set)
    doors: dict[tuple[int, int], str] = field(default_factory=dict)
    keys: dict[tuple[int, int], str] = field(default_factory=dict)
    goals: set[tuple[int, int]] = field(default_factory=set)
    lava: set[tuple[int, int]] = field(default_factory=set)

    @property
    def width(self) -> int:
        return int(self.grid.shape[0])

    @property
    def height(self) -> int:
        return int(self.grid.shape[1])

    @classmethod
    def from_grid(cls, grid: np.ndarray, rooms: np.ndarray | None = None) -> Layout:
        import numpy as np

        lay = cls(grid=np.asarray(grid, dtype=np.uint8))
        W, H = lay.width, lay.height
        for x in range(W):
            for y in range(H):
                obj, col = int(grid[x, y, 0]), int(grid[x, y, 1])
                name = IDX_TO_OBJECT.get(obj, "unseen")
                if name == "wall":
                    lay.walls.add((x, y))
                elif name == "door":
                    lay.doors[(x, y)] = IDX_TO_COLOR.get(col, "grey")
                elif name == "key":
                    lay.keys[(x, y)] = IDX_TO_COLOR.get(col, "grey")
                elif name == "goal":
                    lay.goals.add((x, y))
                elif name == "lava":
                    lay.lava.add((x, y))
        if rooms is not None:
            lay.rooms = [
                (int(x), int(y), int(w), int(h)) for x, y, w, h in np.asarray(rooms).reshape(-1, 4)
            ]
        return lay


@contextmanager
def _open_episode(path: Path) -> Generator[tuple[NpzFile, dict[str, Any]]]:
    """The arrays and `meta` of one episode file. Whatever fails while they are read raises a
    TraceError that names the file. A missing file raises FileNotFoundError."""
    import numpy as np

    with open(path, "rb") as fh:  # outside the try: a missing file stays a FileNotFoundError
        try:
            with np.load(fh) as z:
                meta = json.loads(str(z["meta"]))
                if not isinstance(meta, dict):
                    raise TraceError(f"{path}: damaged episode file, meta is not a JSON object")
                json.dumps(meta, ensure_ascii=False).encode()  # a lone surrogate cannot be printed
                yield z, meta
        except TraceError:
            raise
        except Exception as e:  # zipfile, zlib, numpy and json fail on damaged bytes in many ways
            # numpy says of a file without the zip signature that it holds pickled data
            reason = f"({type(e).__name__}: {e})"
            if not zipfile.is_zipfile(fh):
                reason = "not a complete .npz archive"
            raise TraceError(f"{path}: damaged episode file, {reason}") from e


def _read_arrays(path: Path, z: NpzFile, meta: dict[str, Any]) -> dict[str, np.ndarray]:
    """The arrays of the README's format table that the file holds. Each holds real numbers or
    booleans, with the number of dimensions and the sizes of the table. None stands for a size that
    any episode may have. An array of four dimensions holds images, which have no empty side."""
    states = z["actions"].size + 1  # before each step and after the last
    shapes: dict[str, tuple[int | None, ...] | None] = {
        "layout": (None, None, 3),
        "rooms": (None, 4),
        "actions": (None,),
        "rewards": (states - 1,),
        "terminated": None,  # read with `bool`, which takes any single value
        "truncated": None,
        "agent_pos": (states, 2),
        "agent_dir": (states,),
        "carrying": (states,),
        "door_pos": (None, 2),
        "door_open": (states, z["door_pos"].size // 2),
        "obs": (states, None, None, None),
        "dream_start": (),
        "recon_frames": (None, None, None, None),
        "dream_frames": (None, None, None, None),
    }
    arrays = {}
    for name, want in shapes.items():
        if name not in z.files:
            continue
        array = arrays[name] = z[name]
        if array.dtype.kind not in "biuf":
            raise TraceError(
                f"{path}: damaged episode file, {name} holds {array.dtype}, not numbers"
            )
        # `wm` marks observations that are not images, so only their number is fixed. A dream
        # shows its observations, so there they are images.
        if name == "obs" and meta.get("obs_layout") == "native" and "dream_start" not in z.files:
            want = (states, *array.shape[1:])
        if want is None:
            continue
        if array.ndim != len(want) or any(
            n is not None and n != size for n, size in zip(want, array.shape, strict=True)
        ):
            raise TraceError(
                f"{path}: damaged episode file, "
                f"{name} has shape {array.shape}, not {str(want).replace('None', 'any')}"
            )
        if len(want) == 4 and 0 in array.shape[1:]:
            raise TraceError(
                f"{path}: damaged episode file, {name} has shape {array.shape}, an empty image"
            )
    return arrays


def read_meta(path: Path | str) -> dict[str, Any]:
    """The `meta` of one episode file, without its arrays."""
    with _open_episode(Path(path)) as (_, meta):
        return meta


@dataclass
class Episode:
    path: Path
    meta: dict[str, Any]
    actions: np.ndarray
    rewards: np.ndarray
    terminated: bool
    truncated: bool
    agent_pos: np.ndarray
    agent_dir: np.ndarray
    carrying: np.ndarray
    door_pos: np.ndarray
    door_open: np.ndarray
    layout: Layout
    obs: np.ndarray | None = None
    dream: dict[str, Any] | None = None  # {"dream_start", "dream_frames", "recon_frames"?}

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    @property
    def ret(self) -> float:
        return float(self.rewards.sum())

    @classmethod
    def load(cls, path: Path | str) -> Episode:
        import numpy as np

        path = Path(path)
        with _open_episode(path) as (z, meta):
            v = meta.get("format_version")
            if v != FORMAT_VERSION:
                raise TraceError(
                    f"trace format {v} not supported by wmviz (expects {FORMAT_VERSION}): {path}"
                )
            if meta.get("env_family") != "minigrid":
                raise TraceError(f"env_family {meta.get('env_family')!r} not supported yet: {path}")
            arrays = _read_arrays(path, z, meta)
            layout = Layout.from_grid(arrays["layout"], arrays.get("rooms"))
            if not (layout.width and layout.height):
                raise TraceError(f"{path}: damaged episode file, layout has no cells")
            agent_pos = arrays["agent_pos"]
            if not ((agent_pos >= 0) & (agent_pos < (layout.width, layout.height))).all():
                raise TraceError(f"{path}: damaged episode file, agent_pos leaves the layout")
            agent_dir = arrays["agent_dir"].astype(np.int64)
            if not np.isin(agent_dir, range(4)).all():
                raise TraceError(f"{path}: damaged episode file, agent_dir is not a list of 0 to 3")
            dream = None
            if "dream_start" in arrays:
                dream = {
                    "dream_start": int(arrays["dream_start"]),
                    "dream_frames": arrays["dream_frames"],
                }
                if "recon_frames" in arrays:
                    dream["recon_frames"] = arrays["recon_frames"]
            return cls(
                path=path,
                meta=meta,
                actions=arrays["actions"],
                rewards=arrays["rewards"],
                terminated=bool(arrays["terminated"]),
                truncated=bool(arrays["truncated"]),
                agent_pos=agent_pos.astype(np.int64),
                agent_dir=agent_dir,
                carrying=arrays["carrying"].astype(np.int64),
                door_pos=arrays["door_pos"].astype(np.int64),
                door_open=arrays["door_open"].astype(bool),
                layout=layout,
                obs=arrays.get("obs"),
                dream=dream,
            )

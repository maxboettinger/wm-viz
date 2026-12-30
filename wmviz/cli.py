"""wmviz — list, pick, preview and render recorded wm episodes."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer

from .trace import Episode, Index, IndexRow, TraceError, find_runs, parse_ref, read_meta
from .trace.selectors import SELECTORS, SORT_KEYS, Filters, NoMatch, apply_filters, sort_rows
from .trace.selectors import pick as pick_row

if TYPE_CHECKING:
    from rich.console import Console

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)


class State:
    logs: Path = Path("logs")


state = State()


@app.callback()
def _main(
    logs: Path = typer.Option(
        None, "--logs", help="Directory with logs/<run>/ (env WMVIZ_LOGS)", readable=False
    ),
) -> None:
    state.logs = Path(logs or os.environ.get("WMVIZ_LOGS", "logs"))


def _note(msg: str) -> None:
    """A warning or notice. stdout is for results."""
    typer.echo(msg, err=True)


def _fail(msg: str, code: int = 1) -> NoReturn:
    _note(f"error: {msg}")
    raise typer.Exit(code)


def _console() -> Console:
    """For the text form only: rich is not loaded for JSON. Recorded values are printed as they
    are, so rich reads no markup or emoji names in them."""
    from rich.console import Console

    width = None if sys.stdout.isatty() else 200
    return Console(highlight=False, markup=False, emoji=False, width=width)


# ── JSON ──────────────────────────────────────────────────────────────────────

_JSON = typer.Option(
    None, "--json/--no-json", help="JSON or text; default: JSON if stdout is not a terminal"
)


def _as_json(flag: bool | None) -> bool:
    return not sys.stdout.isatty() if flag is None else flag


def _emit(document: dict[str, Any]) -> None:
    typer.echo(json.dumps(document, indent=1, ensure_ascii=False))


def _entry(idx: Index, row: IndexRow) -> dict[str, Any]:
    """An episode in JSON: its reference and the columns of its index row."""
    columns = dataclasses.asdict(row).items()
    return {"ref": row.ref(idx.run_name)} | {
        "return" if name == "ret" else name: value for name, value in columns
    }


def _load_index(run_dir: Path) -> Index:
    """`Index.load` with its warning on stderr."""
    idx = Index.load(run_dir)
    if idx.incomplete_line is not None:
        _note(
            f"warning: {run_dir / 'trace' / 'index.csv'}:{idx.incomplete_line}: "
            "skipped an incomplete last line, wm may still be writing it"
        )
    return idx


def _index(run: str) -> Index:
    try:
        return _load_index(state.logs / run)
    except (TraceError, OSError) as e:
        _fail(str(e))


def _episode(idx: Index, row: IndexRow) -> Episode:
    try:
        return Episode.load(idx.path_of(row))
    except (TraceError, OSError) as e:
        _fail(str(e))


def _fmt(v: object, nd: int = 3) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def _filters(
    phase: str | None,
    actor: str | None,
    after_step: int | None,
    before_step: int | None,
    success: bool | None,
    min_cells: int | None,
    layout: str | None,
) -> Filters:
    return Filters(
        phase=phase,
        actor=actor,
        after_step=after_step,
        before_step=before_step,
        success=success,
        min_cells=min_cells,
        layout=layout,
    )


# Shared filter options (Typer has no option groups; repeat explicitly).
_PHASE = typer.Option(None, "--phase")
_ACTOR = typer.Option(None, "--actor")
_AFTER = typer.Option(None, "--after-step")
_BEFORE = typer.Option(None, "--before-step")
_SUCCESS = typer.Option(None, "--success/--no-success")
_MIN_CELLS = typer.Option(None, "--min-cells")
_LAYOUT = typer.Option(None, "--layout", help="layout-hash prefix or seed:<n>")


def _run_entry(run_dir: Path) -> dict[str, Any]:
    """What `runs` says about one run. A run that cannot be read has its name and the error only."""
    try:
        idx = _load_index(run_dir)
        meta = read_meta(idx.path_of(idx.rows[-1])) if idx.rows else {}
    except (TraceError, OSError) as e:
        _note(f"warning: run {run_dir.name}: {e}")
        unknown = dict.fromkeys(("env_id", "exploration", "episodes", "last_step"))
        return {"run": run_dir.name, **unknown, "error": str(e)}
    return {
        "run": run_dir.name,
        "env_id": meta.get("env_id"),
        "exploration": meta.get("exploration"),
        "episodes": len(idx.rows),
        "last_step": max((r.end_step for r in idx.rows), default=0),
        "error": None,
    }


@app.command()
def runs(as_json: bool | None = _JSON) -> None:
    """Runs under --logs that contain traces."""
    try:
        found = find_runs(state.logs)
    except (FileNotFoundError, NotADirectoryError):
        found = []
    except OSError as e:
        _fail(str(e))
    if not found:
        _fail(f"no runs with trace/index.csv under {state.logs}")
    entries = [_run_entry(p) for p in found]
    if all(e["error"] for e in entries):
        _fail(f"no run under {state.logs} can be read")
    if _as_json(as_json):
        _emit({"runs": entries})
        return
    from rich.table import Table

    t = Table("run", "env", "exploration", "episodes", "last step")
    for e in entries:
        values = (e[key] for key in ("env_id", "exploration", "episodes", "last_step"))
        t.add_row(e["run"], *("?" if e["error"] else _fmt(v) for v in values))
    _console().print(t)


@app.command("list")
def list_cmd(
    run: str,
    phase: str | None = _PHASE,
    actor: str | None = _ACTOR,
    after_step: int | None = _AFTER,
    before_step: int | None = _BEFORE,
    success: bool | None = _SUCCESS,
    min_cells: int | None = _MIN_CELLS,
    layout: str | None = _LAYOUT,
    sort: str = typer.Option("episode_id", "--sort", help=", ".join(SORT_KEYS)),
    asc: bool = typer.Option(False, "--asc"),
    limit: int = typer.Option(50, "--limit", min=1),
    as_json: bool | None = _JSON,
) -> None:
    """Episodes of RUN, as a table or as JSON."""
    idx = _index(run)
    try:
        rows = apply_filters(
            idx.rows, _filters(phase, actor, after_step, before_step, success, min_cells, layout)
        )
        rows = sort_rows(rows, sort, descending=not asc)
    except ValueError as e:
        _fail(str(e), 2)
    if not rows:
        _fail("no episodes match the filters" + _no_match_hint(idx, rows))
    if _as_json(as_json):
        entries = [_entry(idx, r) for r in rows[:limit]]
        _emit({"run": idx.run_name, "total": len(rows), "episodes": entries})
    else:
        _print_table(idx, rows[:limit])
    if len(rows) > limit:
        _note(f"… {len(rows) - limit} more (use --limit)")


def _print_table(idx: Index, rows: list[IndexRow]) -> None:
    from rich.table import Table

    t = Table(
        "ref",
        "phase",
        "actor",
        "seed",
        "start",
        "len",
        "return",
        "ok",
        "cells",
        "cov%",
        "key@",
        "door@",
        "goal@",
        "rooms",
        "layout",
    )
    for r in rows:
        t.add_row(
            r.ref(idx.run_name),
            r.phase,
            r.actor,
            _fmt(r.seed),
            str(r.start_step),
            str(r.length),
            _fmt(r.ret),
            "✓" if r.success else "",
            str(r.unique_cells),
            "" if r.coverage_pct is None else f"{100 * r.coverage_pct:.0f}",
            _fmt(r.first_key_step),
            _fmt(r.first_door_step),
            _fmt(r.first_goal_step),
            _fmt(r.rooms_visited),
            r.layout_hash[:6],
        )
    _console().print(t)


@app.command("pick")
def pick_cmd(
    run: str,
    phase: str | None = _PHASE,
    actor: str | None = _ACTOR,
    after_step: int | None = _AFTER,
    before_step: int | None = _BEFORE,
    success: bool | None = _SUCCESS,
    min_cells: int | None = _MIN_CELLS,
    layout: str | None = _LAYOUT,
    best_return: bool = typer.Option(False, "--best-return"),
    most_cells: bool = typer.Option(False, "--most-cells"),
    first_success: bool = typer.Option(False, "--first-success"),
    first_door: bool = typer.Option(False, "--first-door"),
    first_key: bool = typer.Option(False, "--first-key"),
    at_step: int | None = typer.Option(None, "--at-step"),
    latest: bool = typer.Option(False, "--latest"),
    as_json: bool = typer.Option(
        False, "--json/--no-json", help="the index row as JSON instead of the reference"
    ),
) -> None:
    """Resolve one episode and print its reference (for $(...) in shells)."""
    selector = _chosen_selector(
        best_return, most_cells, first_success, first_door, first_key, at_step, latest
    )
    if selector is None:
        _fail(f"give exactly one selector: {_SELECTOR_FLAGS}", 2)
    idx = _index(run)
    row = _pick(
        idx,
        _filters(phase, actor, after_step, before_step, success, min_cells, layout),
        selector,
        at_step,
    )
    if as_json:
        _emit(_entry(idx, row))
    else:
        typer.echo(row.ref(idx.run_name))


def _pick(idx: Index, filters: Filters, selector: str, at_step: int | None = None) -> IndexRow:
    """Filter `idx.rows`, apply one selector. Bad filter/selector values exit 2; no match exits 1
    with a hint."""
    try:
        rows = apply_filters(idx.rows, filters)
    except ValueError as e:
        _fail(str(e), 2)
    try:
        return pick_row(rows, selector, at_step=at_step)
    except ValueError as e:
        _fail(str(e), 2)
    except NoMatch as e:
        _fail(str(e) + _no_match_hint(idx, rows))


def _no_match_hint(idx: Index, rows: list[IndexRow]) -> str:
    """Extra context appended to a NoMatch message: what the run contains (no filtered
    rows), or the closest candidates (filtered rows exist but none satisfied the selector)."""
    if not rows:
        if not idx.rows:
            return ""
        phases = sorted({r.phase for r in idx.rows})
        actors = sorted({r.actor for r in idx.rows})
        steps = [r.start_step for r in idx.rows]
        seeds = sorted({r.seed for r in idx.rows if r.seed is not None})
        seed_str = ",".join(str(s) for s in seeds[:8]) + ("…" if len(seeds) > 8 else "")
        return (
            f" (run has {len(idx.rows)} episodes: phases {','.join(phases)}; "
            f"actors {','.join(actors)}; steps {min(steps)}..{max(steps)}; seeds {seed_str})"
        )
    candidates = sorted(rows, key=lambda r: r.end_step)[:5]
    return "; candidates: " + ", ".join(r.ref(idx.run_name) for r in candidates)


def _resolve(ref: str) -> tuple[Index, IndexRow, Episode]:
    """`<run>/ep000123` → that episode."""
    try:
        run, ep_id = parse_ref(ref)
    except ValueError as e:
        _fail(str(e), 2)
    idx = _index(run)
    try:
        row = idx.by_id(ep_id)
    except KeyError as e:
        _fail(e.args[0])
    return idx, row, _episode(idx, row)


_SELECTOR_FLAGS = (
    "--best-return, --most-cells, --first-success, --first-door, --first-key, --at-step N, --latest"
)

_BEST = typer.Option(False, "--best-return")
_MOST = typer.Option(False, "--most-cells")
_FSUCC = typer.Option(False, "--first-success")
_FDOOR = typer.Option(False, "--first-door")
_FKEY = typer.Option(False, "--first-key")
_AT = typer.Option(None, "--at-step")
_LATEST = typer.Option(False, "--latest")


def _chosen_selector(
    best_return: bool,
    most_cells: bool,
    first_success: bool,
    first_door: bool,
    first_key: bool,
    at_step: int | None,
    latest: bool,
) -> str | None:
    """The one selector flag that is set, by its `SELECTORS` name (`at_step` counts when not None);
    None if no selector was given. More than one exits 2 — callers decide what "none" means for
    them."""
    chosen = [
        name
        for name, on in zip(
            SELECTORS,
            (
                best_return,
                most_cells,
                first_success,
                first_door,
                first_key,
                at_step is not None,
                latest,
            ),
            strict=False,
        )
        if on
    ]
    if len(chosen) > 1:
        _fail(
            f"give exactly one selector, not {len(chosen)} "
            f"({', '.join('--' + c for c in chosen)}): {_SELECTOR_FLAGS}",
            2,
        )
    return chosen[0] if chosen else None


def _target(
    target: str,
    filters: Filters,
    best_return: bool,
    most_cells: bool,
    first_success: bool,
    first_door: bool,
    first_key: bool,
    at_step: int | None,
    latest: bool,
) -> tuple[Index, IndexRow, Episode]:
    """`<run>/ep000123` → that episode; `<run>` + exactly one selector → picked episode."""
    selector = _chosen_selector(
        best_return, most_cells, first_success, first_door, first_key, at_step, latest
    )
    if "/" in target:
        if selector is not None:
            _fail("give either <run>/ep000123 or <run> plus one selector, not both", 2)
        return _resolve(target)
    if selector is None:
        _fail(
            f"TARGET is a run name: give exactly one selector ({_SELECTOR_FLAGS}) "
            "or pass <run>/ep000123",
            2,
        )
    idx = _index(target)
    row = _pick(idx, filters, selector, at_step)
    return idx, row, _episode(idx, row)


def _parse_res(s: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError:
        _fail(f"--res must look like 1920x1080, got {s!r}", 2)
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        _fail(
            "--res width and height must be positive and even (libx264 needs even dimensions), "
            f"got {s!r}",
            2,
        )
    return w, h


def _default_out(idx: Index, row: IndexRow, suffix: str) -> Path:
    return Path("renders") / idx.run_name / f"ep{row.episode_id:06d}{suffix}"


def _render_options(
    idx: Index,
    row: IndexRow,
    out: Path | None,
    *,
    engine: str,
    samples: int,
    res: str,
    preview: bool,
    camera: str,
    assets: Path | None,
    fps: int,
    frames_per_step: int,
    discrete: bool,
    trail: bool,
    heatmap: bool,
    hud: bool,
    still: int | None,
    save_blend: Path | None,
    no_render: bool,
    dream_layout: str,
) -> dict[str, Any]:
    """`RenderConfig` kwargs from the options that need parsing (bad values exit 2). `RenderConfig`
    checks the values itself. Neither needs bpy, so argument errors are reported independently of
    the Blender check."""
    cams = tuple(c.strip() for c in camera.split(",") if c.strip())
    if not cams:
        _fail("--camera needs at least one preset (topdown, follow, fpv, orbit, iso)", 2)
    if no_render and save_blend is None:
        _fail("--no-render needs --save-blend (the GUI path writes a .blend and stops)", 2)
    return dict(
        out=out or _default_out(idx, row, ".png" if still is not None else ".mp4"),
        engine=engine,
        samples=samples,
        res=_parse_res(res),
        fps=fps,
        frames_per_step=frames_per_step,
        discrete=discrete,
        preview=preview,
        cameras=cams,
        trail=trail,
        heatmap=heatmap,
        hud=hud,
        still=still,
        save_blend=save_blend,
        no_render=no_render,
        assets=assets,
        dream_layout=dream_layout,
    )


def _need_bpy() -> None:
    from .render import output_on_stderr

    try:
        with output_on_stderr():
            import bpy  # noqa: F401
    except ImportError:
        _fail("Blender rendering needs bpy: run `uv sync --extra blender` (Python 3.13 only)", 2)


@app.command()
def render(
    target: str,
    phase: str | None = _PHASE,
    actor: str | None = _ACTOR,
    after_step: int | None = _AFTER,
    before_step: int | None = _BEFORE,
    success: bool | None = _SUCCESS,
    min_cells: int | None = _MIN_CELLS,
    layout: str | None = _LAYOUT,
    best_return: bool = _BEST,
    most_cells: bool = _MOST,
    first_success: bool = _FSUCC,
    first_door: bool = _FDOOR,
    first_key: bool = _FKEY,
    at_step: int | None = _AT,
    latest: bool = _LATEST,
    out: Path | None = typer.Option(
        None, "--out", help="mp4 (or png with --still); default renders/<run>/<ep>"
    ),
    camera: str | None = typer.Option(
        None,
        "--camera",
        help="topdown,follow,fpv,orbit,iso (comma = side by side); "
        "default topdown, fpv for dream episodes",
    ),
    engine: str = typer.Option("eevee", "--engine", help="eevee | cycles"),
    samples: int = typer.Option(64, "--samples"),
    res: str = typer.Option("1920x1080", "--res"),
    fps: int = typer.Option(24, "--fps"),
    frames_per_step: int = typer.Option(6, "--frames-per-step"),
    discrete: bool = typer.Option(False, "--discrete", help="no interpolation between steps"),
    preview: bool = typer.Option(False, "--preview", help="960x540, 3 frames per step"),
    trail: bool = typer.Option(False, "--trail"),
    heatmap: bool = typer.Option(False, "--heatmap"),
    hud: bool = typer.Option(False, "--hud"),
    still: int | None = typer.Option(None, "--still", help="render one frame at this step"),
    save_blend: Path | None = typer.Option(None, "--save-blend"),
    no_render: bool = typer.Option(False, "--no-render", help="stop after --save-blend (GUI path)"),
    assets: Path | None = typer.Option(None, "--assets", help="asset library .blend"),
    dream_layout: str = typer.Option("pip", "--dream-layout", help="pip | split (dream episodes)"),
    as_json: bool | None = _JSON,
) -> None:
    """Render one episode as a Blender animation (or a still) — TARGET is <run>/ep000123 or <run> + one selector."""  # noqa: E501  # typer keeps a line break in the command list
    _need_bpy()
    idx, row, ep = _target(
        target,
        _filters(phase, actor, after_step, before_step, success, min_cells, layout),
        best_return,
        most_cells,
        first_success,
        first_door,
        first_key,
        at_step,
        latest,
    )
    camera = camera or ("fpv" if ep.dream is not None else "topdown")
    opts = _render_options(
        idx,
        row,
        out,
        engine=engine,
        samples=samples,
        res=res,
        preview=preview,
        camera=camera,
        assets=assets,
        fps=fps,
        frames_per_step=frames_per_step,
        discrete=discrete,
        trail=trail,
        heatmap=heatmap,
        hud=hud,
        still=still,
        save_blend=save_blend,
        no_render=no_render,
        dream_layout=dream_layout,
    )
    from .render import RenderConfig, render_episode

    try:
        cfg = RenderConfig(**opts)
    except ValueError as e:
        _fail(str(e), 2)
    try:
        result = render_episode(ep, row, cfg)
    except (ValueError, RuntimeError, OSError) as e:  # bpy and ffmpeg raise the last two
        _fail(str(e))
    if _as_json(as_json):
        _emit({"ref": row.ref(idx.run_name), "path": str(result)})
    else:
        _note(f"wrote {result}")


def _report(work: Callable[[], dict[str, Any]]) -> None:
    """Print a JSON result. Broken data exits 1, a broken figure file or command line exits 2."""
    from .dataset import DatasetError
    from .options import FigureError

    try:
        result = work()
    except (DatasetError, FigureError, OSError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2 if isinstance(e, FigureError) else 1) from None
    _emit(result)


@app.command()
def check(
    folder: Path = typer.Argument(..., exists=True, file_okay=False, help="dataset folder"),
) -> None:
    """Validate a dataset folder and list its columns and values as JSON."""
    from .dataset import describe

    _report(lambda: describe(folder))


@app.command()
def draw(
    path: Path = typer.Argument(
        ..., exists=True, dir_okay=False, metavar="FIGURE", help="figure file (TOML)"
    ),
    out: Path | None = typer.Option(
        None, "--out", help="image, default FIGURE with the suffix .png"
    ),
) -> None:
    """Draw the figure that a figure file describes and print the image path as JSON."""
    from .figure import draw as draw_figure

    _report(lambda: {"image": str(draw_figure(path, out))})


@app.command()
def show(
    ref: str,
    png: Path | None = typer.Option(None, "--png", help="also write a PNG preview"),
    steps: str | None = typer.Option(None, "--steps", help="inclusive episode poses START:END"),
    dwell: bool = typer.Option(False, "--dwell", help="show stationary-action rings on --png"),
    as_json: bool | None = _JSON,
) -> None:
    """Stats and an ASCII top-down map of one episode (<run>/ep000123)."""
    if dwell and png is None:
        _fail("--dwell requires --png", 2)
    from .preview import StepBounds, ascii_map, resolve_steps, save_png

    bounds: StepBounds | None = None
    if steps is not None:
        import re

        match = re.fullmatch(r"([+-]?[0-9]+)?:([+-]?[0-9]+)?", steps)
        if match is None:
            _fail("--steps expects START:END with integer or empty bounds", 2)
        start, end = match.groups()
        try:
            bounds = (None if start is None else int(start), None if end is None else int(end))
        except ValueError:
            _fail("--steps expects START:END with integer or empty bounds", 2)
    if png is not None:
        from .figure import check_suffix
        from .options import FigureError

        try:
            check_suffix(png)
        except FigureError as e:
            _fail(f"--png: {e}", 2)
    idx, row, ep = _resolve(ref)
    try:
        first, last = resolve_steps(ep.length, bounds)
    except ValueError as e:
        _fail(f"--steps: {e}", 2)

    map_text = ascii_map(ep, steps=bounds)
    if png is not None:
        try:
            save_png(ep, png, steps=bounds, dwell=dwell)
        except OSError as e:
            _fail(str(e))
    m = ep.meta
    if _as_json(as_json):
        written = None if png is None else str(png)
        shown: dict[str, Any] = {
            "env_id": m.get("env_id"),
            "map": map_text.splitlines(),
            "png": written,
        }
        if bounds is not None:
            shown["steps"] = {"start": first, "end": last}
        if dwell:
            from .aggregate import dwell_counts, longest_stop

            stop = longest_stop(dwell_counts(ep.agent_pos[first : last + 1]))
            shown["longest_stop"] = None if stop is None else {"cell": stop[0], "actions": stop[1]}
        _emit(_entry(idx, row) | shown)
        return
    from rich.text import Text

    console = _console()
    console.print(
        Text.assemble(
            (row.ref(idx.run_name), "bold"),
            f"  {m.get('env_id')}  phase={row.phase} actor={row.actor}"
            f" seed={_fmt(row.seed)}  steps {row.start_step}→{row.end_step}",
        )
    )
    coverage = "" if row.coverage_pct is None else f"{100 * row.coverage_pct:.0f}%"
    console.print(
        f"length={row.length} return={_fmt(row.ret)} success={row.success} "
        f"cells={row.unique_cells} coverage={coverage} "
        f"key@{_fmt(row.first_key_step)} door@{_fmt(row.first_door_step)} "
        f"goal@{_fmt(row.first_goal_step)} rooms={_fmt(row.rooms_visited)} layout={row.layout_hash}"
    )
    if bounds is not None:
        console.print(f"Map: episode steps {first}:{last} ({last - first} actions)")
    console.print(map_text)
    console.print("# wall  D door  K key  G goal  S start  E end  digits = visits", style="dim")
    if png is not None:
        _note(f"wrote {png}")

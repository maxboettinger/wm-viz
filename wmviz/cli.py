"""wmviz — list, pick, preview and render recorded wm episodes."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.console import Console
from rich.table import Table

from .trace import Episode, Index, IndexRow, TraceError, find_runs, parse_ref, read_meta
from .trace.selectors import SELECTORS, SORT_KEYS, Filters, NoMatch, apply_filters, sort_rows
from .trace.selectors import pick as pick_row

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
console = Console(highlight=False, width=None if sys.stdout.isatty() else 200)


class State:
    logs: Path = Path("logs")


state = State()


@app.callback()
def _main(
    logs: Path = typer.Option(None, "--logs", help="Directory with logs/<run>/ (env WMVIZ_LOGS)"),
) -> None:
    state.logs = Path(logs or os.environ.get("WMVIZ_LOGS", "logs"))


def _fail(msg: str, code: int = 1) -> NoReturn:
    console.print(f"[red]error:[/red] {msg}")
    raise typer.Exit(code)


def _load_index(run_dir: Path) -> Index:
    """`Index.load` with its warning on stderr."""
    idx = Index.load(run_dir)
    if idx.incomplete_line is not None:
        typer.echo(
            f"warning: {run_dir / 'trace' / 'index.csv'}:{idx.incomplete_line}: "
            "skipped an incomplete last line, wm may still be writing it",
            err=True,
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


@app.command()
def runs() -> None:
    """Runs under --logs that contain traces."""
    found = find_runs(state.logs) if state.logs.exists() else []
    if not found:
        _fail(f"no runs with trace/index.csv under {state.logs}")
    t = Table("run", "env", "exploration", "episodes", "last step")
    errors: list[tuple[str, Exception]] = []
    for p in found:
        try:
            idx = _load_index(p)
            meta = read_meta(idx.path_of(idx.rows[-1])) if idx.rows else {}
            last = max((r.end_step for r in idx.rows), default=0)
            t.add_row(
                p.name,
                meta.get("env_id", ""),
                meta.get("exploration", ""),
                str(len(idx.rows)),
                str(last),
            )
        except (TraceError, OSError) as e:
            t.add_row(p.name, "?", "?", "?", "?")
            errors.append((p.name, e))
    console.print(t)
    for name, e in errors:
        console.print(f"[dim]run {name}: {e}[/dim]")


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
    limit: int = typer.Option(50, "--limit"),
) -> None:
    """Episodes of RUN as a table."""
    idx = _index(run)
    try:
        rows = apply_filters(
            idx.rows, _filters(phase, actor, after_step, before_step, success, min_cells, layout)
        )
        rows = sort_rows(rows, sort, descending=not asc)
    except ValueError as e:
        _fail(str(e), 2)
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
    for r in rows[:limit]:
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
    console.print(t)
    if len(rows) > limit:
        console.print(f"… {len(rows) - limit} more (use --limit)")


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
    print(row.ref(idx.run_name))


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
        _fail(str(e))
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
    try:
        import bpy  # noqa: F401
    except ImportError:
        _fail("Blender rendering needs bpy: run `uv sync --extra blender` (Python 3.13 only)")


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
    console.print(f"wrote {result}")


def _report(work: Callable[[], dict[str, Any]]) -> None:
    """Print a JSON result. Broken data exits 1, a broken figure file or command line exits 2."""
    from .dataset import DatasetError
    from .options import FigureError

    try:
        result = work()
    except (DatasetError, FigureError, OSError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2 if isinstance(e, FigureError) else 1) from None
    typer.echo(json.dumps(result, indent=1, ensure_ascii=False))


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
    ref: str, png: Path | None = typer.Option(None, "--png", help="also write a PNG preview")
) -> None:
    """Stats and an ASCII top-down map of one episode (<run>/ep000123)."""
    from .preview import ascii_map, save_png

    idx, row, ep = _resolve(ref)
    m = ep.meta
    console.print(
        f"[bold]{row.ref(idx.run_name)}[/bold]  {m.get('env_id')}  "
        f"phase={row.phase} actor={row.actor}"
        f" seed={_fmt(row.seed)}  steps {row.start_step}→{row.end_step}"
    )
    coverage = "" if row.coverage_pct is None else f"{100 * row.coverage_pct:.0f}%"
    console.print(
        f"length={row.length} return={_fmt(row.ret)} success={row.success} "
        f"cells={row.unique_cells} coverage={coverage} "
        f"key@{_fmt(row.first_key_step)} door@{_fmt(row.first_door_step)} "
        f"goal@{_fmt(row.first_goal_step)} rooms={_fmt(row.rooms_visited)} layout={row.layout_hash}"
    )
    console.print(ascii_map(ep))
    console.print("[dim]# wall  D door  K key  G goal  S start  E end  digits = visits[/dim]")
    if png is not None:
        console.print(f"wrote {save_png(ep, png)}")

# Noridoc: wm-viz

Path: @/

### Overview

`wm-viz` (Python package `wmviz`) is the record → select → render companion to the `wm` reinforcement-learning research repo. `wm` records every training/eval episode as a ground-truth trace on disk; `wmviz` reads those traces, lets a user filter/sort/pick among episodes, and previews or renders them either as a terminal ASCII map / matplotlib PNG ([wmviz/preview.py](wmviz/preview.py), [wmviz/mpl.py](wmviz/mpl.py), described in [docs/preview.md](docs/preview.md)) or as a full Blender animation or still ([wmviz/render.py](wmviz/render.py), scene/camera/overlay layers under [wmviz/scene/](wmviz/scene), [wmviz/cameras.py](wmviz/cameras.py), [wmviz/overlays.py](wmviz/overlays.py)). Dream episodes (`phase=dream`, where the world model first tracks a real episode and then imagines its continuation) are rendered from the real trajectory with the recorded observation and the model's own view composited into each frame.

### How it fits into the larger codebase

`wm-viz` is a deliberately separate repository from `wm`, so the training loop never depends on Blender (current `bpy` wheels only exist for Python 3.13, so the `blender` extra carries a marker for that version while the package itself supports Python 3.12 and later, see [pyproject.toml](pyproject.toml)). The two repos are connected only through a file-format contract, not a code dependency: `wm` writes `logs/<run>/trace/index.csv` plus one `logs/<run>/trace/episodes/ep_NNNNNN.npz` per episode (format_version 1 — MiniGrid grid layout via `grid.encode()`, per-step agent position/heading/carrying/door state, actions, and rewards), plus, for dream episodes, the observations and the model's reconstructed/imagined frames — and `wmviz` reads exactly that layout. The authoritative spec for this format lives in the `wm` repo at `wm/docs/superpowers/specs/2026-09-09-run-visualization-design.md`; [wmviz/trace/reader.py](wmviz/trace/reader.py) and [tests/conftest.py](tests/conftest.py) both cite it directly. `wmviz` does not import `minigrid` — grid-decoding constants are copied locally in `wmviz/trace/reader.py`.

Internally the repo has three layers:

```
wmviz/trace/   data layer     — parse index.csv + .npz episodes, filter/sort/pick rows, replay keys
wmviz/         CLI + render   — wmviz/cli.py commands; preview.py (ASCII/PNG), mpl.py/compose.py
                                (no bpy) and scene/, animate.py, cameras.py, overlays.py, render.py
                                (bpy) backing render
tests/         contract tests — synthetic writer (mirrors wm's format) + real trimmed fixtures
```

A second, independent part draws paper figures. Any experiment can export a dataset folder in the format of [docs/format.md](docs/format.md), and `wmviz draw` turns a figure file plus datasets into an image ([wmviz/dataset.py](wmviz/dataset.py), [wmviz/figure.py](wmviz/figure.py), [wmviz/kinds/](wmviz/kinds)). It shares no code with the trace reader or the renderer.

[examples/](examples) holds synthetic datasets, figure files and a demo notebook. The figures in [docs/images](docs/images) are drawn from them, and the previews there from [tests/fixtures](tests/fixtures).

See [wmviz/docs.md](wmviz/docs.md), [wmviz/trace/docs.md](wmviz/trace/docs.md), and [tests/docs.md](tests/docs.md) for each layer's implementation details.

### Core Implementation

The package is installed as a `uv`-managed project exposing a single console script, `wmviz`, pointing at `wmviz.cli:app` ([pyproject.toml](pyproject.toml)). Core runtime dependencies are `numpy`, `typer`, `rich`, `pillow`, `imageio`/`imageio-ffmpeg` and `matplotlib`; `bpy` (the `blender` extra, Python 3.13 only) backs the Blender render backend; the modules that import it at module scope are [wmviz/scene/](wmviz/scene), [wmviz/animate.py](wmviz/animate.py), [wmviz/cameras.py](wmviz/cameras.py), [wmviz/overlays.py](wmviz/overlays.py). The render functions in [wmviz/render.py](wmviz/render.py) import those lazily, so `wmviz`, `wmviz.render` and every non-render command work without Blender installed.

The data flow of every trace command is: resolve a run directory under `--logs`/`WMVIZ_LOGS` → load its `trace/index.csv` into an `Index` of `IndexRow`s → optionally apply `Filters` and sort. From there commands diverge: `list`/`pick` work on rows alone; `show` loads one `Episode` (including its decoded `Layout`) and renders an ASCII/PNG preview; `render` loads one episode and drives the Blender pipeline. This logic is described in [wmviz/docs.md](wmviz/docs.md) and [wmviz/trace/docs.md](wmviz/trace/docs.md).

### Things to Know

- No pixel/video data is required to render an episode: an episode's world state (grid layout, agent trajectory, door states) is fully reconstructible from the trace arrays, so previews and Blender scenes are built from state rather than replaying recorded frames. Dream episodes are the exception — their `obs`/`dream_frames`/`recon_frames` pixel arrays are composited alongside the rendered scene, not used to reconstruct it.
- The `.npz`-per-episode + CSV-index format is chosen for zero-dependency reads and crash safety (each episode file is self-contained; a truncated run still leaves earlier episodes intact) — this is a `wm`-side design decision that `wmviz` simply consumes.
- `.gitignore` excludes `.venv/`, `__pycache__/`, `.pytest_cache/`, `renders/`, `*_frames/`, `*.blend1`, and `.superpowers/` (the latter is the Superpowers skill's local scratch directory, not part of the package).

Created and maintained by Nori.

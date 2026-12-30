# wm-viz

Browse, preview and render the episodes recorded by the [wm](https://github.com/neural-data-science-lab/wm)
exploration benchmark.

`wm` writes a compact ground-truth trace of every episode it plays: the
maze layout, the agent's position and heading at each step, what it
carried, which doors it opened, actions and rewards. `wmviz` reads those
traces so you can answer questions like *"show me the first episode where
the Plan2Explore agent reached the goal"* or *"which coverage-eval episode
at step 50k visited the most cells"* — and look at it, right in the
terminal, as a PNG, or as a rendered Blender animation.

![A DoorKey-6x6 training episode, top-down, with the exploration trail (coloured by time) and the visit heatmap](docs/doorkey6x6-ep4.png)

The command that renders it from `tests/fixtures`, at 960×540:

```bash
wmviz --logs tests/fixtures render doorkey6x6/ep000004 --preview --trail --heatmap --hud --still 327 --out docs/doorkey6x6-ep4.png
```

`wmviz render` produces Blender animations and stills. It is the only
command that needs Blender's `bpy` package.

`wmviz draw` makes [paper figures](#paper-figures) from datasets that any
experiment can export.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. `render`
needs Python 3.13, the only version that current `bpy` wheels support. The
checked-in `.python-version` selects it.

```bash
git clone https://github.com/maxboettinger/wm-viz
cd wm-viz
uv sync --extra blender --group dev     # everything: CLI, reader, previews, renderer, tests
```

Smaller installs:

```bash
uv sync --group dev          # everything except `render`, plus the tests
uv sync --extra blender      # adds bpy for `render` (Python 3.13 only)
```

Run the CLI with `uv run wmviz …`, or activate the venv and call `wmviz`
directly.

For manual tweaking, `wmviz render … --save-blend out.blend --no-render`
stops after writing the scene — no render, no mp4 — so you can open
`out.blend` in Blender ≥ 5.0 and look around, move lights, or hand-render
a frame yourself.

## Quick start

Point `wmviz` at a `wm` logs directory, either with `--logs` or the
`WMVIZ_LOGS` environment variable. Three small real runs are checked in as
test fixtures (one of them dream episodes), so you can try everything
without training anything:

```bash
export WMVIZ_LOGS=tests/fixtures      # later: /path/to/wm/logs

wmviz runs                            # which runs have traces?
wmviz list doorkey6x6 --phase eval    # episodes of one run, as a table
wmviz pick doorkey6x6 --first-success # resolve one episode to a reference
wmviz show doorkey6x6/ep000004        # stats + ASCII map
wmviz show doorkey6x6/ep000004 --png ep4.png
```

In a terminal, `runs` and `list` print tables:

```
$ wmviz runs
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┓
┃ run              ┃ env                         ┃ exploration  ┃ episodes ┃ last step ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━┩
│ doorkey6x6       │ MiniGrid-DoorKey-6x6-v0     │ plan2explore │ 10       │ 800       │
│ dream-doorkey6x6 │ MiniGrid-DoorKey-6x6-v0     │ plan2explore │ 4        │ 400       │
│ multiroom-n4s5   │ MiniGrid-MultiRoom-N4-S5-v0 │ plan2explore │ 12       │ 800       │
└──────────────────┴─────────────────────────────┴──────────────┴──────────┴───────────┘

$ wmviz list multiroom-n4s5 --limit 3
┏━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━━┳━━━━┳━━━━━━━┳━━━━━━┳━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━┓
┃ ref                     ┃ phase         ┃ actor    ┃ seed ┃ start ┃ len ┃ return ┃ ok ┃ cells ┃ cov% ┃ key@ ┃ door@ ┃ goal@ ┃ rooms ┃ layout ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━━╇━━━━╇━━━━━━━╇━━━━━━╇━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━┩
│ multiroom-n4s5/ep000013 │ coverage_eval │ explorer │ 2001 │ 800   │ 120 │ 0      │    │ 4     │ 11   │      │       │       │ 1     │ f71486 │
│ multiroom-n4s5/ep000012 │ coverage_eval │ explorer │ 2000 │ 800   │ 120 │ 0      │    │ 7     │ 21   │      │ 1     │       │ 1     │ 3daa99 │
│ multiroom-n4s5/ep000011 │ eval          │ task     │ 1001 │ 800   │ 120 │ 0      │    │ 1     │ 3    │      │       │       │ 1     │ 30b4c6 │
└─────────────────────────┴───────────────┴──────────┴──────┴───────┴─────┴────────┴────┴───────┴──────┴──────┴───────┴───────┴───────┴────────┘
… 9 more (use --limit)
```

`pick` prints a single reference, which makes it composable in a shell:

```bash
wmviz show $(wmviz pick p2e-n6-s0 --best-return --phase eval)
wmviz show $(wmviz pick p2e-n6-s0 --most-cells --phase coverage_eval) --png best.png
```

Rendering, once `bpy` is installed (`uv sync --extra blender`):

```bash
wmviz render doorkey6x6/ep000004 --preview --trail --hud            # mp4, ~0.35 s/frame
wmviz render doorkey6x6 --first-success --camera follow,topdown --still 120 --out key.png
```

The first line writes an mp4. `--still N` writes a PNG for step `N` instead.

[examples/demo.ipynb](examples/demo.ipynb) runs `check`, `draw`, `list`, `pick`,
`show` and `render` in a notebook:

```bash
uv run --extra blender --with jupyterlab jupyter lab examples/demo.ipynb
```

## Command reference

| Command | What it does |
|---|---|
| `wmviz runs` | Lists every run under `--logs` that contains traces, with env, exploration method, episode count and last recorded step |
| `wmviz list RUN` | Lists the episodes of a run. Accepts the filters below plus `--sort`, `--asc`, `--limit` |
| `wmviz pick RUN` | Applies the filters, then one selector, and prints exactly one `<run>/ep000123` reference. Fails with a hint if nothing matches |
| `wmviz show REF` | Prints an episode's stats and an ASCII top-down map; `--png PATH` also writes a matplotlib preview, and the suffix of `PATH` sets its format (`.png`, `.pdf`, `.svg`). `--steps START:END` limits both maps and `--dwell` adds stationary-stop rings to the preview, see [Reading the map](#reading-the-map) |
| `wmviz render TARGET` | Renders one episode as a Blender mp4, or a `--still N` PNG. `--camera` defaults to `topdown` (`fpv` for dream episodes); `--trail`, `--heatmap`, `--hud` add overlays |
| `wmviz check FOLDER` | Validates a dataset folder and prints its columns and values as JSON |
| `wmviz draw FIGURE` | Draws a figure file, see [Paper figures](#paper-figures). `--out PATH` sets the image and its format |

`render` takes a `TARGET`: either `<run>/ep000123` directly, or a run name
plus the filters and one selector below. `<run>/123` is accepted too.

**Filters** (shared by `list`, `pick`, `render`):

| Option | Keeps episodes that… |
|---|---|
| `--phase P` | belong to phase `P`: `train`, `train_task`, `train_explorer`, `train_random`, `eval`, `coverage_eval`, `dream` |
| `--actor A` | were played by actor `A`: `task`, `explorer`, `random` |
| `--after-step N` / `--before-step N` | started at or after / started at or before global env step `N` |
| `--success` / `--no-success` | reached the goal / did not |
| `--min-cells N` | visited at least `N` distinct cells |
| `--layout HASH` | were played on the layout whose hash starts with `HASH` |
| `--layout seed:N` | were reset with seed `N` (eval and coverage-eval episodes carry a seed) |

**Sorting** (`list`): `--sort return|unique_cells|length|start_step|episode_id|coverage_pct`
(default `episode_id`, descending; `--asc` flips it; `--limit` caps rows,
default 50, at least 1).

**Selectors** (`pick`, and `render` in place of a `<run>/ep000123`
target — exactly one):

| Selector | Picks the episode with… |
|---|---|
| `--best-return` | the highest return |
| `--most-cells` | the most distinct cells visited |
| `--first-success` | the earliest goal reach |
| `--first-key` / `--first-door` | the earliest key pickup / door opening |
| `--at-step N` | the closest start step to `N` |
| `--latest` | the highest end step (the global env step at which the episode ended) |

### Output for scripts

Results go to stdout. Warnings, notices such as `wrote …` and `… 9 more`,
errors and Blender's log go to stderr.

`runs`, `list`, `show` and `render` print tables or text in a terminal, and
one JSON document when stdout is not a terminal. `--json` asks for JSON,
`--no-json` for the text form, for example in `wmviz show REF --no-json | less`.
`pick` prints the bare reference in both cases, and JSON only with `--json`.
`check` and `draw` always print JSON.

One thing differs from the usual contract of a machine-readable CLI: error
messages are plain text on stderr, also when piped, for every command.

```bash
wmviz list doorkey6x6 | jq -r '.episodes[] | select(.success) | .ref'
```

| Command | JSON document |
|---|---|
| `runs` | `{"runs": [{"run", "env_id", "exploration", "episodes", "last_step", "error"}]}` |
| `list` | `{"run", "total", "episodes": [episode]}`. `total` counts the matches before `--limit` |
| `pick --json` | episode |
| `show` | episode plus `env_id`, `map` (the lines of the ASCII map) and `png` (the path written, or `null`). With `--steps`, `steps` contains the clamped episode-local `start` and `end`. With `--dwell`, `longest_stop` contains `cell` as `[x, y]` and `actions`, or is `null` if no action stayed in place |
| `render` | `{"ref", "path"}` |

An episode is `ref` plus the columns of `index.csv`: `episode_id`, `phase`,
`actor`, `env_slot`, `seed`, `start_step`, `end_step`, `length`, `return`,
`success`, `unique_cells`, `coverage_pct` (a fraction from 0 to 1),
`first_key_step`, `first_door_step`, `first_goal_step`, `rooms_visited`,
`layout_hash` and `file`. An empty column is `null`. For a run that cannot be
read, `runs` sets `error` to the reason and the other values to `null`.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | ok. `runs` also when some, but not all, runs cannot be read |
| 1 | no run can be read, no episode matches, a trace or dataset is damaged, or a render or a write failed |
| 2 | wrong command line: unknown option, wrong value, malformed `<run>/ep000123`, wrong suffix of `--png`, wrong figure file, missing `--assets` file, or `render` without `bpy` |

### `render` options

*What to draw:*

| Option | Meaning |
|---|---|
| `--camera C[,C2,…]` | `topdown`, `follow`, `fpv`, `orbit`, `iso`; a comma list renders each and composites them side by side. Default `topdown`, or `fpv` for dream episodes |
| `--trail` | one thin cylinder per moved step, coloured by time (viridis-like) |
| `--heatmap` | floor tiles glow by cumulative visit count (black → red → yellow), growing during the animation |
| `--hud` | run/episode id, phase, actor, step and return stamped in the corner |
| `--dream-layout pip\|split` | dream episodes only — picture-in-picture inset or a side-by-side split; see [Dream vs. reality](#dream-vs-reality) |

*Quality / cost:*

| Option | Meaning |
|---|---|
| `--engine eevee\|cycles` | default `eevee` |
| `--samples N` | Cycles samples, or Eevee TAA samples; default 64 |
| `--res WxH` | default `1920x1080`, must be even in both dimensions (libx264) |
| `--fps N` | output frame rate, default 24 |
| `--frames-per-step N` | Blender frames per env step, default 6 |
| `--discrete` | no interpolation between steps (snaps instead of tweening) |
| `--preview` | shortcut for `--res 960x540` and 3 frames per step |

*Outputs:*

| Option | Meaning |
|---|---|
| `--out PATH` | mp4, or PNG with `--still`; default `renders/<run>/<ep>.mp4` |
| `--still N` | render one frame at step `N` instead of the whole animation |
| `--save-blend PATH` | write the built scene as a `.blend` |
| `--no-render` | stop after `--save-blend` (needs it) — the GUI path |
| `--assets PATH` | asset library `.blend`; see [Asset library](#asset-library) |

`--samples`, `--fps` and `--frames-per-step` must be at least 1. `render`
exits with 2 for a wrong option or a missing `--assets` file, before it
builds the scene, and with 1 for a failed render or an empty video (see
[Exit codes](#exit-codes)).

### Render cost

Measured on Apple Silicon (Metal):

| Setting | Cost |
|---|---|
| Eevee, 960×540 (`--preview`) | ≈ 0.35 s/frame steady state |
| Eevee, 1920×1080 (default) | ≈ 1 s/frame |
| Cycles, 1920×1080, 64 samples | ≈ 22 s per still |
| `--preview` mp4, full 327-step episode (982 frames @ 3 frames/step) | ≈ 5.7 min |

**Resume:** frames render to `<out stem>_frames/<camera>/f00001.png…`
first, and a completed frame is skipped on the next run — an interrupted
render (or a re-run of the same episode with the same settings) only
renders what's missing. `<out stem>_frames/render.json` fingerprints what
changes a pixel: the content of the episode file, the settings (resolution,
engine, samples, frames-per-step, discrete, cameras, trail, heatmap) and
the path, size and time of the `--assets` file. If it is missing or doesn't
match the current invocation, the frames are deleted and rendered again.
Other files in the folder stay. Delete the folder yourself to force a full
re-render. Don't run two renders with the same `--out` at the same time.
Each frame renders to a `.tmp.png` first and is atomically renamed, so a
killed render never leaves a half-written PNG behind.

## Asset library

`--assets lib.blend` swaps the procedural primitives for objects from your
own `.blend` file, looked up by name: `Agent`, `Key`, `DoorPanel`,
`DoorFrame`, `Wall`, `Floor`, `Goal`. Any name not found in the library
falls back to the procedural version, so a partial library (e.g. just a
nicer `Agent`) works fine. Objects used more than once are copies that
share one mesh. Library objects are relinked into the scene's per-type
collections (`Floor`, `Walls`, `Doors`, `Items`, `Agent`) like everything
else.

One gotcha: a library `DoorPanel` must have its mesh origin at the hinge
edge and extend along local **+X** — the scene builder sets its `location`
to the hinge cell and its `rotation_euler.z` to the wall's yaw, the same
way the procedural panel is placed, so an origin anywhere else makes the
door swing from the wrong point.

## Dream vs. reality

Episodes with `phase=dream` are recorded by `train_dreamer.py` at every
`--video-every` checkpoint (`--dream-actor task|explorer|both` controls
which policy dreams). For these, `render` defaults to `--camera fpv` — eye
height, agent yaw — because that's the view the world model's decoded
frames are meant to compare against.

The world model tracks the real episode for the first `dream_start` steps
(posterior reconstructions), then dreams open-loop for the rest
(imagined states). `render` composites the small decoded frames onto the
Blender view:

- `--dream-layout pip` (default) — "real obs" and "dream"/"recon" insets
  in a corner.
- `--dream-layout split` — Blender view and decoded frame side by side at
  equal size.

Either way, a **white** border/divider means the model is still tracking
(posterior reconstruction); it turns **black** once the model starts
dreaming (open-loop imagination) at `dream_start`. `--still N` renders one
labelled panel, handy for a paper figure.

The `pip` layout needs an output at least 118 px high to fit its insets;
both `--preview` (540 px) and the default 1080p easily qualify, but a
smaller `--res` fails with a clear error (`pip: inset block WxH … does not
fit in base WxH`) rather than a corrupted image.

```bash
wmviz render dream-doorkey6x6/ep000002 --preview --still 10 --hud --out dream.png
```

## Paper figures

`wmviz draw` turns datasets into figures for a paper: learning curves with a
band over seeds, and maps of a value per maze cell. It needs no Blender.

An experiment exports a dataset, which is a folder with CSV tables and a
`datapackage.json` header. A small TOML file says how to draw it:

```toml
# fig3.toml
kind = "curves"
data = ["../my-runs", "../numbers-from-a-paper"]   # stacked into one table
y = "return"
line = "arm"
panel = "env"
band = "std"

[styles.noveld]
label = "NovelD"
colour = "#a2365a"
```

```toml
# fig5.toml
kind = "maps"
data = "../bonus-per-cell"
value = "bonus"
row = "arm"
scale = "row"                 # each method has its own colour range

[steps]                       # a different list of maps per method
rnd = [250000, 500000, 1000000]
noveld = [125000, 250000]
```

```bash
wmviz check ../my-runs              # validate a dataset, list its columns and values
wmviz draw fig3.toml                # writes fig3.png beside the figure file
wmviz draw fig5.toml --out fig5.pdf
```

`wmviz` computes the mean and the band over seeds, the colour scale and the
layout. It never smooths or bins. `check` and `draw` print JSON on stdout and
messages on stderr. They exit with 0, with 1 if the data is broken or lacks
what the figure needs, and with 2 if the command line or the figure file is
wrong.

[docs/format.md](docs/format.md) describes both file formats and every option,
with a complete example of each kind and an image for each layout.

[examples/](examples) holds synthetic datasets and figure files. Run these
from the repository root. Four panels with their own axes and legends
([examples/panels.toml](examples/panels.toml)):

```bash
wmviz draw examples/panels.toml --out docs/images/panels.png
```

![Four panels for return, coverage, success rate and error ratio, each with its own axes, label and legend](docs/images/panels.png)

*Invented numbers. They say nothing about RND, NovelD or any other method.*

Visit maps along a time arrow ([examples/arrow.toml](examples/arrow.toml)):

```bash
wmviz draw examples/arrow.toml --out docs/images/arrow.png
```

![Visit maps of RND and NovelD above and below a time arrow from 100K to 300K steps, with the maze on the left](docs/images/arrow.png)

*Invented numbers. They say nothing about RND, NovelD or any other method.*

To add a kind of figure, write `wmviz/kinds/<name>.py` with a dataclass
`Options` and a function `draw(table, options, style)` that returns a
matplotlib `Figure`. Then add it to `KINDS` in `wmviz/kinds/__init__.py`.

## Reading the map

`show` draws the layout top-down. In the ASCII map each cell shows how many
times the agent stood on it: digits for 1–9, `*` for ten or more. `S` and `E`
mark where the episode started and ended, `D`/`K`/`G` are doors, keys and the
goal, `#` walls, `~` lava, `.` is unvisited floor.

The PNG preview (`--png`) draws the path from dark early actions to yellow late
ones. A white circle marks the start, unless the agent ends there, and a dark
triangle points along the final heading. A door is outlined when open and filled when closed.

One DoorKey episode, in full and after its first 105 actions:

```bash
wmviz --logs tests/fixtures show doorkey6x6/ep000004 --png docs/images/preview-doorkey.png
wmviz --logs tests/fixtures show doorkey6x6/ep000004 --steps :105 --png docs/images/preview-steps.png
```

| Whole episode | `--steps :105` |
|:---:|:---:|
| ![The path runs from the start through the open door to the goal, where the agent looks down](docs/images/preview-doorkey.png) | ![The path of the first 105 actions, with the door closed and a key beside the agent](docs/images/preview-steps.png) |

On the left the agent ends on the green goal, looking down, the door is open and
the key lies where the agent dropped it. On the right the door is still closed,
and the small key beside the triangle shows that the agent carries it.

`--dwell` shows where the agent stayed, here in a MultiRoom episode:

```bash
wmviz --logs tests/fixtures show multiroom-n4s5/ep000012 --dwell --png docs/images/preview-dwell.png
```

![A MultiRoom maze with rings of different widths around the cells of the first room](docs/images/preview-dwell.png)

A ring marks the longest uninterrupted stop in a cell, and a wider ring means
more actions. The line above the maze names the longest stop and its cell. The
outlined purple square is an open door.

[docs/preview.md](docs/preview.md) describes the step bounds, the ring widths
and the header line in full.

## Using the reader from Python

The CLI is a thin layer over `wmviz.trace`, which you can use directly in
notebooks or scripts:

```python
from wmviz.trace.reader import Index, Episode
from wmviz.trace.selectors import Filters, apply_filters, sort_rows, pick

idx = Index.load("tests/fixtures/doorkey6x6")
rows = sort_rows(apply_filters(idx.rows, Filters(phase="eval")), "return")
best = pick(idx.rows, "first-success")

ep = Episode.load(idx.path_of(best))
ep.agent_pos  # (T+1, 2) int64 — x, y per step
ep.agent_dir  # (T+1,) 0=east 1=south 2=west 3=north
ep.door_open  # (T+1, n_doors) bool
ep.layout.rooms  # list of (x, y, w, h) for MultiRoom envs
ep.layout.doors  # {(x, y): colour}
ep.meta["env_id"], ep.length, ep.ret
```

`Layout.from_grid` decodes MiniGrid's `grid.encode()` array into walls,
doors, keys, goals and lava without importing `minigrid`, so `wmviz` has
no dependency on the training stack.

## Trace format

`wm` writes `logs/<run>/trace/index.csv` (one row per episode, appended
as episodes finish) and one `logs/<run>/trace/episodes/ep_NNNNNN.npz`
per episode. Each npz contains a JSON `meta` string and these arrays:

| Array | Shape | Content |
|---|---|---|
| `layout` | `(W, H, 3)` uint8 | MiniGrid `grid.encode()` at reset: object, colour, state per cell |
| `rooms` | `(n_rooms, 4)` | MultiRoom only: `x, y, w, h` per room |
| `actions` | `(T,)` | Action taken at each step |
| `rewards` | `(T,)` float32 | Reward received at each step |
| `terminated`, `truncated` | scalar bool | How the episode ended |
| `agent_pos` | `(T+1, 2)` | Agent x, y before each step and after the last |
| `agent_dir` | `(T+1,)` | Agent heading |
| `carrying` | `(T+1,)` | Object index carried, `-1` for nothing |
| `door_pos` | `(n_doors, 2)` | Door cells, fixed for the episode |
| `door_open` | `(T+1, n_doors)` | Whether each door was open |
| `obs` | `(T+1, H, W, 3)` uint8 | Observations, only when `wm` ran with `--trace-pixels` enabling that phase |
| `dream_start` | scalar int | Dream episodes only: index of the first imagined state |
| `recon_frames` | `(dream_start, H, W, 3)` uint8 | Dream episodes only: the world model's posterior reconstructions of states `0..dream_start-1` |
| `dream_frames` | `(horizon, H, W, 3)` uint8 | Dream episodes only: imagined states from `dream_start` on |

`wm` may still be writing while you read. A last line of `index.csv` without
a line end is skipped with a warning on stderr. Every other line must parse,
otherwise the error names the file and the line. A damaged, truncated or
missing episode file gives an error that names the file, and `runs` still
lists the other runs.

The format is versioned (`format_version` 1 in `meta`); the reader
rejects other versions rather than guessing. The writer lives in
`wm/trace.py` in the `wm` repo; the two projects share no code, only
this file contract.

## Repository layout

```
wmviz/trace/reader.py     Index, IndexRow, Episode, Layout, parse_ref, find_runs
wmviz/trace/selectors.py  Filters, apply_filters, sort_rows, pick
wmviz/trace/keys.py       replay of where each key is, step by step
wmviz/preview.py          ascii_map, save_png, step ranges
wmviz/compose.py          stacking, labels, HUD, picture-in-picture, split view (no bpy)
wmviz/aggregate.py        visit counts for the heatmap, stop lengths for --dwell (no bpy)
wmviz/grid.py             MiniGrid palette and headings shared by mpl.py and the bpy layer
wmviz/mpl.py              matplotlib drawing behind save_png (no bpy)
wmviz/dataset.py          datasets: load, stack, where, distinct, reduce (no bpy)
wmviz/jsonline.py         the line of an entry in datapackage.json, for error messages
wmviz/figure.py           figure file -> matplotlib figure -> image
wmviz/options.py          typed options of a figure file
wmviz/style.py            label, colour, line and marker per method
wmviz/kinds/              curves and maps, one module per kind of figure
wmviz/scene/base.py       Style, materials, asset-library lookup, F-curve helpers (bpy)
wmviz/scene/minigrid.py   build_scene: layout → Blender objects (bpy)
wmviz/animate.py          keyframes agent, doors, carried key (bpy)
wmviz/cameras.py          topdown/follow/fpv/orbit/iso presets (bpy)
wmviz/overlays.py         trail, heatmap overlays (bpy)
wmviz/render.py           RenderConfig, frame rendering, resume, mp4 (bpy at call time)
wmviz/cli.py              the wmviz command (runs, list, pick, show, render, check, draw)
examples/                 synthetic datasets, figure files and demo.ipynb
docs/format.md            dataset and figure file formats
docs/preview.md           how to read the previews of an episode
scripts/ci.sh             every check, as CI runs it
scripts/trim_trace.py     trims a full wm trace down to a small fixture
tests/                    unit tests + contract tests against real wm traces
tests/fixtures/           three real, trimmed runs, one of them dream episodes (see tests/fixtures/README.md)
```

Modules under `wmviz/scene/` plus `animate.py`, `cameras.py` and
`overlays.py` import `bpy` at module scope — they *are* the Blender layer.
`cli.py` and `render.py` import those modules lazily, inside functions,
never at their own module scope, so `import wmviz`/`wmviz.cli` and every
command except `render` work without Blender installed.

## Development

```bash
uv sync --extra blender            # the dev group with pytest, ruff and ty comes along
scripts/ci.sh blender              # every check, the Blender tests included (Python 3.13)
scripts/ci.sh                      # every check without Blender
uv run ruff format .               # fixes the format
```

`scripts/ci.sh` runs `ruff check`, `ruff format --check`, `ty check` and
`pytest` with the locked packages, in a fresh environment. GitHub Actions runs it on every push and
pull request: on Python 3.12 without Blender and on Python 3.13 with it. The
run with Blender fails on a missing `bpy` and on a skipped test.

`tests/conftest.py` builds synthetic traces that mirror `wm`'s writer;
`tests/test_fixtures_real.py` checks the reader against real recordings
so a format drift in `wm` shows up here. To refresh the fixtures after a
`wm` format change, follow `tests/fixtures/README.md`.

Tests that need `bpy` (scene building, rendering) are marked `slow` and
skip automatically when `bpy` isn't importable. While you work on something
else, `uv run pytest -q -m "not slow"` leaves them out.

The images in `docs/images/` are the output of the commands beside them. A test
runs every command. The `wmviz draw` figures are then reduced to 256 colours to
keep the files small. After you redraw one, run:

```bash
uv run python -c '
from pathlib import Path
from PIL import Image
for p in Path("docs/images").glob("*.png"):
    if not p.name.startswith("preview-"):
        Image.open(p).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(p, optimize=True)
'
```

Note that `MiniGrid-MultiRoom-N4-S5-v0` generates six rooms, not four —
an upstream naming quirk in `minigrid`, documented in the fixtures README.

## Roadmap

- Ghost agent from a position probe: render a translucent agent at the
  world model's believed position during dreaming, from
  `analysis/probe_latents.py` (spec §5 future extension).
- MiniWorld family: a second `scene/` builder and `TraceExtractor` for
  continuous 3D envs, behind the same `env_family` dispatch the trace
  format already reserves.

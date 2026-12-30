# Plan: resolve issues #2 to #9 and harden the tool

Status: approved by Max on 2026-12-30. Base: `da95dad`.

## Goal

A figure file or a CLI call produces the wanted image without a script that edits it afterwards. No command
returns a wrong or empty result with exit code 0. Every pull request is checked automatically.

## Triage

| Issue | Verdict | Package |
|---|---|---|
| #2 type errors, private `json` attributes | Fix. Also corrects four cases of wrong line numbers | 1 |
| #3 order of data errors | Close without a change. Both errors are true and both exit 1. Checking all rows first costs 0.67 s on a million rows | none |
| #4 notebook | Write new, run by a test | 6 |
| #5 heading invisible | Fix. Reproduced | 5 |
| #6 log axes, limits, reference lines | Fix | 2 |
| #7 labels and legend per panel | Fix, same design as #6 | 2 |
| #8 colour scale per column | Fix | 2 |
| #9 dwell and step range | Fix. The preview also draws doors and keys in the wrong state | 5 |

An audit of the whole repository found faults that no issue names. These are in scope:

| Id | Fault | Package |
|---|---|---|
| A1 | `render` reuses the frames of another episode when `--out` is the same, and exits 0 with the wrong image | 3 |
| A2 | An odd frame width in the dream split view gives an MP4 of 0 bytes with exit 0 | 3 |
| A3 | Scene building is quadratic: 16 s for a 25x25 maze, 0.44 s with direct mesh creation. A trail of 500 steps: 12.9 s, then 0.11 s | 3 |
| A4 | `--assets` opens the library once per cell (7.4 s extra) and ignores a missing file | 3 |
| A5 | `--frames-per-step 0`, `--fps 0`, `--samples 0` and an unknown `--dream-layout` are accepted or crash late | 3 |
| A6 | A half-written last line in `index.csv` or a damaged episode file ends in a traceback | 4 |
| A7 | Errors of the trace commands go to stdout, there is no JSON output, and some exit codes are wrong | 4 |
| A8 | `list` and `pick` load numpy, and `show` loads matplotlib, without using them: half of the run time | 4 |
| A9 | The README describes `--before-step` and `--latest` differently from the code | 4 |
| A10 | After a second key pickup the animation shows the colour of the first key | 5 |
| A11 | `Table.values` builds a set of all values per column only to check that the column exists | 2 |

Left out on purpose, and therefore allowed to remain in the repeated audit:

- A faster `index.csv` parser. The largest real index loads in 0.14 s.
- Streaming of million-row datasets. Real ones have fewer than 3,000 rows.
- Checks against symlinks that leave the folder. The user owns these files.
- Two renders into one folder at the same time. No real use, and a lock file would block the resume after a kill.
- Python with UTF-8 mode switched off, tracebacks for unwritable output or a missing ffmpeg, dead code without
  a user, and documented behaviour without a test, unless a package touches that code anyway.

## Design decisions

### Figure files (package 2)

All new options are optional. A figure file that works today gives the same pixels.

- Curves: a table `[axes]` for all panels and a list `[[panels]]` for exact overrides. Fields: `xscale`,
  `yscale` (`"linear"` or `"log"`), `xlim`, `ylim`, `hlines`, `xlabel`, `ylabel`. An override selects its panel
  with `value` (a value of the `panel` column) and, if `y` lists several columns, with `metric`. `metric` alone
  selects all panels of that metric, and an entry with both wins over it.
- Panels appear in the order of `[[panels]]`, then in the order of the data. An entry may hold only its selector.
  With several metrics the values of the `panel` column have one order for the whole figure, by first mention, and
  the metrics keep the order of `y`. So each row is a metric and each column one panel value (Max's ruling).
  This has to be decided now, because a meaning added later would change existing images.
- Not `[axes."name"]` as the issues propose. That form cannot tell two metrics of one panel apart, a number
  from text, or a panel that is called `xlabel` from the option.
- On a log axis, a mean, drawn seed value or quoted number at or below zero is an error that names its position
  (exit 1). Clipping would invent values, and hiding them would drop data without a word. The edge of a band is
  different: mean minus one standard deviation can fall below zero for positive data. Such a band is drawn down to
  the end of the axis, with a note on stderr.
- `legend = "panel"` puts a legend above each panel with the methods drawn there. Default `"figure"`.
- Maps: `scale = "column"` with one horizontal bar under each column. A list `[[columns]]` with `value`, `label`
  and `bar` gives the headings, the bar labels and the order. The value is typed, as in `steps` and `notes`. A table
  with the values as keys would fail for numbers, because TOML reads the key `0.5` as two nested keys.
- `[bar_labels]` names the bars for `scale = "row"`, with methods as keys. `[styles]` stays for rows, because a style
  entry creates a row.
- Not added: tick positions, point annotations, labels on reference lines, a legend shared by some panels.

```toml
kind = "curves"
data = "."
y = "error"
line = "method"
panel = "plot"
legend = "panel"

[axes]
yscale = "log"

[[panels]]
value = "lag"
xscale = "log"
xlabel = "Lag (steps)"
hlines = [1]
```

```toml
kind = "maps"
data = "."
value = "value"
row = "window"
column = "quantity"
scale = "column"

[[columns]]
value = "error"
label = "Prediction error"
bar = "Mean error"
```

### Preview (package 5)

- The agent is a dark triangle with a white outline that points along the heading and grows with the cell.
- Max's ruling (2026-12-30): crop the PNG to the layout with all walls intact and one empty cell of
  margin where available, keeping its original pixel width and scaling the drawing and labels within it.
- `wmviz show REF --steps START:END` limits the ASCII map and the PNG. Both ends are included and either may
  be missing. Bounds outside the episode are clamped, as `render --still` does. A reversed range exits 2.
- `--dwell` (needs `--png`) draws a ring around cells where the agent stayed. The width shows the number of
  actions in fixed bands. Stops of 1 to 3 actions get no ring, because every turn on the spot would draw one.
  A line of text names the longest stop and its cell, since a ring alone is easy to miss on a large maze.
- The two rules above (no ring for 1 to 3 actions, the line of text) have no prototype yet. The images decide.
- Doors and keys appear in their state at END. The key logic moves out of the animation into one function that
  the preview and the renderer share. This also fixes A10.

### Command line (package 4)

- The trace commands follow the CLI contract: results on stdout, messages on stderr, JSON when the output is
  piped or with `--json`. `--no-json` asks for the table or the map in a pipe. `pick` keeps printing the bare
  reference, because `$(wmviz pick ...)` depends on it.
- One deviation from the contract: error messages stay prose on stderr, also when piped, as `check` and `draw`
  print them today. The README says so.
- Exit 2 for a malformed reference, a wrong option value or a missing `bpy`. Exit 1 when no run can be read
  or no episode matches.
- `index.csv`: a last line without a line end is incomplete and is skipped with a warning, because `wm` may still
  be writing. Every line with a line end must parse, otherwise the error names file and line.
- `show --png` checks the suffix as `draw` does and reports the path it wrote. Today `--png x` writes `x.png`.
- The README changes to match the code for `--before-step` and `--latest`, so no selection changes.
- This is a breaking change for scripts that parse the tables.

### Rendering (package 3)

- The fingerprint includes a hash of the episode file, and path, size and time of the asset file. Frames without a
  matching fingerprint are deleted, but only files that `wmviz` writes (`<camera>/f*.png`), never the folder.
- `write_mp4` checks that the file is not empty. The split view rounds to an even width.
- Options are validated in `RenderConfig`, before the scene is built. Exit 2 for a wrong option or a missing asset
  file, exit 1 for a failed render or an empty video.

### Size limit for the figure modules

`test_the_figure_modules_stay_small` allows 800 lines, and 771 are used. `ruff format` alone takes them to 1,080.
The prototype of #6 to #8 needs 132 more before formatting. Max's ruling: the test keeps counting lines, and
package 1 raises the limit once to 1,300. Code that passes it stops the package and goes to Max.

## Packages

One package is one pull request with its own worktree, tests first. Packages 2 and 3 run in parallel, because they
share no file. Package 4 waits for 3: both change `render` in `cli.py`, `tests/test_cli.py` and the README.

| # | Package | Closes | Files | Builder | Needs |
|---|---|---|---|---|---|
| 1 | ruff, ty, `uv_build`, `scripts/ci.sh`, GitHub-hosted CI, size limit | #2 | all (formatting) | Sonnet 5.6 | approval |
| 2 | Figure format | #6 #7 #8 | `kinds/`, `dataset.py` (A11), `docs/format.md`, `tests/test_curves.py`, `tests/test_maps.py`, new `tests/test_figure_options.py` | GPT-6.3 Astra | 1 |
| 3 | Renderer | A1 to A5 | `render.py`, `compose.py`, `overlays.py`, `scene/`, `cli.py` (`render`), `tests/test_cli.py`, README ("Resume"), Blender tests | Opus 5.6 | 1 |
| 4 | Trace reader and command line | A6 to A9 | `cli.py`, `trace/`, import in `preview.py`, `tests/test_cli.py`, `README.md` | Sonnet 5.6 | 3 |
| 5 | Preview | #5 #9, A10 | `preview.py`, `mpl.py`, `aggregate.py`, `grid.py`, `animate.py`, `cli.py` (`show`) | GPT-6.2 Sol | 4 |
| 6 | Notebook, images in the docs, remaining README and docs corrections | #4 | `examples/`, `docs/images/`, `tests/test_notebook.py`, `tests/test_doc_images.py`, `README.md`, `docs/format.md`, the `docs.md` files, `kinds/curves.py` | Sonnet 5.6 | 2, 5 |

After package 6, Gemini 4 Neon repeats the audit with the same scripts. No fault from A1 to A11 may reproduce.

Package 6 also shows each feature as an image in the README and `docs/format.md`, with the exact command that
makes it. Max added this on 2026-12-30: "make sure you include these screenshots in the readme and/or docs md
files (best with examples on which command to use for generating them)". The preview images follow when package 5
is merged.

Package 1 comes first because formatting touches 41 of the Python files. Any branch that exists before it conflicts
in nearly every hunk.

## Success criteria

| # | Observable result |
|---|---|
| 1 | CI is green on the pull request with 0 skipped tests in the Blender job, where a missing `bpy` fails the run. A test commit with a type error turns `ci-required` red. Four new tests for header line numbers fail on `da95dad` and pass after. The comparison set keeps its pixels |
| 2 | `wmviz draw` alone draws a log-log curve with a line at 1, four panels with their own labels and legends, and three maps with ranges 0.14, 0.35 and 3.4. The comparison set keeps its pixels |
| 3 | Two episodes rendered to one `--out` give two different images. The 25x25 test maze builds without one `bpy.ops` call per cell. A split video with an odd width plays. A missing `--assets` file and `--frames-per-step 0` exit 2 before the scene is built |
| 4 | `wmviz list RUN \| jq` works. An `index.csv` cut inside its last field lists all complete episodes. A malformed reference exits 2 with an empty stdout. No damaged input from the audit gives a traceback. `list` starts without importing numpy. A test pins `--before-step` and `--latest` as the README describes them |
| 5 | Four headings give four different images. `--steps` and `--dwell` show a long stop in a synthetic episode. An opened door is drawn open. After a second pickup the carried key has the colour of the second key |
| 6 | The notebook test runs every cell, and a failing `wmviz` call fails the test. A test runs the command beside every image in the README and `docs/format.md` |

The comparison set: the three documentation examples, a synthetic case with a shared `style.toml`, several metrics,
one step, a missing method and `scale = "row"`, and Max's eight real figures (local only, never committed).

## Gates

- Each package: acceptance tests for its success criteria first, shown failing, then code. The approval of this plan
  replaces a separate yes per test commit. `scripts/ci.sh` green, then one review by the council, then the pull
  request.
- The lead merges packages 3, 4 and 6 after green checks and the review. For packages 2 and 5 the final images go to
  Max first, and the lead merges after his yes.
- Package 1 changes files that judge later work (`tests/test_acceptance.py`, `scripts/ci.sh`, `.maxapp`, `.github/`).
  Max merges it or approves that merge. It also names `tests/test_acceptance.py` under `judge_paths` in `.maxapp`.
  No later package edits that file: package 2 puts its tests into a new file.
- After package 1, Max adds a ruleset on `main` that requires the check `ci-required`.
- The public repository gets synthetic data only.

## Risks

- `bpy` may not import on a GitHub runner. Then package 1 is not done until another automatic check runs the Blender
  tests on every pull request. A skip never counts as a pass.
- `wm-learning` pins `da95dad` and calls `wmviz draw`. Nothing changes there until its pin moves. The new figure
  options are additions, so the move needs no edit of its figure files.

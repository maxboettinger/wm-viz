# Datasets and figure files

An experiment writes a dataset, `wmviz draw` turns it into a figure. They share the files on this page and no code. Everything a writer needs is here, and the Python standard library is enough to follow it.

- A dataset is a folder with a header `datapackage.json` and one CSV table. A dataset for maps has a second table `cells`.
- A figure file is a TOML file that names one or more datasets and says how to draw them.
- `wmviz check FOLDER` validates a dataset and prints its columns and values.

The header follows the [Frictionless Data Package](https://datapackage.org/standard/data-package/) standard, restricted to what this page lists.

## Header

`datapackage.json` is UTF-8 JSON. These entries have a meaning:

| Entry | Required | Content |
|---|---|---|
| `format_version` | yes | The integer `1` |
| `resources` | yes | List of tables, see below |
| `constants` | no | Object with values that are equal for all rows, such as `{"env": "Rooms-4"}`. A value is text or a finite number |
| `provenance` | no | Object that says how the numbers were made. The usual keys are `repository`, `commit`, `command`, `config_hash` and `manifest_hashes`, a list |
| `sources` | no | List of objects with `title` and `path` for numbers copied from a publication |

The reader turns each constant into a column, so a figure can use `panel = "env"` even when `env` is the same in the whole dataset. A constant must not have the name of a column. A numeric constant has no unit, so it does not stack with a column of that name in another dataset.

`check` prints `provenance` and `sources` unchanged. The reader ignores entries that this page does not list, at every level.

### Tables

A resource with a `schema` is a table. A resource without one is an attachment, which the reader ignores.

| Entry | Content |
|---|---|
| `name` | `cells` for the cell table. The data table can have any other name, and `metrics` is the usual one |
| `path` | CSV file relative to the folder, without `..`. The usual paths are `metrics.csv` and `cells.csv` |
| `schema.fields` | One object per column with `name` and `type`. The type is `string`, `number` or `integer`. A `number` or `integer` also needs a `unit`. An optional `title` becomes the axis label |
| `schema.primaryKey` | List of the columns that together identify a row |

A dataset has exactly one data table. Its `primaryKey` must include `seed` if there is a `seed` column. Two rows with the same key are an error, which catches a run that was counted twice.

The unit is free text such as `steps`, `rollouts`, `cells` or `visits`. The unit `fraction` fixes the vertical axis of curves to the range from 0 to 1.

## CSV files

The files are UTF-8 with commas, `"` as the quote character and one header line. The header line names exactly the declared columns, in any order. Blank lines are skipped.

- A number is written like `12`, `-0.5` or `1e-05`. `nan`, `inf`, `1_000` and spaces are errors.
- An empty value is a missing value. `draw` leaves it out of means and bands, and a map leaves the cell blank. A column of the `primaryKey` must not be empty.
- One row holds the values of one seed at one position. Average episodes, bin steps and smooth before you write. `wmviz` does none of that.

### Reserved columns

| Column | Type | Meaning |
|---|---|---|
| `step` | `number` or `integer` | Environment steps, the default horizontal axis |
| `seed` | `string` | The seed as text, such as `0`. The seed `mean` marks a row that is already averaged |
| `x`, `y` | `number` or `integer` | Position of a cell, whole numbers. `x` grows to the right and `y` grows downwards |

All other names are free. The figure file says what they mean, for example `line = "arm"`.

### Rows with the seed `mean`

`wmviz` computes the mean and the band from the seed rows. A writer can add its own rows with the seed `mean` for people who read the CSV. The reader checks these rows like all others and then leaves them out. `check` does not count them.

### Tables without a `seed` column

A table without `seed` holds numbers from a publication. `curves` draws each row as a point with its label and never averages it.

## Cells

The table `cells` lists every cell of the maze that an agent can stand on. Its `primaryKey` is `x` and `y`. If the dataset holds several mazes, the key also has the columns that tell them apart, for example `layout_id`.

| Column | Type | Content |
|---|---|---|
| `x`, `y` | `number` or `integer`, unit `cells` | Position |
| `kind` | `string` | `floor`, `door`, `start` or `goal` |

Do not list walls. The map draws an outline where a listed cell meets an unlisted one, and around every door. A triangle marks `start` and a square marks `goal`.

The data table needs the same extra key columns, and a row belongs to the maze with equal values. A row without such a maze is an error. A figure selects one maze with `where`. If the key is only `x` and `y`, all rows of the data table belong to the one maze that `cells` describes. Columns outside the key, such as a room name, have no effect.

## Stacking

`data = ["a", "b"]` in a figure file puts the rows of several datasets into one table. The datasets need equal `type` and `unit` for every column they share. Two datasets that hold the same seed at the same position are an error, because the mean would count it twice.

## Figure files

A figure file is TOML. Paths in it are relative to the file. An option that is not listed here is an error.

| Option | Kind | Meaning |
|---|---|---|
| `kind` | both | `"curves"` or `"maps"` |
| `data` | both | Dataset folder, or a list of folders to stack. `"."` is the folder of the figure file |
| `where` | both | Table of columns with a value or a list of values. Other rows are left out. A stacked dataset without the column keeps its rows |
| `title`, `footer` | both | Text above and below the figure. Long lines wrap, and line breaks stay |
| `styles` | both | Table per method, see below |
| `y` | curves | Column, or a list of columns with a panel for each. Required |
| `line` | curves | Column whose values are the methods. Required |
| `x` | curves | Horizontal axis, default `"step"` |
| `panel` | curves | Column with a panel for each value |
| `columns` | curves | Largest number of panels side by side, default 4 |
| `band` | curves | `"range"`, the default, shades from the lowest to the highest seed. `"std"` shades one population standard deviation around the mean |
| `seeds` | curves | `true` adds a thin line for each seed |
| `legend` | curves | `"figure"` puts one legend above the figure. This is the default. `"panel"` puts a legend above each panel for the methods with measurements there |
| `axes` | curves | Axis settings for all panels |
| `panels` | curves | List of panels in display order, with optional axis settings |
| `value` | maps | Column that colours the cells. Required |
| `row` | maps | Column whose values are the methods. Required |
| `column` | maps | Column with a map for each value, default `"step"` |
| `steps` | maps | Table with the list of `column` values to show for a method. A method that is not listed shows all of its values |
| `scale` | maps | `"shared"` uses one colour scale by default. `"row"` gives each method a vertical bar. `"column"` gives each column a horizontal bar |
| `columns` | maps | List of column values in display order, with optional headings and bar labels |
| `bar_labels` | maps | Table of bar labels by method for `scale = "row"` only |
| `arrow` | maps | `true` places the maps along time arrows |
| `maze` | maps | `true` draws the maze beside the maps |
| `colormap` | maps | Name of a matplotlib colour map, default `"Reds"` |
| `notes` | maps | List of tables with `row`, `step` and `text`. The text appears below that map |

The images on this page are drawn from the synthetic datasets [examples/curves](../examples/curves) and [examples/maze](../examples/maze). Their numbers are invented and say nothing about RND, NovelD or any other method. Their figure files share the method styles in [examples/style.toml](../examples/style.toml):

```toml
# Shared by every figure file in this folder.
[styles.none]
label = "Control"
colour = "#4b5563"
line = ":"

[styles.rnd]
label = "RND"
colour = "#0072b2"

[styles.noveld]
label = "NovelD"
colour = "#d55e00"
line = "--"

[styles.deir]
label = "DEIR"
```

Run the commands from the repository root.

### Curve axes and panel order

Put defaults in `[axes]`. Each `[[panels]]` entry can replace any of these settings.

| Setting | Meaning |
|---|---|
| `xscale`, `yscale` | `"linear"` by default, or `"log"` for a base 10 scale |
| `xlim`, `ylim` | Two increasing finite numbers. Limits crop the view. They leave the statistics unchanged. Use `[]` to restore the default range |
| `hlines` | Horizontal reference lines at these finite y values. Use `[]` to remove inherited lines |
| `xlabel`, `ylabel` | Replace the whole axis label, including its unit. Use `""` to hide it |

Select a panel with `value`, a value of the `panel` column after `where` filters the rows. If `y` lists several metrics, also give the column name in `metric`. A `metric` alone selects every panel of that metric. A setting for one exact panel wins over a metric setting, in either order. Each selector can occur once.

Four metrics with their own axes, labels and legends. `[[panels]]` selects each by `metric`, and `legend = "panel"` lists only the methods of that panel. The error panel has no Control, which has no error. [examples/panels.toml](../examples/panels.toml):

```toml
kind = "curves"
data = "curves"
line = "arm"
y = ["return", "coverage", "success", "error"]
columns = 2
legend = "panel"
where = {env = "Rooms"}

[[panels]]
metric = "return"
ylim = [0, 12]
hlines = [10]

[[panels]]
metric = "coverage"
ylabel = "Visited share of cells"

[[panels]]
metric = "success"
xscale = "log"
xlabel = "Steps (log scale)"

[[panels]]
metric = "error"
xscale = "log"
yscale = "log"
hlines = [1]
```

```bash
wmviz draw examples/panels.toml --out docs/images/panels.png
```

![Four panels for return, coverage, success rate and error ratio, each with its own axes, label and legend](images/panels.png)

*Invented numbers. They say nothing about the methods.*

Metrics always appear in the order of `y`. Every metric uses the same panel order. Values appear in the order of their first mention in any `[[panels]]` entry, then in the order they appear in the data. A selector alone is enough to place a value. Entries with only `metric` leave the order unchanged.

Two metrics in two environments. Each row is a metric and each column is a value of the `panel` column. The entry with only `metric` gives both return panels the same y range. [examples/metrics.toml](../examples/metrics.toml):

```toml
kind = "curves"
data = "curves"
line = "arm"
y = ["return", "coverage"]
panel = "env"
columns = 2

[[panels]]
metric = "return"
ylim = [0, 12]
```

```bash
wmviz draw examples/metrics.toml --out docs/images/metrics.png
```

![Return and coverage in rows, the environments Rooms and Keys in columns](images/metrics.png)

*Invented numbers. They say nothing about the methods.*

A quoted point carries its own label and adds no entry to a panel legend.

Automatic limits include reference lines. A linear y axis with unit `fraction` keeps its default range of −0.04 to 1.04 unless you set `ylim`. A log axis needs positive limits and reference values. A nonpositive coordinate, mean, visible seed or quoted number on that axis stops the drawing with exit 1, even outside the limits. Filter out such rows or export positive data before drawing. A band can reach zero even with positive measurements. The band then extends to the bottom of the plot and `draw` prints one note on stderr.

Log axes with a reference line at 1 and a band of one standard deviation. [examples/log.toml](../examples/log.toml):

```toml
kind = "curves"
data = "curves"
line = "arm"
y = "error"
panel = "env"
band = "std"
where = {arm = ["rnd", "noveld"]}  # Control has no error

[axes]
xscale = "log"
yscale = "log"
hlines = [1]
ylabel = "Error ratio"
```

```bash
wmviz draw examples/log.toml --out docs/images/log.png
```

![Error ratio on log-log axes with a dashed line at 1 and a shaded band, one panel per environment](images/log.png)

*Invented numbers. They say nothing about the methods.*

With measurements at a single step and no other x values, a linear x axis without `xlim` puts methods side by side and includes the step in the x label. With log x or explicit x limits, the marks stay at the measured x value. Small dots show seeds, the large mark shows the mean and the vertical line shows the band.

### Map columns and bars

Each `[[columns]]` entry needs a `value` from the displayed maps after `where` and `steps`. Use the same type as in the data, just as for panel values. The numbers `1` and `1.0` select the same column. The string `"1"` is different. List each value at most once. Unlisted values follow in the usual sorted order.

Use `label` to replace the heading or arrow tick. With `scale = "column"`, `bar` names the bar below that column. The same value lines up across rows, with gaps for missing maps. With `scale = "row"`, use a method key such as `bar_labels.noveld = "Visits"` at the top level. Bars use the value column label by default. Labels never convert units.

The three bonuses reach about 0.13, 0.33 and 3.2, so each column has its own colour range. [examples/columns.toml](../examples/columns.toml):

```toml
kind = "maps"
data = "maze"
value = "bonus"
row = "env"
column = "arm"
scale = "column"
where = {step = 300000}

[[columns]]
value = "rnd"
label = "RND"
bar = "RND bonus"

[[columns]]
value = "noveld"
label = "NovelD"
bar = "NovelD bonus"

[[columns]]
value = "deir"
label = "DEIR"
bar = "DEIR reward"
```

```bash
wmviz draw examples/columns.toml --out docs/images/columns.png
```

![Three maps of the same maze for RND, NovelD and DEIR with a horizontal colour bar under each](images/columns.png)

*Invented numbers. They say nothing about the methods.*

### Time arrows and the maze

`arrow = true` places the maps along a time arrow, with one method above it and the next below it. `maze = true` draws the maze beside them. [examples/arrow.toml](../examples/arrow.toml):

```toml
kind = "maps"
data = "maze"
value = "visits"
row = "arm"
arrow = true
maze = true
where = {arm = ["rnd", "noveld"]}
notes = [{row = "rnd", step = 200000, text = "Passes the door"}]
```

```bash
wmviz draw examples/arrow.toml --out docs/images/arrow.png
```

![Visit maps of RND and NovelD above and below a time arrow from 100K to 300K steps, with the maze on the left](images/arrow.png)

*Invented numbers. They say nothing about the methods.*

Each map shows the mean over seeds. The colour range includes zero and the cell means of the displayed maps in that group. Cells with missing or zero values stay blank. A group with only blank cells has no bar.

### Styles

A method is a value of the column `line` or `row`. `[styles.<method>]` says how it looks. All four entries are optional.

| Entry | Content |
|---|---|
| `label` | Text for the legend or the map row |
| `colour` | Colour that matplotlib knows, such as `"#0067a1"` |
| `line` | A matplotlib line style: `"-"`, `"--"`, `"-."` or `":"`. Or a dash pattern `[offset, [on, off, on, off]]` in points, such as `[0, [4, 2, 1, 2]]` |
| `marker` | A matplotlib marker such as `"o"`, `"s"` or `"D"`. A line with many points carries it on some of them |

Methods appear in the order of the figure file, then in the order of the data. A method that the figure file lists under `styles` but that has no rows still gets an entry in the figure legend or a row of empty maps.

A `style.toml` beside the figure file holds the same `[styles.<method>]` tables for all figures in that folder. Its entries apply to methods that a figure shows and add no rows or legend entries. An entry in the figure file wins over it. Methods without a colour take one from a fixed palette, in the order of their names.

## Errors

`wmviz check` and `wmviz draw` print a JSON result on stdout. Messages go to stderr.

| Exit code | Meaning |
|---|---|
| 0 | Done |
| 1 | The dataset is broken, or it does not hold what the figure file asks for |
| 2 | The command line or the figure file is wrong |

An error in a dataset names the file and the line, such as `runs/metrics.csv:7: return 'nan' is not a finite number`. These are errors: another `format_version`, a missing `unit`, `type` or `primaryKey`, a column that is not declared or not in the file, a value that does not fit its type, a repeated or empty key, a reserved column of the wrong type, an unknown `kind` of cell, and a table without rows.

## Example: curves

The second row group shows the optional `mean` rows, and seed 1 of `noveld` has a missing value.

`runs/datapackage.json`:

```json
{
  "format_version": 1,
  "name": "runs",
  "constants": {"env": "Rooms-4"},
  "provenance": {
    "repository": "https://example.org/experiment",
    "commit": "0123abc",
    "command": "export rooms.toml",
    "config_hash": "sha256:9f2c",
    "manifest_hashes": ["sha256:11aa", "sha256:22bb"]
  },
  "resources": [
    {
      "name": "metrics",
      "path": "metrics.csv",
      "schema": {
        "fields": [
          {"name": "arm", "type": "string"},
          {"name": "step", "type": "number", "unit": "steps", "title": "Environment steps"},
          {"name": "seed", "type": "string"},
          {"name": "return", "type": "number", "unit": "points", "title": "Average return"}
        ],
        "primaryKey": ["arm", "step", "seed"]
      }
    }
  ]
}
```

`runs/metrics.csv`:

```csv
arm,step,seed,return
noveld,0,0,0.0
noveld,0,1,0.02
noveld,0,mean,0.01
noveld,100000,0,0.5
noveld,100000,1,
noveld,100000,mean,0.5
noveld,200000,0,0.9
noveld,200000,1,0.8
noveld,200000,mean,0.85
none,0,0,0.0
none,0,1,0.0
none,100000,0,0.1
none,100000,1,0.0
none,200000,0,0.1
none,200000,1,0.2
```

`runs/figure.toml`:

```toml
kind = "curves"
data = "."
y = "return"
line = "arm"
panel = "env"
seeds = true
footer = "Thin lines show seeds. Shading shows the seed range, min to max."

[styles.none]
label = "Control"
colour = "#394454"
line = ":"
marker = "s"

[styles.noveld]
label = "NovelD"
colour = "#a2365a"
line = [0, [4, 2, 1, 2]]

[styles.deir]
label = "DEIR, no runs yet"
```

The next figure uses the two positive steps. Only NovelD has positive seed values at both steps, so only its panel uses log y.

`runs/panels.toml`:

```toml
kind = "curves"
data = "."
y = "return"
line = "arm"
panel = "arm"
legend = "panel"
where = {step = [100000, 200000]}

[axes]
xscale = "log"
xlabel = "Training steps"
hlines = [1]

[[panels]]
value = "none"
ylim = [0, 0.3]
hlines = []

[[panels]]
value = "noveld"
yscale = "log"
ylabel = "Return (points)"
```

## Example: numbers from a paper

The table has no `seed` column. The figure stacks it on the dataset above.

`paper/datapackage.json`:

```json
{
  "format_version": 1,
  "name": "paper",
  "constants": {"env": "Rooms-4"},
  "sources": [{"title": "Doe et al. 2020, Table 2", "path": "https://example.org/paper"}],
  "resources": [
    {
      "name": "metrics",
      "path": "metrics.csv",
      "schema": {
        "fields": [
          {"name": "arm", "type": "string"},
          {"name": "step", "type": "number", "unit": "steps"},
          {"name": "return", "type": "number", "unit": "points"}
        ],
        "primaryKey": ["arm", "step"]
      }
    }
  ]
}
```

`paper/metrics.csv`:

```csv
arm,step,return
RND (paper),200000,0.6
```

`paper/figure.toml`:

```toml
kind = "curves"
data = ["../runs", "."]
y = "return"
line = "arm"
```

## Example: maps

Two rooms with a door between them. At step 100000 the agent has not passed the door.

`maps/datapackage.json`:

```json
{
  "format_version": 1,
  "name": "maps",
  "resources": [
    {
      "name": "metrics",
      "path": "metrics.csv",
      "schema": {
        "fields": [
          {"name": "arm", "type": "string"},
          {"name": "step", "type": "number", "unit": "steps", "title": "Environment steps"},
          {"name": "x", "type": "number", "unit": "cells"},
          {"name": "y", "type": "number", "unit": "cells"},
          {"name": "seed", "type": "string"},
          {"name": "visits", "type": "number", "unit": "visits", "title": "Mean visits per episode"}
        ],
        "primaryKey": ["arm", "step", "x", "y", "seed"]
      }
    },
    {
      "name": "cells",
      "path": "cells.csv",
      "schema": {
        "fields": [
          {"name": "x", "type": "number", "unit": "cells"},
          {"name": "y", "type": "number", "unit": "cells"},
          {"name": "kind", "type": "string"}
        ],
        "primaryKey": ["x", "y"]
      }
    }
  ]
}
```

`maps/metrics.csv`:

```csv
arm,step,x,y,seed,visits
noveld,100000,1,1,0,6
noveld,100000,1,2,0,3
noveld,100000,2,2,0,0
noveld,100000,3,1,0,0
noveld,100000,3,2,0,0
noveld,200000,1,1,0,2
noveld,200000,1,2,0,1
noveld,200000,2,2,0,1
noveld,200000,3,1,0,4
noveld,200000,3,2,0,2
```

`maps/cells.csv`:

```csv
x,y,kind
1,1,start
1,2,floor
2,2,door
3,1,goal
3,2,floor
```

`maps/figure.toml`:

```toml
kind = "maps"
data = "."
value = "visits"
row = "arm"
arrow = true
maze = true
notes = [{ row = "noveld", step = 200000, text = "Reaches the goal" }]

[steps]
noveld = [100000, 200000]
```

The same maps with a separate colour range for each step, latest first.

`maps/columns.toml`:

```toml
kind = "maps"
data = "."
value = "visits"
row = "arm"
scale = "column"

[[columns]]
value = 200000
label = "After training"
bar = "Final visits per episode"

[[columns]]
value = 100000
label = "Halfway"
bar = "Visits per episode"
```

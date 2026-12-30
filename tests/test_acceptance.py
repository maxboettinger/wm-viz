"""The contract of `wmviz check` and `wmviz draw`, through the command line only."""

import ast
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dataset_files import curves, dataset, figure, maps, quoted
from wmviz.cli import app

ROOT = Path(__file__).parent.parent
CURVES = 'kind = "curves"\ndata = "data"\ny = "return"\nline = "arm"\n'
MAPS = 'kind = "maps"\ndata = "data"\nvalue = "visits"\nrow = "arm"\n'


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def answer(*args):
    result = run(*args)
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    return json.loads(result.stdout)


def refused(code, *args):
    result = run(*args)
    assert result.exit_code == code, result.output
    assert result.stdout == ""
    return " ".join(result.stderr.split())


def test_check_lists_columns_and_values(tmp_path):
    folder = curves(
        tmp_path / "data",
        constants={"env": "Rooms"},
        provenance={"commit": "abc"},
        sources=[{"title": "Synthetic"}],
        colour_of_the_day="green",
    )
    report = answer("check", folder)
    assert report["dataset"] == str(folder)
    assert report["rows"] == 18  # the 6 rows with the seed `mean` are skipped
    assert report["provenance"] == {"commit": "abc"} and report["sources"] == [
        {"title": "Synthetic"}
    ]
    assert report["columns"] == {
        "arm": {"type": "string", "values": ["none", "rnd"]},
        "step": {
            "type": "number",
            "unit": "steps",
            "title": "Environment steps",
            "values": [0, 100, 200],
        },
        "seed": {"type": "string", "values": ["0", "1", "2"]},
        "return": {
            "type": "number",
            "unit": "points",
            "title": "Average return",
            "values": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        },
        "env": {"type": "string", "values": ["Rooms"]},
    }


def test_check_summarises_long_number_columns_and_counts_cells(tmp_path):
    rows = [{"arm": "a", "step": step, "seed": "0", "return": step / 2} for step in range(100)]
    report = answer("check", dataset(tmp_path / "long", rows, ["arm", "step", "seed"]))
    assert report["columns"]["step"] == {
        "type": "number",
        "unit": "steps",
        "title": "Environment steps",
        "min": 0,
        "max": 99,
        "distinct": 100,
    }
    assert report["cells"] == {}
    report = answer("check", maps(tmp_path / "maps"))
    assert report["cells"] == {"start": 1, "floor": 16, "door": 1, "goal": 1}


BROKEN = {
    # name: (file, text to replace, replacement, words the message must contain)
    "version": (
        "datapackage.json",
        '"format_version": 1',
        '"format_version": 2',
        ["datapackage.json:2", "format_version 2"],
    ),
    "json": (
        "datapackage.json",
        '"format_version": 1,',
        '"format_version": 1',
        ["datapackage.json:3"],
    ),
    "unit": (
        "datapackage.json",
        '"unit": "points",',
        "",
        ["datapackage.json:25", "return", "unit"],
    ),
    "type": (
        "datapackage.json",
        '"type": "number"',
        '"type": "boolean"',
        ["datapackage.json", "step", "boolean"],
    ),
    "seed type": (
        "datapackage.json",
        '"name": "seed",\n      "type": "string"',
        '"name": "seed",\n      "type": "integer",\n      "unit": "1"',
        ["seed", "string"],
    ),
    "key": ("datapackage.json", '"primaryKey"', '"primary"', ["datapackage.json", "primaryKey"]),
    "key without seed": (
        "datapackage.json",
        '"step",\n     "seed"\n',
        '"step"\n',
        ["primaryKey", "seed"],
    ),
    "path": (
        "datapackage.json",
        '"metrics.csv"',
        '"../metrics.csv"',
        ["datapackage.json", "../metrics.csv"],
    ),
    "undeclared": (
        "metrics.csv",
        "arm,step,seed,return",
        "arm,step,seed,score",
        ["metrics.csv:1", "score"],
    ),
    "nan": ("metrics.csv", "none,0,1,1.0", "none,0,1,nan", ["metrics.csv:3", "return", "nan"]),
    "inf": ("metrics.csv", "none,0,1,1.0", "none,0,1,inf", ["metrics.csv:3", "return", "inf"]),
    "overflow": (
        "metrics.csv",
        "none,0,1,1.0",
        "none,0,1,1e999",
        ["metrics.csv:3", "return", "1e999"],
    ),
    "number": ("metrics.csv", "none,0,1,1.0", "none,0,1,1_0", ["metrics.csv:3", "return", "1_0"]),
    "integer": (
        "datapackage.json",
        '"name": "return",\n      "type": "number"',
        '"name": "return",\n      "type": "integer"',
        ["metrics.csv:2", "return", "0.0"],
    ),
    "short row": ("metrics.csv", "none,0,1,1.0", "none,0,1", ["metrics.csv:3"]),
    "repeated key": ("metrics.csv", "none,0,1,1.0", "none,0,0,1.0", ["metrics.csv:3", "line 2"]),
    "empty key": ("metrics.csv", "none,0,1,1.0", ",0,1,1.0", ["metrics.csv:3", "arm"]),
}


@pytest.mark.parametrize("name", BROKEN)
def test_check_refuses_a_broken_dataset_with_file_and_line(tmp_path, name):
    folder = curves(tmp_path / "data")
    file, old, new, words = BROKEN[name]
    text = (folder / file).read_text()
    assert text.count(old) >= 1, "the fixture no longer contains the text to break"
    (folder / file).write_text(text.replace(old, new, 1))
    message = refused(1, "check", folder)
    for word in words:
        assert word in message, message


def test_check_refuses_an_unknown_cell_kind(tmp_path):
    folder = maps(tmp_path / "data")
    text = (folder / "cells.csv").read_text()
    (folder / "cells.csv").write_text(text.replace("1,0,floor", "1,0,lava"))
    assert "cells.csv:3" in refused(1, "check", folder)


@pytest.mark.parametrize("name", ["metrics", "cells"])
def test_check_refuses_a_table_without_rows(tmp_path, name):
    file = maps(tmp_path / "data") / f"{name}.csv"
    file.write_text(file.read_text().splitlines()[0] + "\n")
    assert f"{name}.csv:1: the table has no rows" in refused(1, "check", tmp_path / "data")


def test_check_refuses_a_cell_between_two_cells(tmp_path):
    folder = maps(tmp_path / "data")
    text = (folder / "cells.csv").read_text()
    (folder / "cells.csv").write_text(text.replace("1,0,floor", "1.5,0,floor"))
    message = refused(1, "check", folder)
    assert "cells.csv:3" in message and "1.5" in message


def test_an_empty_number_is_a_missing_value(tmp_path):
    folder = curves(tmp_path / "data")
    text = (folder / "metrics.csv").read_text()
    (folder / "metrics.csv").write_text(text.replace("none,0,1,1.0", "none,0,1,"))
    assert answer("check", folder)["rows"] == 18


def test_wrong_command_lines_exit_2(tmp_path):
    refused(2, "check", tmp_path / "absent")
    refused(2, "draw", tmp_path / "absent.toml")
    curves(tmp_path / "data")
    path = figure(tmp_path, CURVES)
    assert ".docx" in refused(2, "draw", path, "--out", tmp_path / "a.docx")


@pytest.mark.parametrize("removed", ["figure", "timeline", "heatmap"])
def test_the_old_figure_commands_are_gone(removed):
    assert "No such command" in refused(2, removed)


def test_draw_writes_an_image_beside_the_figure_file(tmp_path):
    curves(tmp_path / "data")
    path = figure(tmp_path, CURVES, "fig3.toml")
    assert answer("draw", path) == {"image": str(tmp_path / "fig3.png")}
    assert (tmp_path / "fig3.png").read_bytes().startswith(b"\x89PNG")
    out = tmp_path / "new" / "fig3.pdf"
    assert answer("draw", path, "--out", out) == {"image": str(out)}
    assert out.read_bytes().startswith(b"%PDF")


def test_draw_accepts_the_generated_compare_figure(tmp_path):
    """Seed rows with empty band columns, `mean` rows with filled ones, a method without rows, `data = "."`."""
    rows = []
    for rollout in (0, 30):
        for seed, value in (("0", 0.2), ("1", 0.4), ("mean", 0.3)):
            band = (
                {"coverage_min": 0.2, "coverage_max": 0.4}
                if seed == "mean"
                else dict.fromkeys(("coverage_min", "coverage_max"))
            )
            rows.append(
                {
                    "arm": "none",
                    "rollout": rollout,
                    "seed": seed,
                    "coverage": value,
                    **band,
                    "success": value,
                }
            )
    folder = dataset(tmp_path / "run", rows, ["arm", "rollout", "seed"])
    path = figure(
        folder,
        """
kind = "curves"
data = "."
x = "rollout"
y = ["coverage", "success"]
line = "arm"
band = "range"
seeds = true
footer = "Thin lines show seeds.\\nNovelD: seed 0 missing."
[styles.none]
label = "Control 2/3"
colour = "#394454"
line = ":"
marker = "s"
[styles.noveld-partial]
label = "NovelD 0/3"
""",
    )
    out = folder / "compare.png"
    assert answer("draw", path, "--out", out) == {"image": str(out)}
    assert answer("check", folder)["columns"]["coverage_min"]["values"] == []


def test_draw_accepts_every_option_of_both_kinds(tmp_path):
    curves(tmp_path / "data", constants={"variant": "CNN"})
    quoted(tmp_path / "paper", constants={"variant": "CNN"})
    maps(tmp_path / "mazes")
    look = '[styles.none]\nlabel = "Control"\ncolour = "#394454"\nline = [0, [4, 2, 1, 2]]\nmarker = "s"\n'
    answer(
        "draw",
        figure(
            tmp_path,
            """
kind = "curves"
data = ["data", "paper"]
x = "step"
y = ["return"]
line = "arm"
panel = "variant"
columns = 2
band = "std"
seeds = true
title = "Return"
footer = "Shading shows one standard deviation."
[where]
step = [0, 100, 150, 200]
"""
            + look,
            "a.toml",
        ),
    )
    answer(
        "draw",
        figure(
            tmp_path,
            """
kind = "maps"
data = "mazes"
value = "visits"
row = "arm"
column = "step"
scale = "row"
arrow = true
maze = true
colormap = "Greens"
title = "Visits"
footer = "Blank cells have no visits."
notes = [{ row = "rnd", step = 300, text = "Reaches the second room" }]
[where]
arm = ["none", "rnd"]
[steps]
none = [200]
"""
            + look,
            "b.toml",
        ),
    )


def test_draw_names_what_is_wrong_in_the_figure_file(tmp_path):
    curves(tmp_path / "data")
    for extra, words in (
        ("smooth = 3", ["smooth"]),
        ('band = "sem"', ["band", "sem"]),
        ('columns = "2"', ["columns"]),
        ("[styles.none]\ncolor = 'red'", ["styles.none", "color"]),
        ("[styles.none]\ncolour = 'reddish'", ["styles.none", "reddish"]),
        ("[styles.none]\nline = [0, 4]", ["styles.none"]),
    ):
        message = refused(2, "draw", figure(tmp_path, CURVES + extra))
        assert all(word in message for word in words), message
    for text, word in (
        ('kind = "pie"', "pie"),
        ('kind = ["curves"]', "kind"),
        ("kind = pie", "line 1"),
        (CURVES.replace('y = "return"', ""), "y"),
    ):
        assert word in refused(2, "draw", figure(tmp_path, text))


def test_draw_names_what_is_wrong_in_the_shared_styles(tmp_path):
    curves(tmp_path / "data")
    for text, word in (
        ("styles = []", "styles"),
        ("[styles]\nnone = 3", "styles.none"),
        ("title = 'x'", "title"),
    ):
        figure(tmp_path, text, "style.toml")
        message = refused(2, "draw", figure(tmp_path, CURVES))
        assert "style.toml" in message and word in message


def test_draw_names_what_is_missing_in_the_data(tmp_path):
    curves(tmp_path / "data")
    maps(tmp_path / "mazes")
    for text, words in (
        (CURVES.replace('"return"', '"score"'), ["score"]),
        (CURVES + '[where]\narm = "nobody"', ["arm", "nobody"]),
        (CURVES.replace('"data"', '"absent"'), ["absent"]),
        (MAPS.replace('"data"', '"mazes"') + "[steps]\nnone = [300]", ["none", "300"]),
    ):
        message = refused(1, "draw", figure(tmp_path, text))
        assert all(word in message for word in words), message


def test_stacked_datasets_must_agree_and_must_not_repeat_a_seed(tmp_path):
    curves(tmp_path / "data")
    curves(tmp_path / "again")
    paper = quoted(tmp_path / "paper")
    both = CURVES.replace('"data"', '["data", "{}"]')
    answer("draw", figure(tmp_path, both.format("paper")))
    assert "seed 0" in refused(1, "draw", figure(tmp_path, both.format("again")))
    header = paper / "datapackage.json"
    header.write_text(header.read_text().replace('"points"', '"fraction"'))
    message = refused(1, "draw", figure(tmp_path, both.format("paper")))
    assert "return" in message and "points" in message and "fraction" in message


def test_the_examples_on_the_format_page_work(tmp_path):
    """Each fenced block under a line such as `rooms/metrics.csv:` is that file. A reader can copy them."""
    page = (ROOT / "docs" / "format.md").read_text()
    files = re.findall(r"^`([\w./-]+)`:\n+```\w+\n(.*?)^```", page, re.MULTILINE | re.DOTALL)
    for name, text in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    folders = {path.parent for path in tmp_path.rglob("datapackage.json")}
    figures = [path for path in tmp_path.rglob("*.toml") if path.name != "style.toml"]
    assert len(folders) == 3 and {path.read_text().split('"')[1] for path in figures} == {
        "curves",
        "maps",
    }
    for folder in folders:
        answer("check", folder)
    for path in figures:
        answer("draw", path)


def code_lines(path):
    """Lines that are not blank, a comment or part of a docstring."""
    source = path.read_text()
    documented = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node)
    ]
    prose = {
        line
        for node in documented
        for line in range(node.body[0].lineno, node.body[0].end_lineno + 1)
    }
    return sum(
        1
        for number, line in enumerate(source.splitlines(), start=1)
        if line.strip() and not line.strip().startswith("#") and number not in prose
    )


def test_the_figure_modules_stay_small():
    package = ROOT / "wmviz"
    names = ("dataset.py", "options.py", "figure.py", "style.py", "jsonline.py")
    assert (
        sum(
            map(
                code_lines, [*(package / name for name in names), *(package / "kinds").glob("*.py")]
            )
        )
        <= 1300
    )

"""Read the SVG written by wmviz draw, without using the renderer's Python API."""

import json
import re
from xml.etree import ElementTree

import matplotlib as mpl
import numpy as np
import pytest
from typer.testing import CliRunner

from dataset_files import cells, curve_rows, dataset, figure, maps
from wmviz.cli import app

CURVES = 'kind = "curves"\ndata = "data"\ny = "return"\nline = "arm"\n'
MAPS = 'kind = "maps"\ndata = "data"\nvalue = "visits"\nrow = "arm"\n'
KEY = ["arm", "step", "seed"]


def draw(folder, spec, *, code=0, message=""):
    out = folder / "out.svg"
    with mpl.rc_context({"svg.fonttype": "none"}):
        result = CliRunner().invoke(app, ["draw", str(figure(folder, spec)), "--out", str(out)])
    assert result.exit_code == code, result.output or result.exception
    if code:
        assert not out.exists() and not result.stdout
        assert message in result.stderr and "Traceback" not in result.stderr
        return []
    assert json.loads(result.stdout) == {"image": str(out)}
    assert len(result.stderr.splitlines()) == int(bool(message)) and message in result.stderr
    root = ElementTree.parse(out)
    return [g for g in root.iterfind(".//{*}g") if g.get("id", "").startswith("axes_")]


def labels(axis):
    return ["".join(t.itertext()).strip() for t in axis.iterfind(".//{*}text")]


def test_log_decades_and_reference_at_one(tmp_path):
    rows = [{"arm": "a", "step": x, "seed": "0", "return": x / 10} for x in (1, 10, 100, 1000)]
    dataset(tmp_path / "data", rows, KEY)
    (axis,) = draw(
        tmp_path,
        CURVES
        + """
[styles.a]
colour = "#123456"
[axes]
xscale = "log"
yscale = "log"
xlim = [1, 1000]
ylim = [0.1, 100]
hlines = [1]
""",
    )
    paths = [p for p in axis.iterfind(".//{*}path") if "clip-path" in p.attrib]

    def points(path):
        return np.array(re.findall(r"[ML]\s+([\d.]+)\s+([\d.]+)", path.attrib["d"]), float)

    (line,) = [points(p) for p in paths if "stroke: #123456" in p.get("style", "")]
    assert line.shape == (4, 2)
    assert np.allclose(np.diff(line, axis=0), line[1] - line[0])
    reference = [[line[0, 0], line[1, 1]], [line[-1, 0], line[1, 1]]]
    assert any(
        np.allclose(points(p), reference)
        for p in paths
        if "stroke-dasharray" in p.get("style", "") and "stroke: #bfbfbf" not in p.get("style", "")
    )


def test_order_labels_and_local_legends(tmp_path):
    rows = [
        row | {"env": name}
        for name in "ABCD"
        for row in curve_rows(["solo"] if name == "C" else list("pqrst"), steps=(1, 2))
    ]
    dataset(tmp_path / "data", rows, [*KEY, "env"])
    spec = CURVES + 'legend = "panel"\npanel = "env"\ncolumns = 2\n[styles.absent]\n'
    spec += '[axes]\nxlabel = "xC"\nylabel = "yC"\n[[panels]]\nvalue = "C"\n'
    for name in "DAB":
        spec += f'[[panels]]\nvalue = "{name}"\nxlabel = "x{name}"\nylabel = "y{name}"\n'
    axes = draw(tmp_path, spec)
    for name, axis in zip("CDAB", axes, strict=True):
        assert {name, "x" + name, "y" + name} <= set(labels(axis))
        methods = {"solo", "absent", *"pqrst"} & set(labels(axis))
        assert methods == ({"solo"} if name == "C" else set("pqrst"))


@pytest.mark.parametrize("ambiguous", [False, True])
def test_metric_defaults_and_exact_override(tmp_path, ambiguous):
    rows = [r | {"env": env, "coverage": 0.3} for env in "AB" for r in curve_rows()]
    dataset(tmp_path / "data", rows, [*KEY, "env"])
    spec = CURVES.replace('"return"', '["return", "coverage"]') + 'panel = "env"\n[[panels]]\n'
    if ambiguous:
        draw(tmp_path, spec + 'value = "B"', code=2, message="metric")
        return
    axes = draw(
        tmp_path,
        spec
        + """
metric = "return"
value = "B"
ylabel = "Exact"
[[panels]]
metric = "return"
ylabel = "General"
xlabel = "Shared"
""",
    )
    assert len(axes) == 4
    assert {"Exact", "B", "Shared"} <= set(labels(axes[0]))
    assert {"General", "A", "Shared"} <= set(labels(axes[1]))
    assert all("Cell coverage" in labels(a) and "Shared" not in labels(a) for a in axes[2:])


@pytest.mark.parametrize("what", ["mean", "seed", "quote", "x"])
def test_bad_log_measurement_names_position(tmp_path, what):
    rows = curve_rows(["sample"], steps=(0, 1), seeds=("0", "1"))[:2]
    rows[0]["return"] = -2 if what == "mean" else 0
    key = KEY
    if what == "quote":
        rows, key = [{"arm": "sample", "step": 0, "return": 0}], KEY[:2]
    dataset(tmp_path / "data", rows, key)
    scale = "x" if what == "x" else "y"
    draw(tmp_path, CURVES + f'[axes]\n{scale}scale = "log"', code=1, message="sample")


def test_low_band_warns_just_once_and_stdout_stays_json(tmp_path):
    rows = [
        {"arm": "a", "step": x, "return": value, "seed": str(i)}
        for x in (1, 2, 3)
        for i, value in enumerate((1, 1, 10))
    ]
    dataset(tmp_path / "data", rows, KEY)
    draw(tmp_path, CURVES + 'band = "std"\n[axes]\nyscale = "log"', message="band")


def test_three_column_ranges_and_typed_order(tmp_path):
    rows = [
        {"arm": "a", "step": step, "x": 1, "y": 1, "visits": value}
        for step, value in [(0.5, 0.35), (1, 0.14), (2, 3.4)]
    ]
    dataset(tmp_path / "data", rows, ["arm", "step", "x", "y"], cells())
    axes = draw(
        tmp_path,
        MAPS
        + """
scale = "column"
[[columns]]
value = 1.0
label = "First"
bar = "Small"
[[columns]]
value = 0.5
label = "Second"
bar = "Medium"
""",
    )
    assert [labels(a) for a in axes[1:4]] == [["First"], ["Second"], ["2 steps"]]
    for axis, name, maximum in zip(
        axes[4:], ("Small", "Medium", "visits (visits)"), ("0.14", "0.35", "3.4"), strict=True
    ):
        assert {name, "0", maximum} <= set(labels(axis))


def test_row_bars_are_named_by_method(tmp_path):
    maps(tmp_path / "data")
    axes = draw(tmp_path, MAPS + 'scale = "row"\n[bar_labels]\nrnd = "Reward"')
    assert "Reward" in labels(axes[-1]) and "visits (visits)" in labels(axes[-2])


@pytest.mark.parametrize(
    ("spec", "code", "reason"),
    [
        ('[[columns]]\nvalue = 100\nbar = "x"', 2, "scale = "),
        ('scale = "column"\n[bar_labels]\nrnd = "x"', 2, "scale = "),
        ("[bar_labels]", 2, "scale = "),
        ("[[columns]]\nvalue = 100\n[[columns]]\nvalue = 100.0", 2, "100"),
        ('[[columns]]\nvalue = "100"', 1, "100"),
    ],
)
def test_invalid_map_options(tmp_path, spec, code, reason):
    maps(tmp_path / "data")
    draw(tmp_path, MAPS + spec, code=code, message=reason)

"""Curve figures, read back from the matplotlib artists."""

import re

import numpy as np
import pytest
from matplotlib.colors import to_rgba

import wmviz.figure
from dataset_files import curve_rows, curves, dataset, figure, quoted
from wmviz.figure import build, draw

BASE = 'kind = "curves"\ndata = "data"\ny = "return"\nline = "arm"\n'


def lines(axis, label):
    """The mean line or mark of a method: its (x, y) values."""
    found = [line for line in axis.lines if line.get_label() == label]
    assert len(found) == 1
    return found[0]


def legend(fig):
    (box,) = fig.legends
    return [text.get_text() for text in box.get_texts()]


def test_means_and_bands(tmp_path):
    curves(tmp_path / "data")
    (axis,) = build(figure(tmp_path, BASE)).axes
    rnd = lines(axis, "rnd")
    assert list(rnd.get_xdata()) == [0, 100, 200] and list(rnd.get_ydata()) == [1, 3, 5]
    bands = [set(map(tuple, band.get_paths()[0].vertices)) for band in axis.collections]
    assert {(100, 2), (100, 4), (200, 4), (200, 6)} <= bands[1]
    assert len(axis.lines) == 2  # no line per seed
    assert axis.get_xlabel() == "Environment steps" and axis.get_ylabel() == "Average return"


def test_standard_deviation_band(tmp_path):
    curves(tmp_path / "data")
    (axis,) = build(figure(tmp_path, BASE + 'band = "std"')).axes
    heights = axis.collections[1].get_paths()[0].vertices
    assert max(heights[heights[:, 0] == 100][:, 1]) == pytest.approx(3 + np.std([2, 3, 4]))


def test_seed_lines_skip_missing_values(tmp_path):
    rows = [row for row in curve_rows(("none",)) if row["seed"] != "mean"]
    rows[4]["return"] = None  # step 100, seed 1
    dataset(tmp_path / "data", rows, ["arm", "step", "seed"])
    (axis,) = build(figure(tmp_path, BASE + "seeds = true")).axes
    thin = [line for line in axis.lines if line.get_label() != "none"]
    assert [list(line.get_xdata()) for line in thin] == [[0, 100, 200], [0, 200], [0, 100, 200]]
    assert list(lines(axis, "none").get_ydata()) == [1, 2, 3]  # step 100 averages seeds 0 and 2


def test_long_lines_carry_a_marker_on_some_points(tmp_path):
    dataset(tmp_path / "data", curve_rows(steps=range(50)), ["arm", "step", "seed"])
    (axis,) = build(figure(tmp_path, BASE + '[styles.rnd]\nmarker = "o"')).axes
    assert lines(axis, "rnd").get_markevery() == 5 and len(lines(axis, "rnd").get_xdata()) == 50


def test_a_single_step_puts_methods_side_by_side(tmp_path):
    dataset(tmp_path / "data", curve_rows(steps=(200,)), ["arm", "step", "seed"])
    (axis,) = build(figure(tmp_path, BASE + "[styles.none]\n[styles.absent]\n[styles.rnd]")).axes
    none, rnd = lines(axis, "none"), lines(axis, "rnd")
    assert (list(none.get_xdata()), list(none.get_ydata())) == ([0], [3])
    assert (list(rnd.get_xdata()), list(rnd.get_ydata())) == ([2], [5])  # slot 1 stays empty
    ranges = [path.vertices.tolist() for lines_ in axis.collections for path in lines_.get_paths()]
    assert ranges == [[[0, 2], [0, 4]], [[2, 4], [2, 6]]]
    dots = [line for line in axis.lines if len(line.get_ydata()) == 3]
    assert [list(line.get_ydata()) for line in dots] == [[2, 3, 4], [4, 5, 6]]
    assert dots[0].get_markersize() < none.get_markersize()
    assert axis.get_xlabel() == "Environment steps: 200"


def test_paper_numbers_are_labelled_points_and_never_averaged(tmp_path):
    curves(tmp_path / "data")
    quoted(tmp_path / "paper")
    fig = build(figure(tmp_path, BASE.replace('"data"', '["data", "paper"]')))
    (axis,) = fig.axes
    assert [text.get_text() for text in axis.texts] == ["paper"] and axis.texts[0].xy == (150, 2.5)
    (point,) = [line for line in axis.lines if list(line.get_xdata()) == [150]]
    assert list(point.get_ydata()) == [2.5]
    assert legend(fig) == ["none", "rnd"]  # the point carries its own label


def test_two_papers_may_report_the_same_method_at_the_same_step(tmp_path):
    rows = [
        {"arm": "rnd", "source": source, "step": 100, "return": value}
        for source, value in (("first", 2.0), ("second", 4.0), ("third", None))
    ]
    dataset(tmp_path / "data", rows, ["arm", "source", "step"])
    (axis,) = build(figure(tmp_path, BASE)).axes
    assert [text.xy for text in axis.texts] == [(100, 2), (100, 4)]
    assert [text.get_text() for text in axis.texts] == ["rnd", "rnd"]


def test_a_method_can_have_runs_and_a_paper_number(tmp_path):
    curves(tmp_path / "data")
    dataset(tmp_path / "paper", [{"arm": "rnd", "step": 100, "return": 9.0}], ["arm", "step"])
    fig = build(figure(tmp_path, BASE.replace('"data"', '["data", "paper"]')))
    assert list(lines(fig.axes[0], "rnd").get_ydata()) == [1, 3, 5]
    assert legend(fig) == ["none", "rnd"]


def test_panels_metrics_and_grid(tmp_path):
    rows = [
        {"env": env, "arm": "a", "step": step, "seed": "0", "return": float(step), "coverage": 0.5}
        for env in ("E1", "E2", "E3")
        for step in (0, 1)
    ]
    dataset(tmp_path / "data", rows, ["env", "arm", "step", "seed"])
    fig = build(figure(tmp_path, BASE + 'panel = "env"\ncolumns = 2'))
    assert [axis.get_title() for axis in fig.axes] == ["E1", "E2", "E3"]
    assert [axis.get_subplotspec().num1 for axis in fig.axes] == [0, 1, 2]
    fig = build(
        figure(
            tmp_path,
            BASE.replace('"return"', '["return", "coverage"]') + 'panel = "env"\ncolumns = 2',
        )
    )
    assert [axis.get_subplotspec().num1 for axis in fig.axes] == [
        0,
        1,
        2,
        4,
        5,
        6,
    ]  # coverage starts a new row
    assert [axis.get_ylabel() for axis in fig.axes[::3]] == ["Average return", "Cell coverage"]
    assert fig.axes[3].get_ylim() == (-0.04, 1.04)  # the unit is `fraction`


def test_styles_and_empty_methods_in_the_legend(tmp_path):
    curves(tmp_path / "data")
    (tmp_path / "style.toml").write_text(
        '[styles.rnd]\nlabel = "Shared"\ncolour = "#112233"\n'
        '[styles.elsewhere]\nlabel = "Not in this figure"\n'
    )
    fig = build(
        figure(
            tmp_path,
            BASE + '[styles.deir]\nlabel = "DEIR 0/3"\n'
            '[styles.rnd]\nlabel = "RND 3/3"\nline = [0, [4, 2, 1, 2]]\nmarker = "s"\n',
        )
    )
    assert legend(fig) == ["DEIR 0/3", "RND 3/3", "none"]
    rnd = lines(fig.axes[0], "RND 3/3")
    assert rnd.get_color() == "#112233" and rnd.get_marker() == "s"
    # matplotlib hides dash patterns behind a private attribute, so compare with a line that has the
    # same one
    assert rnd._unscaled_dash_pattern == (0, (4, 2, 1, 2))
    assert to_rgba(lines(fig.axes[0], "none").get_color()) != to_rgba("#112233")


def drawn_boxes(monkeypatch, path, artists):
    """Where the artists end up in the saved image. `savefig` moves things when it widens the page
    for the title, so boxes measured before or after it prove nothing. The last draw is the one that
    is saved."""
    fig = build(path)
    boxes = {}
    for name, artist in artists(fig).items():

        def draw_and_measure(
            renderer, *args, name=name, artist=artist, original=artist.draw, **kwargs
        ):
            original(renderer, *args, **kwargs)
            boxes[name] = artist.get_window_extent(renderer).frozen()

        monkeypatch.setattr(artist, "draw", draw_and_measure)
    monkeypatch.setattr(wmviz.figure, "build", lambda _: fig)
    draw(path)
    return boxes


@pytest.mark.parametrize("methods", [2, 9])
def test_title_legend_panel_titles_and_footer_do_not_overlap(tmp_path, monkeypatch, methods):
    rows = [
        row | {"env": env}
        for env in ("Rooms", "Keys")
        for row in curve_rows([f"method number {i}" for i in range(methods)])
    ]
    dataset(tmp_path / "data", rows, ["env", "arm", "step", "seed"])
    path = figure(
        tmp_path,
        BASE + 'panel = "env"\ntitle = "A title that is long enough to stand above the legend"\n'
        'footer = "First line.\\nSecond line."',
    )
    boxes = drawn_boxes(
        monkeypatch,
        path,
        lambda fig: {
            "title": fig.texts[0],
            "footer": fig.texts[1],
            "legend": fig.legends[0],
            "left": fig.axes[0].title,
            "right": fig.axes[1].title,
            "axis": fig.axes[0].xaxis.label,
        },
    )
    assert boxes["title"].y0 > boxes["legend"].y1
    assert boxes["legend"].y0 > max(boxes["left"].y1, boxes["right"].y1)
    assert boxes["left"].x1 < boxes["right"].x0
    assert boxes["axis"].y0 > boxes["footer"].y1


@pytest.mark.parametrize(
    "entry",
    [
        "xlim = [2, 1]",
        "ylim = [1]",
        "hlines = [nan]",
        "xlim = [1, inf]",
        'yscale = "log"\nhlines = [0]',
        'xscale = "log"\nxlim = [0, 10]',
        'yscale = "other"',
        "ylim = [false, 1]",
    ],
)
def test_bad_axes(tmp_path, entry):
    from wmviz.options import FigureError

    curves(tmp_path / "data")
    with pytest.raises(FigureError):
        build(figure(tmp_path, BASE + "[axes]\n" + entry))


@pytest.mark.parametrize("table", ["[axes]", "[[panels]]"])
@pytest.mark.parametrize("name", ["xscale", "yscale"])
def test_a_wrong_scale_names_the_allowed_values(tmp_path, table, name):
    from wmviz.options import FigureError

    curves(tmp_path / "data")
    message = f"option {table.strip('[]')}.{name} must be 'linear' or 'log', got 'other'"
    with pytest.raises(FigureError, match=message):
        build(figure(tmp_path, BASE + f'{table}\n{name} = "other"'))


def test_fraction_limits_and_clearing_inherited_fields(tmp_path):
    rows = [r | {"coverage": 0.4} for r in curve_rows()]
    dataset(tmp_path / "data", rows, ["arm", "step", "seed"])
    spec = BASE.replace('"return"', '"coverage"') + '[axes]\nyscale = "log"\nhlines = [5]\n'
    assert build(figure(tmp_path, spec)).axes[0].get_ylim()[1] > 5
    spec += "ylim = [0.1, 1]\n"
    assert build(figure(tmp_path, spec)).axes[0].get_ylim() == (0.1, 1)
    spec += '[[panels]]\nmetric = "coverage"\nyscale = "linear"\nylim = []\nhlines = []'
    (axis,) = build(figure(tmp_path, spec)).axes
    assert axis.get_ylim() == (-0.04, 1.04) and len(axis.lines) == 2


def test_single_step_label_and_slots(tmp_path):
    dataset(tmp_path / "data", curve_rows(steps=(200,)), ["arm", "step", "seed"])
    spec = BASE + '[axes]\nyscale = "log"\n'
    assert build(figure(tmp_path, spec + 'xlabel = "Time"')).axes[0].get_xlabel() == "Time: 200"
    assert build(figure(tmp_path, spec + 'xlabel = ""')).axes[0].get_xlabel() == ""


@pytest.mark.parametrize("entry", ['xscale = "log"', "xlim = [100, 300]"])
def test_single_step_with_numeric_axis_keeps_the_measured_x(tmp_path, entry):
    rows = curve_rows(methods=["a"], steps=(200,))
    dataset(tmp_path / "data", rows, ["arm", "step", "seed"])
    (axis,) = build(figure(tmp_path, BASE + "[axes]\n" + entry)).axes
    assert list(lines(axis, "a").get_xdata()) == [200]
    assert axis.get_xlabel() == "Environment steps"
    if entry.startswith("xscale"):
        assert axis.get_xscale() == "log"
        assert 0 < axis.get_xlim()[0] < 200 < axis.get_xlim()[1]
    else:
        assert axis.get_xscale() == "linear"
        assert axis.get_xlim() == (100, 300)


def test_panel_order_is_shared_and_metrics_keep_y_order(tmp_path):
    rows = [r | {"env": name, "coverage": 0.3} for name in "ABCD" for r in curve_rows()]
    dataset(tmp_path / "data", rows, ["env", "arm", "step", "seed"])
    spec = (
        BASE.replace('"return"', '["return", "coverage"]')
        + """
panel = "env"
[[panels]]
metric = "coverage"
ylabel = "Area"
[[panels]]
metric = "coverage"
value = "D"
[[panels]]
metric = "return"
value = "B"
[[panels]]
metric = "return"
value = "D"
"""
    )
    axes = build(figure(tmp_path, spec)).axes
    assert [a.get_ylabel() for a in axes] == ["Average return"] * 4 + ["Area"] * 4
    assert [a.get_title() for a in axes] == list("DBAC") * 2


def test_only_drawn_seeds_must_be_positive(tmp_path):
    from wmviz.dataset import DatasetError

    rows = [
        {"arm": "a", "step": step, "seed": str(i), "return": v}
        for step in (1, 2)
        for i, v in enumerate((-0.1, 3, 3, 3, 3))
    ]
    dataset(tmp_path / "data", rows, ["arm", "step", "seed"])
    log = 'band = "std"\n[axes]\nyscale = "log"'
    assert build(figure(tmp_path, BASE + log)).axes[0].get_ylim()[0] > 0
    with pytest.raises(DatasetError, match="seed 0"):
        build(figure(tmp_path, BASE + "seeds = true\n" + log))


def test_numeric_selectors_after_filtering_and_duplicates(tmp_path):
    from wmviz.dataset import DatasetError
    from wmviz.options import FigureError

    rows = [r | {"rollout": i} for i in (1, 2, 3) for r in curve_rows()]
    dataset(tmp_path / "data", rows, ["rollout", "arm", "step", "seed"])
    spec = BASE + 'panel = "rollout"\n[[panels]]\nvalue = 2.0\n'
    assert [a.get_title() for a in build(figure(tmp_path, spec)).axes] == ["2", "1", "3"]
    with pytest.raises(DatasetError, match="2"):
        build(figure(tmp_path, spec + "[where]\nrollout = 1"))
    with pytest.raises(FigureError):
        build(figure(tmp_path, spec + '[[panels]]\nmetric = "return"\nvalue = 2'))


def test_local_legend_skips_quotes_and_fits_long_names(tmp_path, monkeypatch):
    rows = [r | {"env": name} for name in "AB" for r in curve_rows(steps=(1, 1000000))]
    dataset(tmp_path / "data", rows, ["env", "arm", "step", "seed"])
    quoted(tmp_path / "paper", constants={"env": "C"})
    spec = BASE.replace('"data"', '["data", "paper"]')
    path = figure(
        tmp_path,
        spec + 'panel = "env"\nlegend = "panel"\ntitle = "Title"\nfooter = "Footer"\n'
        '[axes]\nxlabel = "Number of environment steps since the start of training"\n'
        '[styles.rnd]\nlabel = "A method name that needs to wrap onto another line"',
    )
    fig = build(path)
    assert not fig.legends and fig.axes[-1].get_legend() is None
    assert fig.axes[-1].texts[0].get_text() == "paper"
    boxes = drawn_boxes(
        monkeypatch,
        path,
        lambda fig: {
            "legend": fig.axes[0].get_legend(),
            "neighbor": fig.axes[1].get_legend(),
            "plot": fig.axes[0],
            "title": fig.texts[0],
            "footer": fig.texts[1],
            "label": fig.axes[0].xaxis.label,
            "other_label": fig.axes[1].xaxis.label,
            "offset": fig.axes[0].xaxis.get_offset_text(),
        },
    )
    for name in ("plot", "title", "neighbor"):
        assert not boxes["legend"].overlaps(boxes[name])
    assert boxes["offset"].width > 0
    for name in ("offset", "other_label", "footer"):
        assert not boxes["label"].overlaps(boxes[name])


@pytest.mark.parametrize("limits", ["", "ylim = [0.1, 10]"])
def test_log_band_reaches_the_floor_only_at_the_low_step(tmp_path, limits):
    rows = [
        {"arm": "a", "step": step, "seed": str(i), "return": value}
        for step, values in enumerate(((3, 4, 5), (1, 1, 10), (3, 4, 5)))
        for i, value in enumerate(values)
    ]
    dataset(tmp_path / "data", rows, ["arm", "step", "seed"])
    spec = BASE + 'band = "std"\n[axes]\nyscale = "log"\n' + limits
    (axis,) = build(figure(tmp_path, spec)).axes
    edge = axis.collections[0].get_paths()[0].vertices
    floor = axis.get_ylim()[0]
    assert min(edge[:, 1]) == floor > 0
    assert set(edge[edge[:, 1] == floor, 0]) == {1}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ('[axes]\nyscale = "log"\nhlines = [0]', "return: hlines must be positive"),
        ('panel = "env"\n[axes]\nyscale = "log"\nhlines = [0]', "return, panel A: hlines"),
        ('panel = "env"\n[axes]\nxscale = "log"', "return, panel A, none at x 0: log axis"),
        ('[[panels]]\nmetric = "return"\n' * 2, "panels: repeated target return"),
    ],
)
def test_errors_name_the_metric_and_the_panel(tmp_path, spec, message):
    curves(tmp_path / "data", constants={"env": "A"})
    with pytest.raises(ValueError, match=re.escape(message)):
        build(figure(tmp_path, BASE + spec))


def test_panel_legends_and_bare_panel_titles_share_one_weight(tmp_path):
    curves(tmp_path / "data", constants={"env": "A"})
    quoted(tmp_path / "paper", constants={"env": "B"})  # no measurements, so no legend
    spec = BASE.replace('"data"', '["data", "paper"]') + 'panel = "env"\nlegend = "panel"'
    measured, paper = build(figure(tmp_path, spec)).axes
    assert paper.get_legend() is None and paper.get_title() == "B"
    assert measured.get_legend().get_title().get_fontweight() == "bold"
    assert paper.title.get_fontweight() == "bold"

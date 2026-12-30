"""Map figures, read back from the matplotlib artists."""

import re

import numpy as np
import pytest

from dataset_files import cells, dataset, figure, map_rows, maps
from wmviz.dataset import DatasetError
from wmviz.figure import build
from wmviz.kinds.maps import _positions, _short
from wmviz.options import FigureError

BASE = 'kind = "maps"\ndata = "data"\nvalue = "visits"\nrow = "arm"\n'


def tiles(fig):
    """`method step` -> axes of a map."""
    return {
        axis.get_label(): axis for axis in fig.axes if axis.images and axis.get_label() != "maze"
    }


def values(axis):
    return axis.images[0].get_array()  # (H, W), masked where blank


def test_cells_show_the_mean_over_seeds_and_blank_ones_are_masked(tmp_path):
    maps(tmp_path / "data")
    shown = tiles(build(figure(tmp_path, BASE)))
    assert list(shown) == ["none 100", "none 200", "rnd 100", "rnd 300"]
    image = values(shown["none 100"])
    assert image.shape == (3, 7)
    assert image[:, 0].tolist() == [1.5, 2.5, 3.5]  # (1 + 2) / 2 + y
    assert image.mask[:, 2:].all() and not image.mask[:, :2].any()  # zero visits are blank
    assert values(shown["rnd 300"]).mask[0, 3]  # a wall
    assert shown["none 100"].texts[0].get_text() == "100 steps"


def test_outlines_follow_rooms_and_doors(tmp_path):
    maps(tmp_path / "data")
    axis = next(iter(tiles(build(figure(tmp_path, BASE))).values()))
    (outline,) = axis.collections
    sides = {tuple(map(tuple, path.vertices.tolist())) for path in outline.get_paths()}
    assert len(sides) == 11 + 11 + 4  # two 3x3 rooms without the door side, one door
    assert {
        ((2.5, 0.5), (2.5, 1.5)),
        ((3.5, 0.5), (3.5, 1.5)),
        ((2.5, 0.5), (3.5, 0.5)),
    } <= sides  # the door
    assert ((0.5, 0.5), (0.5, 1.5)) not in sides  # two floor cells of a room
    marks = {line.get_marker(): (line.get_xdata()[0], line.get_ydata()[0]) for line in axis.lines}
    assert marks == {"^": (0, 0), "s": (6, 1)}


@pytest.mark.parametrize("scale", ["shared", "row"])
def test_colour_scales(tmp_path, scale):
    maps(tmp_path / "data")
    fig = build(figure(tmp_path, BASE + f'scale = "{scale}"'))
    limits = {name: axis.images[0].get_clim() for name, axis in tiles(fig).items()}
    top = {"none": 7.0 if scale == "row" else 10.5, "rnd": 10.5}  # 3.5 * step / 100
    assert limits == {name: (0, top[name.split()[0]]) for name in limits}
    bars = [axis for axis in fig.axes if axis.get_label().endswith("scale") or axis.get_ylabel()]
    assert len(bars) == (1 if scale == "shared" else 2)


def test_step_lists_per_method(tmp_path):
    maps(tmp_path / "data")
    shown = tiles(build(figure(tmp_path, BASE + "[steps]\nrnd = [300]")))
    assert list(shown) == ["none 100", "none 200", "rnd 300"]
    with pytest.raises(DatasetError, match="no arm is typo"):
        build(figure(tmp_path, BASE + "[steps]\ntypo = [300]"))


def test_a_method_without_rows_gets_empty_maps(tmp_path):
    maps(tmp_path / "data")
    fig = build(
        figure(tmp_path, BASE + '[styles.none]\n[styles.deir]\nlabel = "DEIR 0/3"\n[styles.rnd]')
    )
    shown = tiles(fig)
    empty = [axis for name, axis in shown.items() if name.startswith("deir")]
    assert len(empty) == 3 and all(values(axis).mask.all() and axis.collections for axis in empty)
    labels = [axis.texts[0].get_text() for axis in fig.axes if axis.get_label().endswith("label")]
    assert labels == ["none", "DEIR 0/3", "rnd"]


def test_only_empty_values_draw_outlines_without_a_scale(tmp_path):
    rows = [row | {"visits": 0.0} for row in map_rows()]
    dataset(tmp_path / "data", rows, ["arm", "step", "x", "y", "seed"], cells())
    fig = build(figure(tmp_path, BASE))
    assert all(values(axis).mask.all() for axis in tiles(fig).values())
    assert len(fig.axes) == 2 + 4  # labels and maps, no colour bar


def test_an_arrow_keeps_time_order_and_never_overlaps():
    steps = {"rnd": [160, 2500, 9800], "bebold": [259, 1700, 2800, 4600]}
    places = _positions(steps, arrow=True)
    ordered = sorted(places, key=lambda key: key[1])
    assert [places[key] for key in ordered] == sorted(places.values()) and len(
        set(places.values())
    ) == 7
    for name, row in steps.items():
        assert min(np.diff([places[name, step] for step in row])) >= 1
    shared = _positions({"a": [1, 2], "b": [1, 2]}, arrow=True)
    assert shared["a", 2] == shared["b", 2] == 1


def test_nothing_overlaps_with_arrow_maze_and_notes(tmp_path):
    maps(tmp_path / "data")
    fig = build(
        figure(
            tmp_path,
            BASE + 'arrow = true\nmaze = true\n[[notes]]\nrow = "rnd"\nstep = 300\n'
            'text = "A remark that is longer than one line of the map"\n',
        )
    )
    fig.draw_without_rendering()
    boxes = [
        axis.get_window_extent() for axis in fig.axes if not axis.get_label().startswith("arrow")
    ]
    texts = [text.get_window_extent() for axis in fig.axes for text in axis.texts]
    for group in (boxes, texts):
        for i, box in enumerate(group):
            assert not any(box.overlaps(other) for other in group[:i])
    (arrow,) = [axis for axis in fig.axes if axis.get_label() == "arrow 0"]
    assert [text.get_text() for text in arrow.texts] == [
        "100",
        "200",
        "100",
        "300",
        "Environment\nsteps",
    ]
    note = tiles(fig)["rnd 300"].texts[0]
    area = tiles(fig)["rnd 300"].get_window_extent()
    box = note.get_window_extent()
    assert area.x0 <= box.x0 and box.x1 <= area.x1 and area.y0 <= box.y0
    assert box.y1 <= tiles(fig)["rnd 300"].images[0].get_window_extent().y0


def test_the_cells_key_tells_mazes_apart(tmp_path):
    def two(rows):
        """The rows for layout a, and those of the left room for layout b."""
        return [
            row | {"layout": name} for name in "ab" for row in rows if name == "a" or row["x"] < 3
        ]

    dataset(
        tmp_path / "data",
        two(map_rows()),
        ["arm", "step", "x", "y", "seed", "layout"],
        two(cells()),
        ["layout", "x", "y"],
    )
    with pytest.raises(DatasetError, match="2 mazes"):
        build(figure(tmp_path, BASE))
    fig = build(figure(tmp_path, BASE + '[where]\nlayout = "b"'))
    assert values(next(iter(tiles(fig).values()))).shape == (3, 3)


def test_a_filter_drops_the_maze_of_a_stacked_dataset_with_its_rows(tmp_path):
    left = [cell for cell in cells() if cell["x"] < 3]
    for name, maze in (("a", cells()), ("b", left)):
        rows = [row | {"layout": name} for row in map_rows() if name == "a" or row["x"] < 3]
        dataset(
            tmp_path / name, rows, ["arm", "step", "x", "y", "seed"], maze
        )  # `cells` has no layout column
    path = figure(tmp_path, BASE.replace('"data"', '["a", "b"]') + '[where]\nlayout = "b"')
    assert values(next(iter(tiles(build(path)).values()))).shape == (3, 3)


def test_other_columns_of_cells_do_not_split_the_maze(tmp_path):
    rooms = [cell | {"room": "left" if cell["x"] < 3 else "right"} for cell in cells()]
    dataset(tmp_path / "data", map_rows(), ["arm", "step", "x", "y", "seed"], rooms)
    assert values(next(iter(tiles(build(figure(tmp_path, BASE))).values()))).shape == (3, 7)


def test_values_outside_the_maze_and_notes_without_a_map_are_errors(tmp_path):
    maps(tmp_path / "data")
    with pytest.raises(DatasetError, match="no map for arm none at step 300"):
        build(figure(tmp_path, BASE + 'notes = [{ row = "none", step = 300, text = "x" }]'))
    rows = [*map_rows(), {"arm": "none", "step": 100, "x": 3, "y": 0, "seed": "0", "visits": 1.0}]
    dataset(tmp_path / "data", rows, ["arm", "step", "x", "y", "seed"], cells())
    with pytest.raises(DatasetError, match="x 3, y 0"):
        build(figure(tmp_path, BASE))


def test_step_labels_tell_steps_apart():
    assert [_short(step, {"a": [step]}) for step in (0, 30, 160000, 999999, 2.5e6, 1e9)] == [
        "0",
        "30",
        "160K",
        "1M",
        "2.5M",
        "1B",
    ]
    close = {"a": [1000000, 1004000]}
    assert [_short(step, close) for step in close["a"]] == ["1M", "1.004M"]


def test_column_scales_pool_only_selected_cells_and_keep_gaps(tmp_path):
    rows = [
        r | {"visits": -20 if r["arm"] == "rnd" and r["step"] == 100 else r["visits"]}
        for r in map_rows()
    ]
    dataset(tmp_path / "data", rows, ["arm", "step", "x", "y", "seed"], cells())
    spec = BASE + 'scale = "column"\narrow = true\nmaze = true\n[styles."100"]\n'
    spec += '[[columns]]\nvalue = 100.0\nlabel = "Start"\n'
    fig = build(figure(tmp_path, spec))
    shown = tiles(fig)
    first, second = shown["none 100"], shown["rnd 100"]
    assert first.images[0].norm is second.images[0].norm
    assert first.images[0].get_clim() == (-20, 3.5)
    assert first.get_position().x0 == second.get_position().x0
    assert shown["none 200"].get_position().x1 < shown["rnd 300"].get_position().x0
    assert len(shown) == 7
    filtered = build(figure(tmp_path, spec + "[steps]\nrnd = [300]"))
    assert tiles(filtered)["none 100"].images[0].get_clim() == (0, 3.5)


def test_blank_column_has_no_bar_and_new_labels_fit(tmp_path):
    rows = [r | {"visits": 0.0 if r["step"] == 200 else r["visits"]} for r in map_rows()]
    dataset(tmp_path / "data", rows, ["arm", "step", "x", "y", "seed"], cells())
    spec = (
        BASE
        + """
scale = "column"
arrow = true
maze = true
[[notes]]
row = "rnd"
step = 300
text = "A note below the last map that takes two lines"
[[columns]]
value = 100
label = "The first measurement after training"
bar = "Number of visits in each cell before the first update"
[[columns]]
value = 200
bar = "Blank"
"""
    )
    fig = build(figure(tmp_path, spec))
    fig.draw_without_rendering()
    bars = [a for a in fig.axes if a.get_xlabel()]
    assert len(bars) == 2 and "Blank" not in [a.get_xlabel() for a in bars]
    assert bars[0].get_xlim() == (0, 3.5) and bars[1].get_xlim() == (0, 10.5)
    texts = [t for a in fig.axes for t in a.texts]
    texts += [t for a in bars for t in [a.xaxis.label, *a.get_xticklabels()]]
    boxes = [t.get_window_extent() for t in texts]
    for i, box in enumerate(boxes):
        assert not any(box.overlaps(other) for other in boxes[:i])
    assert bars[0].get_position().y1 < tiles(fig)["rnd 300"].get_position().y0


def test_text_placeholder_beside_numeric_steps(tmp_path):
    maps(tmp_path / "data")
    spec = BASE + '[styles.future]\n[steps]\nfuture = ["pending"]'
    shown = tiles(build(figure(tmp_path, spec)))
    assert list(shown) == ["future pending", "none 100", "none 200", "rnd 100", "rnd 300"]
    assert values(shown["future pending"]).mask.all()
    assert shown["rnd 300"].images[0].get_clim() == (0, 10.5)


@pytest.mark.parametrize(
    ("row", "steps", "message"),
    [
        ("future", '["pending", 100]', "mixes text and numbers: ['pending', 100]"),
        ("rnd", "[100, 300, 100.0]", "lists step 100.0 twice"),
        ("future", "[100, 100]", "lists step 100 twice"),
        ("rnd", "[]", "is an empty list, leave the row out to show all"),
    ],
)
def test_a_wrong_steps_list_names_its_row(tmp_path, row, steps, message):
    maps(tmp_path / "data")
    spec = BASE + f"[styles.future]\n[steps]\n{row} = {steps}"
    with pytest.raises(FigureError, match=re.escape(f"steps: {row} {message}")):
        build(figure(tmp_path, spec))


@pytest.mark.parametrize("layout", ["", "arrow = true\n", 'scale = "column"\n'])
def test_methods_without_rows_may_differ_in_text_and_numbers(tmp_path, layout):
    maps(tmp_path / "data")
    spec = BASE + layout + '[styles.a]\n[styles.b]\n[steps]\na = ["pending"]\nb = [5]'
    assert {"a pending", "b 5"} <= tiles(build(figure(tmp_path, spec))).keys()


def test_a_method_without_rows_may_list_numbers_beside_a_text_column(tmp_path):
    rows = [{"arm": "a", "phase": "early", "x": 0, "y": 0, "visits": 1}]
    dataset(tmp_path / "data", rows, ["arm", "phase", "x", "y"], cells())
    spec = BASE + 'column = "phase"\n[styles.future]\n[steps]\nfuture = [100]'
    assert list(tiles(build(figure(tmp_path, spec)))) == ["future 100", "a early"]


def test_row_scale_skips_a_method_without_steps(tmp_path):
    rows = [{"arm": "a", "step": None, "x": 1, "y": 1, "visits": None}]
    dataset(tmp_path / "data", rows, ["arm", "x", "y"], cells())
    spec = BASE + 'scale = "row"\n[styles.future]\n[steps]\nfuture = [100]'
    fig = build(figure(tmp_path, spec))
    assert list(tiles(fig)) == ["future 100"]
    assert [a.get_label() for a in fig.axes] == ["future label", "future 100", "a label"]

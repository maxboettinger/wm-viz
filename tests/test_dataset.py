"""wmviz/dataset.py: reading, stacking, filtering and the statistics over seeds."""

import json

import pytest

from dataset_files import cells, curves, dataset, map_rows, maps, quoted
from wmviz.dataset import DatasetError, Row, load, stack


def test_reduce_gives_mean_and_band_over_seeds(tmp_path):
    table = load(curves(tmp_path / "data"))
    points = table.reduce(("arm", "step"), "return")
    assert len(points) == 6
    point = points["rnd", 100]  # seeds 0, 1, 2 have 2, 3, 4
    assert (point.mean, point.low, point.high) == (3, 2, 4) and point.seeds == {
        "0": 2,
        "1": 3,
        "2": 4,
    }
    spread = table.reduce(("arm", "step"), "return", "std")["rnd", 100]
    assert spread.high - 3 == pytest.approx((2 / 3) ** 0.5) == 3 - spread.low


def test_missing_values_and_mean_rows_do_not_count(tmp_path):
    rows = [
        {"arm": "a", "step": 0, "seed": seed, "return": value}
        for seed, value in (("0", 1.0), ("1", None), ("2", 3.0), ("mean", 99.0))
    ]
    point = load(dataset(tmp_path / "data", rows, ["arm", "step", "seed"])).reduce(
        ("step",), "return"
    )[(0,)]
    assert point.mean == 2 and list(point.seeds) == ["0", "2"]


def test_reduce_refuses_to_average_anything_but_seeds(tmp_path):
    table = load(curves(tmp_path / "data"))
    with pytest.raises(DatasetError, match=r"more than one row for step 0.*seed 0"):
        table.reduce(("step",), "return")  # would mix the two methods
    paper = load(quoted(tmp_path / "paper"))
    with pytest.raises(DatasetError, match="more than one row"):
        stack([paper, paper]).reduce(("arm", "step"), "return")
    with pytest.raises(DatasetError, match="arm is text"):
        table.reduce(("step",), "arm")


def test_where_filters_rows(tmp_path):
    table = load(maps(tmp_path / "maps"))
    assert {row["step"] for row in table.where({"step": [100, 300]}).rows} == {100, 300}
    left = table.where({"arm": "none", "x": [0, 1]}).rows
    assert {row["arm"] for row in left} == {"none"} and {row["x"] for row in left} == {0, 1}


def test_large_integers_stay_exact(tmp_path):
    rows = [{"arm": "a", "step": 2**53 + i, "seed": "0", "return": 1.0} for i in range(2)]
    folder = dataset(tmp_path / "data", rows, ["arm", "step", "seed"])
    header = folder / "datapackage.json"
    header.write_text(header.read_text().replace('"type": "number"', '"type": "integer"', 1))
    assert load(folder).distinct("step") == [2**53, 2**53 + 1]


def test_the_data_must_say_which_maze_a_row_belongs_to(tmp_path):
    layouts = [cell | {"layout": name} for name in "ab" for cell in cells()]
    with pytest.raises(DatasetError, match=r"datapackage.json:\d+: .*layout"):
        load(
            dataset(
                tmp_path / "data",
                map_rows(),
                ["arm", "step", "x", "y", "seed"],
                layouts,
                ["layout", "x", "y"],
            )
        )


def test_stacking_keeps_datasets_without_the_filtered_column(tmp_path):
    both = stack(
        [load(curves(tmp_path / "a", constants={"split": "dev"})), load(quoted(tmp_path / "b"))]
    )
    assert len(both.where({"split": "dev"}).rows) == 19
    assert len(both.with_seeds(True).rows) == 18
    assert [row["arm"] for row in both.with_seeds(False).rows] == ["paper"]


def test_reader_accepts_what_spreadsheets_and_people_write(tmp_path):
    folder = curves(tmp_path / "data")
    lines = (folder / "metrics.csv").read_text().splitlines()
    swapped = [",".join([cells[3], *cells[:3]]) for cells in (line.split(",") for line in lines)]
    (folder / "metrics.csv").write_bytes(b"\xef\xbb\xbf" + "\r\n".join([*swapped, "", ""]).encode())
    header = json.loads((folder / "datapackage.json").read_text())
    header["resources"].append({"name": "attempts", "path": "attempts.json"})
    (folder / "datapackage.json").write_text(json.dumps(header))
    assert load(folder).reduce(("arm", "step"), "return")["rnd", 100].mean == 3


@pytest.mark.parametrize(
    "constants, word",
    [
        ({"arm": "x"}, "also a column"),
        ({"x": "far"}, "must be a number"),
        ({"env": None}, "finite"),
        ({"env": True}, "finite"),
    ],
)
def test_constants_are_checked(tmp_path, constants, word):
    with pytest.raises(DatasetError, match=rf"datapackage.json:\d+: .*{word}"):
        load(curves(tmp_path / "data", constants=constants))


def test_labels_fall_back_to_name_and_unit(tmp_path):
    columns = load(maps(tmp_path / "maps")).columns
    assert (
        columns["step"].label == "Environment steps"
        and columns["visits"].label == "visits (visits)"
    )


def test_a_row_without_a_maze_is_an_error(tmp_path):
    rows = [row | {"layout": "a"} for row in map_rows()]
    rows[4]["layout"] = "old"  # line 6 of the file, after the header
    layouts = [cell | {"layout": "a"} for cell in cells()]
    folder = dataset(
        tmp_path / "data",
        rows,
        ["arm", "step", "x", "y", "seed", "layout"],
        layouts,
        ["layout", "x", "y"],
    )
    with pytest.raises(DatasetError, match=r"metrics.csv:6: .*layout old"):
        load(folder)


def test_values_checks_names_before_reading_rows_and_streams_results(tmp_path):
    from dataclasses import replace

    class CountedRows(list[Row]):
        reads = 0

        def __iter__(self):
            for row in super().__iter__():
                self.reads += 1
                yield row

    original = load(curves(tmp_path / "data"))
    rows = CountedRows(original.rows)
    table = replace(original, rows=rows)
    with pytest.raises(DatasetError, match="unknown"):
        next(table.values(("arm", "step"), "unknown"))
    assert rows.reads == 0
    assert next(table.values(("arm", "step"), "return")) == (("none", 0), rows[0])
    assert rows.reads == 1

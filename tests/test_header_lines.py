"""An error in `datapackage.json` names the line of the entry that is wrong."""

import pytest

from wmviz.dataset import DatasetError, load

HEADER = """{
 "format_version": 1,
 "constants": {
  "env": "Rooms"
 },
 "resources": [
  {
   "name": "metrics",
   "path": "metrics.csv",
   "schema": {
    "fields": [
     {"name": "step",
      "type": "number",
      "unit": "steps"}
    ],
    "primaryKey": ["step"]
   }
  }
 ]
}
"""


def failure(tmp_path, old, new):
    assert HEADER.count(old) == 1
    (tmp_path / "datapackage.json").write_text(HEADER.replace(old, new), encoding="utf-8")
    (tmp_path / "metrics.csv").write_text("step\n1\n")
    with pytest.raises(DatasetError) as error:
        load(tmp_path)
    return str(error.value).removeprefix(str(tmp_path / "datapackage.json") + ":")


@pytest.mark.parametrize(
    "old, new, line",
    [
        ('"format_version": 1', '"format_version": 2', 2),
        ('"env": "Rooms"', '"env": null', 4),
        ('"path": "metrics.csv"', '"path": "/metrics.csv"', 9),
        ('"type": "number"', '"type": "boolean"', 13),
        ('"unit": "steps"', '"unit": 3', 12),  # reported at the field's name
        ('"primaryKey": ["step"]', '"primaryKey": ["other"]', 16),
        ('"primaryKey": ["step"]', '"other": 1', 10),  # absent: where the object starts
        ('"fields": [', '"fields": [ 3,', 11),
        (' "resources": [', ' "resources": [ 3,', 6),
    ],
)
def test_the_line_of_the_wrong_entry(tmp_path, old, new, line):
    assert failure(tmp_path, old, new).startswith(f"{line}: ")


@pytest.mark.parametrize(
    "old, new, line",
    [
        # the same key further in, in an object that comes first
        (
            '{\n "format_version": 1,',
            '{\n "provenance": {"format_version": 1},\n "format_version": 2,',
            3,
        ),
        # a text that reads like the key
        ('{"name": "step",', '{"title": "name",\n      "name": 3,', 13),
        # a repeated key: the last one counts
        ('"type": "number",', '"type": "number",\n      "type": "boolean",', 14),
        # a key that JSON may write as it is or escaped
        ('"env": "Rooms"', '"épisode": null', 4),
    ],
)
def test_the_line_is_that_of_the_entry_and_of_no_look_alike(tmp_path, old, new, line):
    assert failure(tmp_path, old, new).startswith(f"{line}: ")


@pytest.mark.parametrize(
    "text, message",
    [
        ('{\n "format_version": 1\n "name": "a"\n}', "3: "),
        ("\n\n[1]", "1: expected an object"),
    ],
)
def test_text_that_is_no_header(tmp_path, text, message):
    (tmp_path / "datapackage.json").write_text(text)
    with pytest.raises(DatasetError, match=rf"datapackage.json:{message}"):
        load(tmp_path)

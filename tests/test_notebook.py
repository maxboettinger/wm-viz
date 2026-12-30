"""examples/demo.ipynb runs from its own folder, as Jupyter runs it, and a failing call stops it."""

import importlib.util
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # the kernel writes its images here
    return nbformat.read(EXAMPLES / "demo.ipynb", as_version=4)


def execute(notebook):
    NotebookClient(
        notebook,
        timeout=600,
        resources={"metadata": {"path": str(EXAMPLES)}},
        # As on Windows: a child's output reaches a cell only if the cell prints it through Python.
        extra_arguments=["--IPKernelApp.capture_fd_output=False"],
    ).execute()


def code_cells(notebook):
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


def printed(notebook, part):
    """The text under the cells whose source holds `part`."""
    cells = [cell for cell in code_cells(notebook) if part in cell.source]
    return "".join(output.get("text", "") for cell in cells for output in cell.outputs)


def test_every_cell_of_the_demo_runs(tmp_path, notebook):
    stored = [cell.outputs or cell.execution_count for cell in code_cells(notebook)]
    assert not any(stored), "the notebook is committed without outputs"
    execute(notebook)
    written = {path.name for path in tmp_path.glob("wmviz-demo-*/*.png")}
    rendered = {"still.png"} if importlib.util.find_spec("bpy") else set()
    previews = {"episode.png", "part.png", "stops.png"}
    assert written == {"panels.png", "arrow.png"} | previews | rendered
    assert '"dataset": "curves"' in printed(notebook, '"check"')
    assert "doorkey6x6/ep000009" in printed(notebook, '"list"')
    assert "# wall  D door" in printed(notebook, '"show", ref, "--png"')


def test_a_failing_wmviz_call_stops_the_notebook(notebook):
    broken = nbformat.v4.new_code_cell('wmviz("check", "no-such-folder")')
    notebook.cells = [code_cells(notebook)[0], broken]  # the first cell defines `wmviz`
    with pytest.raises(CellExecutionError, match="CalledProcessError"):
        execute(notebook)

"""Each image in README.md and the pages under docs/ comes with the command that makes it, and that
command works. Pixels are not compared, because fonts differ between machines."""

import posixpath
import re
import shlex
from pathlib import Path, PurePosixPath

import pytest
from PIL import Image
from typer.testing import CliRunner

from wmviz.cli import app

ROOT = Path(__file__).parent.parent
PAGES = ("README.md", "docs/format.md", "docs/preview.md")


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def blocks(text, language):
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.MULTILINE | re.DOTALL)


def images():
    """Each image of each page, relative to the repository, with the commands that name it."""
    for page in PAGES:
        text = read(page)
        lines = [line for block in blocks(text, "bash") for line in block.splitlines()]
        commands = [shlex.split(line, comments=True) for line in lines if line.startswith("wmviz ")]
        for link in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text):
            image = posixpath.normpath(PurePosixPath(page).parent / link)
            found = [c for c in commands if image in c]
            slow = [pytest.mark.slow] if any("render" in c for c in found) else []
            yield pytest.param(image, found, id=f"{page}:{image}", marks=slow)


IMAGES = list(images())


def test_every_page_shows_images():
    assert {param.id.split(":")[0] for param in IMAGES} == set(PAGES)


@pytest.mark.parametrize(("image", "commands"), IMAGES)
def test_the_command_beside_an_image_makes_it(tmp_path, monkeypatch, image, commands):
    assert (ROOT / image).is_file()
    assert len(commands) == 1, f"the page needs one command that writes {image}"
    out = tmp_path / Path(image).name
    args = [str(out) if arg == image else arg for arg in commands[0][1:]]
    if "render" in args:
        pytest.importorskip("bpy")
    monkeypatch.chdir(ROOT)  # the commands are written for the repository root
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    with Image.open(out) as written:
        written.verify()


def test_figure_files_on_the_pages_are_the_example_files():
    shown = [
        found
        for page in PAGES
        for found in re.findall(
            r"\]\((?:\.\./)?(examples/[\w-]+\.toml)\):\n\n```toml\n(.*?)^```",
            read(page),
            re.MULTILINE | re.DOTALL,
        )
    ]
    assert shown
    for name, text in shown:
        assert text == read(name), name

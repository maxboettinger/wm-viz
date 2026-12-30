"""Turns a figure file into an image: read it, load its datasets, let the kind draw, add title and
footer."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.figure import Figure

from .dataset import DatasetError, load, stack
from .kinds import KINDS
from .options import FigureError, Options, StyleEntry, StyleFile, parse
from .style import Style, wrap


def _toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise FigureError(f"{path}: {error}") from None


def _shared_styles(path: Path) -> dict[str, StyleEntry]:
    entries = _toml(path) if path.exists() else {}
    try:
        return parse(StyleFile, entries).styles
    except FigureError as error:
        raise FigureError(f"{path}: {error}") from None


def build(path: Path) -> Figure:
    """The matplotlib figure that a figure file describes."""
    entries = _toml(path)
    name = entries.get("kind")
    if not isinstance(name, str) or name not in KINDS:
        raise FigureError(f"{path}: kind {name!r} is not one of {', '.join(KINDS)}")
    kind = KINDS[name]
    options: Options = parse(kind.Options, entries)
    folders = [options.data] if isinstance(options.data, str) else options.data
    table = stack([load(path.parent / folder) for folder in folders]).where(options.where)
    if not table.rows:
        raise DatasetError("where leaves no rows")
    figure: Figure = kind.draw(
        table, options, Style(options.styles, _shared_styles(path.parent / "style.toml"))
    )
    _frame(figure, options.title, options.footer)
    return figure


def _frame(figure: Figure, title: str | None, footer: str | None) -> None:
    """Title and footer sit outside the figure, so they never touch what the kind drew.
    `save` widens the page."""
    width, height = figure.get_size_inches()
    for text, size, y, align, weight in (
        (title, 13, 1 + 0.08 / height, "bottom", "bold"),
        (footer, 9, -0.08 / height, "top", "normal"),
    ):
        if text:
            figure.text(
                0.5,
                y,
                wrap(text, max(width, 4), size),
                size=size,
                weight=weight,
                ha="center",
                va=align,
            )


def check_suffix(out: Path) -> None:
    """The suffix of a saved image sets its format, so matplotlib must know it."""
    if out.suffix[1:].lower() not in FigureCanvasBase.get_supported_filetypes():
        raise FigureError(
            f"cannot write {out.suffix or 'a file without a suffix'}, use .png, .pdf or .svg"
        )


def draw(path: Path, out: Path | None = None) -> Path:
    """Write the figure to `out`, or beside the figure file as a PNG.
    The suffix of `out` sets the format."""
    out = out or path.with_suffix(".png")
    check_suffix(out)
    figure = build(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.08)
    return out

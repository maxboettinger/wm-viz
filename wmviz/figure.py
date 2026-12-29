"""Turns a figure file into an image: read it, load its datasets, let the kind draw, add title and footer."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.figure import Figure

from .dataset import DatasetError, load, stack
from .kinds import KINDS
from .options import FigureError, StyleEntry, parse
from .style import Style, wrap


def _toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise FigureError(f"{path}: {error}") from None


def _shared_styles(path: Path) -> dict[str, StyleEntry]:
    entries = _toml(path) if path.exists() else {}
    if entries.keys() - {"styles"}:
        raise FigureError(f"{path}: only [styles.<method>] tables belong here")
    return {name: parse(StyleEntry, entry, f"styles.{name}") for name, entry in entries.get("styles", {}).items()}


def build(path: Path) -> Figure:
    """The matplotlib figure that a figure file describes."""
    entries = _toml(path)
    kind = KINDS.get(entries.get("kind"))
    if kind is None:
        raise FigureError(f"{path}: kind {entries.get('kind')!r} is not one of {', '.join(KINDS)}")
    options = parse(kind.Options, entries)
    folders = [options.data] if isinstance(options.data, str) else options.data
    table = stack([load(path.parent / folder) for folder in folders]).where(options.where)
    if not table.rows:
        raise DatasetError("where leaves no rows")
    figure = kind.draw(table, options, Style(options.styles, _shared_styles(path.parent / "style.toml")))
    _frame(figure, options.title, options.footer)
    return figure


def _frame(figure: Figure, title: str | None, footer: str | None) -> None:
    """Title and footer sit outside the figure, so they never touch what the kind drew. `save` widens the page."""
    width, height = figure.get_size_inches()
    for text, size, y, align, weight in ((title, 13, 1 + 0.08 / height, "bottom", "bold"),
                                         (footer, 9, -0.08 / height, "top", "normal")):
        if text:
            figure.text(0.5, y, wrap(text, max(width, 4), size), size=size, weight=weight, ha="center", va=align)


def draw(path: Path, out: Path | None = None) -> Path:
    """Write the figure to `out`, or beside the figure file as a PNG. The suffix of `out` sets the format."""
    out = out or path.with_suffix(".png")
    if out.suffix[1:].lower() not in FigureCanvasBase.get_supported_filetypes():
        raise FigureError(f"cannot write {out.suffix or 'a file without a suffix'}, use .png, .pdf or .svg")
    figure = build(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.08)
    return out

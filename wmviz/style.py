"""How a method looks in every figure: label, colour, line and marker."""

from __future__ import annotations

import textwrap
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from matplotlib.lines import Line2D

from .options import FigureError, StyleEntry

# Okabe and Ito's colours, which people with colour blindness can tell apart
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
LINES = ("-", "--", ":", "-.")  # the next one when the palette repeats


@dataclass(frozen=True)
class Look:
    label: str
    colour: str
    line: Any
    marker: str | None

    @property
    def edge(self) -> str:
        """A white rim separates filled markers from lines.
        Markers such as `x` consist of their edge only."""
        return "white" if self.marker in (None, *Line2D.filled_markers) else self.colour

    def line2d(self) -> Line2D:
        """A line without data, for a legend entry."""
        return Line2D(
            [],
            [],
            color=self.colour,
            ls=self.line,
            marker=self.marker,
            lw=2,
            mec=self.edge,
            label=self.label,
        )


class Style:
    """`own` are the styles of the figure file, `shared` those of the `style.toml` beside it."""

    def __init__(self, own: dict[str, StyleEntry], shared: dict[str, StyleEntry]) -> None:
        self._own, self._shared = own, shared

    def looks(self, methods: Iterable[Any]) -> dict[str, Look]:
        """One look per method, keyed by its text.
        Methods of the figure file come first, with or without data."""
        names = list(dict.fromkeys([*self._own, *map(str, methods)]))
        entries = {name: self._entry(name) for name in names}
        used = {entry["colour"] for entry in entries.values()}
        free = [colour for colour in PALETTE if colour not in used] or PALETTE
        plain = sorted(name for name in names if entries[name]["colour"] is None)
        looks = {}
        for name, entry in entries.items():
            colour, line = entry["colour"], "-"
            if colour is None:
                turn, place = divmod(plain.index(name), len(free))
                colour, line = free[place], LINES[turn % len(LINES)]
            looks[name] = Look(
                entry["label"] or name, colour, _line(entry["line"]) or line, entry["marker"]
            )
            try:
                looks[name].line2d()
            except (ValueError, TypeError) as error:
                raise FigureError(f"[styles.{name}]: {error}") from None
        return looks

    def _entry(self, name: str) -> dict[str, Any]:
        own, shared = self._own.get(name, StyleEntry()), self._shared.get(name, StyleEntry())
        return {
            key: value if value is not None else getattr(shared, key)
            for key, value in vars(own).items()
        }


def wrap(text: str, width: float, size: float) -> str:
    """Break text of `size` points into lines of `width` inches. A letter is about 0.56 em wide."""
    letters = max(4, int(width * 72 / (size * 0.56)))
    return "\n".join(
        part for line in text.splitlines() for part in textwrap.wrap(line, letters) or [""]
    )


def _line(value: str | list[Any] | None) -> str | tuple[Any, ...] | None:
    """`[offset, [on, off]]` as the tuples that matplotlib wants."""
    if isinstance(value, list):
        return tuple(tuple(part) if isinstance(part, list) else part for part in value)
    return value

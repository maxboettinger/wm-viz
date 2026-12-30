"""The kinds of figures. Each is a module with `Options` and `draw(table, options, style) -> Figure`."""

from types import ModuleType

from . import curves, maps

KINDS: dict[str, ModuleType] = {"curves": curves, "maps": maps}

"""The kinds of figures. Each is a module with `Options` and `draw(table, options, style) -> Figure`."""
from . import curves, maps

KINDS = {"curves": curves, "maps": maps}

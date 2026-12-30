"""The line of an entry in a JSON text. `json.loads` keeps no positions, so an error walks the text again."""
from __future__ import annotations

import json
from typing import Any, Iterator


def line_of(text: str, root: Any, node: dict[str, Any], key: str) -> int:
    """The line of `key` in `node`, or of the start of `node` without that key.
    `root` is `json.loads(text)` and `node` is one of the objects in it."""
    todo: list[tuple[Any, list[str | int]]] = []
    value, way = root, []
    while value is not node:                        # the way from the root to `node`
        if isinstance(value, dict | list):
            items = value.items() if isinstance(value, dict) else enumerate(value)
            todo += [(child, [*way, step]) for step, child in items]
        value, way = todo.pop()
    at = _after(text, 0)
    for step in way:                                # of two equal keys the last counts, as in `json.loads`
        at = [value for name, _, value in _members(text, at) if name == step][-1]
    found = [start for name, start, _ in _members(text, at) if name == key]
    return text.count("\n", 0, found[-1] if found else at) + 1


def _members(text: str, at: int) -> Iterator[tuple[str | int, int, int]]:
    """Each member of the object or array at `at`: its name or index, where it starts and where its value does."""
    decode = json.JSONDecoder().raw_decode          # reads one value and returns where it ends
    named = text[at] == "{"
    at, index = _after(text, at + 1), 0
    while text[at] not in "}]":
        start, name = at, index
        if named:
            name, at = decode(text, at)
            at = _after(text, _after(text, at) + 1)             # past the colon
        yield name, start, at
        at = _after(text, decode(text, at)[1])
        if text[at] == ",":
            at = _after(text, at + 1)
        index += 1


def _after(text: str, at: int) -> int:
    """The next position from `at` that is not JSON white space."""
    while at < len(text) and text[at] in " \t\n\r":
        at += 1
    return at

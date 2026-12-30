"""Writes small synthetic dataset folders with the standard library, the way an experiment would."""

import csv
import json

UNITS = {
    "step": "steps",
    "rollout": "rollouts",
    "x": "cells",
    "y": "cells",
    "return": "points",
    "coverage": "fraction",
    "coverage_min": "fraction",
    "coverage_max": "fraction",
    "success": "fraction",
    "visits": "visits",
}
TITLES = {"step": "Environment steps", "return": "Average return", "coverage": "Cell coverage"}
ROOMS = ["S..#...", "...+..G", "...#..."]  # two rooms joined by one door
KINDS = {"S": "start", "G": "goal", "+": "door", ".": "floor"}


def field(name, values):
    if all(isinstance(v, str) for v in values):
        return {"name": name, "type": "string"}
    return {"name": name, "type": "number", "unit": UNITS[name]} | (
        {"title": TITLES[name]} if name in TITLES else {}
    )


def resource(folder, name, rows, key):
    with (folder / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = [field(column, [row[column] for row in rows]) for column in rows[0]]
    return {"name": name, "path": f"{name}.csv", "schema": {"fields": fields, "primaryKey": key}}


def dataset(folder, rows, key, cells=None, cells_key=("x", "y"), **header):
    """`rows` as `metrics.csv`, `cells` as `cells.csv`, and the header with one entry per line."""
    folder.mkdir(parents=True, exist_ok=True)
    resources = [resource(folder, "metrics", rows, key)]
    if cells:
        resources.append(resource(folder, "cells", cells, list(cells_key)))
    package = {"format_version": 1, "name": folder.name, **header, "resources": resources}
    (folder / "datapackage.json").write_text(json.dumps(package, indent=1))
    return folder


def curve_rows(methods=("none", "rnd"), steps=(0, 100, 200), seeds=("0", "1", "2")):
    """Return of seed s at step t is `t/100 * (method index + 1) + s`, plus the writer's own mean
    rows."""
    rows = []
    for number, arm in enumerate(methods, start=1):
        for step in steps:
            values = [step / 100 * number + int(seed) for seed in seeds]
            rows += [
                {"arm": arm, "step": step, "seed": s, "return": v}
                for s, v in zip(seeds, values, strict=False)
            ]
            rows.append(
                {"arm": arm, "step": step, "seed": "mean", "return": sum(values) / len(values)}
            )
    return rows


def curves(folder, **header):
    return dataset(folder, curve_rows(), ["arm", "step", "seed"], **header)


def quoted(folder, **header):
    """One number typed in from a paper: no seed column."""
    return dataset(
        folder, [{"arm": "paper", "step": 150, "return": 2.5}], ["arm", "step"], **header
    )


def cells():
    return [
        {"x": x, "y": y, "kind": KINDS[mark]}
        for y, line in enumerate(ROOMS)
        for x, mark in enumerate(line)
        if mark != "#"
    ]


def map_rows(steps=None):
    """Two seeds.
    A cell is visited while `x <= reach`, so every map has empty cells on its right."""
    rows = []
    for arm, listed in (steps or {"none": (100, 200), "rnd": (100, 300)}).items():
        for step in listed:
            for cell in cells():
                for seed in ("0", "1"):
                    visits = (
                        (1 + int(seed) + cell["y"]) * step / 100 if cell["x"] <= step // 100 else 0
                    )
                    rows.append(
                        {
                            "arm": arm,
                            "step": step,
                            "x": cell["x"],
                            "y": cell["y"],
                            "seed": seed,
                            "visits": float(visits),
                        }
                    )
    return rows


def maps(folder, **header):
    return dataset(folder, map_rows(), ["arm", "step", "x", "y", "seed"], cells(), **header)


def figure(folder, text, name="figure.toml"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)
    return folder / name

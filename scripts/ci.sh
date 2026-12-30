#!/usr/bin/env bash
# The one list of checks. GitHub CI runs this file, and so does `maxapp ship`.
#   scripts/ci.sh           the package without Blender, the Blender tests skip themselves
#   scripts/ci.sh blender   Python 3.13 with the `blender` extra: a missing bpy or a skipped test fails
set -euo pipefail
cd "$(dirname "$0")/.."

extra=()
case "${1:-}" in
    "") ;;
    blender)
        extra=(--extra blender)
        export WMVIZ_REQUIRE_BPY=1 # read by tests/conftest.py
        ;;
    *)
        echo "usage: scripts/ci.sh [blender]" >&2
        exit 2
        ;;
esac

# --isolated: a fresh environment with what this run asks for. The project's .venv may hold bpy from
# an earlier sync, and it stays as it is.
run() { uv run --isolated --locked ${extra[@]+"${extra[@]}"} "$@"; }
run ruff check .
run ruff format --check .
run ty check
run pytest -rs

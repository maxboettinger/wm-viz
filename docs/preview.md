# Reading the previews of an episode

`show` draws the layout top-down. Each cell shows how many times the
agent stood on it: digits for 1–9, `*` for ten or more. `S` and `E` mark
where the episode started and ended, `D`/`K`/`G` are doors, keys and the
goal, `#` walls, `~` lava, `.` is unvisited floor.

The header line above the map is the index row for that episode: phase,
actor, reset seed, global step range, length, return, success, cells and
coverage, the step of the first key / door / goal event, rooms entered
(MultiRoom only) and the layout hash. These values cover the full episode.

Run the commands on this page from the repository root.

The PNG preview (`--png`) draws the path in time order, from dark early
actions to yellow late actions. A white circle marks the start when it
differs from the end. A dark triangle points along the final heading.
Doors are outlined when open and filled when closed. Doors and keys show
their final state, and a badge beside the triangle shows what the agent
carries. The PNG crops space outside the maze and keeps one empty cell
of margin where available. Its pixel width stays fixed for the layout,
so the maze grows to fill it.

```bash
wmviz --logs tests/fixtures show doorkey6x6/ep000004 --png docs/images/preview-doorkey.png
```

![The path runs from the start through the open door to the goal, where the agent looks down](images/preview-doorkey.png)

Use `--steps START:END` to select an inclusive range in both maps.
Pose 0 is reset. Pose N is the state after N actions. The bounds default
to reset and the final pose, and values outside the episode are clamped.
For example, `--steps 38:94` shows 56 actions, `--steps :94` begins at
reset, and `--steps 94:94` shows a single pose. Reversed or malformed
bounds exit 2 before writing a file.

The ASCII map counts poses within the range and keeps the reset layout
as a reference. The PNG shows the heading, doors and keys at END.
Trail colours follow action time inside the range. If the agent stops
before END, the last visible move may have an earlier colour than yellow.

```bash
wmviz --logs tests/fixtures show doorkey6x6/ep000004 --steps :105 --png docs/images/preview-steps.png
```

![The path of the first 105 actions, with the door closed and a key beside the agent](images/preview-steps.png)

Add `--dwell` to `--png` to see where the agent stayed. A stop counts
consecutive actions in the same cell, including turns and failed moves.
Each ring represents that cell's longest uninterrupted stop in the
selected range. Stops of 1 to 3 actions get no ring. Ring widths mark
4 to 11, 12 to 23, 24 to 47, and 48 or more actions. The preview names
the longest stop and its cell even when the stop is too short for a ring.

```bash
wmviz --logs tests/fixtures show multiroom-n4s5/ep000012 --dwell --png docs/images/preview-dwell.png
```

![A MultiRoom maze with rings of different widths around the cells of the first room](images/preview-dwell.png)

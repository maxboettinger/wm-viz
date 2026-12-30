"""Trail and heatmap overlays (spec §4). Trail = one cylinder per moved step (colour = time via
Object.color); heatmap = floor-tile Object.color keyframed from cumulative visit counts."""

from __future__ import annotations

import math

import bpy

from .aggregate import cumulative_visit_counts
from .animate import AnimConfig, step_frame
from .scene.base import (
    keyframe_hidden_alone,
    make_object_color_material,
    new_collection,
    set_interpolation,
)
from .scene.minigrid import SceneObjects, cell_center
from .trace.reader import Episode

_VIRIDIS = [(0.27, 0.0, 0.33), (0.13, 0.57, 0.55), (0.99, 0.9, 0.14)]
_HEAT = [(0.0, 0.0, 0.0), (0.85, 0.1, 0.05), (1.0, 0.9, 0.2)]


def _ramp(stops: list[tuple[float, float, float]], u: float) -> tuple[float, ...]:
    u = min(max(float(u), 0.0), 1.0) * (len(stops) - 1)
    i = min(int(u), len(stops) - 2)
    f = u - i
    a, b = stops[i], stops[i + 1]
    return (*(round(a[k] + (b[k] - a[k]) * f, 4) for k in range(3)), 1.0)


def time_color(u: float) -> tuple[float, ...]:
    return _ramp(_VIRIDIS, u)


def heat_color(u: float) -> tuple[float, ...]:
    return _ramp(_HEAT, u)


def _segment_mesh(radius: float, material: bpy.types.Material) -> bpy.types.Mesh:
    """A cylinder of length 1 to copy. A bpy.ops call per segment would update the whole scene
    each time."""
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=1.0, vertices=12)
    obj = bpy.context.active_object
    mesh = obj.data
    bpy.data.objects.remove(obj)
    mesh.materials.append(material)
    return mesh


def add_trail(
    sc: SceneObjects, ep: Episode, cfg: AnimConfig, radius: float = 0.06, z: float = 0.12
) -> list[bpy.types.Object]:
    col = new_collection("Trail")
    mesh = _segment_mesh(radius, make_object_color_material("Trail"))
    segs = []
    T = max(ep.length, 1)
    for t in range(1, ep.length + 1):
        p0, p1 = ep.agent_pos[t - 1], ep.agent_pos[t]
        if tuple(p0) == tuple(p1):
            continue
        a = cell_center(int(p0[0]), int(p0[1]), z)
        b = cell_center(int(p1[0]), int(p1[1]), z)
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z)
        # a cylinder's axis is local Z; rotation (π/2, 0, yaw) maps Z → (sin yaw, -cos yaw, 0)
        yaw = math.atan2(dx, -dy)
        # Segments of one edge lie in the same place. With a shared mesh Blender shows another one.
        seg = bpy.data.objects.new(f"Trail_{t:05d}", mesh.copy())
        seg.location = mid
        seg.rotation_euler = (math.pi / 2, 0.0, yaw)
        seg.scale = (1.0, 1.0, length)
        col.objects.link(seg)
        seg.color = time_color(t / T)
        keyframe_hidden_alone(seg, 1, True)
        f = step_frame(t, cfg)
        if f > 1:
            keyframe_hidden_alone(seg, f - 1, True)
        keyframe_hidden_alone(seg, f, False)
        segs.append(seg)
    bpy.data.meshes.remove(mesh)
    bpy.context.view_layer.update()  # objects made through bpy.data have no matrix_world before
    sc.collections["Trail"] = col
    return segs


def add_heatmap(sc: SceneObjects, ep: Episode, cfg: AnimConfig) -> None:
    W, H = ep.layout.width, ep.layout.height
    cum = cumulative_visit_counts(ep.agent_pos, W, H)
    peak = max(int(cum[-1].max()), 1)
    for cell, tile in sc.floor.items():
        series = cum[:, cell[0], cell[1]]
        prev = -1
        for t, c in enumerate(series.tolist()):
            if c == prev:
                continue
            tile.color = heat_color(c / peak)
            tile.keyframe_insert("color", frame=step_frame(t, cfg))
            prev = c
        set_interpolation(tile, True, data_path="color")

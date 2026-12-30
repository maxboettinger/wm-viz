"""Blender primitives shared by the MiniGrid scene builder, overlays and renderer.

Carried over from blender-dream's scene.py: world-space brick walls, noise floor,
warm sun + flat sky, AgX. bpy 5.0 gotchas: Action.fcurves is gone (use fcurves()),
noise/ramp sockets are called "Factor".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import bpy

RGBA = tuple[float, float, float, float]

ENGINES = {"eevee": "BLENDER_EEVEE", "cycles": "CYCLES"}


@dataclass
class Style:
    wall_color1: RGBA = (0.55, 0.35, 0.25, 1)
    wall_color2: RGBA = (0.45, 0.25, 0.18, 1)
    mortar: RGBA = (0.75, 0.72, 0.68, 1)
    brick_scale: float = 1.2  # bricks are ~0.2 units tall at cell size 1
    floor_dark: RGBA = (0.15, 0.15, 0.17, 1)
    floor_light: RGBA = (0.35, 0.34, 0.32, 1)
    goal_color: RGBA = (1.0, 0.45, 0.1, 1)
    goal_strength: float = 8.0
    lava_color: RGBA = (0.95, 0.4, 0.1, 1)
    agent_color: RGBA = (0.9, 0.15, 0.15, 1)
    wall_height: float = 1.0
    door_thickness: float = 0.08
    sun_energy: float = 3.0
    sun_rotation_deg: tuple[float, float, float] = (40.0, 0.0, 30.0)
    sky: RGBA = (0.35, 0.55, 0.9, 1)


# ── Scene / animation plumbing ────────────────────────────────────────────────


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.view_settings.view_transform = "AgX"
    s.render.fps = 24
    s.frame_start = 1
    s.frame_set(1)
    return s


def fcurves(obj: bpy.types.Object) -> list[bpy.types.FCurve]:
    """All F-curves animating `obj` (bpy 5 slotted actions; Action.fcurves is gone)."""
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return []
    act = ad.action
    slot = ad.action_slot or act.slots[0]
    return list(act.layers[0].strips[0].channelbag(slot).fcurves)


def set_interpolation(obj: bpy.types.Object, discrete: bool, data_path: str | None = None) -> None:
    for fc in fcurves(obj):
        if data_path is not None and fc.data_path != data_path:
            continue
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT" if discrete else "BEZIER"
            kp.easing = "EASE_IN_OUT"


def set_linear(obj: bpy.types.Object) -> None:
    for fc in fcurves(obj):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def keyframe_hidden(obj: bpy.types.Object, frame: int, hidden: bool) -> None:
    """`keyframe_hidden_alone` for `obj` and all its descendants (Blender does not propagate
    hide_* through parenting). Finding them searches all objects of the scene."""
    for o in (obj, *obj.children_recursive):
        keyframe_hidden_alone(o, frame, hidden)


def keyframe_hidden_alone(obj: bpy.types.Object, frame: int, hidden: bool) -> None:
    """Keyframe render+viewport visibility of `obj` at `frame` (booleans hold until the next
    key)."""
    obj.hide_render = hidden
    obj.hide_viewport = hidden
    obj.keyframe_insert("hide_render", frame=frame)
    obj.keyframe_insert("hide_viewport", frame=frame)


def new_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_only(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)


def new_mesh_object(
    name: str,
    mesh: bpy.types.Mesh,
    center: Sequence[float],
    collection: bpy.types.Collection,
    scale: Sequence[float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    """Made through bpy.data: a bpy.ops call updates the whole scene, which makes a loop over
    cells quadratic. `matrix_world` is therefore stale until the next `view_layer.update()`."""
    obj = bpy.data.objects.new(name, mesh)
    obj.location = tuple(center)
    obj.scale = tuple(scale)
    collection.objects.link(obj)
    return obj


def _new_mesh(
    name: str,
    verts: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    material: bpy.types.Material | None,
) -> bpy.types.Mesh:
    """Adding a material searches all objects. A loop over cells copies one mesh instead, and the
    copy has the material."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    if material is not None:
        mesh.materials.append(material)
    return mesh


def box_mesh(material: bpy.types.Material | None) -> bpy.types.Mesh:
    """A unit cube."""
    verts = list(product((-0.5, 0.5), repeat=3))
    faces = [(0, 1, 3, 2), (2, 3, 7, 6), (6, 7, 5, 4), (4, 5, 1, 0), (2, 6, 4, 0), (7, 3, 1, 5)]
    return _new_mesh("Box", verts, faces, material)


def plane_mesh(size: float, material: bpy.types.Material | None) -> bpy.types.Mesh:
    h = size / 2
    verts = [(-h, -h, 0.0), (h, -h, 0.0), (-h, h, 0.0), (h, h, 0.0)]
    return _new_mesh("Plane", verts, [(0, 1, 3, 2)], material)


def new_box(
    name: str,
    center: Sequence[float],
    dims: Sequence[float],
    material: bpy.types.Material | None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    return new_mesh_object(name, box_mesh(material), center, collection, scale=dims)


def new_plane(
    name: str,
    center: Sequence[float],
    size: float,
    material: bpy.types.Material | None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    return new_mesh_object(name, plane_mesh(size, material), center, collection)


# ── Materials ─────────────────────────────────────────────────────────────────


def _new_material(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree]:
    mat = bpy.data.materials.new(name)  # bpy 5 creates the node tree (use_nodes is deprecated)
    return mat, mat.node_tree


def make_wall_material(style: Style) -> bpy.types.Material:
    mat, tree = _new_material("Wall")
    bsdf = tree.nodes["Principled BSDF"]
    # World-space position drives the brick pattern so scale is independent of object scale.
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    along = tree.nodes.new("ShaderNodeMath")
    along.operation = "ADD"
    tree.links.new(sep.outputs["X"], along.inputs[0])
    tree.links.new(sep.outputs["Y"], along.inputs[1])
    vec = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(along.outputs["Value"], vec.inputs["X"])
    tree.links.new(sep.outputs["Z"], vec.inputs["Y"])
    brick = tree.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Color1"].default_value = style.wall_color1
    brick.inputs["Color2"].default_value = style.wall_color2
    brick.inputs["Mortar"].default_value = style.mortar
    brick.inputs["Scale"].default_value = style.brick_scale
    brick.inputs["Mortar Size"].default_value = 0.02
    tree.links.new(vec.outputs["Vector"], brick.inputs["Vector"])
    tree.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    tree.links.new(geo.outputs["Position"], noise.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.3
    tree.links.new(noise.outputs["Factor"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.9
    return mat


def make_floor_material(style: Style) -> bpy.types.Material:
    """Noise/ramp base; emission = Object Info Color so a heatmap can keyframe obj.color.
    Tiles are created with color (0,0,0,1), i.e. no emission until the overlay sets it."""
    mat, tree = _new_material("Floor")
    bsdf = tree.nodes["Principled BSDF"]
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = style.floor_dark
    ramp.color_ramp.elements[1].color = style.floor_light
    tree.links.new(noise.outputs["Factor"], ramp.inputs["Factor"])
    tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    info = tree.nodes.new("ShaderNodeObjectInfo")
    tree.links.new(info.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.5
    return mat


def make_goal_material(style: Style) -> bpy.types.Material:
    mat, tree = _new_material("Goal")
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = style.goal_color
    emit.inputs["Strength"].default_value = style.goal_strength
    tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_color_material(name: str, rgba: RGBA, emission: float = 0.0) -> bpy.types.Material:
    """Flat-colour material, idempotent by name: a repeat call returns the existing one
    unchanged."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat, tree = _new_material(name)
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.5
    if emission > 0:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def make_object_color_material(name: str) -> bpy.types.Material:
    """Base colour and emission both read Object Info → Color (trail segments, markers)."""
    mat, tree = _new_material(name)
    bsdf = tree.nodes["Principled BSDF"]
    info = tree.nodes.new("ShaderNodeObjectInfo")
    tree.links.new(info.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(info.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.4
    return mat


# ── Lighting, render settings, files ─────────────────────────────────────────


def add_lighting(style: Style) -> None:
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 10))
    sun = bpy.context.active_object
    sun.name = "Sun"
    sun.data.energy = style.sun_energy
    sun.data.color = (1.0, 0.9, 0.75)
    sun.rotation_euler = tuple(math.radians(d) for d in style.sun_rotation_deg)
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = style.sky
    bg.inputs["Strength"].default_value = 1.0


def configure_render(engine: str, samples: int, res: tuple[int, int], fps: int) -> None:
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}, got {engine!r}")
    s = bpy.context.scene
    s.render.engine = ENGINES[engine]
    if engine == "cycles":
        s.cycles.samples = samples
        s.cycles.use_denoising = True
    else:
        s.eevee.taa_render_samples = samples
    s.render.resolution_x, s.render.resolution_y = int(res[0]), int(res[1])
    s.render.resolution_percentage = 100
    s.render.fps = fps
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.film_transparent = False


def save_blend(path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    return path


def load_assets(library: Path | None, names: Sequence[str]) -> dict[str, bpy.types.Object]:
    """The objects called `names` that `library` (.blend) holds, not linked into the scene yet."""
    if library is None:
        return {}
    with bpy.data.libraries.load(str(library), link=False) as (src, dst):
        found = [n for n in names if n in src.objects]
        dst.objects = list(found)
    return dict(zip(found, dst.objects, strict=True))


def _copy_object(obj: bpy.types.Object) -> bpy.types.Object:
    copy = obj.copy()
    # Object.copy() shares the action, and keyframes of one copy would move all of them
    if copy.animation_data is not None and copy.animation_data.action is not None:
        copy.animation_data.action = copy.animation_data.action.copy()
    return copy


def asset_or(
    assets: dict[str, bpy.types.Object],
    name: str,
    collection: bpy.types.Collection,
    fallback: Callable[[], bpy.types.Object],
) -> tuple[bpy.types.Object, bool]:
    """Object `name` of `load_assets` if present there, linked into `collection`, else `fallback()`,
    which links its object itself. The first call uses the loaded object, later calls a copy.
    Returns (object, from_library), because only the caller knows where the origin of a procedural
    object is. Runs per cell, so nothing here may search all objects, as `users_collection` does."""
    asset = assets.get(name)
    if asset is None:
        return fallback(), False
    obj = _copy_object(asset) if asset.users else asset
    collection.objects.link(obj)
    return obj, True

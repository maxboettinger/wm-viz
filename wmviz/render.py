"""Render pipeline (spec §4): load → build_scene → animate → cameras → overlays → frames → post →
mp4. One episode per call; the scene is factory-reset first. Existing frames are skipped so an
interrupted render resumes, but only frames of the same episode and settings:
`<out stem>_frames/render.json` holds their fingerprint, and frames without a matching one are
deleted first."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import sys
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import imageio.v2 as iio
import imageio.v3 as iio3
import numpy as np
from imageio_ffmpeg import count_frames_and_secs

from .compose import hstack, hud, pip, split
from .trace.reader import Episode, IndexRow

if TYPE_CHECKING:
    import bpy

    from .animate import AnimConfig
    from .scene.minigrid import SceneObjects

# `.animate` (and everything under `.scene`) imports bpy at module level; import it lazily so
# RenderConfig, hud_lines, compose_frame and write_mp4 stay usable without Blender (mpl backend).

PREVIEW_RES = (960, 540)
PREVIEW_FPS_PER_STEP = 3

# The names in `cameras.PRESETS` and `scene.base.ENGINES`, which cannot be imported without bpy.
CAMERAS = ("topdown", "follow", "fpv", "orbit", "iso")
ENGINES = ("eevee", "cycles")
DREAM_LAYOUTS = ("pip", "split")

# Raise this revision when code changes the pixels produced by the Blender renderer.
_RENDERER_REVISION = 1

_FRAME_FILE = re.compile(r"f\d{5,}(\.tmp)?\.png")  # what `render_frames` writes


@dataclass
class RenderConfig:
    out: Path
    engine: str = "eevee"
    samples: int = 64
    res: tuple[int, int] = (1920, 1080)
    fps: int = 24
    frames_per_step: int = 6
    discrete: bool = False
    preview: bool = False
    cameras: tuple[str, ...] = ("topdown",)
    trail: bool = False
    heatmap: bool = False
    hud: bool = False
    still: int | None = None
    save_blend: Path | None = None
    no_render: bool = False
    assets: Path | None = None
    dream_layout: str = "pip"

    def __post_init__(self) -> None:
        """A value that cannot work raises ValueError here, before a scene is built for it."""
        for name in ("frames_per_step", "fps", "samples"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        for name, value, known in (
            ("engine", self.engine, ENGINES),
            ("dream_layout", self.dream_layout, DREAM_LAYOUTS),
        ):
            if value not in known:
                raise ValueError(f"{name} must be one of {', '.join(known)}, got {value!r}")
        for c in self.cameras:
            if c not in CAMERAS:
                got = ",".join(self.cameras)
                raise ValueError(f"camera must be one of {', '.join(CAMERAS)}, got {c!r} in {got}")
        if self.assets is not None and not Path(self.assets).is_file():
            raise ValueError(f"assets: no such file: {self.assets}")

    @property
    def anim(self) -> AnimConfig:
        from .animate import AnimConfig

        return AnimConfig(
            frames_per_step=PREVIEW_FPS_PER_STEP if self.preview else self.frames_per_step,
            discrete=self.discrete,
        )

    @property
    def resolution(self) -> tuple[int, int]:
        return PREVIEW_RES if self.preview else tuple(self.res)

    def frames_root(self) -> Path:
        out = Path(self.out)
        return out.parent / f"{out.stem}_frames"

    def frames_dir(self, camera: str) -> Path:
        return self.frames_root() / camera

    def fingerprint(self, ep: Episode) -> dict[str, Any]:
        """Everything that changes a rendered PNG (JSON round-trip safe); the key of frame
        resume. The episode counts by content, so a copied trace still matches."""
        a = self.anim
        return {
            "renderer_revision": _RENDERER_REVISION,
            "episode": hashlib.sha256(ep.path.read_bytes()).hexdigest(),
            "resolution": list(self.resolution),
            "engine": self.engine,
            "samples": int(self.samples),
            "frames_per_step": a.frames_per_step,
            "discrete": bool(a.discrete),
            "cameras": list(self.cameras),
            "trail": bool(self.trail),
            "heatmap": bool(self.heatmap),
            "assets": None if self.assets is None else _file_state(Path(self.assets)),
        }


def _file_state(path: Path) -> list[str | int]:
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def prepare_frames_root(cfg: RenderConfig, ep: Episode) -> Path:
    """Create `<out stem>_frames/` stamped with the fingerprint (render.json). Without a matching
    stamp the frames in it are of another episode or other settings and are deleted. Only files
    that `render_frames` writes are deleted, because the folder may hold files of the user."""
    root = cfg.frames_root()
    stamp = root / "render.json"
    fp = cfg.fingerprint(ep)
    try:
        if json.loads(stamp.read_text()) == fp:
            return root
    except (FileNotFoundError, ValueError):
        pass  # no stamp, or one cut off by a kill
    for camera in CAMERAS:
        for frame in (root / camera).glob("f*.png"):
            if _FRAME_FILE.fullmatch(frame.name):
                frame.unlink()
    root.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(fp, indent=1, sort_keys=True))
    return root


def build(ep: Episode, cfg: RenderConfig) -> tuple[SceneObjects, dict[str, bpy.types.Object], int]:
    """Reset Blender, build and animate the scene, add every camera.
    Returns (scene objects, cameras, last frame)."""
    from .animate import animate
    from .cameras import add_camera
    from .overlays import add_heatmap, add_trail
    from .scene.base import configure_render, reset_scene
    from .scene.minigrid import build_scene

    reset_scene()
    sc = build_scene(ep.layout, assets=cfg.assets)
    last = animate(sc, ep, cfg.anim)
    if cfg.trail:
        add_trail(sc, ep, cfg.anim)
    if cfg.heatmap:
        add_heatmap(sc, ep, cfg.anim)
    cams = {name: add_camera(name, ep.layout, ep, cfg.anim) for name in cfg.cameras}
    configure_render(cfg.engine, cfg.samples, cfg.resolution, cfg.fps)
    return sc, cams, last


def render_frames(cam: bpy.types.Object, frames: Sequence[int], out_dir: Path) -> list[Path]:
    import bpy

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.camera = cam
    paths = []
    for f in frames:
        path = out_dir / f"f{int(f):05d}.png"
        if not (path.exists() and path.stat().st_size > 0):  # a 0-byte file is a killed write
            tmp = path.with_name(path.stem + ".tmp.png")  # never leave a truncated final PNG
            scene.frame_set(int(f))
            scene.render.filepath = str(tmp)
            bpy.ops.render.render(write_still=True)
            os.replace(tmp, path)
        paths.append(path)
    return paths


def hud_lines(ep: Episode, row: IndexRow, t: int) -> list[str]:
    ret = float(ep.rewards[:t].sum()) if t > 0 else 0.0
    return [
        f"{ep.meta.get('run_name', '')}/ep{row.episode_id:06d}   {row.phase} · {row.actor}",
        f"step {t}/{ep.length}   return {ret:.2f}",
    ]


def dream_panels(ep: Episode, t: int) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """(real obs, model view, dreaming?) for state t of a dream episode; model view is None past the
    stored frames. Model view = posterior reconstruction while t < dream_start, imagined frame from
    then on."""
    if ep.dream is None or ep.obs is None:
        return None, None, False
    ds = int(ep.dream["dream_start"])
    real = ep.obs[min(t, len(ep.obs) - 1)]
    recon = ep.dream.get("recon_frames")
    if t < ds:
        model = recon[t] if recon is not None and t < len(recon) else None
        return real, model, False
    i = t - ds
    frames = ep.dream["dream_frames"]
    return real, (frames[i] if i < len(frames) else None), True


def compose_frame(
    images: Sequence[np.ndarray], ep: Episode, row: IndexRow, t: int, cfg: RenderConfig
) -> np.ndarray:
    """Side-by-side cameras → dream-vs-reality panels (dream episodes only; white frame while the
    model still tracks the real episode, black once it dreams) → HUD."""
    img = images[0] if len(images) == 1 else hstack(images, gap=6)
    real, model, dreaming = dream_panels(ep, t)
    if real is not None:  # a dream episode with observations
        colour = (0, 0, 0) if dreaming else (255, 255, 255)
        if cfg.dream_layout == "split":
            img = split(img, model if model is not None else real, divider=colour)
        else:
            insets = [(real, "real obs")] + (
                [(model, "dream" if dreaming else "recon")] if model is not None else []
            )
            img = pip(img, insets, corner="tr", frac=0.25, border=colour)
    if cfg.hud:
        img = hud(img, hud_lines(ep, row, t))
    return img


def write_mp4(frames: Iterable[np.ndarray], path: Path, fps: int) -> Path:
    """Encode `frames` and move the video to `path` once it is complete, so an earlier video stays
    on a failure. ffmpeg reports most failures only on stderr, so the written file is checked: it
    must hold every frame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # its own folder: no clash with a file of the user, and the video gets the usual permissions
    with TemporaryDirectory(prefix=f".{path.stem}.", dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        n = 0
        w = iio.get_writer(str(tmp), fps=fps, codec="libx264", quality=8, macro_block_size=None)
        try:
            for fr in frames:
                w.append_data(np.ascontiguousarray(fr[:, :, :3]))
                n += 1
        finally:
            w.close()
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg wrote no video for {path}")
        try:
            written, _ = count_frames_and_secs(str(tmp))
        except RuntimeError as e:
            raise RuntimeError(f"ffmpeg wrote a broken video for {path}") from e
        if written != n:
            raise RuntimeError(f"ffmpeg wrote {written} of {n} frames for {path}")
        os.replace(tmp, path)
    return path


def _render_all(
    ep: Episode,
    row: IndexRow,
    cfg: RenderConfig,
    cams: dict[str, bpy.types.Object],
    frames: Sequence[int],
) -> dict[str, list[Path]]:
    """Render every requested frame of every camera to disk (resumable), before any compositing."""
    prepare_frames_root(cfg, ep)
    return {name: render_frames(cam, frames, cfg.frames_dir(name)) for name, cam in cams.items()}


def _compose_from_disk(
    per_cam: dict[str, list[Path]],
    ep: Episode,
    row: IndexRow,
    cfg: RenderConfig,
    frames: Sequence[int],
) -> Iterator[np.ndarray]:
    """Lazily composite one frame at a time from already-rendered per-camera PNGs on disk, so a
    caller consuming this generator never holds more than one composited frame in memory."""
    from .animate import frame_step

    for i, f in enumerate(frames):
        imgs = [iio3.imread(per_cam[name][i]) for name in cfg.cameras]
        yield compose_frame(imgs, ep, row, frame_step(f, cfg.anim), cfg)


def _composited(
    ep: Episode,
    row: IndexRow,
    cfg: RenderConfig,
    cams: dict[str, bpy.types.Object],
    frames: Sequence[int],
) -> Iterator[np.ndarray]:
    per_cam = _render_all(ep, row, cfg, cams, frames)
    return _compose_from_disk(per_cam, ep, row, cfg, frames)


def _still_frame(
    ep: Episode, row: IndexRow, cfg: RenderConfig, cams: dict[str, bpy.types.Object], step: int
) -> np.ndarray:
    """The composited frame of `step` (clamped to the episode) from an already built scene."""
    from .animate import step_frame

    f = step_frame(min(max(step, 0), ep.length), cfg.anim)
    return next(iter(_composited(ep, row, cfg, cams, [f])))


@contextmanager
def output_on_stderr() -> Generator[None]:
    """Blender writes its log to file descriptor 1, past `sys.stdout`, already on import if `OCIO`
    is set. stdout is for results, so the descriptor points at stderr while bpy works."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        if os.name == "posix":  # the C library holds back what goes into a pipe
            ctypes.CDLL(None).fflush(None)
        os.dup2(saved, 1)
        os.close(saved)


@output_on_stderr()
def render_episode(ep: Episode, row: IndexRow, cfg: RenderConfig) -> Path:
    from .scene.base import save_blend

    _, cams, last = build(ep, cfg)
    if cfg.save_blend is not None:
        save_blend(cfg.save_blend)
    if cfg.no_render:
        if cfg.save_blend is None:
            raise ValueError("no_render needs save_blend: nothing would be written")
        return Path(cfg.save_blend)
    out = Path(cfg.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if cfg.still is not None:
        iio3.imwrite(out.with_suffix(".png"), _still_frame(ep, row, cfg, cams, cfg.still))
        return out.with_suffix(".png")
    return write_mp4(
        _composited(ep, row, cfg, cams, range(1, last + 1)), out.with_suffix(".mp4"), cfg.fps
    )

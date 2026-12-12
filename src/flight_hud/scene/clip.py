"""Frame loop: render a stretch of flight time to an MP4."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from flight_hud.scene.renderer import SceneRenderer
from flight_hud.video.encode import Encoder

if TYPE_CHECKING:
    from flight_hud.scene.overlay import Overlay


@dataclass(frozen=True)
class ClipStats:
    frames: int
    video_s: float  # length of the video
    flight_s: float  # flight time it shows
    wall_s: float  # time it took to make

    @property
    def fps(self) -> float:
        return self.frames / self.wall_s if self.wall_s > 0 else 0.0


def render_frame(renderer: SceneRenderer, t: float, overlay: Overlay | None = None) -> np.ndarray:
    """The frame at flight time ``t``: the 3D scene, with the overlay over it.
    Both the frame command and the clip make every frame here."""
    frame = renderer.render(t)
    if overlay is None:
        return frame
    out = np.empty(frame.shape, np.uint8)
    return render_frame_into(renderer, t, overlay, out, frame)


def render_frame_into(
    renderer: SceneRenderer, t: float, overlay: Overlay | None, out: np.ndarray,
    frame: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """``render_frame`` written into ``out`` (H, W, 4) uint8 (``frame``: the
    3D frame at ``t`` when already rendered)."""
    out[...] = renderer.render(t) if frame is None else frame
    if overlay is not None:
        coverage = renderer.coverage() if overlay.needs_coverage else None
        overlay.draw(out, t, coverage)
    return out


def frame_times(start: float, end: float, fps: float, speed: float) -> np.ndarray:
    """Flight times of a clip's frames."""
    if not end > start:
        raise ValueError("the clip must end after it starts")
    if speed <= 0:
        raise ValueError("speed must be positive")
    n = max(1, round((end - start) / speed * fps))
    return start + np.arange(n) * speed / fps


def render_clip(
    renderer: SceneRenderer,
    start: float,
    end: float,
    out: str | Path,
    fps: float = 30.0,
    speed: float = 1.0,
    encoder: str = "nvenc",
    crf: int | None = 18,
    progress: Callable[[int, int], None] | None = None,
    overlay: Overlay | None = None,
    times: np.ndarray | None = None,
) -> ClipStats:
    """Render flight time ``start`` to ``end`` at ``speed`` times real time
    (``times``: the frames by pace instead, ``scene/tempo.py``)."""
    if times is None:
        times = frame_times(start, end, fps, speed)
    n = len(times)
    w, h = renderer.size
    t0 = time.perf_counter()
    if overlay is not None:
        overlay.plan()
    with Encoder(out, w, h, fps, crf=crf, rgba=True, encoder=encoder) as enc:
        for i, t in enumerate(times):
            enc.write(render_frame(renderer, float(t), overlay))
            if progress is not None and (i + 1) % 100 == 0:
                progress(i + 1, n)
    return ClipStats(n, n / fps, end - start, time.perf_counter() - t0)


def render_scene_clip(
    scene,
    out: str | Path,
    encoder: str = "nvenc",
    crf: int | None = 18,
    progress: Callable[[int, int], None] | None = None,
    overlay: bool = True,
    jobs: int = 1,
) -> ClipStats:
    """``render_clip`` of a resolved ``Scene`` from its start to its end, with
    ``jobs`` processes making frames side by side (``FramePool``; 1: this
    process alone). The frames are the same either way. Frames are taken
    by pace from the scene's time map, which plays its slow motion and
    holds (``scene/tempo.py``); without them, at the flight times
    ``frame_times`` gives."""
    times = scene.frame_times()  # the time map: the one place video time becomes flight time
    t0 = time.perf_counter()
    if jobs <= 1:
        renderer = scene.renderer()
        stats = render_clip(
            renderer, scene.start, scene.end, out, scene.fps, scene.speed, encoder, crf, progress,
            scene.overlay(renderer) if overlay else None, times,
        )  # fmt: skip
        return ClipStats(stats.frames, stats.video_s, stats.flight_s, time.perf_counter() - t0)
    from flight_hud.scene.pool import FramePool

    n = len(times)
    w, h = scene.size
    with (
        Encoder(out, w, h, scene.fps, crf=crf, rgba=True, encoder=encoder) as enc,
        FramePool(scene, jobs, overlay) as pool,
    ):
        for i, frame in enumerate(pool.frames(times)):
            enc.write(frame)
            if progress is not None and (i + 1) % 100 == 0:
                progress(i + 1, n)
    return ClipStats(n, n / scene.fps, scene.end - scene.start, time.perf_counter() - t0)

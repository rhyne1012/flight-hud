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
    coverage = renderer.coverage() if overlay.needs_coverage else None
    return overlay.draw(np.array(frame), t, coverage)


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
) -> ClipStats:
    """Render flight time ``start`` to ``end`` at ``speed`` times real time."""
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

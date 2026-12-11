"""Frame loop: render a stretch of flight time to an MP4."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flight_hud.scene.renderer import SceneRenderer
from flight_hud.video.encode import Encoder


@dataclass(frozen=True)
class ClipStats:
    frames: int
    video_s: float  # length of the video
    flight_s: float  # flight time it shows
    wall_s: float  # time it took to make

    @property
    def fps(self) -> float:
        return self.frames / self.wall_s if self.wall_s > 0 else 0.0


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
) -> ClipStats:
    """Render flight time ``start`` to ``end`` at ``speed`` times real time."""
    if not end > start:
        raise ValueError("the clip must end after it starts")
    if speed <= 0:
        raise ValueError("speed must be positive")
    n = max(1, round((end - start) / speed * fps))
    times = start + np.arange(n) * speed / fps
    w, h = renderer.size
    t0 = time.perf_counter()
    with Encoder(out, w, h, fps, crf=crf, rgba=True, encoder=encoder) as enc:
        for i, t in enumerate(times):
            enc.write(renderer.render(float(t)))
            if progress is not None and (i + 1) % 100 == 0:
                progress(i + 1, n)
    return ClipStats(n, n / fps, end - start, time.perf_counter() - t0)

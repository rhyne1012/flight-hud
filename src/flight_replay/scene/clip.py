"""Frame loop: render a stretch of flight time to an MP4."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from flight_replay.scene.renderer import SceneRenderer
from flight_replay.video.encode import Encoder

if TYPE_CHECKING:
    from flight_replay.scene.overlay import Overlay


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
    3D frame at ``t`` when already rendered). The overlay works out what it
    draws while the GPU renders."""
    if frame is not None:
        out[...] = frame
        if overlay is not None:
            coverage = renderer.coverage() if overlay.needs_coverage else None
            overlay.draw(out, t, coverage)
        return out
    needs_coverage = overlay is not None and overlay.needs_coverage
    renderer.submit(t, coverage=needs_coverage)
    prepared = overlay.prepare(t) if overlay is not None else None
    renderer.collect(out)
    if overlay is not None:
        overlay.paint(out, prepared, renderer.coverage() if needs_coverage else None)
    return out


class FrameWriter:
    """Hands frames to an ``Encoder`` from a thread of its own, so that piping
    one frame (a few milliseconds, the GIL let go) overlaps making the next.
    ``buffer()`` gives a free frame buffer (H, W, 4) to draw into, ``put``
    queues it; ``close`` waits for the last write. A few buffers are made
    once and used again."""

    def __init__(self, encoder: Encoder, shape: tuple[int, ...], buffers: int = 3) -> None:
        self.encoder = encoder
        self._free: queue.Queue = queue.Queue()
        for _ in range(buffers):
            self._free.put(np.zeros(shape, np.uint8))
        self._full: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            frame = self._full.get()
            if frame is None:
                return
            if self._error is None:
                try:
                    self.encoder.write(frame)
                except BaseException as e:  # raised in the caller's thread
                    self._error = e
            self._free.put(frame)

    def _check(self) -> None:
        if self._error is not None:
            raise self._error

    def buffer(self) -> np.ndarray:
        self._check()
        return self._free.get()

    def put(self, frame: np.ndarray) -> None:
        self._full.put(frame)

    def close(self) -> None:
        self._full.put(None)
        self._thread.join()
        self._check()


TIME_DECIMALS = 9  # frame times are kept to the nanosecond


def frame_times(start: float, end: float, fps: float, speed: float) -> np.ndarray:
    """Flight times of a clip's frames."""
    if not end > start:
        raise ValueError("the clip must end after it starts")
    if speed <= 0:
        raise ValueError("speed must be positive")
    n = max(1, round((end - start) / speed * fps))
    times = on_time_grid(start + np.arange(n) * speed / fps)
    times[0] = start
    return times


def on_time_grid(times: np.ndarray) -> np.ndarray:
    """``times`` rounded to the nanosecond: a frame meant to be at 0.8 s is at
    the same 0.8 a scene file or ``--at`` writes (added up it may be
    0.7999999999999999, and land before a cut at 0.8)."""
    return np.round(times, TIME_DECIMALS)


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
        writer = FrameWriter(enc, (h, w, 4))
        try:
            for i, t in enumerate(times):
                writer.put(render_frame_into(renderer, float(t), overlay, writer.buffer()))
                if progress is not None and (i + 1) % 100 == 0:
                    progress(i + 1, n)
        finally:
            writer.close()
    return ClipStats(n, n / fps, end - start, time.perf_counter() - t0)


def check_output(out: str | Path, inputs: list[str | Path | None]) -> None:
    """ValueError when ``out`` is (or links to) one of the ``inputs``."""
    target = Path(out).resolve()
    for p in inputs:
        if p is not None and Path(p).resolve() == target:
            raise ValueError(f"the clip would be written over its input {p}: choose another file")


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
    check_output(out, [scene.file.path, getattr(scene, "path", None)])
    times = scene.frame_times()  # the time map: the one place video time becomes flight time
    t0 = time.perf_counter()
    if jobs <= 1:
        renderer = scene.renderer()
        stats = render_clip(
            renderer, scene.start, scene.end, out, scene.fps, scene.speed, encoder, crf, progress,
            scene.overlay(renderer) if overlay else None, times,
        )  # fmt: skip
        return ClipStats(stats.frames, stats.video_s, stats.flight_s, time.perf_counter() - t0)
    from flight_replay.scene.pool import FramePool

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

"""Frames of a scene made by several processes at once.

Most of a frame's time is spent in Python on one core: the renderer's own
work for each object, the overlay's drawing. The GPU is mostly idle. Since
every frame depends on its time alone (``render_frame``), frames can be made
side by side: ``FramePool`` starts ``jobs`` worker processes, each with its
own renderer and overlay built from the scene, hands each the next frame to
make, and gives the frames back in order. A worker draws its frame straight
into one of a few slots of shared memory, which the caller reads (and pipes
to the encoder) without a copy.

The overlay's plan is made once, in the calling process (it needs no GPU),
while the workers start, and sent to every worker. A worker's frame is the
same as one made alone: the same function on the same inputs.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import traceback
from collections.abc import Iterator, Sequence
from multiprocessing import shared_memory

import numpy as np

SLOTS_PER_JOB = 3
POLL_S = 0.5


def default_jobs() -> int:
    """Worker processes when none are asked for: 4, fewer on a small machine."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def _worker(scene, overlay: bool, supersample: float, slot_names, shape, tasks, done, plans):
    try:
        from flight_hud.scene.clip import render_frame_into

        slots = [shared_memory.SharedMemory(name=n) for n in slot_names]
        views = [np.ndarray(shape, np.uint8, buffer=s.buf) for s in slots]
        renderer = scene.renderer(supersample=supersample)
        ov = scene.overlay(renderer) if overlay else None
        plan_needed = ov is not None
        while True:
            task = tasks.get()
            if task is None:
                break
            i, t, slot = task
            if plan_needed:
                ov._plan = plans.get()
                plan_needed = False
            render_frame_into(renderer, float(t), ov, views[slot])
            done.put((i, slot, None))
        del views
        for s in slots:
            s.close()
    except BaseException:
        done.put((-1, -1, traceback.format_exc()))


class FramePool:
    """``jobs`` processes making frames of ``scene`` (a resolved ``Scene``).
    Use as a context manager; ``frames(times)`` yields each frame (H, W, 4)
    uint8 RGBA in order, valid until the next is asked for."""

    def __init__(self, scene, jobs: int, overlay: bool = True, supersample: float = 2.0) -> None:
        self.scene = scene
        self.jobs = max(1, jobs)
        w, h = scene.size
        self.shape = (h, w, 4)
        ctx = mp.get_context("spawn")  # a fresh interpreter: no GPU state is shared
        n_slots = self.jobs * SLOTS_PER_JOB
        size = h * w * 4
        self._shm = [shared_memory.SharedMemory(create=True, size=size) for _ in range(n_slots)]
        self._views = [np.ndarray(self.shape, np.uint8, buffer=s.buf) for s in self._shm]
        self._tasks = ctx.Queue()
        self._done = ctx.Queue()
        self._plans = ctx.Queue()
        self.overlay = scene.overlay(None) if overlay else None
        names = [s.name for s in self._shm]
        self._procs = [
            ctx.Process(
                target=_worker,
                args=(
                    scene,
                    overlay,
                    supersample,
                    names,
                    self.shape,
                    self._tasks,
                    self._done,
                    self._plans,
                ),
                daemon=True,
            )
            for _ in range(self.jobs)
        ]
        for p in self._procs:
            p.start()
        self.plan_seconds = 0.0
        if self.overlay is not None:  # planned here while the workers start
            plan = self.overlay.plan()
            self.plan_seconds = self.overlay.plan_seconds
            for _ in self._procs:
                self._plans.put(plan)

    def frames(self, times: Sequence[float]) -> Iterator[np.ndarray]:
        n = len(times)
        free = list(range(len(self._shm)))
        ready: dict[int, int] = {}
        sent = 0
        for i in range(n):
            while free and sent < n:
                self._tasks.put((sent, float(times[sent]), free.pop()))
                sent += 1
            while i not in ready:
                ready.update(self._wait())
            slot = ready.pop(i)
            yield self._views[slot]
            free.append(slot)

    def _wait(self) -> dict[int, int]:
        while True:
            try:
                i, slot, err = self._done.get(timeout=POLL_S)
            except queue.Empty:
                dead = [p for p in self._procs if not p.is_alive()]
                if dead:
                    raise RuntimeError(
                        f"a frame worker stopped (exit code {dead[0].exitcode})"
                    ) from None
                continue
            if err is not None:
                raise RuntimeError(f"a frame worker failed:\n{err}")
            return {i: slot}

    def close(self) -> None:
        for _ in self._procs:
            self._tasks.put(None)
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
        del self._views
        for s in self._shm:
            s.close()
            s.unlink()

    def __enter__(self) -> FramePool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

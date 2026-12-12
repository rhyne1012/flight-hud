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

import contextlib
import multiprocessing as mp
import queue
import traceback
from collections.abc import Iterator, Sequence
from multiprocessing import shared_memory

import numpy as np

SLOTS_PER_JOB = 3
POLL_S = 0.5


GPU_MB_PER_JOB = 470  # GPU memory one worker takes (1920x1080, 2x supersampling), measured
LOW_GPU_MB = 2000  # free GPU memory below this after the workers start: a hint to use fewer


def default_jobs() -> int:
    """Worker processes when none are asked for: 4, fewer on a small machine."""
    from flight_replay.machine import usable_cpus

    return max(1, min(4, usable_cpus() // 2))


def free_gpu_mb() -> float | None:
    """Free memory of the first NVIDIA GPU, MB (None: no nvidia-smi)."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        r = subprocess.run(
            [exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )  # fmt: skip
        return float(r.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def jobs_note(jobs: int) -> str:
    """One line on the jobs used and the machine (``machine.jobs_note``), with
    the GPU memory free."""
    from flight_replay.machine import jobs_note as note

    return note(jobs, free_gpu_mb(), GPU_MB_PER_JOB, LOW_GPU_MB)


def _worker(scene, overlay: bool, supersample: float, slot_names, shape, tasks, done, plans):
    slots = []
    try:
        from flight_replay.scene.clip import render_frame_into

        slots = [shared_memory.SharedMemory(name=n) for n in slot_names]
        views = [np.ndarray(shape, np.uint8, buffer=s.buf) for s in slots]
        renderer = scene.renderer(supersample=supersample)
        ov = scene.overlay(renderer) if overlay else None
        if ov is not None:  # every worker takes its plan before any frame
            plan = plans.get()
            if plan is None:  # the pool gave up before it was made
                return
            ov._plan = plan
        while True:
            task = tasks.get()
            if task is None:
                break
            i, t, slot = task
            render_frame_into(renderer, float(t), ov, views[slot])
            done.put((i, slot, None))
        del views
    except BaseException:
        done.put((-1, -1, traceback.format_exc()))
    finally:
        for s in slots:
            s.close()


def _stop(p) -> None:
    """Wait a while for a worker to end, then kill it; an interruption while
    waiting kills it too before it goes on."""
    try:
        p.join(timeout=10)
    finally:
        if p.is_alive():
            p.kill()
            p.join()


def _unlink(s: shared_memory.SharedMemory) -> None:
    with contextlib.suppress(FileNotFoundError):  # already gone: nothing to give back
        s.unlink()


class FramePool:
    """``jobs`` processes making frames of ``scene`` (a resolved ``Scene``).
    Use as a context manager; ``frames(times)`` yields each frame (H, W, 4)
    uint8 RGBA in order, valid until the next is asked for.

    Construction either succeeds or gives back everything it took (shared
    memory, workers, queues) before the error goes on; ``close`` may be
    called more than once."""

    def __init__(self, scene, jobs: int, overlay: bool = True, supersample: float = 2.0) -> None:
        self.scene = scene
        self.jobs = max(1, jobs)
        w, h = scene.size
        self.shape = (h, w, 4)
        self._shm: list[shared_memory.SharedMemory] = []
        self._views: list[np.ndarray] = []
        self._procs: list = []
        self._queues: list = []
        self._plans_given = False
        self._closed = False
        self.plan_seconds = 0.0
        try:
            self._start(scene, overlay, supersample)
        except BaseException as e:  # the error that stopped construction is the one raised
            try:
                self.close()
            except BaseException as also:
                e.add_note(f"while giving back what the pool took: {also!r}")
            raise

    def _start(self, scene, overlay: bool, supersample: float) -> None:
        ctx = mp.get_context("spawn")  # a fresh interpreter: no GPU state is shared
        size = self.shape[0] * self.shape[1] * 4
        for _ in range(self.jobs * SLOTS_PER_JOB):
            self._shm.append(shared_memory.SharedMemory(create=True, size=size))
        self._views = [np.ndarray(self.shape, np.uint8, buffer=s.buf) for s in self._shm]
        self._tasks, self._done, self._plans = ctx.Queue(), ctx.Queue(), ctx.Queue()
        self._queues = [self._tasks, self._done, self._plans]
        self.overlay = scene.overlay(None) if overlay else None
        names = [s.name for s in self._shm]
        args = (scene, overlay, supersample, names, self.shape, self._tasks, self._done,
                self._plans)  # fmt: skip
        for _ in range(self.jobs):
            p = ctx.Process(target=_worker, args=args, daemon=True)
            p.start()
            self._procs.append(p)  # only started ones: close joins each
        if self.overlay is not None:  # planned here while the workers start
            plan = self.overlay.plan()
            self.plan_seconds = self.overlay.plan_seconds
            for _ in self._procs:
                self._plans.put(plan)
        self._plans_given = True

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
        """Stop the workers and give back the shared memory and the queues.

        Every step runs even when an earlier one fails or is interrupted
        (a worker that will not stop is killed); the first such error goes
        on once all is given back."""
        if self._closed:
            return
        self._closed = True
        procs, self._procs = self._procs, []
        steps = []
        if procs:
            if not self._plans_given:  # workers waiting for a plan: let them go
                steps += [lambda: self._plans.put(None) for _ in procs]
            steps += [lambda: self._tasks.put(None) for _ in procs]
            steps += [lambda p=p: _stop(p) for p in procs]
        for q in self._queues:
            # what no worker read (a plan, a stop) must not keep this process
            # waiting at exit for the queue's pipe to take it
            steps += [q.cancel_join_thread, q.close]
        self._queues = []
        self._views = []
        for s in self._shm:
            steps += [s.close, lambda s=s: _unlink(s)]
        self._shm = []
        error: BaseException | None = None
        for step in steps:
            try:
                step()
            except BaseException as e:  # the rest must still run
                error = error or e
        if error is not None:
            raise error

    def __enter__(self) -> FramePool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

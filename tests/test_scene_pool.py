"""The clip's output file, the frame pool's life cycle, frame times at cuts
and the placement cache. Synthetic data only."""

from __future__ import annotations

import multiprocessing as mp
import shutil
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.test_tempo import FRAME_SCENE, _scene

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _shm() -> set[str]:
    """Shared memory segments of this machine (Linux: /dev/shm)."""
    d = Path("/dev/shm")
    return {p.name for p in d.iterdir()} if d.is_dir() else set()


# --- the output file ------------------------------------------------------------------


@needs_ffmpeg
def test_a_failed_clip_keeps_the_file_it_would_replace(tmp_path, monkeypatch):
    from flight_replay.scene import clip, pool

    s = _scene(tmp_path, FRAME_SCENE)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"an earlier clip")

    class Broken:
        def __init__(self, *a, **k):
            raise RuntimeError("no workers today")

    monkeypatch.setattr(pool, "FramePool", Broken)
    with pytest.raises(RuntimeError, match="no workers"):
        clip.render_scene_clip(s, out, encoder="x264", jobs=2)
    assert out.read_bytes() == b"an earlier clip"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".out")] == []


@needs_ffmpeg
def test_a_clip_replaces_its_file_only_when_done(tmp_path):
    from flight_replay.video.encode import Encoder

    out = tmp_path / "x.mp4"
    out.write_bytes(b"old")
    with Encoder(out, 64, 48, 25) as enc:
        enc.write(np.zeros((48, 64, 3), np.uint8))
        assert out.read_bytes() == b"old"  # still the old one while encoding
    assert out.read_bytes() != b"old" and out.stat().st_size > 100
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.mp4"]


@needs_ffmpeg
def test_a_clip_refuses_to_write_over_its_input(tmp_path):
    from flight_replay.scene.clip import render_scene_clip

    s = _scene(tmp_path, FRAME_SCENE)
    before = (tmp_path / "duel.acmi").read_bytes()
    for target in (tmp_path / "duel.acmi", tmp_path / "s.toml"):
        with pytest.raises(ValueError, match="which this command reads"):
            render_scene_clip(s, target, encoder="x264")
    assert (tmp_path / "duel.acmi").read_bytes() == before


# --- the frame pool -------------------------------------------------------------------


def test_pool_that_fails_to_start_leaves_nothing_behind(tmp_path, monkeypatch):
    """Shared memory and workers are given back when construction fails,
    before and after the workers start."""
    import flight_replay.scene.pool as pool_module
    from flight_replay.scene.overlay import Overlay
    from flight_replay.scene.pool import FramePool

    s = _scene(tmp_path, FRAME_SCENE)
    made: list[str] = []  # the segments this pool made: other programs' are not ours to count

    class Recorded(pool_module.shared_memory.SharedMemory):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if k.get("create"):
                made.append(self.name)

    monkeypatch.setattr(pool_module.shared_memory, "SharedMemory", Recorded)

    def left_behind():
        return sorted(set(made) & _shm())

    def broken_overlay(*a, **k):
        raise RuntimeError("no airspeed in this file")

    with monkeypatch.context() as m:
        m.setattr(type(s), "overlay", broken_overlay)
        with pytest.raises(RuntimeError, match="airspeed"):
            FramePool(s, 2)
    assert made and left_behind() == []

    def broken_plan(self):
        raise RuntimeError("planning failed")

    with monkeypatch.context() as m:
        m.setattr(Overlay, "plan", broken_plan)
        with pytest.raises(RuntimeError, match="planning"):
            FramePool(s, 2)
    assert left_behind() == []
    assert mp.active_children() == []


def test_pool_closes_twice_without_harm(tmp_path):
    from flight_replay.scene.pool import FramePool

    s = _scene(tmp_path, "")
    pool = FramePool(s, 1, overlay=False)
    pool.close()
    pool.close()


POOL_EXIT = """
import sys
import time
from pathlib import Path

import numpy as np

from flight_replay.scene.config import load_scene
from flight_replay.scene.overlay import Overlay
from flight_replay.scene.pool import FramePool


def main():
    real = Overlay.plan

    def big_plan(self):
        p = real(self)
        p.ballast = np.zeros(4_000_000, np.uint8)  # far more than a pipe holds
        return p

    Overlay.plan = big_plan
    s = load_scene(Path(sys.argv[1]))
    t0 = time.perf_counter()
    with FramePool(s, 3) as pool:
        for _ in pool.frames([1.0]):  # one frame: two workers never get a task
            pass
    print(f"closed {time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
"""


def test_pool_exits_with_plans_no_worker_took(gpu, tmp_path):
    """A one-frame clip with three workers: the process ends, it does not
    wait for plans nobody read."""
    _scene(tmp_path, FRAME_SCENE)
    script = tmp_path / "pool_exit.py"
    script.write_text(textwrap.dedent(POOL_EXIT))
    root = Path(__file__).parents[1]
    try:
        r = subprocess.run([sys.executable, str(script), str(tmp_path / "s.toml")],
                           capture_output=True, text=True, timeout=120, cwd=root)  # fmt: skip
    except subprocess.TimeoutExpired:
        pytest.fail("the process hung at exit")
    assert r.returncode == 0, r.stderr
    assert "closed" in r.stdout


# --- frame times at cuts --------------------------------------------------------------


CUT_SCENE = """
input = "duel.acmi"

[output]
size = "320x180"
fps = 30
from = 0.1
to = 2.0

[[shot]]
camera = "fit"

[[shot]]
from = 0.8
camera = "top"
"""


@pytest.mark.parametrize("tempo", ["", "[[tempo]]\nfrom = 1.5\nto = 1.8\nrate = 0.5\nease = 0.3\n"])
def test_a_clip_frame_at_a_cut_is_the_standalone_frame_at_the_cut(tmp_path, tempo):
    from flight_replay.scene.config import load_scene
    from tests.test_scene_config import write_acmi

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(CUT_SCENE + tempo)
    s = load_scene(tmp_path / "s.toml")
    director = s.director()
    paces = s.frame_times()
    k = 21  # 0.1 + 21 / 30: 0.7999999999999999 when added up in floating point
    t = float(s.tempo.flight(paces[k]))
    assert t == 0.8
    assert director.active(t) == director.active(0.8) == 1
    assert np.allclose(paces, 0.1 + np.arange(len(paces)) / 30, atol=1e-9, rtol=0)


def test_clip_frame_times_land_on_decimal_times():
    from flight_replay.scene.clip import frame_times

    ts = frame_times(0.1, 2.0, 30, 1.0)
    assert ts[21] == 0.8 and ts[3] == 0.2
    assert ts[0] == 0.1 and len(ts) == 57


# --- the placement cache --------------------------------------------------------------


def test_plan_cache_key_tells_apart_inputs_that_plan_differently():
    """Still aircraft and aircraft creeping at 1e-5 px/s plan differently (the
    planner keeps labels behind any motion), so they must not share a key."""
    from flight_replay.scene.overlay.placement import plan
    from tests.test_overlay import duel_scene

    _, ov = duel_scene()
    g = ov.geometry()
    still = replace(g, velocity=np.where(np.isfinite(g.velocity), 0.0, np.nan))
    creeping = replace(g, velocity=still.velocity.copy())
    creeping.velocity[..., 0] += 1e-5
    pl = ov.config.placement
    a = plan(still, pl.dwell, pl.ease, ov.cuts)
    b = plan(creeping, pl.dwell, pl.ease, ov.cuts)
    assert any(not np.array_equal(a.labels[i].states, b.labels[i].states) for i in a.labels)
    assert ov.plan_key(still) != ov.plan_key(creeping)
    assert ov.plan_key(g) == ov.plan_key(replace(g))  # the same inputs: the same key


class _Lost(Exception):
    """The error a test injects, to see that it is the one that surfaces."""


def _recording_pool(monkeypatch, starts_fail_at: int | None = None):
    """The pool module with its shared memory and processes recorded (only
    what this pool makes counts) and, optionally, the n-th ``Process.start``
    (1-based) failing with ``_Lost``."""
    import flight_replay.scene.pool as pool_module

    made: list[str] = []
    procs: list = []

    class Recorded(pool_module.shared_memory.SharedMemory):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if k.get("create"):
                made.append(self.name)

    monkeypatch.setattr(pool_module.shared_memory, "SharedMemory", Recorded)
    real_context = mp.get_context

    class Context:
        def __init__(self, ctx):
            self._ctx = ctx

        def __getattr__(self, name):
            return getattr(self._ctx, name)

        def Process(self, *a, **k):
            return Started(self._ctx.Process(*a, **k))

    class Started:
        """A process whose ``start`` is counted (and may fail); the rest is
        the real process's."""

        def __init__(self, p):
            self._p = p

        def __getattr__(self, name):
            return getattr(self._p, name)

        def start(self):
            procs.append(self._p)
            if starts_fail_at is not None and len(procs) == starts_fail_at:
                raise _Lost(f"start {starts_fail_at} failed")
            self._p.start()

    monkeypatch.setattr(pool_module.mp, "get_context", lambda m: Context(real_context(m)))
    return pool_module, made, procs


def _nothing_left(made, procs):
    assert made, "the pool made no shared memory: the test checks nothing"
    assert sorted(set(made) & _shm()) == []
    assert [p for p in procs if p._popen is not None and p.is_alive()] == []


@pytest.mark.parametrize("fails_at", [1, 2])
def test_pool_whose_worker_fails_to_start_raises_that_error_and_leaves_nothing(
    tmp_path, monkeypatch, fails_at
):
    s = _scene(tmp_path, FRAME_SCENE)
    pool_module, made, procs = _recording_pool(monkeypatch, fails_at)
    with pytest.raises(_Lost, match=f"start {fails_at} failed"):
        pool_module.FramePool(s, 3)
    _nothing_left(made, procs)


def test_pool_interrupted_while_closing_still_gives_everything_back(tmp_path, monkeypatch):
    """An interruption in the first join: the other workers are still stopped
    and the shared memory unlinked, and the interruption goes on."""
    s = _scene(tmp_path, FRAME_SCENE)
    pool_module, made, procs = _recording_pool(monkeypatch)
    pool = pool_module.FramePool(s, 2)
    first = pool._procs[0]

    def join(timeout=None):
        del first.join  # the next join is the real one
        raise KeyboardInterrupt

    first.join = join
    with pytest.raises(KeyboardInterrupt):
        pool.close()
    _nothing_left(made, procs)
    pool.close()  # again: nothing left to do, no error


# --- the placement plan: one plan, whoever makes it -------------------------------------


PLAN_SCENE = """
input = "duel.acmi"

[output]
size = "180x320"
fps = 10
from = 0.5
to = 8.0

[aircraft_defaults]
trail = 2.0

[[shot]]
camera = "fit"
aircraft = ["101", "102"]

[[shot]]
from = 2.0
camera = "orbit"
target = "101"
fov = 1
range = 4000
bearing = 90
blend = 0.8

[[shot]]
from = 3.5
camera = "top"

[[shot]]
from = 6.5
camera = "orbit"
target = "102"
range = 80
bearing = 200
blend = 0.5

[[tempo]]
from = 4.0
to = 5.0
rate = 0.25
ease = 0.5

[[hold]]
at = 6.0
hold = 1.0
orbit = 30

[overlay]
title = { text = "plan" }
[overlay.placement]
cache = false
"""


def _plan_scene(tmp_path):
    from flight_replay.scene.config import load_scene
    from tests.test_scene_config import write_acmi

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(PLAN_SCENE)
    return load_scene(tmp_path / "s.toml")


def test_the_plan_without_a_renderer_is_the_plan_with_one(gpu, tmp_path):
    """The pool plans in its own process with no renderer: the same plan,
    on a portrait frame with a field of view narrower than the graphics
    library draws."""
    s = _plan_scene(tmp_path)
    alone = s.overlay(s.renderer())
    planned = s.overlay(None)
    ga, gb = alone.geometry(), planned.geometry()
    assert alone.plan_key(ga) == planned.plan_key(gb)


@pytest.fixture(scope="module")
def plan_clip(tmp_path_factory):
    """The plan scene, the times of 16 of its frames and those frames made by
    one process (renderer and overlay together, as ``render_clip``)."""
    from flight_replay.scene.clip import render_frame

    s = _plan_scene(tmp_path_factory.mktemp("plan"))
    paces = s.frame_times()
    pick = np.unique(np.linspace(0, len(paces) - 1, 16).round().astype(int))
    times = [float(paces[k]) for k in pick]
    renderer = s.renderer()
    overlay = s.overlay(renderer)
    return s, times, [render_frame(renderer, t, overlay).copy() for t in times]


@pytest.mark.parametrize("jobs", [1, 2, 3])
def test_pooled_frames_are_the_frames_of_one_process(gpu, plan_clip, jobs):
    """Cuts, blends, a narrow field of view on a portrait frame, slow motion
    and a hold: every frame the pool makes is bit for bit the one process's
    frame, for the whole clip and for a later part of it asked alone."""
    from flight_replay.scene.pool import FramePool

    s, times, alone = plan_clip
    with FramePool(s, jobs) as pool:
        made = [f.copy() for f in pool.frames(times)]
    with FramePool(s, jobs) as pool:  # a later stretch only
        part = [f.copy() for f in pool.frames(times[8:])]
    differ = [t for t, a, b in zip(times, alone, made, strict=True) if not np.array_equal(a, b)]
    assert differ == []
    assert all(np.array_equal(a, b) for a, b in zip(alone[8:], part, strict=True))

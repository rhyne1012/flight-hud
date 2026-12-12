"""One rule for the time of a frame (``scene/tempo.py``, "Frame times"): a
frame of the clip and a single frame at the same address (``scene frame
--video`` and ``--at``, ``scene preview``, the frame pool) are the same,
at a cut and inside slow motion and holds. Synthetic data only."""

from __future__ import annotations

import itertools
from typing import ClassVar

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.scene.camera import Director, Orbit, Shot
from flight_replay.scene.tempo import Hold, Tempo, TimeMap, on_grid
from tests.test_scene_config import write_acmi

runner = CliRunner()

CUT = 0.8  # a cut at a flight time that added-up frame times miss by an ulp

# variants of the time map around the cut
MAPS = {
    "plain": ([], []),
    "slowed across the cut": ([Tempo(0.1, 1.0, 0.5, 0.0)], []),
    "the cut in an ease": ([Tempo(1.0, 1.5, 0.25, 0.4)], []),
    "sped up across the cut": ([Tempo(0.5, 1.2, 3.0, 0.2)], []),
    "a hold at the cut": ([], [Hold(CUT, 0.5)]),
    "a hold just before the cut": ([], [Hold(0.75, 0.4, ease=0.1)]),
    "a hold just after the cut, slowed": ([Tempo(0.3, 1.3, 0.5, 0.1)], [Hold(0.85, 0.3)]),
}


@pytest.mark.parametrize("name", list(MAPS))
@pytest.mark.parametrize(
    ("start", "fps", "speed"),
    list(itertools.product((0.1, 0.0, 0.35), (30.0, 50.0, 60.0), (0.5, 1.0, 2.0))),
)
def test_every_address_of_a_frame_gives_its_pace(name, start, fps, speed):
    tempos, holds = MAPS[name]
    tm = TimeMap(tempos, holds, speed)
    end = 2.0
    paces = tm.frame_paces(start, end, fps)
    director = Director([Shot(0.0, Orbit()), Shot(CUT, Orbit(bearing=90.0))], tm)
    seen = set()
    for k, p in enumerate(paces):
        p = float(p)
        # by video time: exactly the clip's frame
        assert tm.video_to_pace(k / fps, start) == p
        t = float(tm.flight(p))
        assert t == on_grid(t)
        # by flight time: the clip's first frame at that flight time
        if t not in seen:
            seen.add(t)
            assert tm.flight_to_pace(t, start, end, fps) == p
        # a frame meant to be at the cut is at it, on the cut's side
        assert director.active(t) == (1 if t >= CUT else 0)
        if abs(t - CUT) < 1e-6:
            assert t == CUT


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_the_reviewed_cases(speed):
    """A clip from 0.1 s at 30 fps: frame 21 and ``--video 0.7`` (at speed 1)
    are the same, after the cut at 0.8; slowed to half from 0.1 to 1.0, the
    clip's frame at 0.8 s and ``--at 0.8`` are the same."""
    tm = TimeMap(speed=speed)
    paces = tm.frame_paces(0.1, 2.0, 30.0)
    assert tm.video_to_pace(0.7, 0.1) == paces[21]  # 0.7 s of video: frame 21
    slow = TimeMap([Tempo(0.1, 1.0, 0.5, 0.0)], speed=speed)
    paces = slow.frame_paces(0.1, 2.0, 30.0)
    at = [float(p) for p in paces if slow.flight(float(p)) == CUT]
    assert at, "a frame lands on the cut"
    assert slow.flight_to_pace(CUT, 0.1, 2.0, 30.0) == at[0]
    assert slow.flight(slow.video_to_pace(1.4 / speed, 0.1)) == CUT


def test_a_hold_is_addressed_at_its_first_frame():
    tm = TimeMap([], [Hold(CUT, 0.5)], speed=1.0)
    paces = tm.frame_paces(0.1, 2.0, 30.0)
    held = [float(p) for p in paces if tm.held(float(p)) is not None]
    assert tm.flight_to_pace(CUT, 0.1, 2.0, 30.0) == held[0]
    g0, g1 = tm.hold_span(0)
    assert g0 == on_grid(g0) and g1 == on_grid(g1)
    assert tm.flight(g0) == CUT and tm.held(g0) == 0


# --- the pictures (GPU) ---------------------------------------------------------------------

SCENE = """
input = "duel.acmi"

[output]
size = "160x90"
fps = {fps}
speed = {speed}
from = {start}
to = 1.3

[overlay]
title = {{ text = "frame time" }}
[overlay.placement]
cache = false

[[shot]]
camera = "orbit"
turn_rate = 40

[[shot]]
from = 0.8
camera = "top"
"""


class _Frames:
    """Stands in for the encoder: keeps the frames handed to it."""

    made: ClassVar[list[np.ndarray]] = []

    def __init__(self, *args, **kwargs) -> None:
        _Frames.made = []

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def write(self, frame: np.ndarray) -> None:
        _Frames.made.append(np.array(frame))


def _png(path) -> np.ndarray:
    import skia

    image = skia.Image.open(str(path))
    return np.array(image.convert(colorType=skia.kRGBA_8888_ColorType,
                                  alphaType=skia.kUnpremul_AlphaType))  # fmt: skip


@pytest.mark.parametrize(
    ("start", "fps", "speed", "extra"),
    [
        (0.1, 30, 1.0, ""),
        (0.1, 30, 0.5, "[[tempo]]\nfrom = 0.1\nto = 1.0\nrate = 0.5\nease = 0.0\n"),
        (0.35, 50, 2.0, "[[hold]]\nat = 0.8\nhold = 0.2\n"),
    ],
)
def test_clip_frames_and_single_frames_are_the_same_pictures(
    gpu, tmp_path, monkeypatch, start, fps, speed, extra
):
    from flight_replay.scene import clip
    from flight_replay.scene.config import load_scene

    write_acmi(tmp_path / "duel.acmi")
    path = tmp_path / "s.toml"
    path.write_text(SCENE.format(fps=fps, speed=speed, start=start) + extra)
    s = load_scene(path)
    tm, paces = s.tempo, s.frame_times()
    near = [k for k, p in enumerate(paces) if abs(float(tm.flight(float(p))) - CUT) < 0.08]
    assert near
    monkeypatch.setattr(clip, "Encoder", _Frames)
    for jobs in (1, 2):
        clip.render_scene_clip(s, tmp_path / "c.mp4", jobs=jobs)
        made = _Frames.made
        assert len(made) == len(paces)
        for k in near:
            out = tmp_path / f"v{k}.png"
            r = runner.invoke(app, ["scene", "frame", "--scene", str(path), "--video",
                                    repr(k / fps), "-o", str(out)])  # fmt: skip
            assert r.exit_code == 0, r.output
            assert np.array_equal(_png(out), made[k]), (jobs, k)
            t = float(tm.flight(float(paces[k])))
            if tm.flight_to_pace(t, s.start, s.end, s.fps) == paces[k]:
                out = tmp_path / f"a{k}.png"
                r = runner.invoke(app, ["scene", "frame", "--scene", str(path), "--at", repr(t),
                                        "-o", str(out)])  # fmt: skip
                assert r.exit_code == 0, r.output
                assert np.array_equal(_png(out), made[k]), (jobs, k, t)

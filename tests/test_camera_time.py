"""Camera blends and video-time motion: continuity of the whole camera frame
through every kind of blend (straight-down views with any ``up`` included),
through slow motion and holds, and at ``[output] speed`` other than 1.
Geometry only, synthetic tracks, no GPU."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from flight_replay.scene.camera import (
    Chase,
    Director,
    Fit,
    Fixed,
    Follow,
    Orbit,
    Shot,
    Top,
    Tracks,
    View,
)
from flight_replay.scene.tempo import Hold, Tempo, TimeMap
from tests.test_scene_camera import circling


def _tracks() -> Tracks:
    return Tracks(
        [circling("101", radius=150, speed=40), circling("102", radius=150, speed=40, phase=0.6,
                                                         alt=120)],
        16 / 9,
    )  # fmt: skip


def _frame(v: View) -> np.ndarray:
    f, r, u = v.basis()
    return np.column_stack([r, u, -f])


def _frame_turn(a: View, b: View) -> float:
    """Degrees the whole camera frame turns from ``a`` to ``b``."""
    m = _frame(a).T @ _frame(b)
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(m) - 1) / 2))))


def _sight(v: View, points: np.ndarray) -> np.ndarray:
    """Directions (N, 3) to ``points`` in the camera's own frame."""
    q = points - v.eye
    return (q / np.linalg.norm(q, axis=1, keepdims=True)) @ _frame(v)


def _worst_steps(director: Director, tracks: Tracks, paces: np.ndarray, idx: list[int]):
    """Largest turn of the camera frame and largest move of a subject's
    direction in the picture from one pace to the next, degrees."""
    frame = subject = 0.0
    prev = None
    for p in paces:
        t = float(director.tempo.flight(float(p)))
        v = director.view_pace(float(p), tracks)
        d = _sight(v, tracks.positions(idx, np.array([t]))[:, 0])
        if prev is not None:
            frame = max(frame, _frame_turn(prev[0], v))
            moved = np.degrees(np.arccos(np.clip(np.sum(d * prev[1], axis=1), -1, 1)))
            subject = max(subject, float(moved.max()))
        prev = (v, d)
    return frame, subject


# Every kind of camera, smoothing kept short so the sweep stays quick. The
# turning orbit's eye passes through east during the blend: opposite the
# picture's up of the top views looking east, where a blend's roll is half a
# turn and a short-way interpolation flips the picture over.
MODES = {
    "orbit": Orbit(target="101"),
    "orbit turning": Orbit(target="101", bearing=15.0, turn_rate=25.0),
    "fit": Fit(smooth=0.3),
    "chase": Chase(target="101", smooth=0.3),
    "fixed": Fixed(north=-300.0, east=50.0, height=5.0, zoom=True, smooth=0.3),
    "follow": Follow(smooth=0.3),
    "top north": Top(smooth=0.3),
    "top heading": Top(up="heading", target="101", smooth=0.3),
    "top 230": Top(up=230.0, smooth=0.3),
    "top 90": Top(up=90.0, smooth=0.3),
}
BLEND = (2.5, 1.0)  # from, seconds: the turning orbit is at bearing 90 at 3.0 s


@pytest.mark.parametrize("first", list(MODES))
def test_blends_between_every_pair_of_cameras_turn_the_frame_smoothly(first):
    """No blend flips the picture: through each, at 1/240 s steps, the whole
    camera frame (line of sight and roll) turns little per step (a flip is
    tens of degrees in one step), and the aircraft both shots show move
    little in the picture."""
    tracks = _tracks()
    steps = np.arange(BLEND[0] - 0.02, BLEND[0] + BLEND[1] + 0.02, 1 / 240)
    for second in MODES:
        if second == first:
            continue
        a, b = MODES[first], MODES[second]
        d = Director([Shot(0.0, a), Shot(BLEND[0], b, blend=BLEND[1])])
        idx = sorted(set(a.framed(tracks)) & set(b.framed(tracks)))  # shown throughout
        frame, subject = _worst_steps(d, tracks, steps, idx)
        assert frame < 2.5, (first, second, frame)
        assert subject < 4.0, (first, second, subject)


@pytest.mark.parametrize("up", [0.0, 90.0, 180.0, 230.0, 315.0])
def test_a_blend_down_from_a_view_straight_down_never_flips(up):
    """Blending from a view straight down with a fixed compass ``up`` to a
    camera whose eye passes the bearing of that up (the picture must roll
    half a turn there) keeps turning the same way: no flip in one frame."""
    tracks = _tracks()
    top = Top(up=up, smooth=0.3)
    orbit = Orbit(target="101", bearing=up - 25.0 * 3.0, turn_rate=25.0)  # at the up at 3 s
    for shots in (
        [Shot(0.0, top), Shot(2.5, orbit, blend=1.0)],
        [Shot(0.0, orbit), Shot(2.5, top, blend=1.0)],
    ):
        d = Director(shots)
        frame, _ = _worst_steps(d, tracks, np.arange(2.45, 3.55, 1 / 240), [0])
        assert frame < 2.5, (up, frame)


# --- blends through slow motion and holds ------------------------------------------


@pytest.mark.parametrize("clock", ["flight", "video"])
@pytest.mark.parametrize("keep", [True, False])
def test_a_blend_slowed_by_the_tempo_turns_with_the_camera(clock, keep):
    """A circling camera keeps turning on video time while the flight is
    slowed; the blend's way round follows it and the eye does not swap
    sides of the aircraft."""
    tracks = _tracks()
    tm = TimeMap([Tempo(0.0, 5.0, 0.25, 0.0)])
    d = Director(
        [Shot(0.0, Orbit(target="101", bearing=0.0)),
         Shot(1.0, Orbit(target="101", bearing=0.0, turn_rate=30.0), blend=2.0, keep=keep,
              clock=clock)],
        tm,
    )  # fmt: skip
    p0, p1 = d.blend_span(1)
    prev, worst = None, 0.0
    for p in np.arange(p0 - 0.1, p1 + 0.1, 1 / 240):
        v = d.view_pace(float(p), tracks)
        off = v.eye - v.target
        if prev is not None:
            worst = max(worst, float(np.linalg.norm(off - prev)))
        prev = off
    assert worst < 0.5  # metres per 1/240 s at 30 m; a swap of sides is tens of metres


def test_a_blend_through_a_hold_keeps_turning_with_the_camera():
    tracks = _tracks()
    tm = TimeMap([], [Hold(2.0, 8.0)])  # the flight stands still for 8 s of video
    d = Director(
        [Shot(0.0, Orbit(target="101", bearing=0.0)),
         Shot(1.0, Orbit(target="101", bearing=0.0, turn_rate=40.0), blend=2.0)],
        tm,
    )  # fmt: skip
    p0, p1 = d.blend_span(1)
    frame, _ = _worst_steps(d, tracks, np.arange(p0, p1, 1 / 240), [0])
    assert frame < 2.5


# --- video clock at [output] speed other than 1 ---------------------------------------


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_turn_rate_counts_video_seconds_at_any_speed(speed):
    tracks = _tracks()
    tm = TimeMap(speed=speed)
    d = Director([Shot(0.0, Orbit(target="101", bearing=0.0, turn_rate=30.0))], tm)
    flight = Director([Shot(0.0, Orbit(target="101", bearing=0.0, turn_rate=30.0,
                                       turn_clock="flight"))], tm)  # fmt: skip

    def bearing(v: View) -> float:
        o = v.eye - v.target
        return math.degrees(math.atan2(o[1], o[0]))

    p = 1.0  # one video second later the pace has moved on by ``speed``
    assert bearing(d.view_pace(p + speed, tracks)) - bearing(d.view_pace(p, tracks)) == (
        pytest.approx(30.0)
    )
    assert bearing(flight.view_pace(p + speed, tracks)) - bearing(
        flight.view_pace(p, tracks)
    ) == pytest.approx(30.0 * speed)


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_digits_and_label_moves_count_video_seconds_at_any_speed(speed):
    from tests.test_tempo import _overlay

    tm = TimeMap(speed=speed)
    ov = _overlay(tm)
    ro = ov.readouts
    ps = np.arange(0.5, 9.5, 1 / 240)
    shown = [ro.field("off_angle", 0, float(p)) for p in ps]
    changes = [ps[k] for k in range(1, len(ps)) if shown[k] != shown[k - 1]]
    assert len(changes) > 4
    assert np.diff(changes).min() / speed >= 0.25 - 1e-6  # four a second of video at most
    pl = ov.config.placement
    assert ov._plan_times() == pytest.approx((pl.dwell * speed, pl.ease * speed))
    g = ov.geometry()
    assert ov.plan_key(g) != _overlay(TimeMap(speed=1.0)).plan_key(g)


# --- fleet scenes and blend_clock --------------------------------------------------------


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_a_shot_at_one_speed_is_the_same_motion_in_flight_seconds(speed):
    """A fleet scene plays at one speed: its shots are told in flight
    seconds, and move as the same shots would on a director that knows the
    speed."""
    tracks = _tracks()
    video = [Shot(0.0, Fit(smooth=0.3)),
             Shot(1.0, Follow(turn_rate=20.0, smooth=0.3), blend=2.0, clock="video")]  # fmt: skip
    knows = Director(video, TimeMap(speed=speed))
    told = [s.at_one_speed(speed) for s in video]
    assert told[1].clock == "flight" and told[1].blend == pytest.approx(2.0 * speed)
    for director in (Director(told), Director(told, TimeMap(speed=speed))):
        assert director.blend_end(1) == pytest.approx(knows.blend_end(1))
        for t in (0.5, 1.0 + 0.3 * speed, 1.0 + 1.7 * speed, 6.0):
            a, b = knows.view(t, tracks), director.view(t, tracks)
            assert np.allclose(a.eye, b.eye, atol=1e-6) and np.allclose(a.up, b.up, atol=1e-9)


def test_fleet_scene_keeps_blend_clock(tmp_path):
    import runpy
    from pathlib import Path

    from flight_replay.scene.fleet.config import load_fleet_scene

    make = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "make_fleet.py"))
    np.savez(tmp_path / "fleet.npz", **make["simulate"](4, 0))
    data = {
        "tracks": {"file": str(tmp_path / "fleet.npz")},
        "output": {"size": "320x180", "speed": 2.0},
        "shot": [{"camera": "follow"},
                 {"from": 1.0, "camera": "follow", "bearing": 90, "blend": 2.0,
                  "blend_clock": "video"}],
    }  # fmt: skip
    s = load_fleet_scene(tmp_path / "s.toml", data)
    assert s.director().blend_end(1) == pytest.approx(5.0)  # two video seconds at speed 2


def test_every_pair_is_listed():
    assert len(list(itertools.permutations(MODES, 2))) == len(MODES) * (len(MODES) - 1)

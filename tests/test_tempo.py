"""Slow motion and holds (``scene/tempo.py``): the time map, how the camera,
the overlay and the frame loop use it, and the scene file's tables. Synthetic
data only; rendering with the ``gpu`` fixture at small sizes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.scene.tempo import Hold, Tempo, TimeMap, on_grid, rate_text, smootherstep
from tests.test_scene_config import write_acmi

runner = CliRunner()


def _numeric_base(tm: TimeMap, t: float, n: int = 200_001) -> float:
    """Pace without holds by brute force: the trapezoid rule on 1 / rate."""
    x = np.linspace(0.0, t, n)
    r = np.array([tm.base_rate(float(v)) for v in x])
    return float(np.trapezoid(1.0 / r, x))


# --- the map --------------------------------------------------------------------------


def test_identity_without_tempo_or_holds():
    tm = TimeMap(speed=2.0)
    assert tm.identity
    assert tm.flight(3.7) == 3.7 and tm.pace(3.7) == 3.7
    times = tm.frame_paces(1.0, 5.0, 30.0)
    from flight_replay.scene.clip import frame_times

    assert np.array_equal(times, frame_times(1.0, 5.0, 30.0, 2.0))  # as a clip without tempo
    assert np.allclose(times, 1.0 + np.arange(60) * 2.0 / 30.0, atol=1e-9, rtol=0)


def test_before_the_first_range_pace_is_flight_time_exactly():
    tm = TimeMap([Tempo(5.0, 6.0, 0.25, 0.5)])
    for t in (0.0, 1.3, 4.5):
        assert tm.base(t) == t
        assert tm.flight(t) == t
        assert tm.pace(t) == t


def test_slowed_range_without_ease_has_the_closed_form_length():
    tm = TimeMap([Tempo(2.0, 3.0, 0.25, 0.0)])
    assert tm.video_length(0.0, 10.0) == pytest.approx(9.0 + 1.0 / 0.25, abs=1e-12)
    assert tm.flight(2.0 + 2.0) == pytest.approx(2.5, abs=1e-12)  # half way through the range


def test_eased_range_length_matches_brute_force():
    tm = TimeMap([Tempo(2.0, 3.0, 0.25, 0.6)])
    assert tm.base(4.0) == pytest.approx(_numeric_base(tm, 4.0), rel=1e-6)
    # each ease takes in 0.6 s of flight at a mean of 1 / rate over the curve
    assert tm.base(10.0) - 10.0 > (1.0 / 0.25 - 1.0)


def test_map_is_monotonic_and_round_trips():
    tm = TimeMap([Tempo(2.0, 3.0, 0.125, 0.5), Tempo(6.0, 7.0, 3.0, 0.4)],
                 [Hold(4.5, 1.0, 0.4), Hold(8.0, 0.5)])  # fmt: skip
    a, b = tm.clip_span(0.0, 10.0)
    ps = np.linspace(a, b, 6000)
    ts = tm.flight(ps)
    assert np.all(np.diff(ts) >= -1e-12)
    held = np.array([tm.held(float(p)) is not None for p in ps])
    assert np.all(np.diff(ts)[~held[:-1] & ~held[1:]] > 0)
    for t in np.linspace(0.0, 10.0, 97):
        if any(abs(t - h.at) < 1e-9 for h in tm.holds):
            continue
        # both ways on the nanosecond grid of frame times (tempo.on_grid)
        assert tm.flight(tm.pace(float(t))) == on_grid(float(t))


def test_ends_are_exact():
    tm = TimeMap([Tempo(1.0, 2.0, 0.25, 0.5)], [Hold(3.0, 1.0, 0.5)], speed=1.5)
    for start, end in ((0.0, 4.0), (1.2, 3.0), (3.0, 3.7)):
        a, b = tm.clip_span(start, end)
        assert tm.flight(a) == pytest.approx(start, abs=1e-12)
        assert tm.flight(b) == pytest.approx(end, abs=1e-12)
        frames = tm.frame_paces(start, end, 30.0)
        assert tm.flight(frames[0]) == pytest.approx(start, abs=1e-12)
        assert len(frames) == round(tm.video_length(start, end) * 30.0)


def test_eased_rate_is_continuous():
    """No jump in rate: the rate changes by at most a small amount from one
    video frame at 240 fps to the next, and its change is smooth too."""
    tm = TimeMap([Tempo(2.0, 3.0, 0.25, 0.5)], [Hold(5.0, 1.0, 0.6)])
    a, b = tm.clip_span(0.0, 7.0)
    ps = np.arange(a, b, 1 / 240)
    r = np.array([tm.rate(float(p)) for p in ps])
    assert r.min() == pytest.approx(0.0)
    assert r.max() == pytest.approx(1.0)
    assert np.abs(np.diff(r)).max() < 0.02
    assert np.abs(np.diff(r, 2)).max() < 5e-4
    # and the flight time it gives has that slope
    ts = tm.flight(ps)
    slope = np.diff(ts) / np.diff(ps)
    mid = 0.5 * (r[1:] + r[:-1])
    assert np.abs(slope - mid).max() < 1e-3


def test_holds_freeze_and_add_their_video_length():
    tm = TimeMap(holds=[Hold(2.0, 1.5)], speed=1.0)
    assert tm.video_length(0.0, 4.0) == pytest.approx(5.5)
    h0, h1 = tm.hold_span(0)
    assert (h0, h1) == pytest.approx((2.0, 3.5))
    for p in np.linspace(h0, h1, 7):
        assert tm.flight(float(p)) == 2.0
        assert tm.rate(float(p)) == 0.0
    assert tm.pace(2.0, "left") == h0 and tm.pace(2.0, "right") == h1
    # an eased hold takes in half its ease of flight on each side and adds the ease
    eased = TimeMap(holds=[Hold(2.0, 1.5, 0.8)])
    assert eased.video_length(0.0, 4.0) == pytest.approx(5.5 + 0.8)
    a, b = eased.hold_span(0)
    assert eased.flight(a - 0.8) == pytest.approx(2.0 - 0.4)
    assert eased.flight(b + 0.8) == pytest.approx(2.0 + 0.4)


def test_a_hold_at_the_clip_end_is_in_the_clip():
    tm = TimeMap(holds=[Hold(4.0, 1.0)])
    assert tm.video_length(0.0, 4.0) == pytest.approx(5.0)
    assert tm.video_length(4.0, 6.0) == pytest.approx(3.0)


def test_speed_composes():
    slow = Tempo(2.0, 3.0, 0.5, 0.0)
    one = TimeMap([slow], [Hold(5.0, 1.0)], speed=1.0)
    two = TimeMap([slow], [Hold(5.0, 1.0)], speed=2.0)
    # flight shown twice as fast, the hold stays one second of video
    assert two.video_length(0.0, 6.0) == pytest.approx((one.video_length(0.0, 6.0) - 1.0) / 2 + 1)


def test_cue_eases_in_and_out_and_names_the_range():
    tm = TimeMap([Tempo(2.0, 3.0, 0.25, 0.5, "on target")], [Hold(4.0, 1.0, 0.0, caption="win")])
    assert tm.cue(tm.pace(1.0)).strength == 0.0
    mid = tm.cue(tm.pace(1.75))
    assert 0.0 < mid.strength < 1.0 and mid.rate == 0.25
    inside = tm.cue(tm.pace(2.5))
    assert inside.strength == 1.0 and inside.caption == "on target" and inside.caption_alpha == 1
    h0, h1 = tm.hold_span(0)
    held = tm.cue(0.5 * (h0 + h1))
    assert held.rate == 0.0 and held.caption == "win" and held.caption_alpha == 1.0
    assert tm.cue(h0).strength == 0.0  # a plain freeze's cue fades in
    strengths = [tm.cue(float(p)).strength for p in np.linspace(0, tm.pace(5.0), 2000)]
    assert np.abs(np.diff(strengths)).max() < 0.05


def test_camera_move_is_smooth_at_both_ends():
    tm = TimeMap(holds=[Hold(2.0, 2.0, orbit=40.0, release=1.0)])
    h0, h1 = tm.hold_span(0)
    assert tm.camera_move(h0 - 0.1) is None
    assert tm.camera_move(h0)[1] == 0.0
    assert tm.camera_move(h1)[1] == 1.0
    assert tm.camera_move(h1 + 1.0) is None
    amounts = [(tm.camera_move(float(p)) or (None, 0.0))[1] for p in np.arange(1.5, 6.0, 0.01)]
    assert np.abs(np.diff(amounts)).max() < 0.02


def test_rate_text():
    assert rate_text(0.25) == "1/4\u00d7"
    assert rate_text(0.125) == "1/8\u00d7"
    assert rate_text(2.0) == "2\u00d7"
    assert rate_text(0.3) == "\u00d70.3"
    assert rate_text(0.25, "decimal") == "\u00d70.25"


@pytest.mark.parametrize(
    ("tempos", "holds", "expected"),
    [
        ([Tempo(2.0, 3.0, 0.25, 0.5), Tempo(3.2, 4.0, 0.5, 0.5)], [], "overlaps the one at 2"),
        ([Tempo(2.0, 3.0, 0.0)], [], "out of range"),
        ([], [Hold(2.0, 1.0, 2.0), Hold(2.5, 1.0, 2.0)], "too close"),
        ([], [Hold(2.0, 0.0)], "hold must be positive"),
        ([], [Hold(2.0, 1.0), Hold(2.0, 1.0)], "same time"),
    ],
)
def test_map_errors(tempos, holds, expected):
    with pytest.raises(ValueError, match=expected):
        TimeMap(tempos, holds)


# --- scene file -------------------------------------------------------------------------

SCENE = """
input = "duel.acmi"

[output]
size = "320x180"
fps = 10

[aircraft_defaults]
trail = 2.0

[[shot]]
camera = "fit"
aircraft = ["101", "102"]
"""


def _scene(tmp_path, extra: str):
    from flight_replay.scene.config import load_scene

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(SCENE + extra)
    return load_scene(tmp_path / "s.toml")


TEMPO = """
[[tempo]]
from = 4.0
to = 5.0
rate = 0.25
ease = 0.5

[[hold]]
at = 6.0
hold = 1.0
orbit = 30
"""


def test_scene_file_tables_and_summary(tmp_path):
    s = _scene(tmp_path, TEMPO)
    tm = s.tempo
    assert tm.tempos[0].rate == 0.25 and tm.holds[0].orbit == 30.0
    assert s.video_s == pytest.approx(tm.video_length(0.0, 10.0))
    assert s.frames == round(s.video_s * 10)
    text = s.summary()
    assert "tempo       4.00 -   5.00 s at 1/4\u00d7" in text
    assert "hold      at   6.00 s for 1 s of video" in text
    assert f"{s.video_s:.2f} s of video (10.00 s without tempo and holds)" in text


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("[[tempo]]\nfrom = 4\nto = 3\nrate = 0.5\n", "tempo[0].to: 3 must be later than from"),
        ("[[tempo]]\nfrom = 4\nto = 5\nrate = 0.5\nspeed = 2\n", "tempo[0].speed: unknown key"),
        ("[[tempo]]\nfrom = 4\nto = 5\n", "tempo[0].rate: required"),
        ("[[tempo]]\nfrom = 4\nto = 5\nrate = 0.001\n", "rate 0.001 is out of range"),
        (
            "[[tempo]]\nfrom = 4\nto = 5\nrate = 0.5\n[[tempo]]\nfrom = 5.2\nto = 6\nrate = 0.5\n",
            "tempo and holds: tempo at 5.2 s overlaps the one at 4 s",
        ),
        ("[[hold]]\nat = 12\nhold = 1\n", "hold[0].at: 12 s is after the end of the file"),
        ("[[hold]]\nat = 2\nhold = 0\n", "hold[0].hold: Input should be greater than 0"),
        ("[[tempo]]\nfrom = 14\nto = 15\nrate = 0.5\n", "tempo[0]: 14 - 15 s is outside the file"),
        ("[[shot]]\nfrom = 3\ncamera = 'fit'\nblend = 1\nblend_clock = 'wall'\n", "blend_clock"),
    ],
)
def test_scene_file_errors(tmp_path, extra, expected):
    from flight_replay.scene.config import SceneError

    with pytest.raises(SceneError) as e:
        _scene(tmp_path, extra)
    assert expected in str(e.value)


def test_check_warns_of_a_blend_through_slow_motion(tmp_path):
    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(
        SCENE + "[[shot]]\nfrom = 3.5\ncamera = 'top'\nblend = 2\n" + TEMPO
    )
    r = runner.invoke(app, ["scene", "check", str(tmp_path / "s.toml")])
    assert r.exit_code == 0, r.output
    assert "runs through the tempo 4-5 s" in r.output
    assert 'blend_clock = "video"' in r.output
    (tmp_path / "s.toml").write_text(
        SCENE + "[[shot]]\nfrom = 3.5\ncamera = 'top'\nblend = 2\nblend_clock = 'video'\n" + TEMPO
    )
    r = runner.invoke(app, ["scene", "check", str(tmp_path / "s.toml")])
    assert "runs through the tempo" not in r.output
    assert "blend 2 s of video" in r.output


# --- camera ----------------------------------------------------------------------------


def _tracks():
    from flight_replay.scene.camera import Subject, Tracks

    def poses(times):
        times = np.asarray(times, float)
        ned = np.stack([20.0 * times, 0.0 * times, -100.0 + 0.0 * times], axis=-1)
        return ned, np.repeat(np.eye(3)[None], len(times), axis=0)

    return Tracks([Subject("101", poses, 1.0, (0.0, 20.0))], 16 / 9)


def test_flight_time_views_are_the_same_whatever_the_tempo():
    from flight_replay.scene.camera import Chase, Director, Fit, Shot

    tracks = _tracks()
    shots = [Shot(0.0, Fit()), Shot(5.0, Chase(target="101"), blend=2.0)]
    plain = Director(shots)
    slow = Director(shots, TimeMap([Tempo(5.5, 6.5, 0.25, 0.5)], [Hold(3.0, 1.0)]))
    for t in (1.0, 3.0, 5.2, 6.0, 6.9, 9.0):
        a, b = plain.view(t, tracks), slow.view(t, tracks)
        assert np.allclose(a.eye, b.eye, atol=1e-9) and np.allclose(a.target, b.target)
        b2 = slow.view_pace(slow.tempo.pace(t), tracks)
        assert np.allclose(a.eye, b2.eye, atol=1e-9)


def test_hold_orbit_and_push_about_the_point_looked_at():
    from flight_replay.scene.camera import Director, Fit, Shot

    tracks = _tracks()
    tm = TimeMap(holds=[Hold(3.0, 2.0, orbit=40.0, push=0.8, release=1.0)])
    d = Director([Shot(0.0, Fit())], tm)
    base = Director([Shot(0.0, Fit())]).view(3.0, tracks)
    h0, h1 = tm.hold_span(0)
    first = d.view_pace(h0, tracks)
    assert np.allclose(first.eye, base.eye)
    end = d.view_pace(h1, tracks)
    a, b = base.eye - base.target, end.eye - end.target
    assert np.linalg.norm(b) == pytest.approx(0.8 * np.linalg.norm(a))
    turned = math.degrees(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))
    assert turned == pytest.approx(40.0)
    # back on the shot's own view once released
    after = d.view_pace(h1 + 1.0, tracks)
    plain_after = Director([Shot(0.0, Fit())]).view(float(tm.flight(h1 + 1.0)), tracks)
    assert np.allclose(after.eye, plain_after.eye)
    # and no jump through the hold and the release
    eyes = np.array(
        [d.view_pace(float(p), tracks).eye for p in np.arange(h0 - 0.2, h1 + 1.2, 1 / 60)]
    )
    assert np.linalg.norm(np.diff(eyes, axis=0), axis=1).max() < 2.0


def test_orbit_turns_on_video_time_unless_told():
    from flight_replay.scene.camera import Orbit

    tracks = _tracks()
    video = Orbit(target="101", turn_rate=30.0)
    flight = Orbit(target="101", turn_rate=30.0, turn_clock="flight")
    v = video.view_at(2.0, 3.0, tracks)  # flight 2 s, pace 3 s: turned by 3 s of video
    f = flight.view(3.0, tracks)
    assert np.allclose(v.eye - v.target, f.eye - f.target)
    assert np.allclose(flight.view_at(2.0, 3.0, tracks).eye, flight.view(2.0, tracks).eye)
    assert not np.allclose(video.view_at(2.0, 3.0, tracks).eye, video.view(2.0, tracks).eye)


def test_blend_counted_in_video_seconds():
    from flight_replay.scene.camera import Chase, Director, Fit, Shot

    tm = TimeMap([Tempo(4.0, 8.0, 0.25, 0.0)])
    shots = [Shot(0.0, Fit()), Shot(5.0, Chase(target="101"), blend=1.0, clock="video")]
    d = Director(shots, tm)
    p0 = tm.pace(5.0)
    assert d.blending(5.0) == pytest.approx(0.0)
    assert d.blending(float(tm.flight(p0 + 0.5))) == pytest.approx(0.5)
    assert d.blend_end(1) == pytest.approx(5.25)  # one video second at 1/4
    flight_clock = Director([shots[0], Shot(5.0, Chase(target="101"), blend=1.0)], tm)
    assert flight_clock.blending(5.5) == pytest.approx(0.5)


# --- overlay ------------------------------------------------------------------------------


def _overlay(tempo: TimeMap | None, config=None):
    """The synthetic duel's overlay (``tests.test_overlay.duel_scene``), with
    the camera and the overlay on ``tempo``."""
    from flight_replay.scene.camera import Director, Fit, Shot, Tracks
    from flight_replay.scene.overlay import Overlay
    from flight_replay.scene.screen import Projector
    from tests.test_overlay import duel_scene

    aircraft, ov = duel_scene(config)
    if tempo is None:
        return ov
    tracks = Tracks([ac.subject((0.0, 0.0, 0.0), str(i)) for i, ac in enumerate(aircraft)],
                    960 / 540)  # fmt: skip
    director = Director([Shot(0.0, Fit(bearing=200.0, elevation=60.0, margin=0.45))], tempo)
    projector = Projector(aircraft, (0.0, 0.0, 0.0), (960, 540),
                          lambda p: director.view_pace(p, tracks), tracks.keys)  # fmt: skip
    return Overlay(ov.config, ov.members, projector, [a.flight for a in aircraft], 10.0, [],
                   tempo)  # fmt: skip


def test_digits_keep_their_video_pace_in_slow_motion():
    """Digits change at most ``digit_rate`` times a second of video, also
    in slow motion: per second of flight they may change four times as
    often at 1/4."""
    tm = TimeMap([Tempo(3.0, 7.0, 0.25, 0.0)])
    ov = _overlay(tm)
    ro = ov.readouts
    p0, p1 = tm.pace(3.5), tm.pace(6.5)
    ps = np.arange(p0, p1, 1 / 120)
    shown = [ro.field("off_angle", 0, float(p)) for p in ps]
    changes = [ps[k] for k in range(1, len(ps)) if shown[k] != shown[k - 1]]
    assert len(changes) > 8  # it moves
    gaps = np.diff(changes)
    assert gaps.min() >= 0.25 - 1e-6  # four times a second of video at most
    # and the ticks follow video time: some changes lie between flight ticks of 0.25 s
    flight_at = np.array([tm.flight(float(c)) for c in changes])
    assert np.diff(flight_at).min() < 0.25 / 2


def test_label_moves_take_their_video_time_in_slow_motion():
    """A label move eases over ``placement.ease`` seconds of video: planned on
    a grid of pace, the plan's steps are 0.1 s of video in slow motion."""
    tm = TimeMap([Tempo(2.0, 8.0, 0.25, 0.0)])
    ov = _overlay(tm)
    g = ov.geometry()
    assert np.diff(g.times).max() <= 0.1 + 1e-9
    assert g.times[-1] == pytest.approx(tm.pace(10.0, "right"))


def test_overlay_flight_quantities_follow_the_flight_time():
    """The clock and the scoring states are taken at the frame's flight time."""
    tm = TimeMap([Tempo(3.0, 7.0, 0.25, 0.3)], [Hold(5.0, 1.0)])
    ov = _overlay(tm)
    plain = _overlay(None)
    for t in (2.0, 4.0, 5.0, 6.5):
        p = tm.pace(t)
        assert ov.readouts.states(float(tm.flight(p))) == plain.readouts.states(t)
        assert ov.clock.text(float(tm.flight(p))) == plain.clock.text(t)


# --- frames (GPU) --------------------------------------------------------------------------

FRAME_SCENE = """
[overlay]
title = { text = "tempo" }
[overlay.placement]
cache = false
"""


def test_3d_frame_at_a_flight_time_is_the_same_whatever_the_tempo(gpu, tmp_path):
    from flight_replay.scene.clip import render_frame

    plain = _scene(tmp_path, "")
    slow = _scene(
        tmp_path, "[[tempo]]\nfrom = 3\nto = 5\nrate = 0.25\n[[hold]]\nat = 6\nhold = 1\n"
    )
    ra, rb = plain.renderer(), slow.renderer()
    tm = slow.tempo
    for t in (2.0, 4.2, 6.0):
        a = render_frame(ra, t).copy()
        b = render_frame(rb, tm.pace(t)).copy()
        assert np.array_equal(a, b)


def test_frame_pool_gives_the_frames_of_one_process_with_tempo(gpu, tmp_path):
    from flight_replay.scene.clip import render_frame
    from flight_replay.scene.pool import FramePool

    s = _scene(tmp_path, FRAME_SCENE.replace("[overlay]", TEMPO + "\n[overlay]")
               + '[overlay.tempo]\nstyle = "bars"\n')  # fmt: skip
    times = s.tempo.frame_paces(3.5, 7.5, 4.0)
    renderer = s.renderer()
    overlay = s.overlay(renderer)
    alone = [render_frame(renderer, float(p), overlay).copy() for p in times]
    with FramePool(s, 2) as pool:
        made = [f.copy() for f in pool.frames(times)]
    assert len(made) == len(alone)
    for a, b in zip(alone, made, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("style", ["readout", "boxed", "bars", "desaturate", "vignette", "tape"])
def test_every_cue_style_draws_and_fades_with_the_rate(gpu, tmp_path, style):
    from flight_replay.scene.clip import render_frame

    s = _scene(tmp_path, TEMPO + FRAME_SCENE + f'[overlay.tempo]\nstyle = "{style}"\n')
    plain = _scene(tmp_path, FRAME_SCENE)
    renderer, base = s.renderer(), plain.renderer()
    ov, ov_plain = s.overlay(renderer), plain.overlay(base)
    tm = s.tempo
    # before any range the cue is not drawn: the clock area (top right) is as without
    # tempo (the data blocks may sit elsewhere: their way is worked out over the
    # whole file, slow motion included)
    a = render_frame(renderer, tm.pace(1.0), ov)
    b = render_frame(base, 1.0, ov_plain)
    top = (slice(0, 40), slice(a.shape[1] // 2, None))
    assert np.array_equal(a[top], b[top])
    inside = render_frame(renderer, tm.pace(4.5), ov)
    plain_inside = render_frame(base, 4.5, ov_plain)
    assert not np.array_equal(inside, plain_inside)


def test_cli_frame_by_video_time_inside_a_hold(gpu, tmp_path):
    s = _scene(tmp_path, TEMPO)
    h0, _ = s.tempo.hold_span(0)
    video = (h0 + 0.5) / s.speed
    out = tmp_path / "f.png"
    r = runner.invoke(app, ["scene", "frame", "--scene", str(tmp_path / "s.toml"), "--video",
                            str(video), "-o", str(out)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "t = 6 s" in r.output and "hold" in r.output
    r = runner.invoke(app, ["scene", "frame", "--scene", str(tmp_path / "s.toml"), "-o", str(out)])
    assert r.exit_code != 0 and "either --at" in r.output


def test_preview_shows_the_tempo(gpu, tmp_path):
    from flight_replay.scene.sheet import panel_infos

    s = _scene(tmp_path, TEMPO)
    d = s.director()
    h0, h1 = s.tempo.hold_span(0)
    infos = panel_infos(d, [s.tempo.pace(2.0), s.tempo.pace(4.5), 0.5 * (h0 + h1)])
    assert [i.tempo for i in infos] == ["", "1/4\u00d7", "HOLD 0.5 s"]
    out = tmp_path / "sheet.png"
    r = runner.invoke(app, ["scene", "preview", "--scene", str(tmp_path / "s.toml"), "-o",
                            str(out), "--count", "4", "--panel-width", "160"])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "s of video" in r.output or out.exists()
    r = runner.invoke(app, ["scene", "preview", "--scene", str(tmp_path / "s.toml"), "-o",
                            str(out), "--strip", str(h0 + 0.2), "--video", "--count", "3",
                            "--panel-width", "160"])  # fmt: skip
    assert r.exit_code == 0, r.output


def test_smootherstep_ends():
    assert smootherstep(0.0) == 0.0 and smootherstep(1.0) == 1.0 and smootherstep(0.5) == 0.5


@pytest.mark.parametrize("ease", [0.0, 0.6])
def test_a_hold_at_the_clip_end_brings_its_camera_move_to_rest(ease):
    """No frame follows the hold, so ``release`` has nothing to do: the move
    eases to its end and is at rest by the clip's last frame."""
    tm = TimeMap([], [Hold(10.0, 3.0, ease, orbit=30, release=1.0)])
    paces = tm.frame_paces(5.0, 10.0, 30.0)
    amount = np.array([m[1] if (m := tm.camera_move(float(p))) else 0.0 for p in paces])
    steps = np.diff(amount)
    assert amount[-1] > 0.9999 and np.all(steps >= 0)
    assert steps[-1] < 0.01 * steps.max()


@pytest.mark.parametrize("ease", [0.0, 0.3])
@pytest.mark.parametrize("at", [4.5, 4.05, 3.8, 5.2])  # inside, at the edge, in the eases
def test_a_hold_inside_a_slowed_range_composes(at, ease):
    """A hold whose ``at`` lies in a [[tempo]] range (or its ease) works: the
    map stays monotonic and continuous, stops exactly at ``at`` and adds the
    hold's video seconds to the slowed length."""
    slow = Tempo(4.0, 5.0, 0.25, 0.5)
    tm = TimeMap([slow], [Hold(at, 1.0, ease)], speed=1.0)
    alone = TimeMap([slow], speed=1.0)
    assert tm.video_length(0.0, 8.0) == pytest.approx(alone.video_length(0.0, 8.0) + 1.0 + ease)
    a, b = tm.clip_span(0.0, 8.0)
    ps = np.linspace(a, b, 40_001)
    ts = tm.flight(ps)
    assert np.all(np.diff(ts) >= -1e-12)
    assert np.abs(np.diff(ts)).max() < 1e-3  # no jump
    h0, h1 = tm.hold_span(0)
    for p in np.linspace(h0, h1, 5):
        assert tm.flight(float(p)) == at
    for t in (2.0, 3.9, 4.3, 4.9, 5.4, 7.0):
        if abs(t - at) > 0.2:
            assert tm.flight(tm.pace(t)) == pytest.approx(t, abs=1e-9)


def test_3d_frames_of_a_hold_inside_a_slowed_range(gpu, tmp_path):
    """The held frames are the frame at the hold's flight time."""
    from flight_replay.scene.clip import render_frame

    plain = _scene(tmp_path, "")
    slow = _scene(
        tmp_path, "[[tempo]]\nfrom = 3\nto = 5\nrate = 0.25\n[[hold]]\nat = 4\nhold = 1\n"
    )
    tm = slow.tempo
    ra, rb = plain.renderer(), slow.renderer()
    want = render_frame(ra, 4.0).copy()
    h0, h1 = tm.hold_span(0)
    for p in (h0, 0.5 * (h0 + h1), h1):
        assert np.array_equal(render_frame(rb, p).copy(), want)


def test_check_counts_the_gap_between_win_and_cut_in_video_seconds(tmp_path):
    from flight_replay.scene.shotcheck import changes_in_scoring

    ev = {"aircraft": [], "duel": {"scoring": [], "winner": {"t": 5.0, "aircraft": "101"}}}
    cut = '[[shot]]\nfrom = 5.3\ncamera = "orbit"\n'
    plain = _scene(tmp_path, cut)
    assert any("at the win" in w for w in changes_in_scoring(plain.director(), ev))
    held = _scene(tmp_path, cut + "[[hold]]\nat = 5.0\nhold = 1.5\n")
    assert not changes_in_scoring(held.director(), ev)  # the win is seen 1.5 s before the cut
    slowed = _scene(tmp_path, cut + "[[tempo]]\nfrom = 4.5\nto = 6\nrate = 0.25\nease = 0\n")
    assert not changes_in_scoring(slowed.director(), ev)  # 0.3 s of flight is 1.2 s of video


def test_check_lists_the_last_shot_to_the_clip_end(tmp_path):
    _scene(tmp_path, "")
    (tmp_path / "s.toml").write_text(SCENE.replace("fps = 10", "fps = 10\nto = 6.5"))
    from flight_replay.scene.config import load_scene

    s = load_scene(tmp_path / "s.toml")
    assert s.shot_end(len(s.shots) - 1) == 6.5
    assert "0.00 -   6.50 s" in s.summary()


# --- holds one after another ------------------------------------------------------------


def test_consecutive_hold_moves_carry_on_from_where_the_camera_is():
    """A hold's camera move that starts while the last one's returns goes on
    from where the camera is: no jump."""
    from flight_replay.scene.camera import Director, Orbit, Shot

    tracks = _tracks()
    tm = TimeMap(holds=[Hold(1.0, 1.0, orbit=90.0), Hold(1.2, 1.0, orbit=90.0)])
    d = Director([Shot(0.0, Orbit(target="101"))], tm)
    prev, worst = None, 0.0
    for p in np.arange(0.5, tm.pace(3.0), 1 / 240):
        v = d.view_pace(float(p), tracks)
        o = v.eye - v.target
        bearing = math.degrees(math.atan2(o[1], o[0]))
        if prev is not None:
            worst = max(worst, abs((bearing - prev + 180.0) % 360.0 - 180.0))
        prev = bearing
    assert worst < 1.5
    # each move alone is as before
    one = TimeMap(holds=[Hold(1.0, 1.0, orbit=90.0)])
    assert len(tm.camera_moves(tm.hold_span(1)[0] + 0.1)) == 2
    assert len(one.camera_moves(one.hold_span(0)[1])) == 1


def test_a_cut_ends_only_the_moves_of_holds_before_it():
    from flight_replay.scene.camera import Director, Orbit, Shot

    tm = TimeMap(holds=[Hold(1.0, 1.0, orbit=90.0), Hold(1.5, 1.0, orbit=-40.0)])
    tracks = _tracks()
    shots = [Shot(0.0, Orbit(target="101")), Shot(1.2, Orbit(target="101", bearing=200.0))]
    d, plain = Director(shots, tm), Director(shots)
    h1 = tm.hold_span(1)[1]
    v, base = d.view_pace(h1, tracks), plain.view(1.5, tracks)
    a, b = base.eye - base.target, v.eye - v.target
    turned = math.degrees(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))
    assert (turned + 180.0) % 360.0 - 180.0 == pytest.approx(-40.0)


def test_rate_readout_colour_is_an_option():
    """The rate is cyan unless the scene says otherwise; a bad colour is refused."""
    import pytest
    from pydantic import ValidationError

    from flight_replay.scene.overlay.config import TempoOptions
    from flight_replay.scene.overlay.elements import rgba

    assert rgba(TempoOptions().color)[:3] == (0x4F, 0xE3, 0xF0)
    assert rgba(TempoOptions(color="#fff").color)[:3] == (255, 255, 255)
    with pytest.raises(ValidationError):
        TempoOptions(color="cyan")

"""Camera modes, shots and blends of the 3D scene: geometry only, no GPU.

Aircraft are analytic tracks (circles, straight legs), so every check can
project the points with the view the camera returns and compare.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from flight_replay.scene.camera import (
    CAMERAS,
    NORTH,
    UP,
    Chase,
    Director,
    Fit,
    Fixed,
    Orbit,
    Shot,
    Subject,
    Top,
    Tracks,
    View,
    blend_views,
    describe_cameras,
    ease,
    lowpass,
    smooth_upper,
    tan_needed,
)


def _rot(psi: np.ndarray) -> np.ndarray:
    """Body-to-earth rotations, level, heading ``psi`` (rad)."""
    r = np.zeros((len(psi), 3, 3))
    r[:, 0, 0], r[:, 0, 1] = np.cos(psi), -np.sin(psi)
    r[:, 1, 0], r[:, 1, 1] = np.sin(psi), np.cos(psi)
    r[:, 2, 2] = 1.0
    return r


def circling(key, radius=100.0, speed=30.0, alt=100.0, centre=(0.0, 0.0), phase=0.0, size=3.0):
    """A level right-hand circle (clockwise from above)."""
    w = speed / radius

    def pose(t):
        t = np.asarray(t, dtype=np.float64)
        a = phase + w * t
        ned = np.stack(
            [centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a), np.full_like(t, -alt)],
            axis=-1,
        )
        return ned, _rot(a + np.pi / 2)

    return Subject(key, pose, size)


def straight(key, start=(0.0, 0.0), heading_deg=90.0, speed=30.0, alt=100.0, size=3.0, wobble=0.0):
    """A level straight leg; ``wobble`` adds a fast sideways shake, metres."""
    h = math.radians(heading_deg)

    def pose(t):
        t = np.asarray(t, dtype=np.float64)
        side = wobble * np.sin(2 * np.pi * 7.0 * t)
        ned = np.stack(
            [
                start[0] + speed * t * math.cos(h) - side * math.sin(h),
                start[1] + speed * t * math.sin(h) + side * math.cos(h),
                np.full_like(t, -alt),
            ],
            axis=-1,
        )
        return ned, _rot(np.full_like(t, h))

    return Subject(key, pose, size)


def duel(aspect=16 / 9) -> Tracks:
    """Two aircraft circling apart at different heights and sizes."""
    return Tracks(
        [
            circling("101", radius=120.0, size=4.0),
            circling("102", radius=60.0, centre=(80.0, 40.0), phase=2.0, alt=160.0, size=2.0),
        ],
        aspect,
    )


def inside(view: View, points, radii, aspect: float, margin: float) -> np.ndarray:
    """How far (metres) each sphere is inside the frame less the margin;
    negative = partly outside."""
    f, r, u = view.basis()
    q = np.atleast_2d(points) - view.eye
    z, x, y = q @ f, np.abs(q @ r), np.abs(q @ u)
    ty = (1 - margin) * math.tan(math.radians(view.fov) / 2)
    out = []
    for t, c in ((aspect * ty, x), (ty, y)):
        a = math.atan(t)
        out.append(z * math.sin(a) - c * math.cos(a) - np.asarray(radii))
    return np.minimum(*out)


# --- views and projection ---------------------------------------------------------


def test_view_projects_to_the_frame():
    v = View(np.array([0.0, 0.0, -10.0]), np.array([100.0, 0.0, -10.0]), UP, 40.0)
    xy, z = v.project(np.array([[100.0, 0.0, -10.0]]), 2.0)
    assert xy[0] == pytest.approx([0.0, 0.0]) and z[0] == pytest.approx(100.0)
    top_edge = 100.0 * math.tan(math.radians(20.0))
    xy, _ = v.project(np.array([[100.0, 2 * top_edge, -10.0 - top_edge]]), 2.0)
    assert xy[0] == pytest.approx([1.0, 1.0])  # east is right; twice as wide as high
    px = v.pixels(np.array([[100.0, 0.0, -10.0 - top_edge]]), (200, 100))
    assert px[0] == pytest.approx([100.0, 0.0])


def test_basis_never_degenerates():
    """Looking straight down with the world's up: north becomes the picture's up."""
    v = View(np.array([0.0, 0.0, -100.0]), np.zeros(3), UP, 40.0)
    f, r, u = v.basis()
    assert f == pytest.approx([0, 0, 1]) and u == pytest.approx(NORTH)
    assert np.cross(r, u) == pytest.approx(-f)  # right-handed: right x up = backwards


# --- smoothing -------------------------------------------------------------------


def test_lowpass_is_zero_phase_and_bounded():
    t = np.linspace(0.0, 2.0, 41)
    ramp = 3.0 * t + 1.0
    n = 10
    out = lowpass(ramp, n)
    assert out == pytest.approx(ramp[n:-n])  # no lag on a straight line
    rng = np.random.default_rng(3)
    noisy = rng.normal(size=60)
    out = lowpass(noisy, 5)
    windows = np.lib.stride_tricks.sliding_window_view(noisy, 11)
    assert (out >= windows.min(axis=1) - 1e-12).all() and (out <= windows.max(axis=1) + 1e-12).all()
    bump = np.exp(-(((np.arange(41) - 20) / 4.0) ** 2))  # symmetric about the middle
    smooth = lowpass(bump, 6)
    assert smooth == pytest.approx(smooth[::-1])  # stays symmetric: no shift in time


def test_smooth_upper_never_below():
    rng = np.random.default_rng(4)
    values = rng.random(100)
    n = 6
    out = smooth_upper(values, n)
    assert (out >= values[2 * n : -2 * n] - 1e-12).all()


def test_lowpass_ignores_missing_samples():
    v = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    assert lowpass(v, 2)[0] == pytest.approx(3.0)


# --- modes ------------------------------------------------------------------------


def test_orbit_geometry():
    tracks = Tracks([straight("a", alt=200.0)], 1.0)
    cam = Orbit(range_m=100.0, bearing=90.0, elevation=30.0)
    v = cam.view(0.0, tracks)
    assert v.target == pytest.approx([0.0, 0.0, -200.0])
    assert v.eye == pytest.approx([0.0, 100 * math.cos(math.radians(30)), -250.0])
    low = Orbit(range_m=50.0, elevation=-80.0).view(0.0, Tracks([straight("a", alt=10.0)], 1.0))
    assert low.eye[2] <= -1.0  # never under the ground
    assert Orbit.model_validate({"range": 60, "target": 101}).target == "101"


@pytest.mark.parametrize("aspect", [16 / 9, 1.0, 9 / 16, 2.4])
@pytest.mark.parametrize("margin", [0.0, 0.25, 0.5])
def test_fit_keeps_all_aircraft_in_frame(aspect, margin):
    tracks = duel(aspect)
    cam = Fit(bearing=130.0, elevation=25.0, margin=margin, fov=35.0)
    tightest = []
    for t in np.arange(0.0, 20.0, 0.7):
        v = cam.view(float(t), tracks)
        p = tracks.positions([0, 1], np.array([t]))[:, 0]
        slack = inside(v, p, tracks.radius, aspect, margin)
        assert (slack > -1e-6).all(), (t, slack)
        tightest.append(slack.min())
        assert v.eye[2] < 0  # above the ground
    # Smoothing only adds room; without it the fit is exact.
    exact = Fit(bearing=130.0, elevation=25.0, margin=margin, fov=35.0, smooth=0.0)
    v = exact.view(3.0, tracks)
    p = tracks.positions([0, 1], np.array([3.0]))[:, 0]
    assert inside(v, p, tracks.radius, aspect, margin).min() == pytest.approx(0.0, abs=1e-6)


def test_fit_chooses_aircraft_and_limits_distance():
    tracks = Tracks([straight("a"), straight("b", start=(5000.0, 0.0))], 16 / 9)
    v = Fit(aircraft=["a"], smooth=0.0).view(1.0, tracks)
    assert v.target == pytest.approx(tracks.positions([0], np.array([1.0]))[0, 0])
    far = Fit(max_range=500.0).view(1.0, tracks)
    assert np.linalg.norm(far.eye - far.target) == pytest.approx(500.0)
    near = Fit(aircraft=["a"], min_range=80.0).view(1.0, tracks)
    assert np.linalg.norm(near.eye - near.target) == pytest.approx(80.0)
    with pytest.raises(ValueError, match="min_range"):
        Fit(min_range=100.0, max_range=50.0)


def test_fit_smoothing_has_no_lag_and_removes_jitter():
    """Two aircraft in formation with a fast shake: the smoothed camera moves
    with them (no lag on a straight line) and pumps far less than the raw fit."""

    def tracks(wobble):
        return Tracks(
            [
                straight("a", wobble=wobble),
                straight("b", start=(60.0, 0.0), wobble=-wobble),
            ],
            16 / 9,
        )  # fmt: skip

    calm = tracks(0.0)
    v = Fit().view(5.0, calm)
    raw = calm.positions([0, 1], np.array([5.0]))[:, 0].mean(axis=0)
    assert v.target == pytest.approx(raw)  # straight and level: no lag
    shaky = tracks(4.0)
    times = np.arange(4.0, 6.0, 1 / 30)
    dist = {
        s: np.array([np.linalg.norm(Fit(smooth=s).view(t, shaky).eye) for t in times])
        for s in (0.0, 1.5)
    }
    jerk = {s: np.abs(np.diff(d, 2)).max() for s, d in dist.items()}
    assert jerk[1.5] < 0.05 * jerk[0.0]


def test_chase_stays_behind_through_a_turn():
    tracks = Tracks([circling("a", radius=80.0, speed=40.0)], 16 / 9)
    for follow in ("heading", "track"):
        cam = Chase(range_m=40.0, elevation=10.0, smooth=1.5, follow=follow)
        for t in np.arange(0.5, 15.0, 0.5):
            v = cam.view(float(t), tracks)
            _, rot = tracks.poses(0, np.array([t]))
            nose = rot[0, :, 0]
            back = (v.eye - v.target) * np.array([1.0, 1.0, 0.0])
            back /= np.linalg.norm(back)
            assert back @ nose == pytest.approx(-1.0, abs=2e-3)  # directly behind
            assert v.eye[2] < v.target[2]  # above it
            assert np.linalg.norm(v.eye - v.target) == pytest.approx(40.0)


def test_chase_side_bearing():
    tracks = Tracks([straight("a", heading_deg=0.0)], 1.0)
    v = Chase(bearing=90.0, elevation=0.0).view(1.0, tracks)  # clockwise from behind: left
    assert (v.eye - v.target) == pytest.approx([0.0, -30.0, 0.0])


def test_top_is_north_up_or_heading_up():
    tracks = Tracks([straight("a", heading_deg=90.0), straight("b", start=(200.0, 0.0))], 1.5)
    v = Top().view(2.0, tracks)
    f, r, u = v.basis()
    assert f == pytest.approx([0, 0, 1]) and u == pytest.approx(NORTH)
    assert r == pytest.approx([0, 1, 0])  # east to the right
    xy, _ = v.project(tracks.positions([0, 1], np.array([2.0]))[:, 0], 1.5)
    assert xy[1, 1] > xy[0, 1]  # b, north of a, is higher in the picture
    assert np.abs(xy).max() <= 0.75 + 1e-9
    v = Top(up="heading", target="a").view(2.0, tracks)
    assert v.basis()[2] == pytest.approx([0, 1, 0])  # flying east: east is up
    assert v.up == pytest.approx([0, 1, 0])
    v = Top(up=135.0).view(2.0, tracks)  # a fixed bearing: south-east is up
    assert v.basis()[2] == pytest.approx([-math.sqrt(0.5), math.sqrt(0.5), 0])
    assert Top.model_validate({"up": 270}).up == 270.0
    assert Top.model_validate({"up": "track"}).up == "track"


def test_fixed_camera_aims_and_zooms():
    tracks = duel(16 / 9)
    cam = Fixed(north=-400.0, east=50.0, height=5.0)
    v = cam.view(4.0, tracks)
    assert v.eye == pytest.approx([-400.0, 50.0, -5.0]) and v.fov == 40.0
    zoom = Fixed(north=-400.0, east=50.0, height=5.0, zoom=True, fov_min=2.0, fov_max=90.0)
    fovs = []
    for t in np.arange(0.0, 20.0, 1.0):
        v = zoom.view(float(t), tracks)
        p = tracks.positions([0, 1], np.array([t]))[:, 0]
        assert inside(v, p, tracks.radius, 16 / 9, 0.25).min() > -1e-6
        fovs.append(v.fov)
    assert min(fovs) < max(fovs) < 90.0  # it zooms, within its limits
    clamped = Fixed(north=-400.0, zoom=True, fov_max=5.0).view(4.0, tracks)
    assert clamped.fov == 5.0
    with pytest.raises(ValueError, match="fov_min"):
        Fixed(fov_min=50.0, fov_max=40.0)


# --- blends and the director -----------------------------------------------------


def _path(a: View, b: View, steps: int = 400) -> list[View]:
    return [blend_views(a, b, ease(s)) for s in np.linspace(0.0, 1.0, steps)]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        # Opposite sides, both low: the eye goes round, not through the target.
        (Orbit(bearing=0.0, elevation=5.0, range_m=80.0), Orbit(bearing=180.0, elevation=5.0)),
        # Into a camera looking straight down, from the side that turns the picture most.
        (Fit(bearing=0.0, elevation=20.0), Top()),
        (Fit(bearing=200.0, elevation=20.0), Top(up="heading")),
        (Top(), Chase(range_m=20.0)),
        (Fixed(north=-300.0, height=2.0), Chase(elevation=-30.0)),
    ],
)
def test_blends_are_continuous_and_stay_up(a, b):
    tracks = duel(16 / 9)
    va, vb = a.view(5.0, tracks), b.view(5.0, tracks)
    path = _path(va, vb)
    assert path[0] is va and path[-1] is vb
    for p, q in itertools.pairwise(path):
        assert np.linalg.norm(q.eye - p.eye) < 0.03 * max(np.linalg.norm(vb.eye - va.eye), 50.0)
        assert np.linalg.norm(q.target - p.target) < 0.03 * max(
            np.linalg.norm(vb.target - va.target), 1.0
        )
        assert p.basis()[2] @ q.basis()[2] > 0.99  # the picture never flips
        assert q.eye[2] <= -1.0  # never below the ground
        assert np.linalg.norm(q.eye - q.target) > 1.0  # never through the target


def test_blend_keeps_the_horizon_level():
    """Two views with the world's up: the blend never rolls the picture."""
    tracks = duel()
    va = Orbit(bearing=10.0, elevation=5.0, range_m=40.0).view(5.0, tracks)
    vb = Fit(bearing=150.0, elevation=60.0).view(5.0, tracks)
    for v in _path(va, vb, 50):
        f, r, _ = v.basis()
        assert abs(r[2]) < 1e-9  # the picture's x axis stays horizontal
        assert np.degrees(np.arcsin(-f[2])) > -90  # never straight down


def test_blend_starts_and_ends_on_the_shots():
    tracks = duel()
    a, b = Fit(), Top()
    d = Director([Shot(0.0, a), Shot(6.0, b, blend=2.0)])
    assert d.active(-1.0) == 0 and d.active(5.99) == 0 and d.active(6.0) == 1
    assert d.blending(7.0) == pytest.approx(0.5) and d.blending(8.0) is None
    before, after = d.view(6.0 - 1e-6, tracks), d.view(6.0 + 1e-6, tracks)
    assert np.linalg.norm(after.eye - before.eye) < 0.01
    assert after.basis()[2] @ before.basis()[2] == pytest.approx(1.0, abs=1e-6)
    end = d.view(8.0, tracks)
    assert end.eye == pytest.approx(b.view(8.0, tracks).eye)
    cut = Director([Shot(0.0, a), Shot(6.0, b)])
    assert cut.view(6.0, tracks).eye == pytest.approx(b.view(6.0, tracks).eye)
    with pytest.raises(ValueError, match="in order"):
        Director([Shot(3.0, a), Shot(1.0, b)])


def test_tracks_name_their_aircraft():
    tracks = duel()
    assert tracks.select(None) == [0, 1] and tracks.index("102") == 1
    with pytest.raises(KeyError, match="aircraft: 101, 102"):
        tracks.index("7")


def test_positions_hold_outside_the_data():
    s = straight("a")
    held = Subject("a", s.pose, 1.0, (0.0, 10.0))
    tracks = Tracks([held], 1.0)
    p = tracks.positions([0], np.array([-5.0, 0.0, 15.0, 10.0]))[0]
    assert p[0] == pytest.approx(p[1]) and p[2] == pytest.approx(p[3])


# --- the list of modes ---------------------------------------------------------------


def test_every_camera_option_has_help():
    items = {c["camera"]: c for c in describe_cameras()}
    assert set(items) == set(CAMERAS) == {"orbit", "fit", "chase", "fixed", "top", "follow"}
    for item in items.values():
        assert item["summary"], item["camera"]
        for o in item["options"]:
            assert o["help"], f"{item['camera']}.{o['name']} has no help comment"
    assert "range" in [o["name"] for o in items["orbit"]["options"]]  # the file's key


# --- keeping the aircraft in view during a blend ------------------------------------


def _apart(aspect=16 / 9) -> Tracks:
    """Two aircraft on parallel legs east, 300 m apart north to south."""
    return Tracks(
        [straight("101", start=(0.0, 0.0), size=3.0), straight("102", start=(300.0, 0.0))],
        aspect,
    )


def _chase_to_top(blend: float, keep: bool = True) -> Director:
    return Director([Shot(0.0, Chase(target="101", range_m=30.0)), Shot(2.0, Top(), blend, keep)])


def _kept_inside(d: Director, tracks: Tracks, t: float) -> float:
    """How far (m) the least kept aircraft is inside the frame less the keeping
    margin at ``t`` (negative: outside)."""
    from flight_replay.scene.camera import KEEP_MARGIN

    i = d.active(t)
    idx, w = d.kept(i, d.blending(t), tracks)
    full = [k for k, wt in zip(idx, w, strict=True) if wt >= 1]
    v = d.view(t, tracks)
    p = tracks.positions(full, np.array([t]))[:, 0]
    return float(inside(v, p, tracks.radius[full], tracks.aspect, KEEP_MARGIN - 1e-6).min())


def test_blend_keeps_both_shots_aircraft_in_view():
    tracks = _apart()
    times = np.linspace(2.0, 3.0, 201)[1:-1]
    plain = _chase_to_top(1.0, keep=False)
    assert min(_kept_inside(plain, tracks, t) for t in times) < -50  # 102 leaves the frame
    kept = _chase_to_top(1.0)
    assert min(_kept_inside(kept, tracks, t) for t in times) > -1e-3


def test_keeping_blend_starts_and_ends_on_the_shots_without_a_pop():
    tracks = _apart()
    d = _chase_to_top(1.0)
    a, b = d.shots[0].camera, d.shots[1].camera
    for t, cam in ((2.0, a), (3.0, b)):
        v, w = d.view(t, tracks), cam.view(t, tracks)
        assert np.allclose(v.eye, w.eye) and v.fov == pytest.approx(w.fov)
    eps = 1e-4
    for t, cam in ((2.0 + eps, a), (3.0 - eps, b)):
        v, w = d.view(t, tracks), cam.view(t, tracks)
        assert np.linalg.norm(v.eye - w.eye) < 0.05 and abs(v.fov - w.fov) < 0.05
    times = np.linspace(2.0, 3.0, 201)
    views = [d.view(t, tracks) for t in times]
    steps = [np.linalg.norm(q.eye - p.eye) for p, q in itertools.pairwise(views)]
    t_fast = times[int(np.argmax(steps))]

    def largest_step(dt):
        vs = [d.view(t, tracks) for t in t_fast + dt * np.arange(-10, 11)]
        return max(np.linalg.norm(q.eye - p.eye) for p, q in itertools.pairwise(vs))

    # Continuous where it moves fastest: steps shrink with the time step.
    assert largest_step(1e-3) / largest_step(2.5e-4) == pytest.approx(4.0, rel=0.25)


def _largest_acceleration(d: Director, tracks: Tracks, dt: float) -> float:
    """Largest change of the eye's velocity between steps ``dt`` apart over
    the blend of ``_chase_to_top``, per second (m/s²)."""
    eyes = np.array([d.view(t, tracks).eye for t in np.arange(2.0, 3.0, dt)])
    velocity = np.diff(eyes, axis=0) / dt
    return float(np.linalg.norm(np.diff(velocity, axis=0), axis=1).max() / dt)


def test_keeping_moves_the_eye_back_without_a_jolt(monkeypatch):
    """Keeping moves the eye back as an aircraft comes to the frame's edge:
    smoothly, its speed changing without a step (``Director.pulls``). A
    step in speed shows as an acceleration that grows as the time step
    shrinks; without the smoothing it does."""
    tracks = _apart()
    smooth = [_largest_acceleration(_chase_to_top(1.0), tracks, dt) for dt in (4e-3, 2e-3)]
    assert smooth[1] < 1.25 * smooth[0]
    monkeypatch.setattr(Director, "pulls", lambda self, i, tracks: (np.array([0.0, 1.0]),
                                                                    np.zeros(2)))  # fmt: skip
    hard = [_largest_acceleration(_chase_to_top(1.0), tracks, dt) for dt in (4e-3, 2e-3)]
    assert hard[1] > 1.7 * hard[0]


def test_keeping_changes_nothing_when_both_shots_frame_everything():
    tracks = duel()
    shots = [Shot(0.0, Fit(bearing=200.0)), Shot(5.0, Fit(bearing=260.0, elevation=40.0), 2.0)]
    kept, plain = Director(shots), Director([*shots[:1], Shot(5.0, shots[1].camera, 2.0, False)])
    for t in np.linspace(5.0, 7.0, 21):
        v, w = kept.view(t, tracks), plain.view(t, tracks)
        assert np.allclose(v.eye, w.eye) and v.fov == pytest.approx(w.fov)


def test_keep_weights_ramp():
    from flight_replay.scene.camera import KEEP_RAMP, keep_weights

    both, only_a, only_b = keep_weights(0.0, [True, True, False], [True, False, True])
    assert (both, only_a, only_b) == (1.0, 1.0, 0.0)
    assert list(keep_weights(KEEP_RAMP, [True, False], [False, True])) == [1.0, 1.0]
    assert list(keep_weights(1.0, [True, False], [False, True])) == [0.0, 1.0]
    w = [keep_weights(e, [False], [True])[0] for e in np.linspace(0, 1, 101)]
    assert all(b >= a for a, b in itertools.pairwise(w))


def test_keeping_pulls_the_eye_straight_back_just_as_far_as_needed():
    from flight_replay.scene.camera import keep_in_view, tan_needed

    a = View(np.array([-30.0, 0.0, -110.0]), np.array([0.0, 0.0, -100.0]), UP, 40.0)
    points = np.array([[0.0, 0.0, -100.0], [0.0, 900.0, -100.0]])
    radius, weight = np.array([3.0, 3.0]), np.array([1.0, 1.0])
    v = keep_in_view(a, points, radius, weight, 16 / 9)
    assert v.fov == 40.0 and np.allclose(v.target, a.target)
    back = a.eye - v.eye
    assert np.allclose(_unit_of(back), _unit_of(a.target - a.eye))  # straight back
    assert tan_needed(v, points, radius, 16 / 9) == pytest.approx(
        math.tan(math.radians(40.0) / 2), rel=1e-6
    )  # just as far as needed
    half = keep_in_view(a, points, radius, np.array([1.0, 0.5]), 16 / 9)
    assert 0 < np.linalg.norm(a.eye - half.eye) < np.linalg.norm(back)  # partly kept: less


def _unit_of(v):
    return v / np.linalg.norm(v)


# --- shot checks: fast blends, lost aircraft -------------------------------------------


def hovering(key, at, size=3.0):
    def pose(t):
        t = np.asarray(t, dtype=np.float64)
        return np.broadcast_to(np.asarray(at, float), (len(t), 3)).copy(), _rot(np.zeros(len(t)))

    return Subject(key, pose, size)


def test_blend_rates_shrink_with_the_blend_and_suggest_a_length():
    from flight_replay.scene.shotcheck import blend_rates

    tracks = Tracks([hovering("1", (0, 0, -100)), hovering("2", (0, 200, -100))], 16 / 9)

    def director(blend):
        return Director(
            [Shot(0.0, Orbit(target="1", range_m=30.0, bearing=0.0)),
             Shot(5.0, Orbit(target="2", range_m=30.0, bearing=180.0), blend)]
        )  # fmt: skip

    short, long = blend_rates(director(1.0), tracks)[0], blend_rates(director(2.0), tracks)[0]
    assert short.eye == pytest.approx(2 * long.eye, rel=0.02)
    assert short.turn == pytest.approx(2 * long.turn, rel=0.02)
    assert short.fast and short.suggest > 1.0
    assert not blend_rates(director(short.suggest), tracks)[0].fast
    assert blend_rates(director(1.0), tracks, speed=2.0)[0].turn == pytest.approx(
        2 * short.turn, rel=1e-6
    )  # per second of video


def test_lost_aircraft_out_of_frame_and_too_small():
    from flight_replay.scene.shotcheck import describe, lost_aircraft

    tracks = _apart()
    d = Director([Shot(0.0, Chase(target="101")), Shot(2.0, Top(max_range=100.0))])
    lost = lost_aircraft(d, tracks, (320, 180), 0.0, 4.0)
    assert [(x.shot, x.key, x.kind) for x in lost] == [
        (1, "101", "out of frame"), (1, "102", "out of frame")
    ]  # fmt: skip
    for x in lost:
        assert x.start == pytest.approx(2.0) and x.end == pytest.approx(4.0)
    far = Director([Shot(0.0, Orbit(target="101", range_m=5000.0))])
    (small,) = lost_aircraft(far, tracks, (320, 180), 0.0, 1.0)
    assert small.kind == "smaller than 4 px"
    lines = describe(d, [], lost[1:], {"102": "B"})
    assert lines == ["shot 2 (top): 102 (B) out of frame 2.00-4.00 s"]


# --- group framing and the follow camera (fleets) ------------------------------------


def test_fit_share_ignores_an_outlier():
    from flight_replay.scene.camera import fit_distance

    pts = np.zeros((20, 1, 3))
    pts[:, 0, 1] = np.linspace(-10, 10, 20)
    pts[0, 0, 1] = -500.0  # one far away
    args = (np.zeros((1, 3)), np.full(20, 1.0), np.array([-1.0, 0, 0]), np.array([0, 0, -1.0]))
    whole = fit_distance(pts, *args, 0.1, 40.0, 16 / 9)[0]
    most = fit_distance(pts, *args, 0.1, 40.0, 16 / 9, share=0.9)[0]
    assert most < whole / 5


def test_follow_keeps_its_distance_from_the_middle():
    from flight_replay.scene.camera import Follow

    subjects = [straight(k, start=(0.0, 10.0 * i), heading_deg=0.0) for i, k in enumerate("abc")]
    tracks = Tracks(subjects, 16 / 9)
    cam = Follow(range=50.0, bearing=180.0, elevation=0.0, smooth=0.0)
    for t in (0.0, 5.0):
        v = cam.view(t, tracks)
        middle = np.array([30.0 * t, 10.0, -100.0])
        assert np.linalg.norm(v.eye - middle) == pytest.approx(50.0, rel=1e-3)
        assert v.eye[0] == pytest.approx(middle[0] - 50.0, abs=0.1)  # south of it


# --- edge cases: straight overhead, the ground, blends, aircraft that vanish -------------


def vanishing(key, at, until, size=1.0):
    """Hovers at ``at`` and has no position after ``until`` (not drawn)."""

    def pose(t):
        t = np.asarray(t, dtype=np.float64)
        p = np.broadcast_to(np.asarray(at, float), (len(t), 3)).copy()
        p[t > until] = np.nan
        return p, _rot(np.zeros(len(t)))

    return Subject(key, pose, size)


@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.5, 0.0), (30.0, 40.0)])
def test_fixed_zoom_frames_aircraft_straight_overhead(offset):
    # Straight up, nearly straight up and diagonally up from the camera.
    at = [(offset[0], offset[1] + 10.0, -102.0), (offset[0], offset[1] - 10.0, -102.0)]
    tracks = Tracks([hovering("a", at[0], 1.0), hovering("b", at[1], 1.0)], 16 / 9)
    v = Fixed(height=2.0, zoom=True, smooth=0.0, fov_max=150.0).view(0.0, tracks)
    assert inside(v, np.array(at), tracks.radius, 16 / 9, 0.25).min() > -1e-6
    need = tan_needed(v, np.array(at), tracks.radius, 16 / 9, 0.25)
    assert need == pytest.approx(math.tan(math.radians(v.fov) / 2), rel=1e-6)  # and no wider


def test_fixed_zoom_leaves_out_aircraft_that_are_not_drawn():
    tracks = Tracks(
        [vanishing("a", (0.0, 0.0, -100.0), 1.0, 2.0), hovering("b", (400.0, 0.0, -100.0), 2.0)],
        16 / 9,
    )
    v = Fixed(north=-100.0, height=2.0, zoom=True, smooth=0.0).view(5.0, tracks)
    assert v.fov < 10.0  # b alone, far off: narrow; not the widest because a is gone


def test_fit_keeps_its_frame_where_the_ground_stops_the_eye():
    at = np.array([(0.0, 50.0, -10.0), (0.0, -50.0, -10.0)])
    tracks = Tracks([hovering("a", at[0], 1.0), hovering("b", at[1], 1.0)], 16 / 9)
    cam = Fit(bearing=0.0, elevation=-80.0, fov=40.0, margin=0.25, smooth=0.0)
    v = cam.view(0.0, tracks)
    assert v.eye[2] == pytest.approx(-1.0)
    assert inside(v, at, tracks.radius, 16 / 9, 0.25).min() > -1e-3
    above = Fit(bearing=0.0, elevation=30.0, smooth=0.0).view(0.0, tracks)  # not stopped
    assert above.eye[2] < -1.0


def test_blend_turns_one_way_while_the_shots_turn_past_opposite():
    tracks = Tracks([hovering("a", (0.0, 0.0, -100.0), 1.0)], 16 / 9)
    d = Director(
        [Shot(0.0, Orbit(target="a", range_m=30.0, bearing=0.0)),
         Shot(1.0, Orbit(target="a", range_m=30.0, bearing=160.0, turn_rate=10.0), 2.0)]
    )  # fmt: skip
    eyes = np.array([d.view(t, tracks).eye for t in np.linspace(1.0, 3.0, 801)])
    steps = np.linalg.norm(np.diff(eyes, axis=0), axis=1)
    assert steps.max() < 0.5  # about 0.2 m: no swap from one side to the other


def test_blend_between_identical_views_is_that_view():
    tracks = Tracks([hovering("a", (0.0, 0.0, -100.0)), hovering("b", (0.0, 40.0, -100.0))], 16 / 9)
    for margin in (0.0, 0.1, 0.4):
        cam = Fit(margin=margin, smooth=0.0)
        d = Director([Shot(0.0, cam), Shot(1.0, cam, 2.0)])
        want = cam.view(2.0, tracks)
        for t in (1.001, 1.5, 2.0, 2.999):
            v = d.view(t, tracks)
            assert np.allclose(v.eye, want.eye) and v.fov == pytest.approx(want.fov)


@pytest.mark.parametrize(
    "camera",
    [Orbit(target="a"), Chase(target="a"), Fit(), Top(), Top(up="heading"), Fixed(),
     Fixed(zoom=True)],
)  # fmt: skip
def test_cameras_hold_a_finite_view_when_their_aircraft_vanish(camera):
    tracks = Tracks(
        [vanishing("a", (0.0, 0.0, -100.0), 1.0), vanishing("b", (0.0, 50.0, -100.0), 1.0)],
        16 / 9,
    )
    for t in (1.5, 5.0, 100.0):
        assert camera.view(t, tracks).finite
    held = camera.view(5.0, tracks)
    assert np.allclose(held.target, camera.view(1.0, tracks).target, atol=1e-6)

"""Camera modes, shots and blends of the 3D scene: geometry only, no GPU.

Aircraft are analytic tracks (circles, straight legs), so every check can
project the points with the view the camera returns and compare.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from flight_hud.scene.camera import (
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
    assert set(items) == set(CAMERAS) == {"orbit", "fit", "chase", "fixed", "top"}
    for item in items.values():
        assert item["summary"], item["camera"]
        for o in item["options"]:
            assert o["help"], f"{item['camera']}.{o['name']} has no help comment"
    assert "range" in [o["name"] for o in items["orbit"]["options"]]  # the file's key

"""The scoring cone: the rule, its geometry and how it is drawn (synthetic duels only)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from flight_replay.hud.projection import euler_to_dcm
from flight_replay.scene.cone import (
    LOOKS,
    STATES,
    ConeGeometry,
    deep_color,
    in_zone,
    look_colors,
    nose_axis,
    scoring_level,
    state_colors,
    with_look,
)
from flight_replay.scene.frames import EARTH_RADIUS_M, flight_poses
from flight_replay.scene.scoring import ScoringRule, ScoringTimeline
from flight_replay.source.acmi import load_acmi

ALPHA = np.radians(10.0)


def test_geometry_of_the_rule():
    g = ConeGeometry()
    assert (g.half_angle_deg, g.near_m, g.far_m, g.caps) == (10.0, 20.0, 40.0, "sphere")
    # Spherical caps: the edge circles lie on spheres round the apex.
    z, r = g.rim(40.0)
    assert np.hypot(z, r) == pytest.approx(40.0)
    assert np.degrees(np.arctan2(r, z)) == pytest.approx(10.0)
    # Flat caps (the old add-on): discs at 20 and 40 m along the axis.
    zf, rf = ConeGeometry(caps="flat").rim(20.0)
    assert (zf, rf) == pytest.approx((20.0, 20.0 * np.tan(ALPHA)))
    with pytest.raises(ValueError):
        ConeGeometry(near_m=40.0, far_m=20.0)
    with pytest.raises(ValueError):
        ConeGeometry(caps="round")


@pytest.mark.parametrize("roll", [0.0, 0.7, -2.5])
def test_axis_is_the_nose_whatever_the_roll(roll):
    pitch, yaw = np.radians(12.0), np.radians(250.0)
    axis = nose_axis(euler_to_dcm(roll, pitch, yaw))
    want = [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
    assert axis == pytest.approx(want)


def _at(distance, off_deg, around_deg=30.0):
    """A point at a distance from the apex (origin) and an angle off the axis (+x)."""
    o, a = np.radians(off_deg), np.radians(around_deg)
    return distance * np.array([np.cos(o), np.sin(o) * np.cos(a), np.sin(o) * np.sin(a)])


@pytest.mark.parametrize(
    ("distance", "off", "sphere", "flat"),
    [
        (30.0, 0.0, True, True),
        (30.0, 9.9, True, True),
        (30.0, 10.1, False, False),
        (19.9, 0.0, False, False),
        (20.0, 0.0, True, True),  # the limits are part of the zone
        (40.0, 0.0, True, True),
        (40.1, 0.0, False, False),
        (30.0, 180.0, False, False),  # behind
        (20.1, 9.5, True, False),  # inside the near sphere's bulge, short of the flat disc
        (40.2, 9.5, False, True),  # beyond the far sphere, short of the flat disc
    ],
)
def test_in_zone_cases(distance, off, sphere, flat):
    apex, axis, p = np.zeros(3), np.array([1.0, 0.0, 0.0]), _at(distance, off)
    assert bool(in_zone(apex, axis, p)) is sphere
    assert bool(in_zone(apex, axis, p, ConeGeometry(caps="flat"))) is flat


def test_the_angle_limit_is_strict():
    """The referee's test is off < ang_max: just inside scores, just outside not."""
    apex, axis = np.zeros(3), np.array([0.0, 0.0, 1.0])
    for off, want in ((ALPHA - 1e-7, True), (ALPHA + 1e-7, False)):
        p = 30.0 * np.array([np.sin(off), 0.0, np.cos(off)])
        assert bool(in_zone(apex, axis, p)) is want


def _referee(own_ned, theta, psi, target_ned):
    """The duel referee's own test, written as it is: north, east and height,
    the nose from pitch and heading only."""
    r_n = target_ned[0] - own_ned[0]
    r_e = target_ned[1] - own_ned[1]
    r_d = -((-target_ned[2]) - (-own_ned[2]))  # heights in, down out
    d = np.sqrt(r_n * r_n + r_e * r_e + r_d * r_d)
    bx = np.cos(theta) * (np.cos(psi) * r_n + np.sin(psi) * r_e) - np.sin(theta) * r_d
    off = np.arccos(np.clip(bx / max(d, 1e-6), -1.0, 1.0))
    return bool(off < 0.17453292519943295 and 20.0 <= d <= 40.0)


def test_in_zone_agrees_with_the_referee():
    rng = np.random.default_rng(7)
    agree = 0
    scoring = 0
    for _ in range(3000):
        own = rng.uniform(-50, 50, 3)
        roll, pitch, yaw = rng.uniform(-3, 3), rng.uniform(-1.2, 1.2), rng.uniform(-3.2, 3.2)
        axis = nose_axis(euler_to_dcm(roll, pitch, yaw))
        # Targets near the zone, so both answers are common.
        target = own + axis * rng.uniform(10, 50) + rng.normal(0, 4, 3)
        want = _referee(own, pitch, yaw, target)
        agree += bool(in_zone(own, axis, target)) == want
        scoring += want
    assert agree == 3000
    assert 300 < scoring < 2700


def test_in_zone_many_at_once():
    apex = np.zeros((3, 3))
    axis = np.tile([1.0, 0.0, 0.0], (3, 1))
    pts = np.array([_at(30, 0), _at(30, 20), _at(50, 0)])
    assert in_zone(apex, axis, pts).tolist() == [True, False, False]


# --- the state from the file's channels -------------------------------------


def _deg(metres):
    return np.degrees(metres / EARTH_RADIUS_M)


def write_duel(path, ahead_m=30.0, duration=4.0, score_from=2.0, step=0.1):
    """Two aircraft flying east at 60 m, B ``ahead_m`` in front of A. A's
    Scoring property is 1 from ``score_from`` on, its ScoreTime adds up."""
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        "0,ReferenceLongitude=0",
        "0,ReferenceLatitude=0",
    ]
    score_time = 0.0
    for k, t in enumerate(np.arange(0.0, duration + step / 2, step)):
        lines.append(f"#{t:.2f}")
        east_a = 15.0 * t
        scoring = int(t >= score_from - 1e-9)
        score_time += step * scoring if k else 0.0
        for oid, east, alt, s, st, color in (
            ("101", east_a, 60.0, scoring, score_time, "Blue"),
            ("102", east_a + ahead_m, 61.0, 0, 0.0, "Red"),
        ):
            row = f"{oid},T={_deg(east):.9f}|0|{alt:.2f}|0|0|90,Scoring={s},ScoreTime={st:.1f}"
            if k == 0:
                row += f",Type=Air+FixedWing,Color={color}"
            lines.append(row)
    path.write_text("\n".join(lines) + "\n")
    return path


def _timeline(f, win_s=1.0):
    """The scoring timeline of a written duel (the file's scoring channels)."""
    flights = [o.flight for o in f.objects.values()]
    poses = [lambda times, fl=fl: flight_poses(fl, times, (0.0, 0.0, 0.0)) for fl in flights]
    return ScoringTimeline([o.id_text for o in f.objects.values()], flights, poses, f.duration,
                           (0, 1), ScoringRule(win_s=win_s))  # fmt: skip


def test_scoring_level_ramps_over_150_ms(tmp_path):
    s = _timeline(load_acmi(write_duel(tmp_path / "duel.acmi")))
    assert s.source == "file"
    assert scoring_level(s, 0, 1.9) == 0.0
    assert scoring_level(s, 0, 2.2) == 1.0
    assert 0.3 < scoring_level(s, 0, 2.07) < 0.7
    assert scoring_level(s, 1, 3.0) == 0.0


def test_win_after_one_second(tmp_path):
    s = _timeline(load_acmi(write_duel(tmp_path / "duel.acmi")))
    assert not s.won(0, 2.5)
    assert s.won(0, 3.1)


def test_look_colours_turn_green_while_scoring():
    for name, look in LOOKS.items():
        idle, _, gain0 = look_colors(look, "#2f7bd6", 0.0)
        hit, line, gain1 = look_colors(look, "#2f7bd6", 1.0)
        assert gain0 == 1.0 and gain1 >= gain0, name
        assert hit[1] > hit[0] and hit[1] > hit[2], name  # green
        assert line[1] > line[0] and line[1] > line[2], name
        assert np.all((idle >= 0) & (idle <= 1)), name


def test_round_two_looks_are_kept_with_the_first():
    first = {"veil", "mist", "tinted", "outline", "rim"}
    second = {"haze", "capped", "contour", "sheath"}
    assert first | second <= set(LOOKS)
    for name in second:
        look = LOOKS[name]
        assert look.cap > 0 and look.edge, name  # cap layers and a grey-blue edge
        assert 0.15 <= look.tint <= 0.55, name


def test_edge_colour_is_darker_and_turns_green():
    from flight_replay.scene.cone import edge_color

    look = LOOKS["contour"]
    fill, _, _ = look_colors(look, "#0072B2", 0.0)
    edge = edge_color(look, "#0072B2", 0.0)
    assert edge.sum() < fill.sum()  # dims a bright sky instead of whitening it
    hit = edge_color(look, "#0072B2", 1.0)
    assert hit[1] > hit[0] and hit[1] > hit[2]
    assert np.allclose(
        edge_color(LOOKS["veil"], "#0072B2", 0.0), look_colors(LOOKS["veil"], "#0072B2", 0.0)[0]
    )  # no edge colour: the fill's


# --- state treatments ----------------------------------------------------------


def _hls(linear_rgb):
    import colorsys

    c = np.clip(np.asarray(linear_rgb, dtype=float), 0, 1)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return colorsys.rgb_to_hls(*srgb)


def _hue_gap(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d) * 360.0


def test_states_are_kept_side_by_side():
    assert {"green", "deepen", "fill", "lock"} <= set(STATES)
    assert not STATES["green"].owner and STATES["green"].near_side == 1.0
    assert STATES["fill"].fill and not STATES["fill"].lock
    assert STATES["lock"].lock and not STATES["lock"].fill
    for name, st in STATES.items():
        assert st.note, name


def test_green_state_is_the_first_treatment():
    for level in (0.0, 0.4, 1.0):
        sc = state_colors(LOOKS["rim"], "green", "#0072B2", level)
        fill, line, gain = look_colors(LOOKS["rim"], "#0072B2", level)
        assert np.allclose(sc.body, fill) and np.allclose(sc.line, line) and sc.gain == gain


def test_unknown_state():
    with pytest.raises(ValueError, match="unknown cone state 'flash'; choose from green"):
        state_colors(LOOKS["rim"], "flash", "#0072B2", 0.0)


def test_deep_colour_lifts_a_dark_blue_and_keeps_its_hue():
    w = np.array([0.2126, 0.7152, 0.0722])
    for owner in ("#0072B2", "#D55E00"):
        from flight_replay.scene.cone import _linear

        deep = deep_color(owner, 0.24)
        assert deep @ w >= 0.24 - 1e-3
        assert _hue_gap(_hls(deep)[0], _hls(_linear(owner))[0]) < 1.0
    # A colour already light enough stays as it is.
    assert np.allclose(deep_color("#D55E00", 0.1), _linear("#D55E00"))
    assert deep_color("#0072B2") @ w > _linear("#0072B2") @ w


@pytest.mark.parametrize("state", ["deepen", "fill", "lock"])
@pytest.mark.parametrize("owner", ["#0072B2", "#D55E00"])
def test_owner_states_deepen_within_the_owner_hue(state, owner):
    look = LOOKS["rim"]
    deep_h = _hls(deep_color(owner))[0]
    idle = state_colors(look, state, owner, 0.0)
    hot = state_colors(look, state, owner, 1.0)
    for c in (idle.body, hot.body, hot.filled, hot.line, hot.marker):
        assert _hue_gap(_hls(c)[0], deep_h) < 20.0
    assert _hls(hot.filled)[2] > _hls(idle.body)[2] + 0.2  # more saturated
    assert hot.filled_gain > 2 * idle.gain  # and denser
    assert idle.gain <= 1.0  # an idle zone is no heavier than the look itself
    assert idle.ring_alpha < hot.ring_alpha == 1.0


def test_fill_keeps_the_filled_part_when_not_scoring():
    look = LOOKS["rim"]
    idle = state_colors(look, "fill", "#0072B2", 0.0)
    hot = state_colors(look, "fill", "#0072B2", 1.0)
    assert np.allclose(idle.filled, hot.filled)  # the colour stays; the weight drops
    assert idle.filled_gain == pytest.approx(idle.gain) and hot.filled_gain > idle.filled_gain
    assert hot.gain < hot.filled_gain  # the rest of the zone only wakes a little


def test_score_fraction(tmp_path):
    f = load_acmi(write_duel(tmp_path / "duel.acmi"))
    s = _timeline(f)
    assert s.score_at(0, 1.0) == 0.0
    # ScoreTime counts from the 2.0 s sample on: 0.6 s at 2.5 s.
    assert s.score_at(0, 2.5) == pytest.approx(0.6, abs=0.02)
    assert _timeline(f, win_s=2.0).won(0, 2.5) is False
    assert s.score_at(1, 3.0) == 0.0


def test_unknown_look():
    pytest.importorskip("pygfx")
    from flight_replay.scene.cone import ScoringCone

    with pytest.raises(ValueError, match="unknown cone look"):
        ScoringCone("#ffffff", "neon")


# --- drawn ---------------------------------------------------------------------


def _scene(
    tmp_path,
    look=None,
    size=(640, 360),
    bearing=180.0,
    elevation=4.0,
    range_m=50.0,
    palette="clear",
):
    pytest.importorskip("trimesh")
    from flight_replay.scene.camera import Orbit
    from flight_replay.scene.cone import attach_cones
    from flight_replay.scene.model import placeholder_model
    from flight_replay.scene.renderer import Aircraft, SceneRenderer

    f = load_acmi(write_duel(tmp_path / "duel.acmi"))
    colors = ("#2050ff", "#ff2020")
    aircraft = [
        Aircraft(o.flight, placeholder_model(2.0), color=colors[i], scale=4.0, trail_s=0)
        for i, o in enumerate(f.objects.values())
    ]
    # Square to A's cone, which points east: the camera south of its middle.
    cam = Orbit(target=0, range_m=range_m, bearing=bearing, elevation=elevation, fov=45.0)
    r = SceneRenderer(
        aircraft, (0.0, 0.0, 0.0), size=size, camera=cam, supersample=1.0, palette=palette
    )
    cones = attach_cones(r, look) if look is not None else []
    return r, cones


def _project(r, world):
    m = np.asarray(r.camera.camera_matrix, dtype=np.float64)
    h = np.c_[world, np.ones(len(world))] @ m.T
    ndc = h[:, :2] / h[:, 3:4]
    w, hgt = r.size
    return np.c_[(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * hgt]


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _hull(pts):
    pts = sorted(map(tuple, pts))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and _cross2(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


def _mask(poly, shape, grow_px):
    """Pixels inside a convex polygon moved outwards (or inwards) by ``grow_px``."""
    c = poly.mean(axis=0)
    v = poly - c
    poly = c + v * (1 + grow_px / np.linalg.norm(v, axis=1, keepdims=True))
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
    inside = np.ones(shape, bool)
    for a, b in itertools.pairwise(np.vstack([poly, poly[:1]])):
        inside &= (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0]) >= 0
    return inside


def _zone_outline(cone, n=48, distances=None):
    """World points on the zone's surface (side and caps), from the near to
    the far end or between two distances."""
    g = cone.geometry
    lo, hi = distances or (g.near_m, g.far_m)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = []
    for dist in np.linspace(lo, hi, 9):
        z, rad = g.rim(dist)
        pts.append(np.stack([rad * np.cos(phi), rad * np.sin(phi), np.full(n, z)], -1))
    m = np.asarray(cone.group.local.matrix, dtype=np.float64)
    local = np.concatenate(pts)
    return local @ m[:3, :3].T + m[:3, 3]


def _red(img):
    """Pixels of the red aircraft, also seen through a veil."""
    r, g, b = (img[..., k].astype(int) for k in range(3))
    return np.nonzero((r > 80) & (r - np.maximum(g, b) > 45))


def test_cone_changes_pixels_inside_its_outline_only(gpu, tmp_path):
    r, _ = _scene(tmp_path)
    plain = r.render(1.0).astype(int)
    from flight_replay.scene.cone import attach_cones

    (cone, _) = attach_cones(r, with_look("veil", body=0.08, rings=()))
    drawn = r.render(1.0).astype(int)
    changed = np.abs(drawn[..., :3] - plain[..., :3]).max(axis=-1) > 2
    hull = _hull(_project(r, _zone_outline(cone)))
    shape = changed.shape
    outside = ~_mask(hull, shape, 3.0)
    inner = _mask(hull, shape, -4.0)
    assert inner.sum() > 1500  # the zone is well in the frame
    assert changed[outside].sum() == 0
    assert changed[inner].mean() > 0.6


def test_outline_band_marks_the_silhouette_only(gpu, tmp_path):
    r, _ = _scene(tmp_path)
    plain = r.render(1.0).astype(int)
    from flight_replay.scene.cone import attach_cones

    (cone, _) = attach_cones(r, with_look("veil", body=0.0, rings=(), band=0.6))
    drawn = r.render(1.0).astype(int)
    changed = np.abs(drawn[..., :3] - plain[..., :3]).max(axis=-1) > 2
    hull = _hull(_project(r, _zone_outline(cone)))
    shape = changed.shape
    assert changed[~_mask(hull, shape, 3.0)].sum() == 0
    # Looking through the middle of the zone the band leaves the view clear.
    middle = _project(r, _zone_outline(cone)).mean(axis=0).astype(int)
    x, y = middle
    assert not changed[y - 3 : y + 4, x - 3 : x + 4].any()
    assert changed.sum() > 200  # but it is drawn along the edge


def test_opponent_inside_stays_visible(gpu, tmp_path):
    from flight_replay.scene.cone import attach_cones

    r, _ = _scene(tmp_path)
    t = 3.0  # A is scoring: B is in its zone and the zone is green
    ys0, xs0 = _red(r.render(t))
    assert len(xs0) > 40
    for name in LOOKS:
        r.updaters.clear()
        cones = attach_cones(r, name)
        assert cones[0]._level == 0.0
        img = r.render(t)
        assert cones[0]._level == 1.0
        ys, xs = _red(img)
        # Two thirds: the densest look (rim) sits at about 0.70 and moves by a
        # few pixels with the renderer's anti-aliasing.
        assert len(xs) > 0.66 * len(xs0), name
        assert abs(xs.mean() - xs0.mean()) < 3 and abs(ys.mean() - ys0.mean()) < 3, name
        for c in cones:
            r.scene.remove(c.group)


def test_looks_differ(gpu, tmp_path):
    from flight_replay.scene.cone import attach_cones

    r, _ = _scene(tmp_path)
    images = {}
    for name in LOOKS:
        r.updaters.clear()
        cones = attach_cones(r, name)
        images[name] = r.render(1.0)[..., :3].astype(float)
        for c in cones:
            r.scene.remove(c.group)
    for a, b in itertools.combinations(images, 2):
        assert np.abs(images[a] - images[b]).mean() > 0.05, (a, b)


def test_camera_inside_the_zone(gpu, tmp_path):
    """From inside, the zone covers the whole frame (no near side to draw it)."""
    from flight_replay.scene.camera import Director, Orbit

    r, _ = _scene(tmp_path, look=with_look("veil", body=0.08, rings=()))
    plain_r, _ = _scene(tmp_path)
    # A's cone points east from A: 26 m east and 1.4 m up is inside it, looking
    # back at A (B is behind the camera).
    for rr in (r, plain_r):
        rr.director = Director.single(
            Orbit(target=0, range_m=26.0, bearing=90.0, elevation=3.0, fov=45.0)
        )
    inside = r.render(1.0)[..., :3].astype(int)
    plain = plain_r.render(1.0)[..., :3].astype(int)
    changed = np.abs(inside - plain).max(axis=-1) > 2
    assert changed.mean() > 0.9


def _cone_on(r, state, level, fraction=0.0, color="#0072B2", t=1.0):
    """A's cone with a fixed state (no updater), posed at time t, its rings
    shaded for the camera's current place."""
    from flight_replay.scene.cone import ScoringCone
    from flight_replay.scene.frames import NED_TO_WORLD, ned_to_world

    cone = ScoringCone(color, "rim", state=state)
    ned, rot = r.aircraft[0].poses(np.array([t]), r.origin)
    cone.set_pose(ned_to_world(ned[0]), NED_TO_WORLD @ nose_axis(rot[0]))
    cone.set_state(level, False, fraction)
    cone.set_camera(np.asarray(r.camera.local.position, dtype=np.float64))
    r.scene.add(cone.group)
    return cone


def _linear_image(img):
    from flight_replay.scene.frames import srgb_to_linear

    return srgb_to_linear(img[..., :3] / 255.0)


def test_deepen_scores_in_the_owner_hue(gpu, tmp_path):
    """The colour the zone adds, unmixed from two different skies behind it
    (drawn = a * colour + (1 - a) * behind), stays the owner's hue while
    scoring and gets denser and more saturated."""
    deep_h = _hls(deep_color("#0072B2"))[0]
    seen = {}
    for level in (0.0, 1.0):
        pairs = []
        for palette in ("clear", "dusk"):
            r, _ = _scene(tmp_path, palette=palette)
            plain = _linear_image(r.render(1.0))
            _cone_on(r, "deepen", level)
            pairs.append((plain, _linear_image(r.render(1.0))))
        (p1, d1), (p2, d2) = pairs
        dp, dd = (p1 - p2).sum(-1), (d1 - d2).sum(-1)
        ok = np.abs(dp) > 0.15
        a = np.clip(1.0 - dd[ok] / dp[ok], 0.0, 1.0)
        pre = d1[ok] - (1.0 - a)[:, None] * p1[ok]
        sel = a > 0.05
        assert sel.sum() > 3000
        colour = pre[sel].sum(axis=0) / a[sel].sum()
        seen[level] = (_hls(colour), a[sel].mean())
    (idle_hls, idle_a), (hot_hls, hot_a) = seen[0.0], seen[1.0]
    assert _hue_gap(idle_hls[0], deep_h) < 20.0
    assert _hue_gap(hot_hls[0], deep_h) < 12.0
    assert hot_hls[2] > idle_hls[2] + 0.15
    assert hot_a > 1.5 * idle_a  # the idle zone is itself clearly visible


def test_fill_front_is_where_the_fraction_says(gpu, tmp_path):
    """Half the winning time fills the zone from 20 m to 30 m: the picture
    changes there (the filled part and the ring at its front) and not
    beyond."""
    r, _ = _scene(tmp_path)
    r.render(1.0)  # places the camera, which the rings are shaded for
    empty = _cone_on(r, "fill", 0.0, 0.0)
    before = r.render(1.0)[..., :3].astype(int)
    r.scene.remove(empty.group)
    cone = _cone_on(r, "fill", 0.0, 0.5)
    assert cone.fill_front() == pytest.approx(30.0)
    after = r.render(1.0)[..., :3].astype(int)
    changed = np.abs(after - before).max(axis=-1) > 2
    # The near end is soft (to 19.4 m); the rim circle at 31 m lies beyond
    # the 30 m sphere's bulge on the axis and the front's softness (0.25 m).
    filled = _hull(_project(r, _zone_outline(cone, distances=(19.0, 31.0))))
    rest = _hull(_project(r, _zone_outline(cone, distances=(32.0, 40.0))))
    shape = changed.shape
    # (4 px: the front ring is 1.6 px wide, anti-aliased)
    assert changed[~_mask(filled, shape, 4.0)].sum() == 0  # nothing changes beyond 30 m
    inner = _mask(filled, shape, -4.0) & ~_mask(rest, shape, 3.0)
    assert inner.sum() > 1000
    assert changed[inner].mean() > 0.6  # and the part up to it does


@pytest.mark.parametrize("state", ["deepen", "fill", "lock"])
def test_opponent_inside_keeps_its_colour(gpu, tmp_path, state):
    from flight_replay.scene.cone import attach_cones

    r, _ = _scene(tmp_path)
    t = 3.0  # A is scoring: B is in its zone
    xs0 = _red(r.render(t))[1]
    cones = attach_cones(r, "rim", state=state)
    xs = _red(r.render(t))[1]
    assert cones[0]._level == 1.0
    # The zone is drawn boldly (the owner's choice): most of the red stays red.
    assert len(xs) > 0.6 * len(xs0)
    assert cones[0]._marker is None or state == "fill" or cones[0]._marker.visible

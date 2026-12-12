"""Ground shadows of the aircraft: where they fall, their tone and what they leave alone."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pygfx")
pytest.importorskip("trimesh")

from flight_replay.hud.background import PALETTES
from flight_replay.scene.camera import Orbit
from flight_replay.scene.frames import ned_to_world, srgb_to_linear
from flight_replay.scene.model import placeholder_model
from flight_replay.scene.shadow import (
    FADE_ELEVATION,
    SQUASH,
    GroundShadows,
    elevation_fade,
    flatten_matrix,
    sun_direction,
    sun_disc,
)
from tests.test_scene import straight_flight

SIZE = (480, 270)
# Without haze the shadow's darkening can be measured: haze adds light over it.
NO_HAZE = replace(PALETTES["clear"], haze_distance=1e12)


def test_sun_direction():
    s = sun_direction(222.0, 53.2)
    assert np.linalg.norm(s) == pytest.approx(1.0)
    # The light the scene had before the sun was a parameter: south-west, about 53 deg up.
    old = ned_to_world(np.array([-0.5, -0.45, -0.9]))
    assert np.degrees(np.arccos(s @ old / np.linalg.norm(old))) < 0.05
    assert sun_direction(90.0, 30.0) == pytest.approx([np.cos(np.radians(30)), 0.5, 0.0])
    assert sun_direction(0.0, 90.0) == pytest.approx([0.0, 1.0, 0.0])


def test_flatten_matrix_moves_points_along_the_sun_to_the_ground():
    sun = sun_direction(222.0, 40.0)
    m = flatten_matrix(sun)
    p = np.array([3.0, 80.0, -7.0])
    q = (m @ np.append(p, 1.0))[:3]
    assert q[1] == pytest.approx(80.0 * SQUASH)
    ground = p - p[1] / sun[1] * sun
    assert q[[0, 2]] == pytest.approx(ground[[0, 2]])
    assert np.linalg.det(m) != 0.0


def test_sun_disc():
    sun = sun_direction(222.0, 53.2)
    d = sun_disc(sun, 2.0, 12)
    assert d.shape == (12, 3)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    angles = np.degrees(np.arccos(np.clip(d @ sun, -1, 1)))
    assert angles.max() <= 2.0 and angles.min() < 0.6
    assert np.linalg.norm(d.mean(axis=0) / np.linalg.norm(d.mean(axis=0)) - sun) < 2e-3
    assert np.array_equal(sun_disc(sun, 0.0, 12), sun[None])


def test_elevation_fade():
    lo, hi = FADE_ELEVATION
    assert elevation_fade(lo) == 0.0 and elevation_fade(1.0) == 0.0
    assert elevation_fade(hi) == 1.0 and elevation_fade(80.0) == 1.0
    assert 0.0 < elevation_fade((lo + hi) / 2) < 1.0


def test_shadow_parameters_are_checked():
    with pytest.raises(ValueError, match="elevation"):
        GroundShadows(222.0, 0.0, 0.5, 0.5)
    with pytest.raises(ValueError, match="strength"):
        GroundShadows(222.0, 50.0, 1.5, 0.5)
    with pytest.raises(ValueError, match="softness"):
        GroundShadows(222.0, 50.0, 0.5, -1.0)
    assert not GroundShadows(222.0, 50.0, 0.0, 0.5).enabled
    assert not GroundShadows(222.0, FADE_ELEVATION[0], 0.5, 0.5).enabled  # sun too low
    assert GroundShadows(222.0, 50.0, 0.0, 0.5).make(None) is None


def test_shadow_hides_for_missing_or_underground_positions():
    import pygfx as gfx

    shadows = GroundShadows(222.0, 50.0, 0.5, 0.5)
    group = gfx.Group()
    group.add(gfx.Mesh(gfx.box_geometry(1, 1, 1), gfx.MeshBasicMaterial()))
    shadow = shadows.make(group)
    m = np.eye(4)
    m[1, 3] = 30.0
    shadows.place(shadow, m)
    assert shadow.visible
    for bad in (None, np.full((4, 4), np.nan)):
        shadows.place(shadow, bad)
        assert not shadow.visible
    m[1, 3] = -0.5  # below the ground
    shadows.place(shadow, m)
    assert not shadow.visible
    shadows.place(None, m)  # shadows off: nothing to place


# --- rendered -----------------------------------------------------------------


def _renderer(flights, cam, palette=NO_HAZE, **options):
    from flight_replay.scene.renderer import Aircraft, SceneRenderer

    model = placeholder_model(2.0)
    aircraft = [Aircraft(f, model, color="#ff2020", scale=scale, trail_s=0) for f, scale in flights]
    return SceneRenderer(
        aircraft, (0.0, 0.0, 0.0), size=SIZE, palette=palette, camera=cam, **options
    )


def _linear(img: np.ndarray) -> np.ndarray:
    return srgb_to_linear(img[..., :3] / 255.0)


def _darkening(with_shadow: np.ndarray, without: np.ndarray) -> np.ndarray:
    """Per pixel, the share of light left (1 = untouched), in linear light."""
    a, b = _linear(with_shadow), _linear(without)
    ok = b > 0.02
    ratio = np.where(ok, a / np.where(ok, b, 1.0), 1.0)
    return ratio.mean(axis=2)


def _project(r, world: np.ndarray) -> np.ndarray:
    """Pixel (x, y) of world points (N, 3) in renderer ``r``'s last frame."""
    m = r.camera.camera_matrix
    h = np.c_[world, np.ones(len(world))] @ m.T
    ndc = h[:, :2] / h[:, 3:4]
    w, hgt = SIZE
    return np.c_[(ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * hgt]


def _expected_box(r, ac, sun_az, sun_el) -> np.ndarray:
    """Pixel bounding box (x0, y0, x1, y1) of the aircraft's model flattened
    onto the ground along the sun, worked out here without the scene's matrix."""
    pts = np.concatenate([p.positions - ac.model.origin for p in ac.model.parts])
    world = (np.c_[pts, np.ones(len(pts))] @ ac._mesh.world.matrix.T)[:, :3]
    az, el = np.radians(sun_az), np.radians(sun_el)
    sun = ned_to_world(np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)]))
    ground = world - world[:, 1:2] / sun[1] * sun
    px = _project(r, ground)
    return np.r_[px.min(axis=0), px.max(axis=0)]


def _box(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)


TOP = Orbit(range_m=90.0, bearing=180.0, elevation=89.9, fov=40.0)


@pytest.mark.parametrize(("sun_az", "sun_el"), [(222.0, 53.2), (90.0, 35.0), (330.0, 60.0)])
@pytest.mark.parametrize("scale", [4.0, 8.0])
def test_shadow_falls_where_the_sun_puts_it(gpu, sun_az, sun_el, scale):
    """The dark shape is the drawn (scaled) model moved along the sun onto the
    ground from the aircraft's true position."""
    flight = straight_flight(heading_deg=60.0, roll_deg=20.0, alt=40.0)  # clear of the shadow
    sun = {"sun_azimuth": sun_az, "sun_elevation": sun_el, "shadow_softness": 0.0}
    r0 = _renderer([(flight, scale)], TOP, shadow_strength=0.0, **sun)
    r1 = _renderer([(flight, scale)], TOP, shadow_strength=0.6, **sun)
    without, with_shadow = r0.render(5.0), r1.render(5.0)
    mask = _darkening(with_shadow, without) < 0.97  # partly covered pixels count
    assert mask.sum() > 100
    expected = _expected_box(r1, r1.aircraft[0], sun_az, sun_el)
    assert _box(mask) == pytest.approx(expected, abs=1.5)


def _leg(heading_deg: float, alt: float, start_ne: tuple[float, float]):
    """A level leg at 20 m/s starting ``start_ne`` metres from the origin."""
    from pathlib import Path

    from flight_replay.channels.derive import derive
    from flight_replay.channels.registry import CHANNELS
    from flight_replay.channels.series import Series
    from flight_replay.scene.frames import EARTH_RADIUS_M
    from flight_replay.source.ulog import LogInfo
    from flight_replay.timeline import FlightData

    t = np.arange(0.0, 10.0, 0.02)
    h = np.radians(heading_deg)
    north = start_ne[0] + 20.0 * t * np.cos(h)
    east = start_ne[1] + 20.0 * t * np.sin(h)
    q = np.array([np.cos(h / 2), 0.0, 0.0, np.sin(h / 2)])
    values = {
        "lat": np.degrees(north / EARTH_RADIUS_M),
        "lon": np.degrees(east / EARTH_RADIUS_M),
        "alt.amsl": np.full_like(t, alt),
        "attitude.q": np.tile(q, (len(t), 1)),
    }
    series = {n: Series.build(CHANNELS[n], t, v, "synthetic") for n, v in values.items()}
    info = LogInfo(Path("synthetic"), 0, 10.0, None, None, None, None, 0, 0.0)
    return FlightData(info, series, derive(series), "synthetic")


def _crossing_pair():
    """Two aircraft whose shadows cross at t = 5 s: one heading east at 30 m,
    one heading north at 34 m passing just ahead of it."""
    return [(_leg(90.0, 30.0, (0.0, 0.0)), 6.0), (_leg(0.0, 34.0, (-100.0, 103.0)), 6.0)]


@pytest.mark.parametrize("softness", [0.0, 1.0])
def test_shadow_is_one_uniform_tone(gpu, softness):
    """Overlapping parts of one model, and the shadows of two aircraft where
    they cross, darken the ground once: no pixel is darker than one layer."""
    strength = 0.6
    flights = _crossing_pair()
    r0 = _renderer(flights, TOP, shadow_strength=0.0)
    r1 = _renderer(flights, TOP, shadow_strength=strength, shadow_softness=softness)
    plain = r0.render(5.0).copy()
    ratio = _darkening(r1.render(5.0), plain)
    shadow = ratio < 0.97
    assert shadow.sum() > 500
    # Never darker than one layer (8-bit rounding of dark pixels: a few
    # hundredths), and the inside of the shadow reaches that value.
    assert ratio.min() > 1 - strength - 0.04
    assert ratio.min() < 1 - strength + 0.03
    if softness == 0:
        # A hard shadow is one value inside; only its outline is partly covered.
        # Inside: not at its outline, nor at the outline of an aircraft over it.
        r, g, b = (plain[..., k].astype(int) for k in range(3))
        clear = ~((r > 50) & (r > 1.8 * g) & (r > 1.8 * b))
        inside = shadow.copy()
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                inside &= np.roll(shadow & clear, (dy, dx), axis=(0, 1))
        assert inside.sum() > 200
        assert np.abs(ratio[inside] - (1 - strength)).max() < 0.04


def test_soft_edge_grows_with_height(gpu):
    """With softness, the edge of a shadow (pixels between full shadow and
    none) is wider under a high aircraft than under a low one. The two
    shadows fall side by side on the ground, seen from straight above."""
    low = _leg(0.0, 8.0, (-100.0, 0.0))  # shadow 8 m north of it
    high = _leg(0.0, 60.0, (-152.0, 30.0))  # shadow 60 m north, 30 m east
    cam = Orbit(range_m=60.0, bearing=180.0, elevation=89.9, fov=40.0)
    options = {"sun_azimuth": 180.0, "sun_elevation": 45.0, "shadow_softness": 1.0}
    r0 = _renderer([(low, 6.0), (high, 6.0)], cam, shadow_strength=0.0, **options)
    r1 = _renderer([(low, 6.0), (high, 6.0)], cam, shadow_strength=0.6, **options)
    ratio = _darkening(r1.render(5.0), r0.render(5.0))
    split = SIZE[0] // 2 + 80  # 15 m east of the low shadow, at about 5.3 px/m

    def edge_share(part: np.ndarray) -> float:
        touched = part < 0.97
        return float((touched & (part > 0.45)).sum() / max(touched.sum(), 1))

    assert (ratio[:, :split] < 0.97).sum() > 100 and (ratio[:, split:] < 0.97).sum() > 100
    low_part, high_part = ratio[:, :split], ratio[:, split:]
    assert low_part.min() < 0.4 + 0.03  # full strength inside the low one's shadow
    # Measured 1.0 and 0.47: the high one's penumbra is wider than its parts.
    assert edge_share(high_part) > edge_share(low_part) + 0.3


def test_strength_zero_is_the_picture_without_shadows(gpu):
    """Shadow strength 0 gives exactly the frame of a scene whose shadows are
    hidden: the stencil buffer and the shadow code change nothing else."""
    flights = [(straight_flight(alt=20.0), 4.0)]
    cam = Orbit(range_m=50.0, bearing=200.0, elevation=40.0)
    off = _renderer(flights, cam, shadow_strength=0.0)
    hidden = _renderer(flights, cam, shadow_strength=0.6)
    on = hidden.render(5.0).copy()
    hidden.shadows.place = lambda shadow, matrix: None
    hidden.aircraft[0]._shadow.visible = False
    plain = off.render(5.0)
    assert off.aircraft[0]._shadow is None
    assert np.array_equal(plain, hidden.render(5.0))
    changed = np.abs(on.astype(int) - plain.astype(int)).max(axis=2) > 0
    assert changed.sum() > 100  # the shadow is the only difference
    # It only darkens; the library's Mitchell filter, which shrinks the
    # supersampled frame, can lift a pixel beside an edge by a level or two.
    assert (on[changed][:, :3].astype(int) <= plain[changed][:, :3].astype(int) + 3).all()


@pytest.mark.parametrize("sun_el", [8.0, 20.0])
def test_shadow_stays_below_the_horizon(gpu, sun_el):
    """A low sun throws the shadow of a high aircraft far away; it still lies
    on the ground below the horizon, and it only darkens."""
    flights = [(straight_flight(heading_deg=90.0, alt=100.0), 10.0)]
    # Level camera at the aircraft's height looking east, the way the shadow falls.
    cam = Orbit(range_m=150.0, bearing=270.0, elevation=0.0)
    sun = {"sun_azimuth": 260.0, "sun_elevation": sun_el}
    plain = _renderer(flights, cam, shadow_strength=0.0, **sun).render(5.0).copy()
    on = _renderer(flights, cam, shadow_strength=1.0, **sun).render(5.0)
    diff = on[..., :3].astype(int) - plain[..., :3].astype(int)
    changed = np.abs(diff).max(axis=2) > 0
    assert changed.any()
    rows = np.nonzero(changed.any(axis=1))[0]
    assert rows.min() > SIZE[1] / 2  # the horizon is the middle row
    assert (diff[changed] <= 3).all()  # only darker, but for the filter's ringing

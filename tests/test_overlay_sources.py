"""The overlay's quantities: the file's channels first, computed second."""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.scene.frames import quat_to_dcm_many
from flight_replay.scene.overlay.config import OverlayConfig
from flight_replay.scene.overlay.measure import (
    FT_M,
    KT_MS,
    Craft,
    Measures,
    file_channel,
    load_factor,
    sources,
)
from tests.conftest import euler_to_quat
from tests.test_overlay import FakeFlight, straight

G = 9.80665
T = np.arange(0, 4.001, 0.1)


def measures(channels: dict[str, np.ndarray], speed="auto") -> Measures:
    """One aircraft, level due north at 20 m/s, 100 m up, with these file channels."""
    fl = FakeFlight(T, {"lat": T, **channels})
    craft = Craft("A", fl, lambda ts: straight(ts, 0.0, 20.0, 100.0))
    return Measures([craft], 4.0, speed=speed)


def test_without_file_channels_everything_is_computed():
    m = measures({})
    i = m.index(2.0)
    assert m.speed[0, i] == pytest.approx(20.0) and m.height[0, i] == pytest.approx(100.0)
    assert m.g[0, i] == pytest.approx(1.0)
    assert m.sources[0] == {
        "speed": "ground speed from positions",
        "height": "computed above the scene's ground",
        "g": "computed from the trajectory",
    }
    assert m.controls[0] == {}


def test_file_values_come_first():
    one = np.ones_like(T)
    m = measures(
        {
            "user.Kts": 50 * one,
            "user.AglFt": 300 * one,
            "user.G": 2.5 * one,
            "throttle": 0.6 * one,
            "elevator": -0.1 * one,
        }
    )
    i = m.index(0.0)  # the file has values where the trajectory gives none
    assert m.speed[0, i] == pytest.approx(50 * KT_MS)
    assert m.ground_speed[0, m.index(2.0)] == pytest.approx(20.0)  # kept for closure, turns
    assert m.height[0, i] == pytest.approx(300 * FT_M)
    assert m.g[0, i] == pytest.approx(2.5)
    assert m.controls[0]["throttle"][i] == pytest.approx(0.6)
    assert m.controls[0]["elevator"][i] == pytest.approx(-0.1)
    assert m.sources[0]["speed"] == "file user.Kts (airspeed)"
    assert m.sources[0]["height"] == "file user.AglFt"
    assert m.sources[0]["g"] == "file user.G"
    assert m.sources[0]["throttle"] == "file throttle"


def test_order_of_preference():
    one = np.ones_like(T)
    fl = FakeFlight(T, {"lat": T, "user.Kts": one, "airspeed.tas": one, "airspeed.ias": one})
    assert file_channel(fl, "airspeed") == ("airspeed.ias", 1.0)
    fl = FakeFlight(T, {"lat": T, "user.LoadFactor": one, "user.Nz": one, "nz": one})
    assert file_channel(fl, "g") == ("nz", 1.0)
    fl = FakeFlight(T, {"lat": T, "user.LoadFactor": one, "user.G": one})
    assert file_channel(fl, "g") == ("user.G", 1.0)
    fl = FakeFlight(T, {"lat": T, "user.AglFt": one, "alt.agl": one})
    assert file_channel(fl, "height") == ("alt.agl", 1.0)


def test_speed_option():
    kts = {"user.Kts": np.full_like(T, 50.0)}
    i = measures({}).index(2.0)
    assert measures(kts, "ground").speed[0, i] == pytest.approx(20.0)
    assert measures(kts, "air").speed[0, i] == pytest.approx(50 * KT_MS)
    assert measures(kts, "ground").sources[0]["speed"] == "ground speed from positions"
    with pytest.raises(ValueError, match="no airspeed"):
        measures({}, "air")
    fl = FakeFlight(T, {"lat": T})
    assert sources(fl, "auto")["speed"] == "ground speed from positions"
    assert OverlayConfig.model_validate({"label": {"speed": "air"}}).label.speed == "air"
    with pytest.raises(ValueError):
        OverlayConfig.model_validate({"label": {"speed": "true"}})


def test_load_factor_from_a_10_hz_trajectory():
    """The substitute when the file has no load factor, on 10 Hz data: good
    to 0.01 G in a steady turn or pull-up, 0.2 G off where it changes from
    1 to 2 G within a second (the fit's 0.8 s window smooths the change)."""
    t = np.arange(0.0, 4.0 + 1e-9, 0.1)
    v, r = 30.0, 80.0
    psi = v / r * t
    bank = np.arctan(v * v / (G * r))
    ned = np.stack([r * np.sin(psi), r * (1 - np.cos(psi)), 0 * t - 100], axis=1)
    rot = quat_to_dcm_many(euler_to_quat(0 * t + bank, 0 * t, psi))
    g = load_factor(t, ned, rot)
    ok = np.isfinite(g)
    assert ok.sum() > 30
    assert np.abs(g[ok] - np.hypot(1.0, v * v / (G * r))).max() < 0.01
    rounded = np.round(ned, 2)  # positions written to the centimetre
    assert np.abs(load_factor(t, rounded, rot)[ok] - np.hypot(1.0, v * v / (G * r))).max() < 0.02


def test_ground_speed_is_horizontal():
    """Climbing straight up at 20 m/s: no ground speed; the speed along the
    track (merges use it) is 20 m/s."""

    def climb(ts):
        ned = np.stack([0 * ts, 0 * ts, -100 - 20 * ts], -1)
        return ned, np.repeat(np.eye(3)[None], len(ts), 0)

    m = Measures([Craft("A", FakeFlight(T, {"lat": T}), climb)], 4.0)
    i = m.index(2.0)
    assert m.ground_speed[0, i] == pytest.approx(0.0, abs=1e-9)
    assert m.speed[0, i] == pytest.approx(0.0, abs=1e-9)
    assert m.space_speed[0, i] == pytest.approx(20.0)

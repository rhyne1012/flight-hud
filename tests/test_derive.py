import numpy as np
import pytest

from flight_replay.channels.derive import derive, quat_to_euler
from flight_replay.channels.registry import CHANNELS
from flight_replay.channels.series import Series
from tests.conftest import euler_to_quat


def series(name, t, v):
    return Series.build(CHANNELS[name], np.asarray(t, float), np.asarray(v, float), "test")


def test_quat_to_euler_round_trip():
    rng = np.random.default_rng(1)
    roll = rng.uniform(-3, 3, 200)
    pitch = rng.uniform(-1.5, 1.5, 200)
    yaw = rng.uniform(-3, 3, 200)
    r, p, y = quat_to_euler(euler_to_quat(roll, pitch, yaw))
    assert r == pytest.approx(roll, abs=1e-9)
    assert p == pytest.approx(pitch, abs=1e-9)
    assert y == pytest.approx(yaw, abs=1e-9)


def test_ground_track_vs_fpa():
    t = np.arange(0, 1, 0.1)
    s = {
        "vel.n": series("vel.n", t, np.full_like(t, -10.0)),
        "vel.e": series("vel.e", t, np.full_like(t, -10.0)),
        "vel.d": series("vel.d", t, np.full_like(t, 2.0)),
    }
    res = derive(s)
    assert res["track"].status == "derived"
    assert s["groundspeed"].v[0] == pytest.approx(np.hypot(10, 10))
    assert np.degrees(s["track"].v[0]) == pytest.approx(225.0)
    assert s["vs"].v[0] == pytest.approx(-2.0)
    assert np.degrees(s["fpa"].v[0]) == pytest.approx(np.degrees(np.arctan2(-2, np.hypot(10, 10))))


def test_track_hidden_when_stationary():
    t = np.arange(0, 1, 0.1)
    s = {
        "vel.n": series("vel.n", t, np.zeros_like(t)),
        "vel.e": series("vel.e", t, np.zeros_like(t)),
    }
    derive(s)
    assert "groundspeed" in s and "track" not in s


def test_load_factor_and_wind_direction():
    t = np.arange(0, 1, 0.1)
    s = {
        "accel.z": series("accel.z", t, np.full_like(t, -9.80665)),
        "wind.n": series("wind.n", t, np.zeros_like(t)),
        "wind.e": series("wind.e", t, np.full_like(t, 5.0)),  # blowing towards east
    }
    derive(s)
    assert s["nz"].v[0] == pytest.approx(1.0)
    assert s["wind.speed"].v[0] == pytest.approx(5.0)
    assert np.degrees(s["wind.from"].v[0]) == pytest.approx(270.0)  # from the west


def test_mapped_channel_is_not_overwritten():
    t = np.arange(0, 1, 0.1)
    q = euler_to_quat(np.full_like(t, 0.3), np.zeros_like(t), np.zeros_like(t))
    s = {"attitude.q": series("attitude.q", t, q), "roll": series("roll", t, np.full_like(t, 0.1))}
    res = derive(s)
    assert "roll" not in res
    assert s["roll"].v[0] == pytest.approx(0.1)
    assert s["pitch"].source == "derived from attitude.q"

import numpy as np
import pytest

from flight_replay.channels.registry import CHANNELS
from flight_replay.channels.series import Series, interpolate, slerp


def build(name, t, v):
    s = Series.build(CHANNELS[name], np.asarray(t, float), np.asarray(v, float), "test")
    assert s is not None
    return s


def test_linear_interpolation_and_no_extrapolation():
    s = build("airspeed.ias", [0.0, 0.1, 0.2], [10.0, 12.0, 14.0])
    out = interpolate(s, [-0.01, 0.0, 0.05, 0.2, 0.21])
    assert np.isnan(out[0]) and np.isnan(out[-1])
    assert out[1:4] == pytest.approx([10.0, 11.0, 14.0])


def test_gap_is_not_bridged():
    # 10 Hz with one missing second.
    t = np.r_[np.arange(0, 1.0, 0.1), np.arange(2.0, 3.0, 0.1)]
    s = build("airspeed.ias", t, np.ones_like(t))
    assert np.isnan(interpolate(s, [1.5])[0])
    assert interpolate(s, [0.55])[0] == pytest.approx(1.0)


def test_nan_values_become_gaps():
    t = np.arange(0, 2.0, 0.1)
    v = np.ones_like(t)
    v[5:15] = np.nan
    s = build("cmd.airspeed", t, v)
    assert s.nominal_dt == pytest.approx(0.1)
    assert np.isnan(interpolate(s, [1.0])[0])


def test_duplicate_times_keep_last_and_unsorted_input():
    s = build("airspeed.ias", [0.2, 0.0, 0.1, 0.1], [3.0, 1.0, 2.0, 2.5])
    assert list(s.t) == [0.0, 0.1, 0.2]
    assert list(s.v) == [1.0, 2.5, 3.0]


def test_angle_takes_the_short_way_across_pi():
    s = build("roll", [0.0, 0.1], [np.pi - 0.1, -np.pi + 0.1])
    mid = interpolate(s, [0.05])[0]
    assert abs(abs(mid) - np.pi) < 1e-9


def test_heading_wraps_to_0_2pi():
    s = build("heading", [0.0, 0.1], [2 * np.pi - 0.1, 0.1])
    out = interpolate(s, [0.0, 0.05, 0.075, 0.1])
    assert out[1] == pytest.approx(0.0, abs=1e-9) or out[1] == pytest.approx(2 * np.pi)
    assert out[2] == pytest.approx(0.05)
    assert np.all((out >= 0) & (out < 2 * np.pi))


def test_quaternion_slerp_midpoint():
    q0 = np.array([[1.0, 0, 0, 0]])
    half = np.pi / 4  # 90 deg about z
    q1 = np.array([[np.cos(half), 0, 0, np.sin(half)]])
    mid = slerp(q0, q1, np.array([0.5]))[0]
    assert mid == pytest.approx([np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])


def test_quaternion_sign_flip_is_handled():
    q0 = np.array([[1.0, 0, 0, 0]])
    q1 = np.array([[-1.0, 0, 0, 0]])  # same rotation
    mid = slerp(q0, q1, np.array([0.5]))[0]
    assert abs(mid[0]) == pytest.approx(1.0)


def test_step_holds_until_given_time():
    s = build("mode", [0.0, 5.0], [0, 15])
    out = interpolate(s, [-1.0, 0.0, 4.9, 5.0, 100.0], hold_until=50.0)
    assert np.isnan(out[0]) and np.isnan(out[-1])
    assert list(out[1:4]) == [0, 0, 15]


def test_wrong_width_is_rejected():
    with pytest.raises(ValueError):
        Series.build(CHANNELS["attitude.q"], np.arange(3.0), np.zeros(3), "x")


def test_all_invalid_gives_none():
    assert Series.build(CHANNELS["vs"], np.arange(3.0), np.full(3, np.nan), "x") is None

"""Poses between samples (scene/poses.py): smooth against linear on motions
with a known analytic truth, sampled as a simulator writes them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from flight_replay.channels.derive import derive
from flight_replay.channels.mapping import Resolution
from flight_replay.channels.registry import CHANNELS
from flight_replay.channels.series import Series
from flight_replay.scene.frames import EARTH_RADIUS_M, flight_poses, quat_to_dcm_many
from flight_replay.scene.poses import qexp, qlog, qmul, same_hemisphere, sample_pose
from flight_replay.source.acmi import parse_acmi
from flight_replay.source.ulog import LogInfo
from flight_replay.timeline import FlightData
from tests.conftest import euler_to_quat

G = 9.80665
ORIGIN = (0.0, 0.0, 0.0)


def truth(kind: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NED positions (N, 3) and quaternions (N, 4) of an analytic manoeuvre."""
    t = np.asarray(t, dtype=np.float64)
    zero = np.zeros_like(t)
    if kind == "circle":  # level turn, 30 m/s on an 80 m radius, banked for it, climbing
        v, r = 30.0, 80.0
        psi = v / r * t
        ned = np.stack([r * np.sin(psi), r * (1 - np.cos(psi)), -100 - 2 * t], axis=1)
        q = euler_to_quat(zero + np.arctan(v * v / (G * r)), zero + 0.05, psi)
    elif kind == "roll":  # 180 deg/s roll at 10 deg nose up while the heading turns 30 deg/s
        ned = np.stack([30 * t, zero, zero - 100], axis=1)
        q = euler_to_quat(np.pi * t, zero + np.radians(10), np.radians(30) * t)
        return ned, q
    elif kind == "reversal":  # rolls 60 deg either way and back, 0.5 Hz
        ned = np.stack([30 * t, zero, zero - 100], axis=1)
        q = euler_to_quat(np.radians(60) * np.sin(np.pi * t), zero + np.radians(5), zero)
    elif kind == "pullup":  # a loop's first half: 30 m/s on a 60 m radius
        th = 0.5 * t
        ned = np.stack([60 * np.sin(th), zero, -100 - 60 * (1 - np.cos(th))], axis=1)
        q = euler_to_quat(zero, th, zero)
    elif kind == "accelerating":  # straight, 20 to 60 m/s in 4 s
        ned = np.stack([20 * t + 5 * t * t, zero, zero - 100], axis=1)
        q = euler_to_quat(zero, zero, zero)
    else:  # pragma: no cover
        raise KeyError(kind)
    return ned, q


def flight(times: np.ndarray, kind: str, flip: bool = False) -> FlightData:
    ned, q = truth(kind, times)
    if flip:  # q and -q are the same attitude; files may write either
        q = q * np.where(np.arange(len(q)) % 3 == 1, -1.0, 1.0)[:, None]
    values = {
        "lat": np.degrees(ned[:, 0] / EARTH_RADIUS_M),
        "lon": np.degrees(ned[:, 1] / EARTH_RADIUS_M),
        "alt.amsl": -ned[:, 2],
        "attitude.q": q,
    }
    series = {n: Series.build(CHANNELS[n], times, v, "synthetic") for n, v in values.items()}
    dur = float(times[-1])
    info = LogInfo(Path("synthetic"), 0, dur, None, None, None, None, 0, 0.0)
    return FlightData(info, series, derive(series), "synthetic")


def sampled(kind: str, rate: float, duration: float = 4.0, **kw) -> FlightData:
    return flight(np.arange(0.0, duration + 1e-9, 1.0 / rate), kind, **kw)


def angle_deg(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    c = (np.trace(np.einsum("nij,nkj->nik", ra, rb), axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


BETWEEN = np.arange(0.5, 3.5, 0.002)  # many times between samples, away from the ends


def errors(kind: str, rate: float, method: str) -> tuple[float, float]:
    """Largest position (m) and attitude (deg) error against the truth."""
    ned_t, q_t = truth(kind, BETWEEN)
    ned, rot = flight_poses(sampled(kind, rate), BETWEEN, ORIGIN, method)
    return (
        float(np.linalg.norm(ned - ned_t, axis=1).max()),
        float(angle_deg(rot, quat_to_dcm_many(q_t)).max()),
    )


# Measured largest errors at 10 Hz (2026-12), linear / smooth:
#   circle:       position 1.41 cm / 0.007 cm; attitude exact for both (one axis, steady)
#   pull-up:      position 1.87 cm / 0.012 cm; attitude exact for both
#   accelerating: position 1.25 cm / 0.000 cm (a quadratic: the cubic is exact)
#   roll in turn: attitude 0.116 deg / 0.003 deg
#   reversal:     attitude 0.730 deg / 0.030 deg
# Steps at samples: angular rate 9.3 / 0.009 deg/s (roll in turn), 58.7 / 0.06 deg/s
# (reversal); velocity 1.12 / 0.001 m/s (circle), 1.50 / 0.002 m/s (pull-up).
@pytest.mark.parametrize("kind", ["circle", "pullup", "accelerating"])
def test_smooth_position_is_far_closer_than_linear_at_10_hz(kind):
    lin, _ = errors(kind, 10.0, "linear")
    smooth, _ = errors(kind, 10.0, "smooth")
    assert lin > 0.004  # linear cuts the corner by millimetres to centimetres
    assert smooth < lin / 20


@pytest.mark.parametrize("kind", ["roll", "reversal"])
def test_smooth_attitude_is_far_closer_than_linear_at_10_hz(kind):
    _, lin = errors(kind, 10.0, "linear")
    _, smooth = errors(kind, 10.0, "smooth")
    assert lin > 0.1
    assert smooth < lin / 20


@pytest.mark.parametrize("kind", ["circle", "roll", "reversal", "pullup"])
def test_at_60_hz_the_two_methods_agree(kind):
    fl = sampled(kind, 60.0)
    ned_l, rot_l = flight_poses(fl, BETWEEN, ORIGIN, "linear")
    ned_s, rot_s = flight_poses(fl, BETWEEN, ORIGIN, "smooth")
    assert np.linalg.norm(ned_l - ned_s, axis=1).max() < 0.002  # 2 mm
    assert angle_deg(rot_l, rot_s).max() < 0.03


@pytest.mark.parametrize("kind", ["circle", "roll", "reversal", "pullup"])
def test_exact_at_the_samples(kind):
    fl = sampled(kind, 10.0, flip=True)
    t = fl["lat"].t
    lin = sample_pose(fl, t, ("lat", "lon", "alt.amsl", "attitude.q"), "linear")
    smo = sample_pose(fl, t, ("lat", "lon", "alt.amsl", "attitude.q"), "smooth")
    for n in ("lat", "lon", "alt.amsl"):
        np.testing.assert_allclose(smo[n], lin[n], rtol=0, atol=1e-12)
    # The same attitude, whichever sign the file wrote.
    dot = np.abs(np.sum(smo["attitude.q"] * lin["attitude.q"], axis=1))
    np.testing.assert_allclose(dot, 1.0, atol=1e-12)


def body_rate(fl: FlightData, times: np.ndarray, method: str, eps: float = 1e-4) -> np.ndarray:
    """Body angular rate (rad/s) by a one-sided difference ending at ``times``."""
    names = ("attitude.q",)
    a = sample_pose(fl, times - eps, names, method)["attitude.q"]
    b = sample_pose(fl, times, names, method)["attitude.q"]
    d = qmul(a * np.array([1, -1, -1, -1]), b)
    return qlog(d) / eps


def velocity(fl: FlightData, times: np.ndarray, method: str, eps: float = 1e-4) -> np.ndarray:
    a, _ = flight_poses(fl, times - eps, ORIGIN, method)
    b, _ = flight_poses(fl, times, ORIGIN, method)
    return (b - a) / eps


@pytest.mark.parametrize("kind", ["roll", "reversal"])
def test_angular_rate_has_no_steps_at_samples(kind):
    fl = sampled(kind, 10.0)
    t = fl["lat"].t[5:-5]
    eps = 1e-4
    jumps = {}
    for method in ("linear", "smooth"):
        before = body_rate(fl, t, method)
        after = body_rate(fl, t + eps, method)
        jumps[method] = np.degrees(np.linalg.norm(after - before, axis=1)).max()
    assert jumps["linear"] > 5.0  # deg/s: slerp's rate changes in one go at each sample
    assert jumps["smooth"] < 0.5  # what is left is the difference step itself


@pytest.mark.parametrize("kind", ["circle", "pullup"])
def test_velocity_has_no_steps_at_samples(kind):
    fl = sampled(kind, 10.0)
    t = fl["lat"].t[5:-5]
    eps = 1e-4
    jumps = {}
    for method in ("linear", "smooth"):
        jumps[method] = np.linalg.norm(
            velocity(fl, t + eps, method) - velocity(fl, t, method), axis=1
        ).max()
    assert jumps["linear"] > 1.0  # m/s
    assert jumps["smooth"] < 0.05


def test_nothing_outside_the_data_and_gaps_as_linear():
    """Before the first and after the last sample there is no pose; a gap
    the channel does not bridge stays empty; a bridged gap is a straight
    line (no swing), and the steps next to it keep their curve."""
    t = np.concatenate([np.arange(0.0, 2.0, 0.1), np.arange(2.6, 4.0, 0.1)])  # 0.7 s gap
    fl = flight(t, "circle")
    probe = np.array([-0.05, 0.0, 1.85, 2.3, 2.65, 3.85, 3.95])
    for method in ("linear", "smooth"):
        ned, _ = flight_poses(fl, probe, ORIGIN, method)
        ok = np.isfinite(ned).all(axis=1)
        assert ok.tolist() == [False, True, True, False, True, True, False], method

    acmi = "\n".join(
        ["FileType=text/acmi/tacview", "FileVersion=2.2", "0,ReferenceTime=2026-01-01T00:00:00Z"]
        + [f"#{k / 10:.1f}\n101,T={k * 1e-5:.7f}|0|100|0|0|90" for k in range(10)]
        + ["#3.0\n101,T=0.0003|0|100|0|0|90", "#3.1\n101,T=0.00031|0|100|0|0|90", "#4.0"]
    )
    obj = parse_acmi(acmi).object("101")
    times = np.linspace(0.0, 4.0, 401)
    lin, _ = flight_poses(obj.flight, times, ORIGIN, "linear")
    smo, _ = flight_poses(obj.flight, times, ORIGIN, "smooth")
    # The keyframe gap 0.9 - 3.0 s and the hold to the file's end are straight.
    gap = (times > 0.9) & (times < 3.0) | (times > 3.1)
    np.testing.assert_allclose(smo[gap], lin[gap], atol=1e-9)
    # The east position never runs back or past its samples (monotone data).
    east = smo[:, 1]
    assert np.all(np.diff(east) >= -1e-9)


def test_a_sudden_stop_does_not_ring():
    """Steady motion that stops dead: the curve does not swing past the
    last position (the limit on the slopes)."""
    t = np.arange(0.0, 3.0, 0.1)
    north = np.minimum(t, 1.5) * 30.0
    values = {
        "lat": np.degrees(north / EARTH_RADIUS_M),
        "lon": np.zeros_like(t),
        "alt.amsl": np.full_like(t, 100.0),
        "attitude.q": euler_to_quat(0 * t, 0 * t, 0 * t),
    }
    series = {n: Series.build(CHANNELS[n], t, v, "synthetic") for n, v in values.items()}
    info = LogInfo(Path("synthetic"), 0, 3.0, None, None, None, None, 0, 0.0)
    fl = FlightData(info, series, derive(series), "synthetic")
    times = np.linspace(0.0, 2.9, 2901)
    ned, _ = flight_poses(fl, times, ORIGIN, "smooth")
    assert ned[:, 0].max() <= 45.0 + 1e-6
    assert np.all(np.diff(ned[:, 0]) >= -1e-9)


def test_measured_velocity_sets_the_slopes():
    """With velocity channels from the file, the curve takes its slopes from
    them: here the true velocity of an accelerating flight, so the position
    between samples is exact to the cubic's order."""
    t = np.arange(0.0, 4.0 + 1e-9, 0.1)
    fl = flight(t, "accelerating")
    series = dict(fl.series)
    res = dict(fl.resolutions)
    for name, v in (("vel.n", 20 + 10 * t), ("vel.e", 0 * t), ("vel.d", 0 * t)):
        series[name] = Series.build(CHANNELS[name], t, v, "synthetic")
        res[name] = Resolution(name, "mapped", "synthetic")
    given = FlightData(fl.info, series, res, "synthetic")
    ned_t, _ = truth("accelerating", BETWEEN)
    ned, _ = flight_poses(given, BETWEEN, ORIGIN, "smooth")
    assert np.linalg.norm(ned - ned_t, axis=1).max() < 1e-4


def test_quaternion_helpers():
    r = np.array([[0.3, -0.2, 0.1], [0.0, 0.0, 0.0], [np.pi - 1e-6, 0, 0]])
    np.testing.assert_allclose(qlog(qexp(r)), r, atol=1e-6)
    q = qexp(np.array([[0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]]))
    flipped = q * np.array([[1.0], [-1.0], [1.0]])
    np.testing.assert_allclose(same_hemisphere(flipped), q)


def test_unknown_method():
    with pytest.raises(ValueError, match="smooth, linear"):
        sample_pose(sampled("circle", 10.0), np.array([1.0]), ("lat",), "cubic")


# --- holds, gaps and single samples -------------------------------------------------


def _held(times, alt, roll_deg) -> FlightData:
    times = np.asarray(times, dtype=np.float64)
    zero = np.zeros_like(times)
    values = {
        "lat": zero,
        "lon": zero,
        "alt.amsl": np.asarray(alt, dtype=np.float64),
        "attitude.q": euler_to_quat(np.radians(np.asarray(roll_deg, float)), zero, zero),
    }
    series = {n: Series.build(CHANNELS[n], times, v, "synthetic") for n, v in values.items()}
    info = LogInfo(Path("synthetic"), 0, float(times[-1]), None, None, None, None, 0, 0.0)
    return FlightData(info, series, derive(series), "synthetic")


def test_a_hold_after_a_reversal_stays_still():
    # Up and back down, then held (as ACMI repeats a last value): no motion in the hold.
    fl = _held([0.0, 1.0, 2.0, 3.0], [100.0, 110.0, 100.0, 100.0], [0.0, 20.0, 0.0, 0.0])
    times = np.linspace(2.0, 3.0, 31)
    s = sample_pose(fl, times, ["alt.amsl", "attitude.q"], "smooth")
    assert np.abs(s["alt.amsl"] - 100.0).max() < 1e-9
    assert np.abs(np.abs(s["attitude.q"][:, 0]) - 1.0).max() < 1e-9


@pytest.mark.parametrize("method", ["smooth", "linear"])
def test_the_first_sample_after_a_gap_is_data(method):
    times = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
    fl = _held(times, 100.0 + times, np.zeros(6))
    s = sample_pose(fl, np.array([0.2, 0.5, 1.0, 1.01]), ["alt.amsl", "attitude.q"], method)
    assert s["alt.amsl"][[0, 2]] == pytest.approx([100.2, 101.0])
    assert np.isnan(s["alt.amsl"][1]) and np.isfinite(s["alt.amsl"][3])
    assert np.isfinite(s["attitude.q"][2]).all() and np.isnan(s["attitude.q"][1]).all()


@pytest.mark.parametrize("method", ["smooth", "linear"])
def test_a_single_sample_is_placed_at_its_time_only(method):
    fl = _held([2.0], [100.0], [0.0])
    s = sample_pose(fl, np.array([1.9, 2.0, 2.1]), ["alt.amsl", "attitude.q"], method)
    assert np.isnan(s["alt.amsl"][[0, 2]]).all() and s["alt.amsl"][1] == 100.0

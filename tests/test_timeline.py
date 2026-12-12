import numpy as np
import pytest

from flight_replay.timeline import load_flight
from tests.conftest import true_pitch, true_roll, true_yaw


def test_attitude_between_samples(flight_log):
    flight = load_flight(flight_log)
    for t in (3.0, 7.37, 12.123, 19.5):
        s = flight.sample(t)
        assert s["roll"] == pytest.approx(true_roll(t), abs=2e-3)
        assert s["pitch"] == pytest.approx(true_pitch(t), abs=2e-3)
        assert s["heading"] == pytest.approx(true_yaw(t) % (2 * np.pi), abs=2e-3)


def test_heading_has_no_wrap_jumps(flight_log):
    flight = load_flight(flight_log)
    times = np.arange(0.2, 19.9, 0.02)
    h = flight.sample_many(times, ["heading"])["heading"]
    step = (np.diff(h) + np.pi) % (2 * np.pi) - np.pi
    assert np.all(np.abs(step) < 0.02)
    assert np.all((h >= 0) & (h < 2 * np.pi))


def test_state_access(flight_log):
    flight = load_flight(flight_log)
    s = flight.sample(5.0)
    assert "roll" in s and "battery.v" not in s
    assert s.get("battery.v", -1) == -1
    assert s.label("mode") == "MANUAL"
    assert flight.sample(15.0).label("mode") == "STAB"
    assert s["nz"] == pytest.approx(1.2, abs=1e-5)
    assert np.degrees(s["track"]) == pytest.approx(315.0)
    assert s["vs"] == pytest.approx(1.0)
    assert s["attitude.q"].shape == (4,)


def test_nan_stretch_of_a_command_is_a_gap(flight_log):
    flight = load_flight(flight_log)
    assert flight.sample(2.0)["cmd.airspeed"] == pytest.approx(15.0)
    assert "cmd.airspeed" not in flight.sample(6.0)


def test_mode_holds_to_end_of_log(flight_log):
    flight = load_flight(flight_log)
    assert flight.sample(flight.duration).label("mode") == "STAB"
    assert "mode" not in flight.sample(flight.duration + 1.0)


def test_unmapped_and_reserved(flight_log):
    flight = load_flight(flight_log)
    assert flight.resolutions["aoa"].status == "unmapped"
    assert "reserved" in flight.resolutions["aoa"].note

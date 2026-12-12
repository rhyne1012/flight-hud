"""Checks against a real flight log, kept outside the repository.

Set FLIGHT_REPLAY_DEV_ULOG to the path of a .ulg file to run them; they are
skipped otherwise (and always in CI).
"""

import os

import numpy as np
import pytest

from flight_replay.source.report import build_report
from flight_replay.source.ulog import load_ulog
from flight_replay.timeline import build_flight, resolve_profile

DEV_ULOG = os.environ.get("FLIGHT_REPLAY_DEV_ULOG")
pytestmark = pytest.mark.skipif(not DEV_ULOG, reason="FLIGHT_REPLAY_DEV_ULOG not set")


@pytest.fixture(scope="module")
def dev():
    raw = load_ulog(DEV_ULOG)
    flight = build_flight(raw, resolve_profile())
    return raw, flight


def test_report_builds(dev):
    raw, flight = dev
    report = build_report(raw, flight)
    assert report["channels"]


def test_attitude_is_smooth_at_50_hz(dev):
    _, flight = dev
    if not flight.has("attitude.q"):
        pytest.skip("log has no attitude")
    s = flight["attitude.q"]
    times = np.arange(s.t[0], s.t[-1], 0.02)
    values = flight.sample_many(times, ["roll", "pitch", "heading"])
    for name, v in values.items():
        ok = np.isfinite(v)
        step = (np.diff(v[ok]) + np.pi) % (2 * np.pi) - np.pi
        # No wrap jumps; 1 rad per 20 ms would be 50 rad/s.
        assert np.max(np.abs(step)) < 1.0, name
        assert np.mean(np.diff(v[ok]) == 0) < 0.01, f"{name} has steps"

"""The small optimisers used by sync and calibration."""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.video.fit import nelder_mead, robust_lsq


def test_robust_lsq_ignores_outliers():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 400)
    y = 1.5 + 0.3 * t + rng.normal(0, 0.05, t.size)
    y[::20] += 8.0  # one sample in twenty is wild
    x, r = robust_lsq(lambda p: p[0] + p[1] * t - y, np.zeros(2), 0.1, np.array([1e-4, 1e-4]))
    assert x == pytest.approx([1.5, 0.3], abs=0.02)
    assert np.median(np.abs(r)) < 0.06


def test_nelder_mead_finds_a_valley():
    def rosen(p):
        return (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2 + (p[2] - 2) ** 2

    x, v = nelder_mead(rosen, np.array([-1.0, 1.5, 0.0]), np.array([0.5, 0.5, 0.5]), tol=1e-12)
    assert x == pytest.approx([1, 1, 2], abs=1e-3) and v < 1e-6

"""Shown digits: rounded to a step, held against flicker, changed at most 4 times a second.

A number that changes every frame cannot be read. The rules (flight-test
display practice): digits change at most ``rate`` times a second (4); a
shown value moves only when the true value is more than ``band`` steps
(0.6) away from it, so the last digit cannot toggle between two values; a
value moving faster than ``fast`` steps a second (4) is shown in steps twice
as coarse while it does.

The shown values are worked out once on ticks fixed to the file's clock
(``k / rate`` seconds from its start), each tick reading the true value at
the middle of its interval (rendering is offline, so it may look ahead half
a tick and the digits do not lag). The value at a time is the value of the
tick it falls in, so a single frame shows what the clip shows at that time.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def hold(
    values: np.ndarray, step: float, band: float = 0.6, fast: float | None = 4.0, rate: float = 4.0
) -> np.ndarray:
    """Shown values for true values sampled once per tick (``rate`` ticks a second).

    NaN (no data) is shown as NaN; the first value after it is rounded afresh.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), np.nan)
    per_s = max(1, round(rate))
    shown = math.nan
    for k, v in enumerate(values):
        if not math.isfinite(v):
            shown = math.nan
            continue
        q = step
        before = values[k - per_s] if k >= per_s else math.nan
        if fast is not None and math.isfinite(before) and abs(v - before) > fast * step:
            q = 2 * step
        if not math.isfinite(shown) or abs(v - shown) > band * q:
            shown = round(v / q) * q
        out[k] = shown
    return out


class Held:
    """A quantity's shown values on ticks of ``1 / rate`` s from time 0;
    ``true_many`` gives the true values at an array of times."""

    def __init__(
        self,
        true_many: Callable[[np.ndarray], np.ndarray],
        duration: float,
        step: float,
        band: float = 0.6,
        fast: float | None = 4.0,
        rate: float = 4.0,
    ) -> None:
        self.rate = rate
        n = max(1, math.ceil(duration * rate - 1e-9) + 1)
        mids = (np.arange(n) + 0.5) / rate
        self.true = np.asarray(true_many(np.minimum(mids, duration)), dtype=np.float64)
        self.shown = hold(self.true, step, band, fast, rate)

    def at(self, t: float) -> float:
        k = int(np.clip(math.floor(t * self.rate + 1e-9), 0, len(self.shown) - 1))
        return float(self.shown[k])


def counter(value: float, step: float = 0.1) -> float:
    """A rising counter (time on target) shown in ``step``s, rounded down."""
    return math.floor(value / step + 1e-6) * step

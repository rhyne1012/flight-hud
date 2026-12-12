"""A channel's samples on the log clock, and interpolation by channel kind."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from flight_replay.channels.registry import ChannelSpec, Kind, Wrap

# A value between two samples is only interpolated when the samples are at
# most max(MIN_GAP_S, GAP_FACTOR * nominal sample interval) apart.
MIN_GAP_S = 0.25
GAP_FACTOR = 3.0

TWO_PI = 2.0 * np.pi


def wrap_pi(x: np.ndarray | float) -> np.ndarray | float:
    """Wrap to [-pi, pi)."""
    return (np.asarray(x) + np.pi) % TWO_PI - np.pi


def wrap_2pi(x: np.ndarray | float) -> np.ndarray | float:
    """Wrap to [0, 2 pi)."""
    return np.asarray(x) % TWO_PI


def wrap(x: np.ndarray, how: Wrap | None) -> np.ndarray:
    if how is Wrap.PI:
        return wrap_pi(x)
    if how is Wrap.TWO_PI:
        return wrap_2pi(x)
    return x


@dataclass(frozen=True)
class Series:
    """Cleaned samples of one channel: times strictly increasing, values finite."""

    spec: ChannelSpec
    t: np.ndarray
    v: np.ndarray
    source: str
    nominal_dt: float
    labels: Mapping[int, str] | None = None

    @classmethod
    def build(
        cls,
        spec: ChannelSpec,
        t: np.ndarray,
        v: np.ndarray,
        source: str,
        labels: Mapping[int, str] | None = None,
    ) -> Series | None:
        """Clean raw samples; return None when nothing usable is left.

        Non-finite rows are dropped after the nominal interval is measured, so
        a stretch of invalid values (PX4 logs NaN for an inactive setpoint)
        becomes a gap instead of being bridged by interpolation.
        """
        t = np.asarray(t, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if (v.ndim == 1 and spec.width != 1) or (v.ndim == 2 and v.shape[1] != spec.width):
            raise ValueError(f"{spec.name}: expected width {spec.width}, got shape {v.shape}")
        keep = np.isfinite(t)
        t, v = t[keep], v[keep]
        order = np.argsort(t, kind="stable")
        t, v = t[order], v[order]
        # Keep the last of samples sharing a time stamp.
        if len(t) > 1:
            last = np.append(np.diff(t) > 0, True)
            t, v = t[last], v[last]
        nominal_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0

        finite = np.isfinite(v) if v.ndim == 1 else np.all(np.isfinite(v), axis=1)
        t, v = t[finite], v[finite]
        if spec.kind is Kind.QUATERNION:
            norm = np.linalg.norm(v, axis=1)
            ok = norm > 1e-6
            t, v = t[ok], v[ok] / norm[ok, None]
        if spec.kind is Kind.ANGLE:
            v = wrap(v, spec.wrap)
        if len(t) == 0:
            return None
        return cls(spec, t, v, source, nominal_dt, labels)

    @property
    def max_gap(self) -> float:
        return max(MIN_GAP_S, GAP_FACTOR * self.nominal_dt)

    @property
    def rate_hz(self) -> float:
        span = self.t[-1] - self.t[0]
        return (len(self.t) - 1) / span if span > 0 else 0.0

    def __len__(self) -> int:
        return len(self.t)


def interpolate(s: Series, times: np.ndarray, hold_until: float | None = None) -> np.ndarray:
    """Values of ``s`` at ``times``; NaN where the channel has no data.

    Step channels hold their last value until ``hold_until`` (default: one
    maximum gap after the last sample). Other kinds are never extrapolated.
    """
    times = np.atleast_1d(np.asarray(times, dtype=np.float64))
    t, v = s.t, s.v
    n = len(t)
    out = np.full((len(times), *v.shape[1:]), np.nan)

    if s.spec.kind is Kind.STEP:
        end = t[-1] + s.max_gap if hold_until is None else max(hold_until, t[-1])
        idx = np.searchsorted(t, times, side="right") - 1
        ok = (idx >= 0) & (times <= end)
        out[ok] = v[idx[ok]]
        return out

    if n == 1:
        ok = np.abs(times - t[0]) <= s.max_gap / 2
        out[ok] = v[0]
        return out

    i1 = np.clip(np.searchsorted(t, times, side="left"), 1, n - 1)
    i0 = i1 - 1
    t0, t1 = t[i0], t[i1]
    knot = (times == t0) | (times == t1)  # a sample: data even beside a gap
    ok = (times >= t[0]) & (times <= t[-1]) & ((t1 - t0 <= s.max_gap) | knot)
    if not np.any(ok):
        return out
    i0, i1, f = i0[ok], i1[ok], ((times - t0) / (t1 - t0))[ok]
    v0, v1 = v[i0], v[i1]

    kind = s.spec.kind
    if kind is Kind.LINEAR:
        out[ok] = v0 + f * (v1 - v0)
    elif kind is Kind.ANGLE:
        out[ok] = wrap(v0 + f * wrap_pi(v1 - v0), s.spec.wrap)
    elif kind is Kind.QUATERNION:
        out[ok] = slerp(v0, v1, f)
    else:  # pragma: no cover - all kinds handled above
        raise AssertionError(kind)
    return out


def slerp(q0: np.ndarray, q1: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Row-wise spherical interpolation of unit quaternions."""
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)
    theta = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    sin = np.sin(theta)
    small = sin < 1e-6
    safe = np.where(small, 1.0, sin)
    w0 = np.where(small, 1.0 - f, np.sin((1.0 - f) * theta) / safe)
    w1 = np.where(small, f, np.sin(f * theta) / safe)
    q = w0[:, None] * q0 + w1[:, None] * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)

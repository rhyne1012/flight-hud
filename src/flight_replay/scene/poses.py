"""Aircraft position and attitude between samples: the one place it is done.

Everything that places an aircraft (the 3D model, its trail and shadow, the
cameras, the scoring cone, the overlay's projection and measurements, `scene
events`) asks ``frames.flight_poses``, which asks this module, so they never
disagree about where an aircraft is.

Two methods (the scene file's ``[output] interpolation``):

- ``linear``: position along the straight line between two samples,
  attitude by spherical linear interpolation (slerp). The speed and the
  angular rate jump at every sample: when the video has more frames than the
  data has samples (60 fps from 10 Hz data, or slow motion) the motion moves
  in visible steps.
- ``smooth`` (default): position by a cubic Hermite curve through the
  samples, attitude by a cubic Hermite curve on the rotation group. Both
  pass through every sample exactly and have a continuous first derivative
  (velocity and angular rate do not jump at samples).

Position (each of latitude, longitude and altitude on its own). The slope
at a sample is the file's velocity when the flight has measured ``vel.n/e/d``
channels (``mapped``, not derived from position), else the three-point
finite difference (exact for a quadratic; for uneven steps the weighted mean
of the two neighbouring secants). It is then limited after Hyman (1983):
where the data rises (or falls) on both sides of a sample, the slope keeps
that sign and is at most three times the smaller secant, the condition of
Fritsch and Carlson (1980) under which a cubic Hermite stays monotone; next
to a flat step it is zero. So a sudden stop or start does not ring, and the
curve does not swing past the samples where the data is monotone. Where the
data turns (rises on one side of a sample and falls on the other), and at
the samples on either side of such a turn, the bound is the larger secant
(three times it beside the turn): the real path rounds the turn between
samples, beyond the highest sample, and the curve is let do the same; it
cannot go further than the slopes of the data allow. Beside a flat step (a
hold, which ACMI writes as a repeated value) the slope is zero even next to
a turn, so a held position or attitude stays still. Smooth motion, where
the limit does not bind, keeps the full accuracy of the cubic.

A centripetal Catmull-Rom spline was compared: it is a curve in space, not
in time, so the place along it at a given time has to be guessed (here:
in proportion to the time within the step). At steady speed it is as
accurate as the Hermite curve (0.007 cm on the circle of the tests at 10
Hz); where the speed changes it is not (0.62 cm on a straight line from 20
to 60 m/s in 4 s, where the Hermite curve is exact), and it cannot use the
file's velocity.

Attitude. The rotation from one sample to the next is a rotation vector in
the body axes; the angular rate at a sample (body axes, rad/s) is the
weighted mean of the rotation vectors of the two neighbouring steps divided
by their durations (the rotation axis of a step is the same in the body
axes at both of its ends), limited per axis as the position's slope. A step
is the cumulative cubic Hermite curve of Kim, Kim and Shin (1995):
``q(s) = q0 exp(a b1(s)) exp(b b2(s)) exp(c b3(s))`` with ``a`` and ``c``
the rates at the two ends times a third of the step, ``b`` what is left of
the rotation, and ``b1 = 1 - (1 - s)^3``, ``b2 = 3 s^2 - 2 s^3``,
``b3 = s^3``. It starts and ends on the samples with the angular rates at
the samples. Signs: each quaternion is first put in the hemisphere of the
one before (q and -q are one attitude), and every logarithm takes the
shorter way, so no step turns the long way round.

Ends and gaps behave as with ``linear`` (``series.interpolate``):
nothing before the first or after the last sample (also for a channel with
a single sample, which is placed at that time only), nothing across a gap
the channel does not bridge (``Series.max_gap``) though the samples at its
two ends are data, and the same treatment of
held values (``source/acmi.py``). A step longer than ``GAP_FACTOR`` times
the usual step (a bridged gap or a hold) is drawn linearly, and the samples
at its ends take their slope from the other side alone.

Cost: the slopes and rates are worked out once per flight and kept; a call
takes any number of times at once and costs a few array operations per
time. ``frames.flight_poses`` (with the conversion to metres and matrices)
took 0.8 ms for one time and 2.2 ms for 1200 against 0.5 and 1.4 ms with
``linear`` (one CPU core, 2026-12).
"""

from __future__ import annotations

import weakref
from typing import Literal

import numpy as np

from flight_replay.channels.series import GAP_FACTOR, Series, slerp

Method = Literal["linear", "smooth"]
METHODS: tuple[str, ...] = ("smooth", "linear")
DEFAULT_METHOD: Method = "smooth"

# Sphere used for the position's slope from velocity (frames.EARTH_RADIUS_M).
_EARTH_RADIUS_M = 6_371_008.8


# --- quaternions [w, x, y, z], rows ------------------------------------------------


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Hamilton product."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def qconj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qexp(r: np.ndarray) -> np.ndarray:
    """Unit quaternions of rotation vectors (..., 3) (axis times angle, rad)."""
    angle = np.linalg.norm(r, axis=-1)
    half = angle / 2
    # sin(half) / angle, with its limit 1/2 near zero.
    k = np.where(angle > 1e-8, np.sin(half) / np.where(angle > 1e-8, angle, 1.0), 0.5)
    return np.concatenate([np.cos(half)[..., None], r * k[..., None]], axis=-1)


def qlog(q: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) of unit quaternions, the shorter way (angle <= pi)."""
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(s, q[..., 0])
    k = np.where(s > 1e-12, angle / np.where(s > 1e-12, s, 1.0), 2.0)
    return v * k[..., None]


def same_hemisphere(q: np.ndarray) -> np.ndarray:
    """Flip signs so that each quaternion is within 90 deg (in 4D) of the one before."""
    q = np.array(q, dtype=np.float64)
    if len(q) < 2:
        return q
    flip = np.sum(q[1:] * q[:-1], axis=1) < 0
    sign = np.concatenate([[1.0], np.where(np.cumsum(flip) % 2 == 1, -1.0, 1.0)])
    return q * sign[:, None]


# --- slopes ----------------------------------------------------------------------------


def regular_steps(t: np.ndarray) -> np.ndarray:
    """Which steps (len(t) - 1) are ordinary: at most GAP_FACTOR times the median step."""
    h = np.diff(t)
    if len(h) == 0:
        return np.zeros(0, bool)
    return h <= GAP_FACTOR * float(np.median(h)) * (1.0 + 1e-9)


def slopes(t: np.ndarray, d: np.ndarray, regular: np.ndarray, given=None) -> np.ndarray:
    """Slopes (n, k) at samples from the secants ``d`` (n - 1, k) of the steps.

    Three-point finite differences where both neighbouring steps are regular,
    the one regular secant where only one is, zero where none is; ``given``
    (n, k, NaN = not given) replaces them. Then limited (see the module text).
    """
    n = len(t)
    k = d.shape[1]
    h = np.diff(t)
    m = np.zeros((n, k))
    d0 = np.full((n, k), np.nan)  # secant of the step before, where regular
    d1 = np.full((n, k), np.nan)  # and after
    d0[1:][regular] = d[regular]
    d1[:-1][regular] = d[regular]
    both = np.isfinite(d0[:, 0]) & np.isfinite(d1[:, 0])
    if np.any(both):
        i = np.nonzero(both)[0]
        h0, h1 = h[i - 1][:, None], h[i][:, None]
        m[i] = (h1 * d0[i] + h0 * d1[i]) / (h0 + h1)
    only0 = np.isfinite(d0[:, 0]) & ~both
    only1 = np.isfinite(d1[:, 0]) & ~both
    m[only0] = d0[only0]
    m[only1] = d1[only1]
    if given is not None:
        given = np.asarray(given, dtype=np.float64).reshape(n, k)
        m = np.where(np.isfinite(given), given, m)
    return _limit(m, d0, d1)


def _limit(m: np.ndarray, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
    """Hyman's limit, relaxed next to a turning point (see the module text)."""
    a0 = np.where(np.isfinite(d0), d0, d1)  # one-sided: the one secant on both sides
    a1 = np.where(np.isfinite(d1), d1, d0)
    have = np.isfinite(a0)
    a0, a1 = np.nan_to_num(a0), np.nan_to_num(a1)
    small = np.minimum(np.abs(a0), np.abs(a1))
    large = np.maximum(np.abs(a0), np.abs(a1))
    turning = a0 * a1 < 0
    near = np.zeros_like(turning)
    near[1:] |= turning[:-1]
    near[:-1] |= turning[1:]
    bound = np.where(turning, large, np.where(near, 3.0 * large, 3.0 * small))
    bound = np.where((a0 == 0) | (a1 == 0), 0.0, bound)  # beside a flat step (a hold): flat
    rising = (a0 > 0) & (a1 > 0)
    falling = (a0 < 0) & (a1 < 0)
    lo = np.where(rising, 0.0, -bound)
    hi = np.where(falling, 0.0, bound)
    return np.where(have, np.clip(m, lo, hi), m)


# --- the curves -------------------------------------------------------------------------


class _Knots:
    """Sample times of a series and where a time falls among them."""

    def __init__(self, s: Series) -> None:
        self.t = s.t
        self.max_gap = s.max_gap
        self.regular = regular_steps(s.t)

    def locate(self, times: np.ndarray):
        """For each time with data: its index, step j and place x in [0, 1]
        within the step, and whether the step is regular. Data as in
        ``series.interpolate``: within the samples, steps up to ``max_gap``."""
        t = self.t
        j = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
        h = t[j + 1] - t[j]
        knot = (times == t[j]) | (times == t[j + 1])  # a sample: data even beside a gap
        ok = (times >= t[0]) & (times <= t[-1]) & ((h <= self.max_gap) | knot)
        idx = np.nonzero(ok)[0]
        j, h = j[idx], h[idx]
        x = (times[idx] - t[j]) / h
        return idx, j, h, x, self.regular[j]


class _Curve(_Knots):
    """Hermite curves through the samples of channels that share their sample
    times: values (n, k), slopes from the differences or ``given`` (n, k)."""

    def __init__(self, s: Series, values: np.ndarray, given: np.ndarray | None = None) -> None:
        super().__init__(s)
        t = s.t
        self.v = values
        d = np.diff(values, axis=0) / np.diff(t)[:, None]
        self.m = slopes(t, d, self.regular, given)

    def __call__(self, times: np.ndarray) -> np.ndarray:
        out = np.full((len(times), self.v.shape[1]), np.nan)
        idx, j, h, x, regular = self.locate(times)
        h, x = h[:, None], x[:, None]
        v0, v1 = self.v[j], self.v[j + 1]
        x2 = x * x
        x3 = x2 * x
        cubic = (
            (2 * x3 - 3 * x2 + 1) * v0
            + (x3 - 2 * x2 + x) * h * self.m[j]
            + (-2 * x3 + 3 * x2) * v1
            + (x3 - x2) * h * self.m[j + 1]
        )
        out[idx] = np.where(regular[:, None], cubic, v0 + x * (v1 - v0))
        return out


class _Attitude(_Knots):
    """Cumulative cubic Hermite curve through unit quaternions. Per step,
    worked out once: the end terms ``a`` and ``c`` and the middle ``b``."""

    def __init__(self, s: Series) -> None:
        super().__init__(s)
        t = s.t
        q = same_hemisphere(s.v)
        self.q = q
        h = np.diff(t)[:, None]
        step = qlog(qmul(qconj(q[:-1]), q[1:]))  # body axes, rad
        rate = slopes(t, step / h, self.regular)  # rad/s, body axes
        self.a = rate[:-1] * h / 3.0
        self.c = rate[1:] * h / 3.0
        self.b = qlog(qmul(qmul(qexp(-self.a), qmul(qconj(q[:-1]), q[1:])), qexp(-self.c)))

    def __call__(self, times: np.ndarray) -> np.ndarray:
        out = np.full((len(times), 4), np.nan)
        idx, j, _, x, regular = self.locate(times)
        x = x[:, None]
        q0 = self.q[j]
        y = 1.0 - x
        cubic = qmul(
            qmul(
                qmul(q0, qexp(self.a[j] * (1.0 - y * y * y))),
                qexp(self.b[j] * (x * x * (3 - 2 * x))),
            ),
            qexp(self.c[j] * (x * x * x)),
        )
        if not regular.all():
            lin = slerp(q0, self.q[j + 1], x[:, 0])
            cubic = np.where(regular[:, None], cubic, lin)
        out[idx] = cubic / np.linalg.norm(cubic, axis=1, keepdims=True)
        return out


class _Track:
    """The smooth pose curves of one flight, built once."""

    def __init__(self, flight) -> None:
        self.curves: dict[str, tuple[_Curve | _Attitude, int | None]] = {}
        names = [n for n in ("lat", "lon", "alt.amsl") if flight.has(n)]
        measured = _measured_velocity(flight)
        while names:  # channels with the same sample times share one curve
            first = flight[names[0]]
            group = [n for n in names if np.array_equal(flight[n].t, first.t)]
            names = [n for n in names if n not in group]
            if len(first.t) < 2:
                continue
            values = np.stack([flight[n].v for n in group], axis=1)
            given = None
            if measured:
                given = np.stack([_position_rate(n, first.t, flight) for n in group], axis=1)
            curve = _Curve(first, values, given)
            for k, n in enumerate(group):
                self.curves[n] = (curve, k)
        if flight.has("attitude.q") and len(flight["attitude.q"].t) >= 2:
            self.curves["attitude.q"] = (_Attitude(flight["attitude.q"]), None)

    def sample(self, times: np.ndarray, names) -> dict[str, np.ndarray | None]:
        out: dict[str, np.ndarray | None] = {}
        done: dict[int, np.ndarray] = {}
        for name in names:
            hit = self.curves.get(name)
            if hit is None:
                out[name] = None
                continue
            curve, k = hit
            if id(curve) not in done:
                done[id(curve)] = curve(times)
            out[name] = done[id(curve)] if k is None else done[id(curve)][:, k]
        return out


def _measured_velocity(flight) -> bool:
    """True when the flight has velocity channels from its file (not derived)."""
    names = ("vel.n", "vel.e", "vel.d")
    if not all(flight.has(n) for n in names):
        return False
    res = getattr(flight, "resolutions", {}) or {}
    return all(getattr(res.get(n), "status", None) == "mapped" for n in names)


def _position_rate(name: str, times: np.ndarray, flight) -> np.ndarray:
    """d(name)/dt at ``times`` from the velocity channels (deg/s or m/s)."""
    s = flight.sample_many(times, ("vel.n", "vel.e", "vel.d", "lat"))
    if name == "lat":
        return np.degrees(s["vel.n"] / _EARTH_RADIUS_M)
    if name == "lon":
        return np.degrees(s["vel.e"] / (_EARTH_RADIUS_M * np.cos(np.radians(s["lat"]))))
    return -s["vel.d"]


_TRACKS: dict[int, tuple[weakref.ref, _Track]] = {}


def _track(flight) -> _Track:
    key = id(flight)
    hit = _TRACKS.get(key)
    if hit is not None and hit[0]() is flight:
        return hit[1]
    track = _Track(flight)
    try:
        ref = weakref.ref(flight, lambda _r, key=key: _TRACKS.pop(key, None))
    except TypeError:  # not weakly referable: build each time
        return track
    _TRACKS[key] = (ref, track)
    return track


def sample_pose(flight, times: np.ndarray, names, method: str = DEFAULT_METHOD):
    """Values of the pose channels ``names`` (lat, lon, alt.amsl, attitude.q)
    at ``times`` by ``method``; NaN where there is no data, as
    ``FlightData.sample_many``."""
    times = np.asarray(times, dtype=np.float64)
    if method == "linear":
        return _within_samples(flight, times, flight.sample_many(times, names))
    if method != "smooth":
        raise ValueError(f"interpolation {method!r}: use one of {', '.join(METHODS)}")
    got = _track(flight).sample(times, names)
    missing = [n for n, v in got.items() if v is None]
    if missing:
        got.update(flight.sample_many(times, missing))
    return _within_samples(flight, times, got)


def _within_samples(flight, times: np.ndarray, got: dict) -> dict:
    """NaN outside each channel's first and last sample: an aircraft is not
    placed before it appears or after it is gone, also when a channel has a
    single sample (which the general sampling holds for half a gap either
    way, as telemetry may)."""
    for name, v in got.items():
        if v is None or not flight.has(name):
            continue
        t = flight[name].t
        out = (times < t[0]) | (times > t[-1])
        if out.any():
            v = np.array(v, dtype=np.float64)
            v[out] = np.nan
            got[name] = v
    return got

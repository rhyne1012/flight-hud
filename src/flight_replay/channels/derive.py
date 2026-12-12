"""Channels computed from other channels.

A derived channel is only computed when no profile mapped it directly, so a
log that carries a value is always shown as logged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from flight_replay.channels.mapping import Resolution
from flight_replay.channels.registry import CHANNELS
from flight_replay.channels.series import TWO_PI, Series, interpolate

G0 = 9.80665  # standard gravity, m/s^2

# Below these speeds direction-like quantities are noise and are not shown.
MIN_TRACK_SPEED = 0.5  # m/s, ground speed for track
MIN_FPA_SPEED = 1.0  # m/s, total speed for flight path angle


def quat_to_euler(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll, pitch, yaw (ZYX order) from body-to-earth quaternions [w, x, y, z]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _euler(q):
    return quat_to_euler(q)


def _ground(vn, ve):
    gs = np.hypot(vn, ve)
    track = np.where(gs >= MIN_TRACK_SPEED, np.arctan2(ve, vn) % TWO_PI, np.nan)
    return gs, track


def _vs(vd):
    return (-vd,)


def _fpa(vn, ve, vd):
    gs = np.hypot(vn, ve)
    speed = np.hypot(gs, vd)
    return (np.where(speed >= MIN_FPA_SPEED, np.arctan2(-vd, gs), np.nan),)


def _nz(az):
    return (-az / G0,)


def _wind(wn, we):
    speed = np.hypot(wn, we)
    # Direction the wind comes from: opposite to the direction it blows to.
    return speed, np.arctan2(-we, -wn) % TWO_PI


@dataclass(frozen=True)
class Derivation:
    outputs: tuple[str, ...]
    inputs: tuple[str, ...]
    fn: Callable[..., tuple[np.ndarray, ...]]


DERIVATIONS: tuple[Derivation, ...] = (
    Derivation(("roll", "pitch", "heading"), ("attitude.q",), _euler),
    Derivation(("cmd.roll", "cmd.pitch", "cmd.heading"), ("cmd.q",), _euler),
    Derivation(("groundspeed", "track"), ("vel.n", "vel.e"), _ground),
    Derivation(("vs",), ("vel.d",), _vs),
    Derivation(("fpa",), ("vel.n", "vel.e", "vel.d"), _fpa),
    Derivation(("nz",), ("accel.z",), _nz),
    Derivation(("wind.speed", "wind.from"), ("wind.n", "wind.e"), _wind),
)


def derive(series: dict[str, Series]) -> dict[str, Resolution]:
    """Add derived channels to ``series`` in place; return their resolutions."""
    resolutions: dict[str, Resolution] = {}
    for d in DERIVATIONS:
        wanted = [name for name in d.outputs if name not in series]
        if not wanted or not all(name in series for name in d.inputs):
            continue
        base = series[d.inputs[0]]
        t = base.t
        values = [base.v] + [interpolate(series[name], t) for name in d.inputs[1:]]
        results = d.fn(*values)
        source = "derived from " + ", ".join(d.inputs)
        for name, result in zip(d.outputs, results, strict=True):
            if name not in wanted:
                continue
            s = Series.build(CHANNELS[name], t, result, source)
            if s is None:
                continue
            # Inherit the input's nominal rate so gaps match the source.
            series[name] = Series(s.spec, s.t, s.v, s.source, base.nominal_dt)
            resolutions[name] = Resolution(name, "derived", source)
    return resolutions

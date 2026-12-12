"""The fixed list of channels: the contract between the log side and the HUD.

A channel is a named physical quantity with a fixed unit and sign convention.
Mapping profiles say where a channel comes from in a log; HUD elements only
ever see channels.

Conventions: SI units, angles in radians, body axes forward-right-down,
earth axes north-east-down, quaternions as [w, x, y, z] rotating body to
earth (PX4's convention).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Kind(StrEnum):
    """How a channel is interpolated between log samples."""

    LINEAR = "linear"
    ANGLE = "angle"  # interpolated on the circle, then wrapped
    QUATERNION = "quaternion"  # spherical interpolation
    STEP = "step"  # last value holds until the next sample


class Wrap(StrEnum):
    PI = "pi"  # [-pi, pi)
    TWO_PI = "2pi"  # [0, 2 pi)


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    unit: str
    kind: Kind
    group: str
    description: str
    width: int = 1
    wrap: Wrap | None = None
    reserved: bool = False  # no stock source; filled only by a user profile


def _c(name, unit, kind, group, description, **kw) -> ChannelSpec:
    return ChannelSpec(name, unit, Kind(kind), group, description, **kw)


_ALL = [
    # Attitude
    _c("attitude.q", "1", "quaternion", "attitude", "Attitude quaternion", width=4),
    _c("roll", "rad", "angle", "attitude", "Roll angle", wrap=Wrap.PI),
    _c("pitch", "rad", "angle", "attitude", "Pitch angle", wrap=Wrap.PI),
    _c("heading", "rad", "angle", "attitude", "Heading (true)", wrap=Wrap.TWO_PI),
    _c("rate.p", "rad/s", "linear", "attitude", "Roll rate"),
    _c("rate.q", "rad/s", "linear", "attitude", "Pitch rate"),
    _c("rate.r", "rad/s", "linear", "attitude", "Yaw rate"),
    # Position
    _c("lat", "deg", "linear", "position", "Latitude"),
    _c("lon", "deg", "linear", "position", "Longitude"),
    _c("alt.amsl", "m", "linear", "position", "Altitude above mean sea level"),
    _c("alt.rel", "m", "linear", "position", "Height above the local origin"),
    _c("alt.agl", "m", "linear", "position", "Height above the ground below"),
    # Velocity
    _c("vel.n", "m/s", "linear", "velocity", "Velocity north"),
    _c("vel.e", "m/s", "linear", "velocity", "Velocity east"),
    _c("vel.d", "m/s", "linear", "velocity", "Velocity down"),
    _c("groundspeed", "m/s", "linear", "velocity", "Ground speed"),
    _c("track", "rad", "angle", "velocity", "Ground track (true)", wrap=Wrap.TWO_PI),
    _c("vs", "m/s", "linear", "velocity", "Vertical speed, up positive"),
    _c("fpa", "rad", "angle", "velocity", "Flight path angle, up positive", wrap=Wrap.PI),
    # Air data
    _c("airspeed.ias", "m/s", "linear", "air data", "Indicated airspeed"),
    _c("airspeed.cas", "m/s", "linear", "air data", "Calibrated airspeed"),
    _c("airspeed.tas", "m/s", "linear", "air data", "True airspeed"),
    _c("aoa", "rad", "angle", "air data", "Angle of attack", wrap=Wrap.PI, reserved=True),
    _c("aos", "rad", "angle", "air data", "Angle of sideslip", wrap=Wrap.PI, reserved=True),
    # Load
    _c("accel.x", "m/s^2", "linear", "load", "Specific force, body x"),
    _c("accel.y", "m/s^2", "linear", "load", "Specific force, body y"),
    _c("accel.z", "m/s^2", "linear", "load", "Specific force, body z"),
    _c("nz", "g", "linear", "load", "Normal load factor"),
    # Commands
    _c("cmd.q", "1", "quaternion", "commands", "Attitude command quaternion", width=4),
    _c("cmd.roll", "rad", "angle", "commands", "Roll command", wrap=Wrap.PI),
    _c("cmd.pitch", "rad", "angle", "commands", "Pitch command", wrap=Wrap.PI),
    _c("cmd.heading", "rad", "angle", "commands", "Heading command", wrap=Wrap.TWO_PI),
    _c("cmd.airspeed", "m/s", "linear", "commands", "Airspeed command"),
    _c("cmd.alt", "m", "linear", "commands", "Altitude command, above mean sea level"),
    _c("cmd.vs", "m/s", "linear", "commands", "Vertical speed command, up positive"),
    # Actuation
    _c("throttle", "1", "linear", "actuation", "Throttle, 0 to 1"),
    _c("flaps", "1", "linear", "actuation", "Flaps position, 0 (up) to 1 (fully down)"),
    _c("aileron.left", "1", "linear", "actuation", "Left aileron position, ratio of full travel"),
    _c("aileron.right", "1", "linear", "actuation", "Right aileron position, ratio of full travel"),
    _c("elevator", "1", "linear", "actuation", "Elevator position, ratio of full travel"),
    _c("rudder", "1", "linear", "actuation", "Rudder position, ratio of full travel"),
    # Status
    _c("mode", "-", "step", "status", "Flight mode"),
    _c("armed", "-", "step", "status", "Armed, 1 or 0"),
    _c("vtol_state", "-", "step", "status", "VTOL state"),
    _c("landed", "-", "step", "status", "Landed, 1 or 0"),
    # Energy
    _c("battery.v", "V", "linear", "energy", "Battery voltage"),
    _c("battery.a", "A", "linear", "energy", "Battery current"),
    _c("battery.remaining", "1", "linear", "energy", "Battery remaining, 0 to 1"),
    # Environment
    _c("wind.n", "m/s", "linear", "environment", "Wind velocity north"),
    _c("wind.e", "m/s", "linear", "environment", "Wind velocity east"),
    _c("wind.speed", "m/s", "linear", "environment", "Wind speed"),
    _c(
        "wind.from",
        "rad",
        "angle",
        "environment",
        "Direction the wind blows from",
        wrap=Wrap.TWO_PI,
    ),
    # Time
    _c("utc", "s", "linear", "time", "UTC time, seconds since 1970"),
]

CHANNELS: dict[str, ChannelSpec] = {c.name: c for c in _ALL}
GROUPS: list[str] = list(dict.fromkeys(c.group for c in _ALL))

USER_PREFIX = "user."


def is_user_channel(name: str) -> bool:
    """Channels named ``user.*`` are declared by a user profile, not here."""
    return name.startswith(USER_PREFIX) and len(name) > len(USER_PREFIX)


def spec(name: str) -> ChannelSpec:
    try:
        return CHANNELS[name]
    except KeyError:
        raise KeyError(f"unknown channel {name!r}") from None

"""Flight data on the log clock, and snapshots of it at one instant.

``FlightData`` holds every channel with its own sample times; nothing is
resampled at load time. ``FlightData.sample(t)`` returns a ``FlightState``,
the only thing HUD elements read.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flight_replay.channels.derive import derive
from flight_replay.channels.mapping import (
    Profile,
    Resolution,
    apply_profile,
    load_profile,
    merge,
    stock_profile,
)
from flight_replay.channels.registry import CHANNELS, Kind
from flight_replay.channels.series import Series, interpolate
from flight_replay.source.ulog import LogInfo, RawLog, load_ulog


class FlightState:
    """Values of all available channels at one log time.

    A channel with no data at this time is simply absent: ``get`` returns the
    default and ``name in state`` is False.
    """

    __slots__ = ("_labels", "_values", "t")

    def __init__(
        self,
        t: float,
        values: Mapping[str, float | np.ndarray],
        labels: Mapping[str, Mapping[int, str]],
    ) -> None:
        self.t = t
        self._values = dict(values)
        self._labels = labels

    def get(self, name: str, default=None):
        return self._values.get(name, default)

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def __getitem__(self, name: str):
        return self._values[name]

    def names(self) -> list[str]:
        return list(self._values)

    def label(self, name: str) -> str | None:
        """Text for an enumerated channel (flight mode), or the number as text."""
        value = self._values.get(name)
        if value is None:
            return None
        code = round(float(value))
        table = self._labels.get(name)
        if table is None:
            return str(code)
        return table.get(code, str(code))

    def __repr__(self) -> str:
        return f"FlightState(t={self.t:.3f}, {len(self._values)} channels)"


@dataclass(frozen=True)
class FlightData:
    info: LogInfo
    series: Mapping[str, Series]
    resolutions: Mapping[str, Resolution]
    profile: str

    @property
    def duration(self) -> float:
        return self.info.duration_s

    def has(self, name: str) -> bool:
        return name in self.series

    def __getitem__(self, name: str) -> Series:
        return self.series[name]

    def channels(self) -> list[str]:
        return list(self.series)

    def sample_many(
        self, times: np.ndarray, names: Iterable[str] | None = None
    ) -> dict[str, np.ndarray]:
        """Values of the named channels (default: all) at many times; NaN = no data."""
        times = np.asarray(times, dtype=np.float64)
        out: dict[str, np.ndarray] = {}
        for name in self.series if names is None else names:
            s = self.series.get(name)
            if s is None:
                if name not in CHANNELS and not name.startswith("user."):
                    raise KeyError(f"unknown channel {name!r}")
                width = CHANNELS[name].width if name in CHANNELS else 1
                shape = (len(times),) if width == 1 else (len(times), width)
                out[name] = np.full(shape, np.nan)
                continue
            hold = self.duration if s.spec.kind is Kind.STEP else None
            out[name] = interpolate(s, times, hold_until=hold)
        return out

    def sample(self, t: float) -> FlightState:
        values: dict[str, float | np.ndarray] = {}
        for name, arr in self.sample_many(np.array([t])).items():
            v = arr[0]
            if np.ndim(v) == 0:
                if np.isfinite(v):
                    values[name] = float(v)
            elif np.all(np.isfinite(v)):
                values[name] = v
        labels = {n: s.labels for n, s in self.series.items() if s.labels is not None}
        return FlightState(float(t), values, labels)


def build_flight(raw: RawLog, profile: Profile) -> FlightData:
    series, resolutions = apply_profile(raw, profile)
    resolutions.update(derive(series))
    for name, spec in CHANNELS.items():
        if name not in resolutions:
            note = "reserved; map it in a user profile" if spec.reserved else None
            resolutions[name] = Resolution(name, "unmapped", note=note)
    return FlightData(raw.info, series, resolutions, profile.name)


def resolve_profile(user_profiles: Sequence[str | Path] = ()) -> Profile:
    return merge(stock_profile(), *(load_profile(p) for p in user_profiles))


def load_flight(path: str | Path, user_profiles: Sequence[str | Path] = ()) -> FlightData:
    """Load a ULog and map it to channels, parsing only the topics needed."""
    profile = resolve_profile(user_profiles)
    raw = load_ulog(path, topics=profile.topics())
    return build_flight(raw, profile)

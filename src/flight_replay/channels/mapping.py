"""Mapping profiles: where each channel comes from in a log.

A profile is a TOML file::

    name = "my-airframe"

    [channel."airspeed.ias"]
    source = ["airspeed_validated.indicated_airspeed_m_s"]   # first that exists wins

    [channel.aoa]
    source = "my_topic.alpha_deg"
    scale = 0.017453292519943295                              # deg -> rad

    [channel."user.vane_left"]                                # user channels declare
    source = "my_topic.vane[0]"                               # their unit and kind
    unit = "deg"
    kind = "angle"

The built-in stock profile is always loaded first; user profiles are merged on
top of it, a user rule replacing the stock rule for the same channel.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from flight_replay.channels.registry import (
    CHANNELS,
    ChannelSpec,
    Kind,
    Wrap,
    is_user_channel,
)
from flight_replay.channels.series import Series
from flight_replay.source.ulog import RawLog, RawTopic

STOCK_PROFILE = "px4.toml"


class ProfileError(ValueError):
    """A profile file is invalid; the message says what to change."""


class ChannelRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str | list[str] = Field(description="'topic.field', or a list of them tried in order")
    instance: int = Field(0, ge=0, description="Topic instance (multi_id)")
    scale: float = 1.0
    offset: float = 0.0
    valid: str | None = Field(
        None, description="Field of the same topic; samples where it is 0 are dropped"
    )
    zero_is_invalid: bool = Field(False, description="Drop samples whose raw value is 0")
    labels: str | None = Field(None, description="Name of a [labels.*] table (step channels)")
    # Only for user.* channels:
    unit: str | None = None
    kind: Kind | None = None
    wrap: Wrap | None = None
    description: str | None = None

    @property
    def sources(self) -> list[str]:
        return [self.source] if isinstance(self.source, str) else list(self.source)

    @model_validator(mode="after")
    def _check_sources(self) -> ChannelRule:
        if not self.sources:
            raise ValueError("source must not be empty")
        for src in self.sources:
            topic, _, field = src.partition(".")
            if not topic or not field:
                raise ValueError(f"source {src!r} must look like 'topic.field'")
        return self


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    channel: dict[str, ChannelRule] = Field(default_factory=dict)
    labels: dict[str, dict[str, str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_channels(self) -> Profile:
        for name, rule in self.channel.items():
            if is_user_channel(name):
                if rule.unit is None or rule.kind is None:
                    raise ValueError(f"channel {name!r}: user channels need 'unit' and 'kind'")
            elif name in CHANNELS:
                if rule.unit or rule.kind or rule.wrap or rule.description:
                    raise ValueError(
                        f"channel {name!r}: unit, kind, wrap and description are fixed by "
                        "the registry; set them only on user.* channels"
                    )
            else:
                raise ValueError(
                    f"unknown channel {name!r}; use a registry channel name "
                    "(flight-replay channels) or a name starting with 'user.'"
                )
        for table, entries in self.labels.items():
            for key in entries:
                if not key.lstrip("-").isdigit():
                    raise ValueError(f"labels.{table}: key {key!r} must be an integer")
        return self

    def topics(self) -> set[str]:
        """Every topic a rule of this profile may read."""
        return {src.partition(".")[0] for rule in self.channel.values() for src in rule.sources}


def load_profile(path: str | Path) -> Profile:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise ProfileError(f"profile not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ProfileError(f"{path}: not valid TOML: {e}") from None
    return _validate(data, str(path))


def stock_profile() -> Profile:
    text = resources.files("flight_replay.channels.profiles").joinpath(STOCK_PROFILE).read_text()
    return _validate(tomllib.loads(text), STOCK_PROFILE)


def _validate(data: dict, where: str) -> Profile:
    try:
        return Profile.model_validate(data)
    except ValidationError as e:
        lines = [f"{where}: invalid profile"]
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"])
            lines.append(f"  {loc}: {err['msg']}" if loc else f"  {err['msg']}")
        raise ProfileError("\n".join(lines)) from None


def merge(base: Profile, *overrides: Profile) -> Profile:
    channel = dict(base.channel)
    labels = {k: dict(v) for k, v in base.labels.items()}
    names = [base.name]
    for p in overrides:
        channel.update(p.channel)
        for table, entries in p.labels.items():
            labels.setdefault(table, {}).update(entries)
        names.append(p.name)
    return Profile(
        name=" + ".join(names),
        description=base.description,
        channel=channel,
        labels=labels,
    )


@dataclass(frozen=True)
class Resolution:
    """How one channel was obtained from a log, for the inspect report."""

    channel: str
    status: str  # "mapped", "derived", "missing", "unmapped"
    source: str | None = None
    tried: tuple[str, ...] = ()
    note: str | None = None


def channel_spec(name: str, rule: ChannelRule | None = None) -> ChannelSpec:
    if name in CHANNELS:
        return CHANNELS[name]
    if rule is None or rule.unit is None or rule.kind is None:
        raise KeyError(f"unknown channel {name!r}")
    wrap = rule.wrap if rule.wrap is not None else (Wrap.PI if rule.kind is Kind.ANGLE else None)
    return ChannelSpec(
        name=name,
        unit=rule.unit,
        kind=rule.kind,
        group="user",
        description=rule.description or "",
        width=4 if rule.kind is Kind.QUATERNION else 1,
        wrap=wrap,
    )


def apply_profile(raw: RawLog, profile: Profile) -> tuple[dict[str, Series], dict[str, Resolution]]:
    series: dict[str, Series] = {}
    resolutions: dict[str, Resolution] = {}
    for name, rule in profile.channel.items():
        spec = channel_spec(name, rule)
        labels = _labels(profile, rule, name)
        tried: list[str] = []
        notes: list[str] = []
        for src in rule.sources:
            label = src if rule.instance == 0 else f"{src} (instance {rule.instance})"
            tried.append(label)
            topic_name, _, field = src.partition(".")
            topic = raw.get(topic_name, rule.instance)
            if topic is None:
                continue
            values = _read_field(topic, field, spec.width)
            if values is None:
                notes.append(f"{topic_name} has no field {field}")
                continue
            values = _transform(values, topic, rule, spec, notes)
            s = Series.build(spec, topic.t, values, label, labels)
            if s is None:
                notes.append(f"{label} has no valid samples")
                continue
            series[name] = s
            resolutions[name] = Resolution(name, "mapped", label, tuple(tried))
            break
        else:
            resolutions[name] = Resolution(
                name, "missing", None, tuple(tried), "; ".join(notes) or None
            )
    return series, resolutions


def _labels(profile: Profile, rule: ChannelRule, name: str) -> dict[int, str] | None:
    if rule.labels is None:
        return None
    try:
        table = profile.labels[rule.labels]
    except KeyError:
        raise ProfileError(
            f"channel {name!r} refers to labels.{rule.labels}, which no profile defines"
        ) from None
    return {int(k): v for k, v in table.items()}


def _read_field(topic: RawTopic, field: str, width: int) -> np.ndarray | None:
    if width == 1:
        if not topic.has(field):
            return None
        return np.asarray(topic.fields[field], dtype=np.float64)
    names = [f"{field}[{i}]" for i in range(width)]
    if not all(topic.has(n) for n in names):
        return None
    return np.column_stack([np.asarray(topic.fields[n], dtype=np.float64) for n in names])


def _transform(
    values: np.ndarray,
    topic: RawTopic,
    rule: ChannelRule,
    spec: ChannelSpec,
    notes: list[str],
) -> np.ndarray:
    values = values.copy()
    bad = np.zeros(len(values), dtype=bool)
    if rule.zero_is_invalid:
        bad |= (values == 0) if values.ndim == 1 else np.all(values == 0, axis=1)
    if rule.valid is not None:
        if topic.has(rule.valid):
            bad |= np.asarray(topic.fields[rule.valid]) == 0
        else:
            notes.append(f"{topic.name} has no field {rule.valid}; validity not checked")
    if spec.kind is not Kind.QUATERNION:
        values = values * rule.scale + rule.offset
    values[bad] = np.nan
    return values


def referenced_topics(profiles: Iterable[Profile]) -> set[str]:
    out: set[str] = set()
    for p in profiles:
        out |= p.topics()
    return out


def describe_rules(profile: Profile) -> Mapping[str, list[str]]:
    """Channel -> source list, for documentation and the channels command."""
    return {name: rule.sources for name, rule in profile.channel.items()}

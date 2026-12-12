"""Read a PX4 ULog file into raw topics.

This module knows the ULog container and nothing about what the topics mean.
Times are converted to seconds from the start of the log (the log clock).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np
from pyulog import ULog

# Topics that exist in stock PX4 but whose content is defined by the firmware
# that publishes them.
DEBUG_TOPICS = ("debug_array", "debug_key_value", "debug_value", "debug_vect")

_RELEASE_TYPES = {0: "dev", 64: "alpha", 128: "beta", 192: "rc", 255: ""}


@dataclass(frozen=True)
class RawTopic:
    """One instance of one topic: sample times and every field as an array."""

    name: str
    instance: int
    t: np.ndarray
    fields: Mapping[str, np.ndarray]

    def has(self, field_name: str) -> bool:
        return field_name in self.fields

    def __len__(self) -> int:
        return len(self.t)


@dataclass(frozen=True)
class LogMessage:
    t: float
    level: str
    text: str


@dataclass(frozen=True)
class LogInfo:
    path: Path
    start_us: int
    duration_s: float
    sys_name: str | None
    hardware: str | None
    software_version: str | None
    software_hash: str | None
    dropouts: int
    dropout_s: float
    messages: tuple[LogMessage, ...] = ()
    parameters: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RawLog:
    info: LogInfo
    topics: Mapping[tuple[str, int], RawTopic]

    def get(self, name: str, instance: int = 0) -> RawTopic | None:
        return self.topics.get((name, instance))

    def names(self) -> list[str]:
        return sorted({name for name, _ in self.topics})

    def instances(self, name: str) -> list[int]:
        return sorted(i for n, i in self.topics if n == name)


def decode_release(value: int | None) -> str | None:
    """Decode PX4's packed ``ver_sw_release`` (0xMMmmppTT) into text."""
    if not value:
        return None
    major = (value >> 24) & 0xFF
    minor = (value >> 16) & 0xFF
    patch = (value >> 8) & 0xFF
    kind = _RELEASE_TYPES.get(value & 0xFF, f"type {value & 0xFF}")
    text = f"{major}.{minor}.{patch}"
    return f"{text} ({kind})" if kind else text


@cache
def stock_topics() -> frozenset[str]:
    """Topic names defined by stock PX4 releases (see px4_topics.txt)."""
    text = resources.files("flight_replay.source").joinpath("px4_topics.txt").read_text()
    return frozenset(
        line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")
    )


def _sample_times(data: Mapping[str, np.ndarray], start_us: int) -> np.ndarray:
    """Sample time of each row in seconds from log start.

    ``timestamp_sample`` (when the sensor sample was taken) is preferred over
    ``timestamp`` (when the message was published) when every row has it.
    """
    stamp = data["timestamp"]
    sample = data.get("timestamp_sample")
    if sample is not None and len(sample) == len(stamp) and np.all(sample > 0):
        stamp = sample
    return (stamp.astype(np.int64) - np.int64(start_us)) / 1e6


def load_ulog(path: str | Path, topics: Iterable[str] | None = None) -> RawLog:
    """Load a ULog file. ``topics`` limits which topics are parsed.

    With ``topics`` the log ends at the last sample of those topics (pyulog
    skips the others). The stock profile reads attitude, which PX4 logs to
    the end, so this differs from the full log by milliseconds (20 ms on the
    development log); parsing everything would cost a third more time.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"log file not found: {path}")
    ulog = ULog(str(path), list(topics) if topics is not None else None)
    start_us = int(ulog.start_timestamp)

    raw: dict[tuple[str, int], RawTopic] = {}
    for data in ulog.data_list:
        if "timestamp" not in data.data:
            continue
        fields = {k: v for k, v in data.data.items() if k != "timestamp"}
        raw[(data.name, int(data.multi_id))] = RawTopic(
            name=data.name,
            instance=int(data.multi_id),
            t=_sample_times(data.data, start_us),
            fields=fields,
        )

    info = ulog.msg_info_dict
    messages = tuple(
        LogMessage(
            t=(int(m.timestamp) - start_us) / 1e6,
            level=m.log_level_str(),
            text=m.message.strip(),
        )
        for m in ulog.logged_messages
    )
    dropout_ms = sum(int(d.duration) for d in ulog.dropouts)
    return RawLog(
        info=LogInfo(
            path=path,
            start_us=start_us,
            duration_s=(int(ulog.last_timestamp) - start_us) / 1e6,
            sys_name=_text(info.get("sys_name")),
            hardware=_text(info.get("ver_hw")),
            software_version=decode_release(info.get("ver_sw_release")),
            software_hash=_text(info.get("ver_sw")),
            dropouts=len(ulog.dropouts),
            dropout_s=dropout_ms / 1e3,
            messages=messages,
            parameters=dict(ulog.initial_parameters),
        ),
        topics=raw,
    )


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None

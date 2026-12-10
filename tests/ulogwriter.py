"""Write small ULog files for tests, following the PX4 ULog file format.

Only what the tests need: flag bits, formats, info, parameters, subscriptions,
data, logged strings and dropouts. Every field is written packed, in order.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HEADER = b"ULog\x01\x12\x35"

_TYPES = {
    np.dtype(np.int8): ("int8_t", "b"),
    np.dtype(np.uint8): ("uint8_t", "B"),
    np.dtype(np.int16): ("int16_t", "h"),
    np.dtype(np.uint16): ("uint16_t", "H"),
    np.dtype(np.int32): ("int32_t", "i"),
    np.dtype(np.uint32): ("uint32_t", "I"),
    np.dtype(np.int64): ("int64_t", "q"),
    np.dtype(np.uint64): ("uint64_t", "Q"),
    np.dtype(np.float32): ("float", "f"),
    np.dtype(np.float64): ("double", "d"),
    np.dtype(np.bool_): ("bool", "?"),
}


@dataclass
class Topic:
    """One topic instance. ``fields`` maps a field name to an array of rows.

    A 2-D array ``(n, k)`` becomes a fixed-size array field ``type[k] name``.
    ``timestamp`` (uint64 microseconds) is required.
    """

    name: str
    fields: dict[str, np.ndarray]
    instance: int = 0


@dataclass
class LogSpec:
    start_us: int = 1_000_000
    topics: list[Topic] = field(default_factory=list)
    info: dict[str, str | int] = field(default_factory=dict)
    params: dict[str, float | int] = field(default_factory=dict)
    messages: list[tuple[int, str, str]] = field(default_factory=list)  # (t_us, level, text)
    dropouts_ms: list[int] = field(default_factory=list)


def _msg(kind: str, payload: bytes) -> bytes:
    return struct.pack("<HB", len(payload), ord(kind)) + payload


def _key_value(type_str: str, name: str, value: bytes) -> bytes:
    key = f"{type_str} {name}".encode()
    return struct.pack("<B", len(key)) + key + value


def write_ulog(path: str | Path, spec: LogSpec) -> Path:
    path = Path(path)
    out = bytearray(HEADER + b"\x01" + struct.pack("<Q", spec.start_us))
    out += _msg("B", bytes(16) + bytes(24))

    for name, value in spec.info.items():
        if isinstance(value, str):
            raw = value.encode()
            out += _msg("I", _key_value(f"char[{len(raw)}]", name, raw))
        else:
            out += _msg("I", _key_value("uint32_t", name, struct.pack("<I", value)))
    for name, value in spec.params.items():
        if isinstance(value, int):
            out += _msg("P", _key_value("int32_t", name, struct.pack("<i", value)))
        else:
            out += _msg("P", _key_value("float", name, struct.pack("<f", value)))

    layouts: list[tuple[Topic, list[tuple[str, np.ndarray, str]]]] = []
    written_formats: set[str] = set()
    for topic in spec.topics:
        if "timestamp" not in topic.fields:
            raise ValueError(f"{topic.name}: a timestamp field is required")
        cols: list[tuple[str, np.ndarray, str]] = []
        defs: list[str] = []
        order = ["timestamp"] + [k for k in topic.fields if k != "timestamp"]
        for key in order:
            arr = np.asarray(topic.fields[key])
            if key == "timestamp":
                arr = arr.astype(np.uint64)
            type_str, code = _TYPES[arr.dtype]
            if arr.ndim == 2:
                defs.append(f"{type_str}[{arr.shape[1]}] {key}")
                cols.append((key, arr, code * arr.shape[1]))
            else:
                defs.append(f"{type_str} {key}")
                cols.append((key, arr, code))
        if topic.name not in written_formats:
            fmt = f"{topic.name}:" + "".join(f"{d};" for d in defs)
            out += _msg("F", fmt.encode())
            written_formats.add(topic.name)
        layouts.append((topic, cols))

    for msg_id, (topic, _) in enumerate(layouts):
        out += _msg("A", struct.pack("<BH", topic.instance, msg_id) + topic.name.encode())

    rows: list[tuple[int, int, bytes]] = []
    for msg_id, (_, cols) in enumerate(layouts):
        n = len(cols[0][1])
        fmt = "<" + "".join(code for _, _, code in cols)
        for i in range(n):
            values: list = []
            for _, arr, _code in cols:
                row = arr[i]
                values.extend(row.tolist() if np.ndim(row) else [row.item()])
            payload = struct.pack("<H", msg_id) + struct.pack(fmt, *values)
            rows.append((int(cols[0][1][i]), 0, _msg("D", payload)))
    for t_us, level, text in spec.messages:
        payload = struct.pack("<BQ", ord(level), t_us) + text.encode()
        rows.append((t_us, 1, _msg("L", payload)))
    rows.sort(key=lambda r: (r[0], r[1]))
    for _, _, data in rows:
        out += data
    for ms in spec.dropouts_ms:
        out += _msg("O", struct.pack("<H", ms))

    path.write_bytes(bytes(out))
    return path

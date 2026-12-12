"""Read Tacview ACMI 2.2 text files: one ``FlightData`` per object.

The format, as read here:

- Header: ``FileType=text/acmi/tacview`` then ``FileVersion=2.x``. A UTF-8
  byte order mark is skipped; zip-compressed files (``.zip.acmi``) are
  refused with a message.
- ``#<seconds>`` starts a frame: seconds from ``ReferenceTime``. Lines before
  the first frame belong to it. ``//`` starts a comment line.
- ``<hex id>,Prop=value,...`` updates an object. Ids are hexadecimal, so
  ``101`` is object 0x101 (``AcmiObject.id_text`` keeps the text as written).
  In values ``\\,`` is a comma and a backslash at the end of a line continues
  the value on the next line. Properties keep their value until written
  again.
- ``T=`` is the transform, in one of four forms: ``lon|lat|alt``,
  ``lon|lat|alt|u|v``, ``lon|lat|alt|roll|pitch|yaw`` and
  ``lon|lat|alt|roll|pitch|yaw|u|v|heading``. An empty field leaves that value
  unchanged, and so do the fields a shorter form does not have. Longitude and
  latitude are offsets from ``ReferenceLongitude`` and ``ReferenceLatitude``
  of object 0 (default 0); altitude is metres above sea level; roll (right
  wing down positive), pitch (nose up positive) and yaw (true heading) are
  degrees, applied in the aerospace order yaw, pitch, roll.
- ``-<hex id>`` removes an object; ``0,Event=...`` is an event; other
  properties of object 0 describe the recording (``Title``, ``Author`` ...).

Every object becomes a ``FlightData`` on one clock for the whole file, re-based
so that the first time stamp is t = 0 (``AcmiFile.t0`` keeps it on the ACMI
clock). Channels: ``lat``, ``lon``, ``alt.amsl``, ``attitude.q`` (when the
object has attitude), ``vel.n/e/d`` (central differences of position, see
``_velocity``), ``utc`` (when the file has ``ReferenceTime``), the standard
numeric properties that have a registry channel (``REGISTRY_PROPERTIES``:
``IAS``, ``CAS``, ``TAS``, ``AGL``, ``AOA``, ``AOS``, ``Throttle``, ``Flaps``,
``AileronLeft``, ``AileronRight``, ``Elevator``, ``Rudder``,
``VerticalGForce``) and every other numeric property as ``user.<Name>``; then
the usual derived channels (roll, pitch, heading, ground speed, track ...).
Text properties are kept on the object, not as channels. docs/ACMI.md lists
what the scene reads.

A record is a keyframe: Tacview interpolates between an object's records
however far apart they are, and an object stays where it was last written
until it is removed or the file ends. So each series bridges all of its gaps
(its ``nominal_dt`` is widened to the largest gap) and gets one more sample,
the last value again, at the object's removal or the end of the file. A
removed object's ``FlightData`` ends at its removal (its ``duration``), so
step channels such as ``Scoring`` stop there too. An id written again after
its object was removed is refused: one id is one object with one lifetime.

A user channel is ``step`` when every value of that property in the file (all
objects together) is a whole number and at most ``STEP_MAX_LEVELS`` different
values occur (flags and small counters such as ``Scoring``), ``linear``
otherwise. The same property thus has the same kind on every object.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from itertools import repeat
from pathlib import Path
from typing import NamedTuple, NoReturn

import numpy as np

from flight_replay.channels.derive import derive
from flight_replay.channels.mapping import Resolution
from flight_replay.channels.registry import CHANNELS, ChannelSpec, Kind, Wrap
from flight_replay.channels.series import GAP_FACTOR, Series
from flight_replay.source.ulog import LogInfo
from flight_replay.timeline import FlightData

FILE_TYPE = "text/acmi/tacview"
PROFILE = "acmi"

# WGS 84 ellipsoid.
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

DEG = math.pi / 180.0

STEP_MAX_LEVELS = 16

# Fields of each T= form -> columns of (lon, lat, alt, roll, pitch, yaw, u, v, heading).
_T_COLUMNS: dict[int, tuple[int, ...]] = {
    3: (0, 1, 2),
    5: (0, 1, 2, 6, 7),
    6: (0, 1, 2, 3, 4, 5),
    9: (0, 1, 2, 3, 4, 5, 6, 7, 8),
}

# Properties that ACMI 2.2 defines as text, even when the value looks like a number.
TEXT_PROPERTIES = frozenset(
    {
        "Name",
        "Type",
        "Parent",
        "Next",
        "ShortName",
        "LongName",
        "FullName",
        "CallSign",
        "Registration",
        "Squawk",
        "ICAO24",
        "Pilot",
        "Group",
        "Country",
        "Coalition",
        "Color",
        "Shape",
        "Debug",
        "Label",
        "FocusedTarget",
        "LockedTarget",
        *(f"LockedTarget{k}" for k in range(2, 10)),
    }
)

# Standard numeric properties with a registry channel: property -> (channel, scale to SI).
REGISTRY_PROPERTIES: dict[str, tuple[str, float]] = {
    "IAS": ("airspeed.ias", 1.0),  # m/s
    "CAS": ("airspeed.cas", 1.0),  # m/s
    "TAS": ("airspeed.tas", 1.0),  # m/s
    "AGL": ("alt.agl", 1.0),  # m above the ground below
    "AOA": ("aoa", DEG),  # deg -> rad
    "AOS": ("aos", DEG),  # deg -> rad
    "Throttle": ("throttle", 1.0),  # 0 to 1 (above 1 with afterburner)
    "Flaps": ("flaps", 1.0),  # ratio
    "AileronLeft": ("aileron.left", 1.0),  # ratio
    "AileronRight": ("aileron.right", 1.0),  # ratio
    "Elevator": ("elevator", 1.0),  # ratio
    "Rudder": ("rudder", 1.0),  # ratio
    "VerticalGForce": ("nz", 1.0),  # g
}

# Units of standard numeric properties kept as user channels; any other: "-".
# Custom properties the scene reads (G, Nz, LoadFactor, Kts, AglFt) are
# user channels too; their units are those of docs/ACMI.md.
PROPERTY_UNITS: dict[str, str] = {
    "Mach": "1",
    "HDG": "deg",
    "HDM": "deg",
    "LongitudinalGForce": "g",
    "LateralGForce": "g",
    "FuelWeight": "kg",
    "FuelVolume": "l",
    "Length": "m",
    "Width": "m",
    "Height": "m",
    "Radius": "m",
    **dict.fromkeys(
        (
            "Throttle2",
            "Afterburner",
            "AirBrakes",
            "LandingGear",
            "LandingGearHandle",
            *(
                f"{axis}Control{kind}"
                for axis in ("Roll", "Pitch", "Yaw")
                for kind in ("Input", "Position")
            ),
        ),
        "1",
    ),  # ratios
}

_UNESCAPED_COMMA = re.compile(r"(?<!\\),")
_HEX = frozenset("0123456789abcdefABCDEF")


class AcmiError(ValueError):
    """An ACMI file cannot be read; the message names the file and line."""


class AcmiEvent(NamedTuple):
    """``0,Event=Kind|id|...|text`` at time ``t`` (s from the file's start)."""

    t: float
    text: str

    @property
    def kind(self) -> str:
        return self.text.split("|", 1)[0]

    @property
    def object_ids(self) -> tuple[int, ...]:
        """The hexadecimal object ids between the kind and the message."""
        fields = (f.strip() for f in self.text.split("|")[1:-1])
        return tuple(int(f, 16) for f in fields if f and set(f) <= _HEX)

    @property
    def message(self) -> str:
        fields = self.text.split("|")
        return fields[-1] if len(fields) > 1 else ""


class Origin(NamedTuple):
    """A local origin: latitude, longitude (deg) and altitude (m above sea level)."""

    lat: float
    lon: float
    alt: float = 0.0


@dataclass(frozen=True)
class AcmiObject:
    """One object of the file. Times are seconds from the file's first time stamp."""

    id: int
    id_text: str  # the id as first written, e.g. "101" for 0x101
    flight: FlightData
    name: str | None = None
    callsign: str | None = None
    pilot: str | None = None
    color: str | None = None
    type: str | None = None
    properties: Mapping[str, str] = field(default_factory=dict)  # other text, first value
    text_changes: Mapping[str, tuple[tuple[float, str], ...]] = field(default_factory=dict)
    first_seen: float = 0.0
    removed_at: float | None = None

    @property
    def label(self) -> str:
        return self.callsign or self.name or self.id_text


@dataclass(frozen=True)
class AcmiFile:
    """A whole ACMI file: what object 0 says about the recording, its events
    and every other object. Times are seconds from the first time stamp."""

    path: Path
    version: str
    t0: float  # first time stamp on the ACMI clock (s from ReferenceTime)
    duration: float
    reference_time: datetime | None
    reference_lat: float | None  # None: not in the file (offsets from 0)
    reference_lon: float | None
    title: str | None
    author: str | None
    comments: str | None
    properties: Mapping[str, str]  # other text properties of object 0
    events: tuple[AcmiEvent, ...]
    objects: dict[int, AcmiObject]  # in order of first appearance

    @property
    def start_utc(self) -> datetime | None:
        """UTC time at t = 0."""
        if self.reference_time is None:
            return None
        return self.reference_time + timedelta(seconds=self.t0)

    def object(self, key: int | str) -> AcmiObject:
        """An object by id: an int, or the hexadecimal text as in the file ("101")."""
        try:
            oid = key if isinstance(key, int) else int(key, 16)
            return self.objects[oid]
        except (KeyError, ValueError):
            have = ", ".join(f"{o.id_text} ({o.label})" for o in self.objects.values())
            raise KeyError(f"no object {key!r} in {self.path}; objects: {have or 'none'}") from None

    def origin(self) -> Origin:
        """Default local origin: the reference point where the file has one,
        else the mean of the objects' first positions; altitude 0 (sea level)."""
        lat, lon = self.reference_lat, self.reference_lon
        if lat is None or lon is None:
            first = [
                (o.flight["lat"].v[0], o.flight["lon"].v[0])
                for o in self.objects.values()
                if o.flight.has("lat") and o.flight.has("lon")
            ]
            mean_lat, mean_lon = np.mean(first, axis=0) if first else (0.0, 0.0)
            lat = mean_lat if lat is None else lat
            lon = mean_lon if lon is None else lon
        return Origin(float(lat), float(lon), 0.0)


def load_acmi(path: str | Path) -> AcmiFile:
    """Read an ACMI 2.x text file (``.acmi`` / ``.txt.acmi``)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ACMI file not found: {path}")
    data = path.read_bytes()
    if data[:4] == b"PK\x03\x04":
        raise AcmiError(
            f"{path}: zip-compressed ACMI is not supported; unzip it first "
            "(the archive holds one .txt.acmi file) and give that file"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        line = data.count(b"\n", 0, e.start) + 1
        raise AcmiError(f"{path}:{line}: not UTF-8 text ({e.reason})") from None
    return parse_acmi(text, path)


class _Obj:
    """Records of one object while parsing. Plain lines are only noted by
    index (``rec``) and split into columns in bulk later; lines with escapes
    are split at once into ``slow``: key -> (line indices, frames, values)."""

    __slots__ = ("first_fi", "id", "id_text", "rec", "removed_fi", "removed_line", "slow")

    def __init__(self, oid: int, id_text: str, fi: int) -> None:
        self.id = oid
        self.id_text = id_text
        self.first_fi = fi
        self.rec: list[int] = []
        self.slow: dict[str, tuple[list[int], list[int], list[str]]] = {}
        self.removed_fi: int | None = None
        self.removed_line = 0


# Values of one property of one object in file order: line indices, frame
# indices and the raw text of each value.
_Column = tuple[np.ndarray, np.ndarray, list[str]]

_MISSING = object()


def parse_acmi(text: str, path: str | Path = "<text>") -> AcmiFile:
    """Parse ACMI 2.x text; ``path`` is used in messages and ``FlightData.info``."""
    path = Path(path)
    if text.startswith("\ufeff"):
        text = text[1:]
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise AcmiError(f"{path}: empty file")
    lines = text.split("\n")
    starts: list[int] | None = None
    if "\\\n" in text:
        lines, starts = _join_continued(lines)

    def fail(i: int, message: str) -> NoReturn:
        i = min(int(i), len(lines) - 1)
        line = starts[i] if starts is not None else i + 1
        raise AcmiError(f"{path}:{line}: {message}")

    head = _next_line(lines, 0)
    if head >= len(lines) or not lines[head].startswith("FileType="):
        fail(head, f"not an ACMI text file: the first line must be FileType={FILE_TYPE}")
    file_type = lines[head].partition("=")[2].strip()
    if file_type != FILE_TYPE:
        fail(head, f"FileType {file_type!r} is not {FILE_TYPE!r}")
    head = _next_line(lines, head + 1)
    if head >= len(lines) or not lines[head].startswith("FileVersion="):
        fail(head, "the second line must be FileVersion=2.2")
    version = lines[head].partition("=")[2].strip()
    if not version.startswith("2."):
        fail(head, f"FileVersion {version} is not supported; flight-replay reads ACMI 2.x")

    # Frame k starts at line frame_lines[k]; lines before the first time stamp
    # belong to frame 0.
    frame_times: list[float] = []
    frame_lines: list[int] = []
    fi = 0
    by_text: dict[str, _Obj | None] = {"0": None}  # None: the global object 0
    by_id: dict[int, _Obj] = {}
    # Id text -> record list of objects not removed, for the plain-line fast path.
    sink: dict[str, list[int]] = {}
    glob: dict[str, str] = {}
    ref: dict[str, float] = {}
    ref_time: datetime | None = None
    event_fi: list[int] = []
    event_text: list[str] = []

    def new_object(i: int, id_text: str, fi: int) -> _Obj | None:
        try:
            oid = int(id_text, 16)
        except ValueError:
            fail(i, f"cannot read {lines[i][:60]!r}: an object line starts with a hex id")
        if oid == 0:
            by_text[id_text] = None
            return None
        o = by_id.get(oid)
        if o is None:
            o = by_id[oid] = _Obj(oid, id_text.strip(), fi)
        by_text[id_text] = o
        return o

    for i in range(head + 1, len(lines)):
        line = lines[i]
        if not line:
            continue
        c = line[0]
        if c in " \t":
            line = line.strip()
            if not line:
                continue
            c = line[0]
        if c == "#":
            try:
                t = float(line[1:])
            except ValueError:
                t = math.nan
            if not math.isfinite(t):
                fail(i, f"bad time stamp {line!r}; expected #<seconds>")
            frame_times.append(t)
            frame_lines.append(i)
            fi = len(frame_times) - 1
            continue
        escaped = "\\" in line
        if not escaped:
            k = line.find(",")
            rec = sink.get(line[:k] if k >= 0 else line)
            if rec is not None:
                rec.append(i)
                continue
        if c == "-":
            key = line[1:].strip()
            o = by_text.get(key, _MISSING)
            if o is _MISSING:
                try:
                    o = by_id.get(int(key, 16))
                except ValueError:
                    fail(i, f"bad removal {line!r}; expected -<hex id>")
            if o is not None:
                o.removed_fi = fi
                o.removed_line = i
                for k in [k for k, v in sink.items() if v is o.rec]:
                    del sink[k]
            continue
        if c == "/" and line.startswith("//"):
            continue

        fields = _split_escaped(line) if escaped else line.split(",")
        id_text = fields[0]
        o = by_text.get(id_text, _MISSING)
        if o is _MISSING:
            o = new_object(i, id_text, fi)
        if o is None:
            for f in fields[1:]:
                if not f:
                    continue
                key, sep, value = f.partition("=")
                if not sep or not key:
                    fail(i, f"bad property {f[:40]!r}; expected Name=value")
                if key == "Event":
                    event_fi.append(fi)
                    event_text.append(value)
                elif key in ("ReferenceLongitude", "ReferenceLatitude"):
                    try:
                        ref[key] = float(value)
                    except ValueError:
                        fail(i, f"{key} {value!r} is not a number")
                elif key == "ReferenceTime":
                    try:
                        ref_time = _parse_utc(value)
                    except ValueError:
                        fail(i, f"ReferenceTime {value!r} is not an ISO 8601 time")
                else:
                    glob[key] = value
            continue

        if o.removed_fi is not None:
            fail(
                i,
                f"object {o.id_text} is written again after it was removed at "
                f"{frame_times[o.removed_fi] if frame_times else 0.0:g} s (line "
                f"{starts[o.removed_line] if starts is not None else o.removed_line + 1}): a "
                "removed id cannot be used for a new object; give the new object an id of its own",
            )
        if not escaped:
            o.rec.append(i)
            sink[id_text] = o.rec
            continue
        for f in fields[1:]:
            if not f:
                continue
            key, sep, value = f.partition("=")
            if not sep or not key:
                fail(i, f"bad property {f[:40]!r}; expected Name=value")
            col = o.slow.get(key)
            if col is None:
                col = o.slow[key] = ([], [], [])
            col[0].append(i)
            col[1].append(fi)
            col[2].append(value)

    times = np.asarray(frame_times or [0.0], dtype=np.float64)
    t0 = float(times[0])
    rel = times - t0
    duration = max(float(rel.max()), 0.0)

    starts_arr = np.asarray(frame_lines, dtype=np.intp)
    columns = {o.id: _columns(o, lines, starts_arr, fail) for o in by_id.values()}
    numbers, kinds = _numbers(columns, fail)
    ref_lat = ref.get("ReferenceLatitude")
    ref_lon = ref.get("ReferenceLongitude")
    utc = None
    if ref_time is not None:
        utc = _keyframes(
            CHANNELS["utc"], rel, ref_time.timestamp() + times, "acmi ReferenceTime + time stamp"
        )
    builder = _Builder(
        rel=rel,
        duration=duration,
        ref_lat=ref_lat or 0.0,
        ref_lon=ref_lon or 0.0,
        utc=utc,
        info=LogInfo(path, 0, duration, None, None, None, None, 0, 0.0),
        numbers=numbers,
        kinds=kinds,
        fail=fail,
    )
    objects = {o.id: builder.build(o, columns[o.id]) for o in by_id.values()}

    return AcmiFile(
        path=path,
        version=version,
        t0=t0,
        duration=duration,
        reference_time=ref_time,
        reference_lat=ref_lat,
        reference_lon=ref_lon,
        title=glob.pop("Title", None),
        author=glob.pop("Author", None),
        comments=glob.pop("Comments", None),
        properties=glob,
        events=tuple(
            AcmiEvent(float(rel[k]), text) for k, text in zip(event_fi, event_text, strict=True)
        ),
        objects=objects,
    )


def _next_line(lines: list[str], i: int) -> int:
    """Index of the next line that is neither blank nor a comment."""
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("//")):
        i += 1
    return i


def _join_continued(lines: list[str]) -> tuple[list[str], list[int]]:
    """Join lines ending with a backslash to the next one (a newline in a
    value); return the joined lines and the file line number each starts at."""
    out: list[str] = []
    starts: list[int] = []
    parts: list[str] = []
    for k, line in enumerate(lines):
        if not parts:
            starts.append(k + 1)
        if line.endswith("\\"):
            parts.append(line[:-1])
            continue
        parts.append(line)
        out.append("\n".join(parts))
        parts = []
    if parts:
        out.append("\n".join(parts))
    return out, starts


def _split_escaped(line: str) -> list[str]:
    return [f.replace("\\,", ",") for f in _UNESCAPED_COMMA.split(line)]


def _parse_utc(text: str) -> datetime:
    t = datetime.fromisoformat(text.strip())
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t


def _columns(
    o: _Obj, lines: list[str], frame_lines: np.ndarray, fail: Callable[[int, str], NoReturn]
) -> dict[str, _Column]:
    """Every property of one object as a column in file order.

    Lines with the same number of fields are joined and split once; when every
    field of a column has the same key the column is taken whole, otherwise
    those lines are read one by one.
    """
    parts: dict[str, list[_Column]] = {}
    for key, (ln, fi, values) in o.slow.items():
        parts.setdefault(key, []).append((np.asarray(ln), np.asarray(fi), values))
    if o.rec:
        all_ln = np.asarray(o.rec, dtype=np.intp)
        # Frame of each line: the last time stamp above it (frame 0 before the first).
        all_fi = np.maximum(np.searchsorted(frame_lines, all_ln) - 1, 0)
        raw = list(map(lines.__getitem__, o.rec))
        commas = np.fromiter(map(str.count, raw, repeat(",")), dtype=np.intp, count=len(raw))
        for n in np.unique(commas).tolist():
            if n == 0:
                continue
            sel = np.flatnonzero(commas == n)
            group = raw if len(sel) == len(raw) else [raw[k] for k in sel.tolist()]
            ln, fi = all_ln[sel], all_fi[sel]
            flat = ",".join(group).split(",")
            whole = []
            for j in range(1, n + 1):
                col = flat[j :: n + 1]
                key, sep, _ = col[0].partition("=")
                if not sep or not key:
                    whole = None
                    break
                pairs = "=".join(col).split("=")
                if len(pairs) == 2 * len(col) and pairs[0::2].count(key) == len(col):
                    whole.append((key, pairs[1::2]))  # one "=" in every field
                    continue
                prefix = key + "="
                if not all(map(str.startswith, col, repeat(prefix))):
                    whole = None
                    break
                whole.append((key, list(map(str.removeprefix, col, repeat(prefix)))))
            if whole is not None:
                for key, values in whole:
                    parts.setdefault(key, []).append((ln, fi, values))
                continue
            single: dict[str, tuple[list[int], list[int], list[str]]] = {}
            for k, line in zip(sel.tolist(), group, strict=True):
                for f in line.split(",")[1:]:
                    if not f:
                        continue
                    key, sep, value = f.partition("=")
                    if not sep or not key:
                        fail(all_ln[k], f"bad property {f[:40]!r}; expected Name=value")
                    col = single.setdefault(key, ([], [], []))
                    col[0].append(all_ln[k])
                    col[1].append(all_fi[k])
                    col[2].append(value)
            for key, (c_ln, c_fi, values) in single.items():
                parts.setdefault(key, []).append((np.asarray(c_ln), np.asarray(c_fi), values))

    out: dict[str, _Column] = {}
    for key, chunks in parts.items():
        if len(chunks) == 1:
            out[key] = chunks[0]
            continue
        ln = np.concatenate([c[0] for c in chunks])
        fi = np.concatenate([c[1] for c in chunks])
        values = list(itertools.chain.from_iterable(c[2] for c in chunks))
        order = np.argsort(ln, kind="stable")
        if np.any(np.diff(order) != 1):
            ln, fi = ln[order], fi[order]
            values = [values[k] for k in order.tolist()]
        out[key] = (ln, fi, values)
    return out


def _numbers(
    columns: Mapping[int, Mapping[str, _Column]], fail: Callable[[int, str], NoReturn]
) -> tuple[dict[tuple[int, str], np.ndarray], dict[str, tuple[Kind, str | None]]]:
    """Numeric properties of every object, and the kind of each user channel,
    chosen per property over the whole file."""
    numbers: dict[tuple[int, str], np.ndarray] = {}
    seen: dict[str, list[np.ndarray]] = {}
    for oid, cols in columns.items():
        for key, (ln, _, values) in cols.items():
            if key == "T" or key in TEXT_PROPERTIES:
                continue
            v = _floats(values)
            if v is None:
                if key in REGISTRY_PROPERTIES:
                    k = _first_bad(values)
                    fail(ln[k], f"{key}={values[k]!r} is not a number")
                continue  # a text property
            numbers[(oid, key)] = v
            if key not in REGISTRY_PROPERTIES:
                seen.setdefault(key, []).append(v[np.isfinite(v)])
    kinds: dict[str, tuple[Kind, str | None]] = {}
    for key, arrays in seen.items():
        v = np.concatenate(arrays)
        levels = len(np.unique(v))
        if np.all(v == np.round(v)) and levels <= STEP_MAX_LEVELS:
            kinds[key] = (Kind.STEP, f"step: whole numbers, {levels} levels")
        else:
            kinds[key] = (Kind.LINEAR, None)
    return numbers, kinds


@dataclass(frozen=True)
class _Builder:
    """Turns the columns of one object into an ``AcmiObject``."""

    rel: np.ndarray  # time of each frame, s from the first
    duration: float
    ref_lat: float
    ref_lon: float
    utc: Series | None
    info: LogInfo
    numbers: Mapping[tuple[int, str], np.ndarray]
    kinds: Mapping[str, tuple[Kind, str | None]]
    fail: Callable[[int, str], NoReturn]

    def build(self, o: _Obj, columns: Mapping[str, _Column]) -> AcmiObject:
        end = self.duration if o.removed_fi is None else float(self.rel[o.removed_fi])
        series: dict[str, Series] = {}
        res: dict[str, Resolution] = {}
        text: dict[str, str] = {}
        changes: dict[str, tuple[tuple[float, str], ...]] = {}

        for key, (ln, fi, values) in columns.items():
            t = self.rel[fi]
            if key == "T":
                self._add_transform(series, res, t, self._transform(values, ln), end)
            elif (o.id, key) in self.numbers:
                self._add_number(series, res, key, t, self.numbers[(o.id, key)], end)
            else:
                text[key] = values[0]
                if any(v != values[0] for v in values):
                    changes[key] = _changes(t, values)

        if self.utc is not None:
            series["utc"] = self.utc
            res["utc"] = Resolution("utc", "mapped", self.utc.source)
        res.update(derive(series))
        for name in CHANNELS:
            if name not in res:
                res[name] = Resolution(name, "unmapped", note="not in the ACMI file")

        return AcmiObject(
            id=o.id,
            id_text=o.id_text,
            flight=FlightData(
                self.info if o.removed_fi is None else replace(self.info, duration_s=end),
                series,
                res,
                PROFILE,
            ),
            name=text.pop("Name", None),
            callsign=text.pop("CallSign", None),
            pilot=text.pop("Pilot", None),
            color=text.pop("Color", None),
            type=text.pop("Type", None),
            properties=text,
            text_changes=changes,
            first_seen=float(self.rel[o.first_fi]),
            removed_at=None if o.removed_fi is None else end,
        )

    def _transform(self, values: list[str], ln: np.ndarray) -> np.ndarray:
        """T= values -> (n, 9) rows of (lon, lat, alt, roll, pitch, yaw, u, v,
        heading), empty and missing fields filled from the record before."""
        n = len(values)
        widths = np.fromiter(map(str.count, values, repeat("|")), dtype=np.intp, count=n) + 1
        bad = np.flatnonzero(~np.isin(widths, list(_T_COLUMNS)))
        if len(bad):
            k = int(bad[0])
            self.fail(
                ln[k],
                f"T={values[k]!r} has {widths[k]} fields; expected 3, 5, 6 or 9 "
                "(lon|lat|alt, +u|v, +roll|pitch|yaw, or all of roll|pitch|yaw|u|v|heading)",
            )
        rows = np.full((n, 9), np.nan)
        for width, cols in _T_COLUMNS.items():
            sel = np.flatnonzero(widths == width)
            if not len(sel):
                continue
            chosen = values if len(sel) == n else [values[k] for k in sel.tolist()]
            flat = "|".join(chosen).split("|")
            v = _floats(flat)
            if v is None:
                k = int(sel[_first_bad(flat) // width])
                self.fail(ln[k], f"T={values[k]!r} has a field that is not a number")
            rows[np.ix_(sel, cols)] = v.reshape(-1, width)
        return _fill_forward(rows)

    def _add_transform(
        self,
        series: dict[str, Series],
        res: dict[str, Resolution],
        t: np.ndarray,
        rows: np.ndarray,
        end: float,
    ) -> None:
        t, rows = _last_per_time(t, rows)
        lat = self.ref_lat + rows[:, 1]
        lon = self.ref_lon + rows[:, 0]
        alt = rows[:, 2]
        items: list[tuple[ChannelSpec, np.ndarray, str]] = [
            (CHANNELS["lat"], lat, "acmi T.Latitude + ReferenceLatitude"),
            (CHANNELS["lon"], lon, "acmi T.Longitude + ReferenceLongitude"),
            (CHANNELS["alt.amsl"], alt, "acmi T.Altitude"),
        ]
        attitude = rows[:, 3:6]
        if np.any(np.all(np.isfinite(attitude), axis=1)):
            q = _quat_from_euler(*np.radians(attitude).T)
            items.append((CHANNELS["attitude.q"], q, "acmi T.Roll, T.Pitch, T.Yaw"))
        flat_world = (
            ("user.T.U", "m", Kind.LINEAR, None, rows[:, 6], "Flat-world x (T.U)"),
            ("user.T.V", "m", Kind.LINEAR, None, rows[:, 7], "Flat-world y (T.V)"),
            ("user.T.Heading", "rad", Kind.ANGLE, Wrap.TWO_PI, np.radians(rows[:, 8]), "T.Heading"),
        )
        for name, unit, kind, wrap, value, description in flat_world:
            if np.any(np.isfinite(value)):
                spec = ChannelSpec(name, unit, kind, "user", description, wrap=wrap)
                items.append((spec, value, "acmi " + name.removeprefix("user.")))
        for spec, value, source in items:
            s = _keyframes(spec, t, value, source, end)
            if s is not None:
                series[spec.name] = s
                res[spec.name] = Resolution(spec.name, "mapped", source)

        velocity = _velocity(t, lat, lon, alt)
        if velocity is not None:
            tv, *vel = velocity
            source = "acmi T (position)"
            note = "central differences of position on a local flat-earth projection"
            for name, value in zip(("vel.n", "vel.e", "vel.d"), vel, strict=True):
                s = _keyframes(CHANNELS[name], tv, value, source)
                if s is not None:
                    series[name] = s
                    res[name] = Resolution(name, "derived", source, note=note)

    def _add_number(
        self,
        series: dict[str, Series],
        res: dict[str, Resolution],
        key: str,
        t: np.ndarray,
        v: np.ndarray,
        end: float,
    ) -> None:
        note = None
        if key in REGISTRY_PROPERTIES:
            name, scale = REGISTRY_PROPERTIES[key]
            spec = CHANNELS[name]
            v = v * scale
        else:
            name = f"user.{key}"
            kind, note = self.kinds.get(key, (Kind.LINEAR, None))
            unit = PROPERTY_UNITS.get(key, "-")
            spec = ChannelSpec(name, unit, kind, "user", f"ACMI property {key}")
        source = f"acmi {key}"
        s = _keyframes(spec, t, v, source, end)
        if s is not None:
            series[name] = s
            res[name] = Resolution(name, "mapped", source, note=note)


def _floats(values: list[str]) -> np.ndarray | None:
    """Values as numbers (empty -> NaN), or None when one is not a number."""
    try:
        return np.array(values, dtype=np.float64)
    except ValueError:
        pass
    try:
        return np.array([float(v) if v.strip() else math.nan for v in values], dtype=np.float64)
    except ValueError:
        return None


def _first_bad(values: list[str]) -> int:
    for k, v in enumerate(values):
        if v.strip():
            try:
                float(v)
            except ValueError:
                return k
    return 0


def _changes(t: np.ndarray, values: list[str]) -> tuple[tuple[float, str], ...]:
    out = [(float(t[0]), values[0])]
    for k in range(1, len(values)):
        if values[k] != out[-1][1]:
            out.append((float(t[k]), values[k]))
    return tuple(out)


def _fill_forward(rows: np.ndarray) -> np.ndarray:
    """Replace NaN by the last finite value above it in the same column."""
    idx = np.where(np.isfinite(rows), np.arange(len(rows))[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return rows[idx, np.arange(rows.shape[1])]


def _last_per_time(t: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by time, keeping the last record (in file order) of each time."""
    order = np.argsort(t, kind="stable")
    t = t[order]
    last = np.append(np.diff(t) > 0, True)
    return t[last], rows[order[last]]


def _keyframes(
    spec: ChannelSpec, t: np.ndarray, v: np.ndarray, source: str, end: float | None = None
) -> Series | None:
    """A series that bridges every gap between its samples and, with ``end``,
    holds its last value until then (see the module docstring)."""
    s = Series.build(spec, t, v, source)
    if s is None:
        return None
    t, v = s.t, s.v
    if end is not None and end > t[-1]:
        t = np.append(t, end)
        v = np.concatenate([v, v[-1:]])
    nominal = s.nominal_dt
    if len(t) > 1:
        nominal = max(nominal, float(np.max(np.diff(t))) / GAP_FACTOR * (1.0 + 1e-9))
    return Series(spec, t, v, source, nominal, s.labels)


def _quat_from_euler(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Body-to-earth quaternions [w, x, y, z] from ZYX Euler angles (rad)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.column_stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def _radii(lat_rad, alt):
    """Metres per radian of latitude and of longitude on the WGS 84 ellipsoid
    at latitude ``lat_rad`` and height ``alt`` (scalars or arrays)."""
    w = np.sqrt(1.0 - WGS84_E2 * np.sin(lat_rad) ** 2)
    north = WGS84_A * (1.0 - WGS84_E2) / w**3 + alt
    east = (WGS84_A / w + alt) * np.cos(lat_rad)
    return north, east


def metres_per_degree(lat: float, alt: float = 0.0) -> tuple[float, float]:
    """Metres per degree of latitude and of longitude at ``lat`` (deg), ``alt`` (m)."""
    north, east = _radii(math.radians(lat), alt)
    return float(north) * DEG, float(east) * DEG


def _velocity(t: np.ndarray, lat: np.ndarray, lon: np.ndarray, alt: np.ndarray):
    """NED velocity by central differences of position (one-sided at the ends).

    Each sample's change of latitude and longitude is turned into metres with
    the WGS 84 radii at that sample: the derivative of a flat-earth projection
    tangent at the sample itself, so no common origin is needed.
    """
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt)
    t, lat, lon, alt = t[ok], lat[ok], lon[ok], alt[ok]
    if len(t) < 2:
        return None
    phi = np.radians(lat)
    north, east = _radii(phi, alt)
    vn = np.gradient(phi, t) * north
    ve = np.gradient(np.radians(np.unwrap(lon, period=360.0)), t) * east
    vd = -np.gradient(alt, t)
    return t, vn, ve, vd


def local_ned(
    src: AcmiObject | FlightData,
    origin_lat: float,
    origin_lon: float,
    origin_alt: float = 0.0,
    times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """North, east, down (m) on a flat-earth plane tangent at the origin.

    Positions at ``times`` (default: the times of the ``lat`` samples), NaN
    where the object has no position. Degrees become metres with the WGS 84
    radii at the origin's latitude and the point's own height. Over a few
    kilometres this is good to a few centimetres; ``down`` does not follow
    the curvature of the earth (0.08 m at 1 km).
    """
    flight = src.flight if isinstance(src, AcmiObject) else src
    if not (flight.has("lat") and flight.has("lon")):
        raise ValueError("no position: the flight has no lat and lon channels")
    if times is None:
        times = flight["lat"].t
    s = flight.sample_many(np.asarray(times, dtype=np.float64), ("lat", "lon", "alt.amsl"))
    alt = s["alt.amsl"]
    per_n, per_e = _radii(math.radians(origin_lat), np.where(np.isfinite(alt), alt, origin_alt))
    north = np.radians(s["lat"] - origin_lat) * per_n
    east = np.radians((s["lon"] - origin_lon + 180.0) % 360.0 - 180.0) * per_e
    down = origin_alt - alt
    return north, east, down

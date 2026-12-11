"""Many flights in local metres: the fleet input of the 3D scene (docs/TRACKS.md).

A track file holds the flights of one study (Monte-Carlo runs, training
episodes, a parameter sweep): time, position in metres from a local origin,
attitude, any further channels and per-flight metadata (group, label,
outcome, ...). Three layouts are read, from one file or from a folder of
files:

- **NPZ, one array per quantity** (``wide``): ``t`` (T,) or (N, T); each
  channel (N, T), flights along the first axis; per-flight metadata (N,);
  quaternion ``q`` (N, T, 4). A file whose position arrays are one-dimensional
  is one flight (channels (T,), metadata 0-d).
- **CSV, one row per sample** (``long``): a ``flight`` column (absent: one
  flight), the time, position and attitude columns, further numeric columns
  as channels; text columns, and numeric ones that are constant within every
  flight and named in ``meta``, are metadata.
- **A folder**: every ``*.npz`` and ``*.csv`` in it (each one flight or many,
  ids from the file name when the file has none), plus an optional
  ``flights.csv`` with one row of metadata per flight (column ``flight``).

The names in a file are mapped to the canonical ones (``time``, ``north``,
``east``, ``down`` or ``up``, ``x``/``y``/``z`` with an axes convention,
``qw``..``qz`` or ``q``, ``roll``/``pitch``/``yaw``) by ``columns``, so files
written for other tools are read as they are.

All flights are put on one time grid (the finest sample step among them),
with NaN where a flight has no data. Positions are north-east-down metres;
attitude is a unit quaternion [w, x, y, z] from body FRD to NED. Everything
here is numpy only (no GPU).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AXES = {
    # what x, y, z of a file mean, as (north, east, down) = M @ (x, y, z)
    "ned": np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]),  # x north, y east, z down
    "enu": np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0]]),  # x east, y north, z up
    "nwu": np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]),  # x north, y west, z up
}
POSITION_NAMES = ("north", "east", "down", "up", "x", "y", "z")
ATTITUDE_NAMES = ("q", "qw", "qx", "qy", "qz", "roll", "pitch", "yaw")
CANONICAL = ("time", "flight", *POSITION_NAMES, *ATTITUDE_NAMES)
META_FILE = "flights.csv"
HEADING_MIN_SPEED = 0.5  # m/s: slower than this, a heading from the path is not used


class TrackError(ValueError):
    """A track file cannot be read as the scene asks; the message says what to change."""


@dataclass
class TrackSet:
    """Flights on one time grid.

    ``position`` is (N, T, 3) north-east-down metres from the file's origin;
    ``quat`` (N, T, 4) body FRD to NED, [w, x, y, z], hemisphere-continuous
    along time; ``channels`` (N, T) each; ``meta`` (N,) each (``group``,
    ``label``, ``outcome`` and any other). NaN where a flight has no data.
    """

    t: np.ndarray
    position: np.ndarray
    quat: np.ndarray
    ids: list[str]
    channels: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, np.ndarray] = field(default_factory=dict)
    source: str = ""
    attitude: str = "file"  # where the attitude came from: file, euler, path, level

    @property
    def count(self) -> int:
        return len(self.ids)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    def spans(self) -> np.ndarray:
        """(N, 2) first and last time with a position, per flight."""
        ok = np.isfinite(self.position).all(axis=-1)
        out = np.full((self.count, 2), np.nan)
        for i in range(self.count):
            k = np.flatnonzero(ok[i])
            if len(k):
                out[i] = self.t[k[0]], self.t[k[-1]]
        return out

    def index(self, key: str) -> int:
        try:
            return self.ids.index(key)
        except ValueError:
            raise KeyError(
                f"no flight {key!r}; flights: {', '.join(self.ids[:12])}"
                + (" ..." if self.count > 12 else "")
            ) from None

    def subset(self, rows: list[int] | np.ndarray) -> TrackSet:
        rows = np.asarray(rows, dtype=np.int64)
        return TrackSet(
            self.t, self.position[rows], self.quat[rows], [self.ids[i] for i in rows],
            {k: v[rows] for k, v in self.channels.items()},
            {k: v[rows] for k, v in self.meta.items()}, self.source, self.attitude,
        )  # fmt: skip

    def sample(self, times, rows=None) -> tuple[np.ndarray, np.ndarray]:
        """Positions (n, K, 3) and quaternions (n, K, 4) at ``times`` (K,):
        linear between samples, normalised linear for the attitude; NaN
        outside each flight's data. ``rows`` picks flights (default all)."""
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        pos = self.position if rows is None else self.position[rows]
        q = self.quat if rows is None else self.quat[rows]
        k, w, inside = _weights(self.t, times)
        p = pos[:, k] * (1 - w)[None, :, None] + pos[:, k + 1] * w[None, :, None]
        qq = q[:, k] * (1 - w)[None, :, None] + q[:, k + 1] * w[None, :, None]
        n = np.linalg.norm(qq, axis=-1, keepdims=True)
        qq = qq / np.where(n > 0, n, 1.0)
        p[:, ~inside] = np.nan
        return p, qq

    def channel(self, name: str, times, rows=None) -> np.ndarray:
        """A channel (n, K) at ``times``, linear between samples."""
        if name not in self.channels:
            raise KeyError(name)
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        v = self.channels[name] if rows is None else self.channels[name][rows]
        k, w, inside = _weights(self.t, times)
        out = v[:, k] * (1 - w) + v[:, k + 1] * w
        out[:, ~inside] = np.nan
        return out


def _weights(t: np.ndarray, times: np.ndarray):
    """Index of the sample before each time, the share of the way to the
    next, and whether the time lies on the grid."""
    if len(t) == 1:
        z = np.zeros(len(times), dtype=np.int64)
        return z, np.zeros(len(times)), np.isclose(times, t[0])
    k = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
    w = np.clip((times - t[k]) / (t[k + 1] - t[k]), 0.0, 1.0)
    inside = (times >= t[0] - 1e-9) & (times <= t[-1] + 1e-9)
    return k, w, inside


# --- one flight as read, before the common grid ---------------------------------------


@dataclass
class _Flight:
    id: str
    t: np.ndarray
    values: dict[str, np.ndarray]  # canonical and channel names -> (T,) or (T, 4)
    meta: dict[str, object]


def _canonical(columns: dict[str, str]) -> dict[str, str]:
    """File name -> canonical name, from the scene file's ``columns``
    (canonical -> file name)."""
    bad = [k for k in columns if k not in CANONICAL and k != "time"]
    if bad:
        raise TrackError(
            f"tracks.columns: {', '.join(bad)} is not a canonical name; the canonical names "
            f"are {', '.join(CANONICAL)} (channels keep their file names)"
        )
    return {v: k for k, v in columns.items()}


def _rename(name: str, rename: dict[str, str]) -> str:
    return rename.get(name, "time" if name == "t" and "time" not in rename.values() else name)


def _read_npz(path: Path, rename: dict[str, str], stem_id: bool) -> list[_Flight]:
    with np.load(path, allow_pickle=False) as z:
        data = {_rename(k, rename): np.asarray(z[k]) for k in z.files}
    if "time" not in data:
        raise TrackError(f"{path}: no time array (name it t or time, or map it in tracks.columns)")
    pos = [k for k in POSITION_NAMES if k in data]
    if not pos:
        raise TrackError(
            f"{path}: no position arrays (north/east/down|up or x/y/z, or map the file's names "
            "in tracks.columns)"
        )
    one = data[pos[0]].ndim == 1
    t = data.pop("time").astype(np.float64)
    if one:
        flight_id = str(data.pop("flight")) if "flight" in data else path.stem
        values, meta = {}, {}
        for k, v in data.items():
            if v.ndim == 0:
                meta[k] = v.item()
            elif v.shape[0] == len(t) and (v.ndim == 1 or (k == "q" and v.shape[1:] == (4,))):
                values[k] = v
        return [_Flight(flight_id, t, values, meta)]
    n, length = data[pos[0]].shape
    ids = (
        [str(x) for x in data.pop("flight")]
        if "flight" in data
        else [f"{path.stem}/{i}" if stem_id else str(i) for i in range(n)]
    )
    flights = []
    for i in range(n):
        ti = t[i] if t.ndim == 2 else t
        values, meta = {}, {}
        for k, v in data.items():
            if v.ndim == 1 and v.shape[0] == n:
                meta[k] = v[i].item()
            elif (v.ndim == 2 and v.shape == (n, length)) or (
                k == "q" and v.shape == (n, length, 4)
            ):
                values[k] = v[i]
        flights.append(_Flight(ids[i], ti, values, meta))
    return flights


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        low = text.strip().lower()
        if low in ("true", "false"):
            return 1.0 if low == "true" else 0.0
        if low in ("", "nan"):
            return math.nan
        return None


def _read_csv(path: Path, rename: dict[str, str], meta_names: set[str]) -> list[_Flight]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise TrackError(f"{path}: needs a header row and at least one row of samples")
    header = [_rename(h.strip(), rename) for h in rows[0]]
    if "time" not in header:
        raise TrackError(f"{path}: no time column (t or time, or map it in tracks.columns)")
    body = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols = {h: [r[j] if j < len(r) else "" for r in body] for j, h in enumerate(header)}
    key = cols.pop("flight", None) or [path.stem] * len(body)
    numeric, text = {}, {}
    for h, v in cols.items():
        nums = [_number(x) for x in v]
        if all(x is not None for x in nums):
            numeric[h] = np.array(nums, dtype=np.float64)
        else:
            text[h] = np.array(v, dtype=object)
    flights = []
    keys = np.array(key, dtype=object)
    for fid in dict.fromkeys(key):
        m = keys == fid
        t = numeric["time"][m]
        order = np.argsort(t, kind="stable")
        values = {h: v[m][order] for h, v in numeric.items() if h != "time"}
        meta = {}
        for h, v in text.items():
            meta[h] = str(v[m][0])
        for h in list(values):
            if h in meta_names:
                meta[h] = float(values.pop(h)[0])
        flights.append(_Flight(str(fid), t[order], values, meta))
    return flights


def _read_meta_table(path: Path) -> dict[str, dict[str, object]]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "flight" not in rows[0]:
        raise TrackError(f"{path}: needs a header with a 'flight' column and one row per flight")
    out = {}
    for r in rows:
        fid = r.pop("flight")
        out[fid] = {k: (_number(v) if _number(v) is not None else v) for k, v in r.items()}
    return out


def read_flights(
    path: str | Path, columns: dict[str, str] | None = None, meta: list[str] | None = None
) -> list[_Flight]:
    """The flights of a file or a folder, as read (each on its own times)."""
    path = Path(path)
    rename = _canonical(columns or {})
    meta_names = set(meta or [])
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".npz", ".csv"))
        table = None
        flights: list[_Flight] = []
        for p in files:
            if p.name == META_FILE:
                table = _read_meta_table(p)
            elif p.suffix.lower() == ".npz":
                flights += _read_npz(p, rename, stem_id=True)
            else:
                flights += _read_csv(p, rename, meta_names)
        if not flights:
            raise TrackError(f"{path}: no .npz or .csv track files in the folder")
        if table is not None:
            for fl in flights:
                fl.meta.update(table.get(fl.id, {}))
        return flights
    if not path.is_file():
        raise TrackError(f"track file not found: {path}")
    if path.suffix.lower() == ".npz":
        return _read_npz(path, rename, stem_id=False)
    if path.suffix.lower() == ".csv":
        return _read_csv(path, rename, meta_names)
    raise TrackError(f"{path}: track files are .npz or .csv (or a folder of them)")


# --- onto one grid ---------------------------------------------------------------------


def _grid(flights: list[_Flight]) -> np.ndarray:
    times = [fl.t for fl in flights]
    if all(len(t) == len(times[0]) and np.array_equal(t, times[0]) for t in times):
        return times[0].astype(np.float64)
    steps = [np.median(np.diff(t)) for t in times if len(t) > 1]
    step = float(min(steps)) if steps else 1.0
    lo = min(float(t[0]) for t in times)
    hi = max(float(t[-1]) for t in times)
    n = math.floor((hi - lo) / step + 1e-6) + 1
    return lo + step * np.arange(n)


def _on_grid(t: np.ndarray, own_t: np.ndarray, v: np.ndarray) -> np.ndarray:
    if len(own_t) == len(t) and np.array_equal(own_t, t):
        return v.astype(np.float64)
    if len(own_t) == 1:
        out = np.full(len(t), np.nan)
        out[np.isclose(t, own_t[0])] = v[0]
        return out
    out = np.interp(t, own_t, v.astype(np.float64))
    out[(t < own_t[0] - 1e-9) | (t > own_t[-1] + 1e-9)] = np.nan
    return out


def euler_to_quat(roll, pitch, yaw) -> np.ndarray:
    """Quaternions [w, x, y, z] (..., 4), body FRD to NED, from aerospace
    angles (yaw, then pitch, then roll), radians."""
    cr, sr = np.cos(np.asarray(roll) / 2), np.sin(np.asarray(roll) / 2)
    cp, sp = np.cos(np.asarray(pitch) / 2), np.sin(np.asarray(pitch) / 2)
    cy, sy = np.cos(np.asarray(yaw) / 2), np.sin(np.asarray(yaw) / 2)
    return np.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        axis=-1,
    )


def continuous(q: np.ndarray) -> np.ndarray:
    """Quaternions (..., T, 4) with signs flipped so each is in the same
    hemisphere as the one before, so linear blends take the short way."""
    q = np.array(q, dtype=np.float64)
    if q.shape[-2] < 2:
        return q
    dot = np.sum(q[..., 1:, :] * q[..., :-1, :], axis=-1)
    flip = np.where(np.isfinite(dot) & (dot < 0), -1.0, 1.0)
    sign = np.concatenate([np.ones((*q.shape[:-2], 1)), np.cumprod(flip, axis=-1)], axis=-1)
    return q * sign[..., None]


def load_tracks(
    path: str | Path,
    columns: dict[str, str] | None = None,
    axes: str = "ned",
    angles: str = "rad",
    meta: list[str] | None = None,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> TrackSet:
    """Read a track file or folder onto one time grid (see the module help).

    ``axes`` says what x, y, z mean (``AXES``); ``angles`` is the unit of
    roll, pitch and yaw (``rad`` or ``deg``); ``meta`` names numeric CSV
    columns to read as per-flight metadata; ``origin`` (north, east, up
    metres) is subtracted from every position.
    """
    if axes not in AXES:
        raise TrackError(f"tracks.axes: {axes!r} is not one of {', '.join(AXES)}")
    if angles not in ("rad", "deg"):
        raise TrackError(f"tracks.angles: {angles!r} must be rad or deg")
    flights = read_flights(path, columns, meta)
    ids = [fl.id for fl in flights]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise TrackError(f"{path}: flight ids are not unique: {', '.join(dup[:8])}")
    t = _grid(flights)
    n, length = len(flights), len(t)
    pos = np.full((n, length, 3), np.nan)
    quat = np.full((n, length, 4), np.nan)
    channels: dict[str, np.ndarray] = {}
    how = "file"
    unit = 1.0 if angles == "rad" else math.pi / 180.0
    for i, fl in enumerate(flights):
        v = {k: _on_grid(t, fl.t, x) for k, x in fl.values.items() if x.ndim == 1}
        if any(k in v for k in ("north", "east", "down", "up")):
            ned = np.stack(
                [
                    v.get("north", np.zeros(length)),
                    v.get("east", np.zeros(length)),
                    v["down"] if "down" in v else -v.get("up", np.zeros(length)),
                ],
                axis=-1,
            )
        elif any(k in v for k in ("x", "y", "z")):
            xyz = np.stack([v.get(k, np.zeros(length)) for k in ("x", "y", "z")], axis=-1)
            ned = xyz @ AXES[axes].T
        else:
            raise TrackError(f"flight {fl.id}: no position (north/east/down|up or x/y/z)")
        known = np.isfinite(v.get("north", v.get("x", ned[:, 0])))
        ned[~known] = np.nan
        pos[i] = ned - np.array([origin[0], origin[1], -origin[2]])
        if "q" in fl.values and fl.values["q"].ndim == 2:
            q = np.stack([_on_grid(t, fl.t, fl.values["q"][:, j]) for j in range(4)], axis=-1)
        elif all(k in v for k in ("qw", "qx", "qy", "qz")):
            q = np.stack([v[k] for k in ("qw", "qx", "qy", "qz")], axis=-1)
        elif any(k in v for k in ("roll", "pitch", "yaw")):
            yaw = v["yaw"] * unit if "yaw" in v else _path_heading(t, pos[i])
            if "yaw" not in v:
                how = "euler, heading from the path"
            elif how == "file":
                how = "euler"
            q = euler_to_quat(v.get("roll", 0.0) * unit, v.get("pitch", 0.0) * unit, yaw)
        else:
            q = euler_to_quat(0.0, 0.0, _path_heading(t, pos[i]))
            how = "level, heading from the path"
        quat[i] = q
        for k, x in v.items():
            if k in CANONICAL:
                continue
            channels.setdefault(k, np.full((n, length), np.nan))[i] = x
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = continuous(quat / np.where(norm > 0, norm, 1.0))
    meta_out: dict[str, np.ndarray] = {}
    names = dict.fromkeys(k for fl in flights for k in fl.meta)
    for k in names:
        vals = [fl.meta.get(k) for fl in flights]
        if all(isinstance(x, (int, float, bool, np.number)) or x is None for x in vals):
            meta_out[k] = np.array([np.nan if x is None else float(x) for x in vals])
        else:
            meta_out[k] = np.array(["" if x is None else str(x) for x in vals], dtype=object)
    return TrackSet(t, pos, quat, ids, channels, meta_out, str(path), how)


def _path_heading(t: np.ndarray, ned: np.ndarray) -> np.ndarray:
    """Heading (rad) along the horizontal path; north where the aircraft
    hardly moves, held over gaps."""
    if len(t) < 2:
        return np.zeros(len(t))
    v = np.gradient(ned[:, :2], t, axis=0)
    speed = np.hypot(v[:, 0], v[:, 1])
    psi = np.arctan2(v[:, 1], v[:, 0])
    ok = np.isfinite(psi) & (speed > HEADING_MIN_SPEED)
    if not ok.any():
        return np.zeros(len(t))
    idx = np.where(ok, np.arange(len(t)), -1)
    idx = np.maximum.accumulate(idx)
    first = np.flatnonzero(ok)[0]
    idx[idx < 0] = first
    return np.unwrap(psi[idx])


# --- placing flights side by side ---------------------------------------------------------


def slots(tracks: TrackSet, order: str, seed: int = 0) -> np.ndarray:
    """The place of each flight in a grid or lane, (N,) ints: by file order,
    shuffled (``shuffle``) or sorted by a metadata field."""
    n = tracks.count
    if order == "file":
        return np.arange(n)
    if order == "shuffle":
        perm = np.random.default_rng(seed).permutation(n)
        out = np.empty(n, dtype=np.int64)
        out[perm] = np.arange(n)
        return out
    if order not in tracks.meta:
        raise TrackError(
            f"tracks.layout.order: {order!r} is not file, shuffle or a metadata field "
            f"({', '.join(tracks.meta) or 'none'})"
        )
    rank = np.argsort(tracks.meta[order], kind="stable")
    out = np.empty(n, dtype=np.int64)
    out[rank] = np.arange(n)
    return out


def lane_index(tracks: TrackSet, field_name: str, lanes: list | None = None) -> np.ndarray:
    """Lane of each flight, (N,), from a metadata field: in the order of
    ``lanes`` when given, else in sorted order of the field's values."""
    if field_name not in tracks.meta:
        raise TrackError(
            f"tracks.layout.lane_by: no metadata field {field_name!r} "
            f"({', '.join(tracks.meta) or 'none'})"
        )
    values = tracks.meta[field_name]
    keys = [str(x) if values.dtype == object else float(x) for x in values]
    if lanes is None:
        order = sorted(set(keys), key=lambda x: (isinstance(x, str), x))
    else:
        order = [str(x) if values.dtype == object else float(x) for x in lanes]
        missing = sorted({str(k) for k in keys if k not in order})
        if missing:
            raise TrackError(f"tracks.layout.lanes: values {', '.join(missing)} have no lane")
    return np.array([order.index(k) for k in keys], dtype=np.int64)


def grid_offsets(
    tracks: TrackSet,
    mode: str,
    columns: int,
    spacing: tuple[float, float],
    order: str = "file",
    lane_by: str | None = None,
    lanes: list | None = None,
    seed: int = 0,
) -> np.ndarray:
    """(N, 3) NED offsets that place flights side by side.

    ``grid``: rows of ``columns`` across the flight direction (north),
    ``spacing`` = (between rows, along north; between columns, along east),
    the first row in front, centred east-west. ``lanes``: one column per
    value of ``lane_by``, from west to east in lane order, the flights of a
    lane one behind the other.
    """
    n = tracks.count
    out = np.zeros((n, 3))
    if mode == "none":
        return out
    dn, de = spacing
    if mode == "grid":
        k = slots(tracks, order, seed)
        cols = max(1, min(columns, n))
        out[:, 0] = -(k // cols) * dn
        out[:, 1] = ((k % cols) - (cols - 1) / 2) * de
        return out
    if mode == "lanes":
        if lane_by is None:
            raise TrackError("tracks.layout: mode lanes needs lane_by (a metadata field)")
        lane = lane_index(tracks, lane_by, lanes)
        k = slots(tracks, order, seed)
        count = int(lane.max()) + 1
        for j in range(count):
            m = np.flatnonzero(lane == j)
            rank = np.argsort(k[m], kind="stable")
            out[m[rank], 0] = -np.arange(len(m)) * dn
            out[m, 1] = (j - (count - 1) / 2) * de
        return out
    raise TrackError(f"tracks.layout.mode: {mode!r} must be none, grid or lanes")


def moving_frame(tracks: TrackSet, speed_field: str) -> np.ndarray:
    """(N, T, 3) NED shifts that show each flight in a frame moving north
    at its own speed (a metadata field, m/s) plus the median of all: the
    flights keep their places side by side while each shows only its
    deviation from its own speed."""
    if speed_field not in tracks.meta:
        raise TrackError(
            f"tracks.layout.frame_speed: no metadata field {speed_field!r} "
            f"({', '.join(tracks.meta) or 'none'})"
        )
    v = tracks.meta[speed_field].astype(np.float64)
    ref = float(np.nanmedian(v))
    dt = tracks.t - tracks.t[0]
    out = np.zeros((tracks.count, len(tracks.t), 3))
    out[:, :, 0] = (ref - v)[:, None] * dt[None, :]
    return out

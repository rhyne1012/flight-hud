"""Where the scene is seen from: camera modes, shots and the blends between them.

A camera mode turns the aircraft tracks into a ``View`` for one flight time:
the eye point, the point looked at and the picture's up direction, all in NED
metres from the scene's origin on the ground, and the vertical field of
view. Modes are pydantic models registered by name (``@register``), so a
scene file's ``[[shot]]`` names one and gives its options, and
``flight-replay scene cameras`` lists them with the comment after each option.

Rendering is offline, so a mode may look ahead in time. ``fit``, ``chase``,
``fixed`` and ``top`` smooth what they follow with a zero-phase low-pass: a
Hann-weighted mean over a window centred on the frame's time (``smooth``
seconds long). A distance or field of view that must keep aircraft in frame
is first replaced by its maximum over half a window, then smoothed, so the
result is never less than what the frame needs. Every view is a function of
the time alone: a single frame shows exactly what the clip shows then.

A ``Director`` holds the shots: each runs from its ``start`` to the next
one's, and may blend from the previous shot for ``blend`` seconds (see
``blend_views``). A blend keeps the aircraft of both shots in view unless
told not to (``keep_in_view``).
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NORTH = np.array([1.0, 0.0, 0.0])
EAST = np.array([0.0, 1.0, 0.0])
UP = np.array([0.0, 0.0, -1.0])  # NED: up is -down
GROUND_CLEARANCE_M = 1.0  # the eye stays at least this high above the ground
SMOOTH_STEP_S = 1.0 / 30.0  # longest step between the samples of a smoothing window
TRACK_DT_S = 0.1  # half the time over which a track is measured from positions


# --- views -------------------------------------------------------------------


@dataclass(frozen=True)
class View:
    """What the camera sees at one time.

    ``eye`` and ``target`` are NED metres from the scene's origin (on the
    ground, so the ground is at down = 0). ``up`` is the direction that
    points to the top of the picture; it need not be at right angles to the
    line of sight, only not along it. ``fov`` is the vertical field of view
    in degrees.
    """

    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov: float

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit vectors (forward, right, up) of the picture, at right angles."""
        return _basis(self.target - self.eye, self.up)

    def project(self, points: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        """Points (N, 3) NED -> (N, 2) normalised picture coordinates and (N,)
        depth along the line of sight. x runs -1 (left edge) to 1 (right edge),
        y -1 (bottom) to 1 (top); ``aspect`` is width / height."""
        f, r, u = self.basis()
        q = np.atleast_2d(np.asarray(points, dtype=np.float64)) - self.eye
        z = q @ f
        ty = math.tan(math.radians(self.fov) / 2)
        xy = np.stack([(q @ r) / (z * ty * aspect), (q @ u) / (z * ty)], axis=-1)
        return xy, z

    def pixels(self, points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Points (N, 3) NED -> (N, 2) pixel column and row in a frame of ``size``."""
        w, h = size
        xy, _ = self.project(points, w / h)
        return np.stack([(xy[:, 0] + 1) / 2 * w, (1 - xy[:, 1]) / 2 * h], axis=-1)

    @property
    def finite(self) -> bool:
        return bool(
            np.isfinite(self.eye).all() and np.isfinite(self.target).all() and np.isfinite(self.fov)
        )


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def _basis(forward: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward, right and up of a camera looking along ``forward``.

    When ``up`` is (nearly) along the line of sight, north is used instead,
    and east if the camera looks north: the picture then turns quickly, as a
    head does when something passes straight overhead.
    """
    f = _unit(np.asarray(forward, dtype=np.float64))
    for candidate in (np.asarray(up, dtype=np.float64), NORTH, EAST):
        r = np.cross(f, candidate)
        n = np.linalg.norm(r)
        if n > 1e-6:
            r = r / n
            return f, r, np.cross(r, f)
    raise ValueError("the camera has no line of sight (eye and target are the same point)")


def _basis_many(forward: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``_basis`` for many lines of sight at once: forward (N, 3), up (3,) or
    (N, 3) -> forward, right and up (N, 3) each, with the same fallbacks."""
    f = _unit(np.asarray(forward, dtype=np.float64))
    up = np.broadcast_to(np.asarray(up, dtype=np.float64), f.shape)
    r = np.cross(f, up)
    for candidate in (NORTH, EAST):
        weak = np.linalg.norm(r, axis=-1) <= 1e-6
        if not weak.any():
            break
        r = np.where(weak[:, None], np.cross(f, candidate), r)
    r = _unit(r)
    return f, r, np.cross(r, f)


def _tans(
    eye: np.ndarray,
    f: np.ndarray,
    r: np.ndarray,
    u: np.ndarray,
    points: np.ndarray,
    radius: np.ndarray,
    aspect: float,
) -> np.ndarray:
    """tan(vertical fov / 2) each sphere needs to be inside the frame (no
    margin): eye (N, 3) or (3,), basis (N, 3) each, ``points`` (A, N, 3) with
    ``radius`` (A,) -> (A, N). Infinite when a sphere is not in front of the
    camera, NaN where it has no position.

    In the plane of the line of sight and one picture axis, a sphere is
    inside the edge plane at angle a when a >= its centre's angle plus
    asin(radius / its distance within that plane).
    """
    q = np.asarray(points, dtype=np.float64) - eye
    z = np.einsum("anj,nj->an", q, f)
    x = np.abs(np.einsum("anj,nj->an", q, r))
    y = np.abs(np.einsum("anj,nj->an", q, u))
    rad = np.asarray(radius, dtype=np.float64)[:, None]
    with np.errstate(invalid="ignore"):
        ax = np.arctan2(x, z) + np.arcsin(np.clip(rad / np.maximum(np.hypot(x, z), 1e-9), 0, 1))
        ay = np.arctan2(y, z) + np.arcsin(np.clip(rad / np.maximum(np.hypot(y, z), 1e-9), 0, 1))
        tx = np.where(ax < np.pi / 2, np.tan(np.minimum(ax, np.pi / 2 - 1e-9)), np.inf) / aspect
        ty = np.where(ay < np.pi / 2, np.tan(np.minimum(ay, np.pi / 2 - 1e-9)), np.inf)
    need = np.maximum(tx, ty)
    return np.where(np.isfinite(q).all(axis=-1), need, np.nan)


def direction(bearing_deg: float | np.ndarray, elevation_deg: float) -> np.ndarray:
    """Unit vector NED towards ``bearing`` (degrees from north, clockwise) and
    ``elevation`` (degrees above the horizontal)."""
    b = np.radians(bearing_deg)
    e = math.radians(elevation_deg)
    b = np.asarray(b, dtype=np.float64)
    return np.stack(
        [math.cos(e) * np.cos(b), math.cos(e) * np.sin(b), np.full_like(b, -math.sin(e))], axis=-1
    )


def above_ground(eye: np.ndarray) -> np.ndarray:
    eye = np.array(eye, dtype=np.float64)
    eye[2] = min(eye[2], -GROUND_CLEARANCE_M)
    return eye


# --- what the camera follows ---------------------------------------------------


@dataclass(frozen=True)
class Subject:
    """One aircraft as a camera sees it.

    ``pose`` maps times (N,) to NED positions (N, 3) and body-to-earth
    rotations (N, 3, 3); NaN where there is no data. ``radius`` is the
    distance from the position to the farthest point of the drawn model,
    metres (display scale included). Between ``span`` (first and last time
    with a position) the aircraft is where its data says; outside it, the
    camera holds the first or last position.
    """

    key: str
    pose: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
    radius: float = 1.0
    span: tuple[float, float] = (-math.inf, math.inf)


class Tracks:
    """The aircraft a camera can look at, and the frame's shape.

    ``default`` are the indices a shot means when it names no aircraft
    (default: all); a fleet scene leaves out its reference paths, which a
    shot can still name.
    """

    def __init__(
        self, subjects: Sequence[Subject], aspect: float, default: Sequence[int] | None = None
    ) -> None:
        if not subjects:
            raise ValueError("the scene has no aircraft")
        self.subjects = tuple(subjects)
        self.aspect = float(aspect)
        self.radius = np.array([s.radius for s in self.subjects])
        self.default = list(range(len(self.subjects))) if default is None else list(default)

    @property
    def keys(self) -> list[str]:
        return [s.key for s in self.subjects]

    def index(self, key: str | None) -> int:
        """Index of the aircraft ``key`` (None: the first)."""
        if key is None:
            return 0
        keys = self.keys
        if key not in keys:
            raise KeyError(f"no aircraft {key!r} in the scene; aircraft: {', '.join(keys)}")
        return keys.index(key)

    def select(self, keys: Sequence[str] | None) -> list[int]:
        """Indices of the aircraft ``keys`` (None: the default ones, normally all)."""
        if keys is None:
            return list(self.default)
        return [self.index(k) for k in keys]

    def poses(self, i: int, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.subjects[i]
        t = np.clip(np.asarray(times, dtype=np.float64), *s.span)
        ned, rot = s.pose(t)
        return np.asarray(ned, dtype=np.float64), np.asarray(rot, dtype=np.float64)

    def positions(self, indices: Sequence[int], times: np.ndarray) -> np.ndarray:
        """Positions (len(indices), N, 3) NED."""
        return np.stack([self.poses(i, times)[0] for i in indices])

    def headings(self, i: int, times: np.ndarray, reference: str = "heading") -> np.ndarray:
        """Horizontal unit vectors (N, 3): where the nose points (``heading``)
        or where the aircraft goes (``track``). Where the nose points straight
        up or down, or the aircraft hardly moves, the other one is used."""
        times = np.asarray(times, dtype=np.float64)
        _, rot = self.poses(i, times)
        nose = rot[:, :, 0] * np.array([1.0, 1.0, 0.0])
        if reference == "track":
            ahead = self.positions([i], times + TRACK_DT_S)[0]
            behind = self.positions([i], times - TRACK_DT_S)[0]
            track = (ahead - behind) * np.array([1.0, 1.0, 0.0])
            moving = np.linalg.norm(track, axis=-1) > 0.2 * TRACK_DT_S  # 0.1 m/s
            nose = np.where(moving[:, None], track, nose)
        flat = np.linalg.norm(nose, axis=-1) < 1e-3
        return _unit(np.where(flat[:, None], NORTH, np.nan_to_num(nose)))


# --- smoothing ---------------------------------------------------------------


def window(t: float, seconds: float, reach: int = 1) -> tuple[np.ndarray, int]:
    """Sample times around ``t`` for a window ``seconds`` long, and its half
    width in samples ``n``. ``reach`` extends the samples to ``reach`` half
    windows on each side, for smoothing what was already filtered."""
    if seconds <= 0:
        return np.array([t], dtype=np.float64), 0
    n = max(1, math.ceil(seconds / 2 / SMOOTH_STEP_S))
    step = seconds / 2 / n
    return t + step * np.arange(-reach * n, reach * n + 1), n


def _hann(n: int) -> np.ndarray:
    k = np.arange(-n, n + 1)
    return 0.5 + 0.5 * np.cos(np.pi * k / (n + 1))


def lowpass(values: np.ndarray, n: int) -> np.ndarray:
    """Hann-weighted mean of every 2n + 1 consecutive rows (a valid convolution:
    len(values) - 2n rows). Non-finite rows are left out of each mean, so
    the result stays within the values of its window."""
    values = np.asarray(values, dtype=np.float64)
    if n == 0:
        return values.copy()
    w = _hann(n)
    shape = values.shape[1:]
    flat = values.reshape(len(values), -1)
    windows = np.lib.stride_tricks.sliding_window_view(flat, 2 * n + 1, axis=0)  # (M, C, 2n+1)
    ok = np.isfinite(windows)
    weights = np.where(ok, w, 0.0)
    total = weights.sum(axis=-1)
    mean = (np.where(ok, windows, 0.0) * weights).sum(axis=-1) / np.where(total > 0, total, 1.0)
    mean[total == 0] = np.nan
    return mean.reshape(len(mean), *shape)


def running_max(values: np.ndarray, n: int) -> np.ndarray:
    """Largest of every 2n + 1 consecutive values, (M,) -> (M - 2n,); NaN ignored."""
    values = np.asarray(values, dtype=np.float64)
    if n == 0:
        return values.copy()
    windows = np.lib.stride_tricks.sliding_window_view(values, 2 * n + 1)
    finite = np.isfinite(windows).any(axis=-1)
    out = np.full(len(windows), np.nan)
    out[finite] = np.nanmax(windows[finite], axis=-1)
    return out


def smooth_upper(values: np.ndarray, n: int) -> np.ndarray:
    """Smoothed and never below the values: the low-pass of the running
    maximum. (M,) -> (M - 4n,): every output is at least the value at its
    own time."""
    return lowpass(running_max(values, n), n)


# --- camera modes ------------------------------------------------------------

CAMERAS: dict[str, type[CameraMode]] = {}


def register(cls: type[CameraMode]) -> type[CameraMode]:
    if not cls.name or cls.name in CAMERAS:
        raise ValueError(f"camera mode name {cls.name!r} is empty or already taken")
    CAMERAS[cls.name] = cls
    return cls


def _key(v):
    """ACMI ids may be written as numbers in TOML: 101 -> "101"."""
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, list):
        return [_key(x) for x in v]
    return v


class CameraMode(BaseModel):
    """A way of placing the camera. Subclasses set ``name``, declare their
    options with a comment after each, and implement ``view``."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, populate_by_name=True, allow_inf_nan=False
    )

    name: ClassVar[str] = ""

    def view(self, t: float, tracks: Tracks) -> View:
        raise NotImplementedError

    def view_at(self, t: float, video: float, tracks: Tracks) -> View:
        """The view at flight time ``t`` and video time ``video`` (seconds;
        ``Director`` gives pace over ``[output] speed``, ``scene/tempo.py``).
        Only what runs on video time (a circling camera) reads it; at speed 1
        without tempo the two are equal."""
        return self.view(t, tracks)

    def _or_held(self, t: float, tracks: Tracks, view: View) -> View:
        """``view``, or when it is not finite (none of the aircraft the shot
        frames has a position at ``t``, as when a fleet's aircraft are not
        drawn) this mode's view at the nearest time when one has; a still
        view of the origin when none ever has."""
        if view.finite:
            return view
        near = _nearest_time(tracks, self.framed(tracks), t)
        if near is not None and near != t:
            held = self.view(near, tracks)
            if held.finite:
                return held
        fov = float(getattr(self, "fov", 40.0))
        return View(np.array([-30.0, 0.0, -10.0]), np.array([0.0, 0.0, -10.0]), UP, fov)

    def framed(self, tracks: Tracks) -> list[int]:
        """Indices of the aircraft this shot is meant to show: the one it
        looks at, or the group it keeps in frame. Blends keep these in view
        and ``scene check`` warns when one leaves the frame."""
        target = getattr(self, "target", None)
        return [tracks.index(target)]

    def aircraft_keys(self) -> list[str]:
        """The aircraft this shot refers to by id, for checking a scene file."""
        keys = []
        for field in ("target", "aircraft"):
            v = getattr(self, field, None)
            keys += [v] if isinstance(v, str) else list(v or [])
        return keys

    @field_validator("*", mode="before")
    @classmethod
    def _ids_as_text(cls, v, info):
        return _key(v) if info.field_name in ("target", "aircraft") else v

    @field_validator("aircraft", mode="after", check_fields=False)
    @classmethod
    def _some_aircraft(cls, v):
        if v is not None and not v:
            raise ValueError("give one or more ACMI ids, or leave aircraft out for all of them")
        return v


@register
class Orbit(CameraMode):
    """Looks at one aircraft from a fixed bearing, height angle and distance.

    The bearing is fixed to north, not to the aircraft's heading, so the
    aircraft turns in the picture; ``turn_rate`` makes the camera circle.
    """

    name: ClassVar[str] = "orbit"

    target: str | None = None  # ACMI id of the aircraft looked at (default: the first)
    range_m: float = Field(30.0, gt=0, alias="range")  # distance from the aircraft, metres
    bearing: float = 200.0  # where the camera stands, seen from the aircraft: degrees from north
    elevation: float = Field(20.0, ge=-89, le=89.9)  # height angle above the aircraft, degrees
    turn_rate: float = 0.0  # circling, degrees per second (+: clockwise from above)
    turn_clock: Literal["video", "flight"] = Field(
        "video",
        description="what turn_rate counts seconds of: video (keeps turning at its pace through "
        "slow motion and holds) or flight (slows and stops with the flight)",
    )
    fov: float = Field(40.0, ge=1, le=150)  # vertical field of view, degrees

    def view(self, t: float, tracks: Tracks) -> View:
        return self.view_at(t, t, tracks)

    def view_at(self, t: float, video: float, tracks: Tracks) -> View:
        target = tracks.positions([tracks.index(self.target)], np.array([t]))[0, 0]
        turned = self.turn_rate * (video if self.turn_clock == "video" else t)
        offset = self.range_m * direction(self.bearing + turned, self.elevation)
        return self._or_held(t, tracks, View(above_ground(target + offset), target, UP, self.fov))


class _Framing(CameraMode):
    """Options of the modes that keep a group of aircraft in frame."""

    aircraft: list[str] | None = None  # ACMI ids of the aircraft kept in frame (default: all)
    margin: float = Field(0.25, ge=0, lt=1)  # share of the frame's width and height kept free
    min_range: float = Field(5.0, gt=0)  # nearest the camera comes to their centre, metres
    max_range: float = Field(20000.0, gt=0)  # farthest it goes (they may leave the frame then)
    smooth: float = Field(1.5, ge=0, le=20)  # smoothing window, seconds (0: follow every jolt)
    fov: float = Field(40.0, ge=1, le=150)  # vertical field of view, degrees
    share: float = Field(
        1.0,
        gt=0,
        le=1,
        description=(
            "share of the aircraft kept in frame: below 1 the distance is the one this share "
            "needs (a percentile), so a few far-off aircraft do not zoom everything out"
        ),
    )
    centre: Literal["box", "median", "mean"] = Field(
        "box",
        description=(
            "point looked at: middle of the bounding box, or the median or mean position "
            "(median: robust when a few aircraft fly off)"
        ),
    )

    @model_validator(mode="after")
    def _ranges(self):
        if self.min_range > self.max_range:
            raise ValueError("min_range must not be larger than max_range")
        return self

    def framed(self, tracks: Tracks) -> list[int]:
        return tracks.select(self.aircraft)

    def _centres(self, tracks: Tracks, idx: list[int], times: np.ndarray) -> np.ndarray:
        """The point looked at at each time (N, 3): see ``centre``."""
        return group_centre(tracks.positions(idx, times), self.centre)

    def _framed(
        self, t: float, tracks: Tracks, away: Callable, up_of: Callable
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Smoothed centre, distance and picture-up at ``t`` for a camera that
        stands in direction ``away(times)`` (unit, from the centre) with the
        picture's up ``up_of(times)``."""
        idx = tracks.select(self.aircraft)
        times, n = window(t, self.smooth, reach=3)
        centre = lowpass(self._centres(tracks, idx, times), n)  # at the middle 4n + 1 times
        mid = times[n : len(times) - n]
        u, up = away(mid), up_of(mid)
        need = fit_distance(
            tracks.positions(idx, mid), centre, tracks.radius[idx], u, up,
            self.margin, self.fov, tracks.aspect, self.share,
        )  # fmt: skip
        dist = smooth_upper(need, n)[0]
        dist = float(np.clip(dist, self.min_range, self.max_range))
        k = 2 * n  # the sample at t
        return centre[k], dist, (u[k] if u.ndim > 1 else u), (up[k] if up.ndim > 1 else up)


def fit_distance(
    points: np.ndarray,
    centre: np.ndarray,
    radius: np.ndarray,
    away: np.ndarray,
    up: np.ndarray,
    margin: float,
    fov: float,
    aspect: float,
    share: float = 1.0,
) -> np.ndarray:
    """Distance from ``centre`` at which a camera standing in direction
    ``away`` and looking at the centre sees every sphere (``points`` (A, N, 3)
    with ``radius`` (A,)) inside the frame less ``margin``. ``away`` and
    ``up`` are (3,) or one per time (N, 3); the result is (N,). With
    ``share`` below 1, the distance that shows that share of the spheres
    (the others may be outside).

    A sphere fits between the edge planes of the frame when its centre is at
    least its radius inside each; with the edge at angle a from the axis and
    the point at depth z and off the axis by x, that is
    z >= |x| / tan a + r / sin a. Moving the camera back along the axis only
    adds depth, so any larger distance keeps them in frame too.
    """
    away = np.broadcast_to(away, centre.shape)
    f = -away
    r = _unit(np.cross(f, np.broadcast_to(up, centre.shape)))
    u = np.cross(r, f)
    ty = (1 - margin) * math.tan(math.radians(fov) / 2)
    tx = aspect * ty
    q = points - centre[None]
    along = np.einsum("anj,nj->an", q, away)
    x = np.abs(np.einsum("anj,nj->an", q, r))
    y = np.abs(np.einsum("anj,nj->an", q, u))
    rad = np.asarray(radius, dtype=np.float64)[:, None]
    dx = along + x / tx + rad * math.sqrt(1 + 1 / tx**2)
    dy = along + y / ty + rad * math.sqrt(1 + 1 / ty**2)
    need = np.maximum(dx, dy)
    finite = np.isfinite(need).any(axis=0)
    out = np.full(need.shape[1], np.nan)
    if share >= 1.0:
        out[finite] = np.nanmax(need[:, finite], axis=0)
    else:
        out[finite] = np.nanquantile(need[:, finite], share, axis=0, method="higher")
    return out


def group_centre(points: np.ndarray, how: str = "box") -> np.ndarray:
    """Centre (N, 3) of positions (A, N, 3), aircraft without a position
    left out: middle of the bounding box, median or mean."""
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if how == "median":
                return np.nanmedian(points, axis=0)
            if how == "mean":
                return np.nanmean(points, axis=0)
            return (np.nanmin(points, axis=0) + np.nanmax(points, axis=0)) / 2


@register
class Fit(_Framing):
    """Keeps the chosen aircraft in frame, seen from a fixed bearing and height angle.

    The camera looks at the centre of their bounding box and moves in or out
    so that all of them, padded by their drawn size, stay inside the frame
    less the margin. Centre and distance are smoothed over ``smooth``
    seconds, looking ahead as well as back, so the picture does not pump.
    """

    name: ClassVar[str] = "fit"

    bearing: float = 200.0  # where the camera stands, seen from the centre: degrees from north
    elevation: float = Field(30.0, ge=-89, le=89.9)  # height angle above the centre, degrees

    def view(self, t: float, tracks: Tracks) -> View:
        u = direction(self.bearing, self.elevation)
        centre, dist, _, _ = self._framed(t, tracks, lambda times: u, lambda times: UP)
        eye = centre + dist * u
        if eye[2] > -GROUND_CLEARANCE_M:
            eye = self._on_the_ground(t, tracks, centre, eye)
        return self._or_held(t, tracks, View(eye, centre, UP, self.fov))

    def _on_the_ground(
        self, t: float, tracks: Tracks, centre: np.ndarray, eye: np.ndarray
    ) -> np.ndarray:
        """The eye where the ground stops it: at the lowest height, on the
        bearing, and as far from the centre as the frame at ``t`` needs.

        Raising the eye turns the line of sight, so the distance worked out
        along the height angle no longer frames the aircraft; this moves the
        eye out along the ground until they are in frame less the margin
        again (``share`` of them), never nearer than where it was put."""
        if not np.isfinite(eye).all():
            return eye
        flat = (eye - centre) * np.array([1.0, 1.0, 0.0])
        if np.linalg.norm(flat) < 1e-9:
            flat = direction(self.bearing, 0.0)
        h = flat / np.linalg.norm(flat)
        idx = tracks.select(self.aircraft)
        points = tracks.positions(idx, np.array([t]))
        cap = math.tan(math.radians(self.fov) / 2) * (1 - self.margin)

        def at(d: float) -> np.ndarray:
            return np.array([centre[0] + d * h[0], centre[1] + d * h[1], -GROUND_CLEARANCE_M])

        def fits(d: float) -> bool:
            e = at(d)
            f, r, u = (b[None] for b in _basis(centre - e, UP))
            need = _tans(e, f, r, u, points, tracks.radius[idx], tracks.aspect)[:, 0]
            need = need[~np.isnan(need)]
            if len(need) == 0:
                return True
            if self.share >= 1.0:
                return bool(need.max() <= cap)
            return bool(np.quantile(need, self.share, method="higher") <= cap)

        lo = float(np.linalg.norm(eye[:2] - centre[:2]))
        if fits(lo):
            return at(lo)
        hi = max(2 * lo, self.min_range)
        while not fits(hi) and hi < self.max_range:
            hi = min(2 * hi, self.max_range)
        if not fits(hi):
            return at(hi)
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if fits(mid) else (mid, hi)
        return at(hi)


TopUp = Literal["north", "heading", "track"] | float


@register
class Top(_Framing):
    """Looks straight down on the chosen aircraft, framing them as fit does.

    North is at the top of the picture, a fixed compass bearing (``up``
    a number of degrees: chosen to match the way a shot blending in or
    out of it looks, so the picture does not turn on arrival), or the
    heading of one aircraft (``up = "heading"``, smoothed like the
    framing). Replaces a 2D map view.
    """

    name: ClassVar[str] = "top"

    up: TopUp = "north"  # picture top: north, heading, track, or a bearing (deg from north)
    target: str | None = None  # whose heading or track is up (default: the first framed aircraft)

    def view(self, t: float, tracks: Tracks) -> View:
        if not isinstance(self.up, str) or self.up == "north":
            fixed = NORTH if isinstance(self.up, str) else direction(float(self.up), 0.0)

            def up_of(times: np.ndarray) -> np.ndarray:
                return fixed

        else:
            who = tracks.select([self.target] if self.target else self.aircraft)[0]
            times, n = window(t, self.smooth, reach=3)
            heading = _unit(lowpass(tracks.headings(who, times, self.up), n))  # (4n + 1, 3)

            def up_of(times: np.ndarray) -> np.ndarray:
                return heading

        centre, dist, _, up = self._framed(t, tracks, lambda times: UP, up_of)
        return self._or_held(t, tracks, View(centre + dist * UP, centre, up, self.fov))


@register
class Follow(CameraMode):
    """Follows the middle of a group at a fixed distance, for fleets.

    The camera looks at the group's median (or mean, or box centre) from a
    fixed bearing, height angle and distance; the point followed is
    smoothed over ``smooth`` seconds, looking ahead as well as back. With
    ``bearing_from = "track"`` the bearing turns with the group's direction
    of travel (0 = straight behind). Aircraft that are not drawn (ended,
    lost, faded out) are left out of the middle. Name a reference path in
    ``aircraft`` to follow it instead of aircraft.
    """

    name: ClassVar[str] = "follow"

    aircraft: list[str] | None = None  # aircraft or reference paths followed (default: all drawn)
    centre: Literal["median", "mean", "box"] = "median"  # the middle of the group
    range_m: float = Field(80.0, gt=0, alias="range")  # distance from the middle, metres
    bearing: float = 200.0  # where the camera stands: degrees from north, or from behind (track)
    bearing_from: Literal["north", "track"] = Field(
        "north",
        description="north: bearing from north; track: clockwise from straight behind the "
        "group's direction of travel (seen from above)",
    )
    elevation: float = Field(20.0, ge=-89, le=89.9)  # height angle above the middle, degrees
    offset: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="point looked at relative to the middle: ahead (along its travel), right, "
        "up, metres",
    )
    turn_rate: float = 0.0  # circling, degrees per second (+: clockwise from above)
    turn_clock: Literal["video", "flight"] = Field(
        "video",
        description="what turn_rate counts seconds of: video (keeps turning through slow motion "
        "and holds) or flight",
    )
    smooth: float = Field(2.0, ge=0, le=20)  # smoothing window of the middle, seconds
    fov: float = Field(40.0, ge=1, le=150)  # vertical field of view, degrees

    def framed(self, tracks: Tracks) -> list[int]:
        return tracks.select(self.aircraft)

    def view(self, t: float, tracks: Tracks) -> View:
        return self.view_at(t, t, tracks)

    def view_at(self, t: float, video: float, tracks: Tracks) -> View:
        idx = tracks.select(self.aircraft)
        times, n = window(t, self.smooth)
        raw = group_centre(tracks.positions(idx, times), self.centre)
        centre = lowpass(raw, n)[0]
        if not np.isfinite(centre).all():  # nothing drawn in the window: hold the nearest
            centre = _nearest_finite(tracks, idx, t, self.centre)
        ahead = np.array([1.0, 0.0, 0.0])
        if self.bearing_from == "track" or np.any(self.offset):
            dt = max(self.smooth / 2, TRACK_DT_S)
            a = group_centre(tracks.positions(idx, times + dt), self.centre)
            b = group_centre(tracks.positions(idx, times - dt), self.centre)
            d = lowpass((a - b) * np.array([1.0, 1.0, 0.0]), n)[0]
            if np.isfinite(d).all() and np.linalg.norm(d) > 1e-3:
                ahead = d / np.linalg.norm(d)
        psi = math.degrees(math.atan2(ahead[1], ahead[0]))
        right = np.array([-ahead[1], ahead[0], 0.0])
        target = centre + self.offset[0] * ahead + self.offset[1] * right + self.offset[2] * UP
        bearing = self.bearing + self.turn_rate * (video if self.turn_clock == "video" else t)
        if self.bearing_from == "track":
            bearing = psi + 180.0 + bearing
        eye = target + self.range_m * direction(bearing, self.elevation)
        return View(above_ground(eye), target, UP, self.fov)


def _nearest_time(tracks: Tracks, idx: list[int], t: float) -> float | None:
    """The time nearest ``t`` (looking up to an hour either way) when one of
    the aircraft ``idx`` has a position; None when none has."""
    for dt in np.concatenate([[0.0], np.geomspace(0.05, 3600.0, 60)]):
        for s in (-1.0, 1.0):
            if np.isfinite(tracks.positions(idx, np.array([t + s * dt]))).all(axis=-1).any():
                return float(t + s * dt)
    return None


def _nearest_finite(tracks: Tracks, idx: list[int], t: float, how: str) -> np.ndarray:
    """The group's middle at the time nearest ``t`` when anything is drawn."""
    near = _nearest_time(tracks, idx, t)
    if near is None:
        return np.zeros(3)
    return group_centre(tracks.positions(idx, np.array([near])), how)[0]


@register
class Chase(CameraMode):
    """Follows one aircraft from behind and above, turning with its heading.

    The direction the camera stands in follows the aircraft's heading (or
    track) smoothed over ``smooth`` seconds, looking ahead as well as back,
    so it swings round in a turn without lagging and without shaking. The
    aircraft stays at the centre of the picture.
    """

    name: ClassVar[str] = "chase"

    target: str | None = None  # ACMI id of the aircraft followed (default: the first)
    range_m: float = Field(30.0, gt=0, alias="range")  # distance from the aircraft, metres
    elevation: float = Field(15.0, ge=-89, le=89.9)  # height angle above the aircraft, degrees
    bearing: float = 0.0  # degrees clockwise (from above) from straight behind: +: to the left
    follow: Literal["heading", "track"] = "heading"  # turn with the nose, or with the path flown
    smooth: float = Field(1.0, ge=0, le=20)  # smoothing of the turns, seconds (longer: calmer)
    fov: float = Field(40.0, ge=1, le=150)  # vertical field of view, degrees

    def view(self, t: float, tracks: Tracks) -> View:
        i = tracks.index(self.target)
        times, n = window(t, self.smooth)
        h = lowpass(tracks.headings(i, times, self.follow), n)[0]
        if np.linalg.norm(h[:2]) < 0.2:  # turned all the way round within the window
            h = tracks.headings(i, np.array([t]), self.follow)[0]
        psi = math.degrees(math.atan2(h[1], h[0]))
        target = tracks.positions([i], np.array([t]))[0, 0]
        offset = self.range_m * direction(psi + 180.0 + self.bearing, self.elevation)
        return self._or_held(t, tracks, View(above_ground(target + offset), target, UP, self.fov))


@register
class Fixed(CameraMode):
    """Stands at a point on the ground and turns to look at the aircraft.

    The camera looks at one aircraft, or at the centre of several. With
    ``zoom`` the field of view follows so that they stay in frame, between
    ``fov_min`` and ``fov_max``. Aim and zoom are smoothed over ``smooth``
    seconds.
    """

    name: ClassVar[str] = "fixed"

    north: float = 0.0  # camera position, metres north of the scene's origin
    east: float = 0.0  # camera position, metres east of the scene's origin
    height: float = Field(2.0, ge=GROUND_CLEARANCE_M)  # camera height above the ground, metres
    aircraft: list[str] | None = None  # ACMI ids of the aircraft looked at (default: all)
    zoom: bool = False  # change the field of view to keep them in frame
    margin: float = Field(0.25, ge=0, lt=1)  # with zoom: share of the frame kept free
    fov: float = Field(40.0, ge=1, le=150)  # vertical field of view without zoom, degrees
    fov_min: float = Field(3.0, ge=1, le=150)  # with zoom: narrowest field of view, degrees
    fov_max: float = Field(60.0, ge=1, le=150)  # with zoom: widest field of view, degrees
    smooth: float = Field(1.5, ge=0, le=20)  # smoothing window of aim and zoom, seconds

    def framed(self, tracks: Tracks) -> list[int]:
        return tracks.select(self.aircraft)

    @model_validator(mode="after")
    def _fovs(self):
        if self.fov_min > self.fov_max:
            raise ValueError("fov_min must not be larger than fov_max")
        return self

    def view(self, t: float, tracks: Tracks) -> View:
        eye = np.array([self.north, self.east, -self.height])
        idx = tracks.select(self.aircraft)
        times, n = window(t, self.smooth, reach=3 if self.zoom else 1)
        p = tracks.positions(idx, times)
        aim = lowpass(group_centre(p), n)
        if not self.zoom:
            return self._or_held(t, tracks, View(eye, aim[0], UP, self.fov))
        mid = slice(n, len(times) - n)
        need = fov_needed(eye, aim, p[:, mid], tracks.radius[idx], self.margin, tracks.aspect)
        tan_half = smooth_upper(need, n)[0]
        fov = math.degrees(2 * math.atan(tan_half)) if np.isfinite(tan_half) else self.fov_max
        v = View(eye, aim[2 * n], UP, float(np.clip(fov, self.fov_min, self.fov_max)))
        return self._or_held(t, tracks, v)


def fov_needed(
    eye: np.ndarray,
    aims: np.ndarray,
    points: np.ndarray,
    radius: np.ndarray,
    margin: float,
    aspect: float,
) -> np.ndarray:
    """tan(vertical fov / 2) that keeps the spheres ``points`` (A, N, 3) with
    ``radius`` (A,) in frame less ``margin``, for an eye looking at ``aims``
    (N, 3) with the world's up at the top of the picture (the picture's
    basis as ``View.basis``, so also straight up). Infinite when one is
    behind the camera; aircraft without a position are left out (NaN when
    none has one)."""
    f, r, u = _basis_many(aims - eye, UP)
    need = _tans(eye, f, r, u, points, radius, aspect) / (1 - margin)
    out = np.full(need.shape[1], np.nan)
    some = np.isfinite(points).all(axis=-1).any(axis=0)
    out[some] = np.nanmax(need[:, some], axis=0)
    return out


# --- shots and blends --------------------------------------------------------


@dataclass(frozen=True)
class Shot:
    """A camera mode from flight time ``start`` until the next shot starts.
    ``blend`` seconds after its start it has fully taken over from the
    previous shot (0: a cut). With ``keep`` the blend keeps the aircraft of
    both shots in view (``keep_in_view``)."""

    start: float
    camera: CameraMode
    blend: float = 0.0
    keep: bool = True
    clock: str = "flight"  # what ``blend`` counts: flight seconds, or video seconds ("video")

    def at_one_speed(self, speed: float) -> Shot:
        """This shot in a scene that plays all of its flight at one ``speed``
        (no slow motion or holds: a fleet scene), told in flight seconds: a
        video second is ``speed`` flight seconds there, so a blend counted in
        video seconds (``clock``) and a circling counted in them
        (``turn_clock``) become the same counted in flight seconds. The same
        motion whatever time map the director is given."""
        cam = self.camera
        if getattr(cam, "turn_clock", None) == "video" and speed != 1.0:  # (at 1 the same)
            turn = {"turn_rate": cam.turn_rate / speed, "turn_clock": "flight"}
            cam = cam.model_copy(update=turn)
        blend = self.blend * speed if self.clock == "video" else self.blend
        return Shot(self.start, cam, blend, self.keep, "flight")


def ease(s: float) -> float:
    """0 to 1 with zero slope and zero curvature at both ends (smootherstep),
    so a blend starts and ends without a jolt in speed or acceleration."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (6 * s - 15) + 10)


def _orientation(v: View) -> np.ndarray:
    """The view's orientation as a rotation whose columns are right, up and back."""
    f, r, u = v.basis()
    return np.column_stack([r, u, -f])


def _spherical(offset: np.ndarray) -> tuple[float, float, float]:
    """Distance, bearing and elevation (degrees) of an offset NED."""
    dist = max(float(np.linalg.norm(offset)), 1e-6)
    horizontal = math.hypot(offset[0], offset[1])
    bearing = math.degrees(math.atan2(offset[1], offset[0])) if horizontal > 1e-9 * dist else None
    return dist, bearing, math.degrees(math.atan2(-offset[2], horizontal))


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """``v`` turned by ``angle`` (radians) about the unit vector ``axis``."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


def _carried(up: np.ndarray, frm: np.ndarray, to: np.ndarray) -> np.ndarray:
    """``up`` (at right angles to the line of sight ``frm``) carried to the
    line of sight ``to`` by the smallest rotation between them: the picture's
    up of a camera that tilts from ``frm`` to ``to`` without rolling."""
    axis = np.cross(frm, to)
    sin, cos = float(np.linalg.norm(axis)), float(frm @ to)
    if sin > 1e-9:
        up = _rotate(up, axis / sin, math.atan2(sin, cos))
    return _unit(up - (up @ to) * to)


def roll_change(forward: np.ndarray, a: View, b: View) -> float:
    """Degrees (-180 to 180, + clockwise looking along the line of sight) the
    picture turns about the line of sight ``forward`` from the orientation of
    ``a`` to that of ``b``, each carried to ``forward`` without rolling
    (``_carried``)."""
    fa, _, ua = a.basis()
    fb, _, ub = b.basis()
    ua, ub = _carried(ua, fa, forward), _carried(ub, fb, forward)
    return math.degrees(math.atan2(float(forward @ np.cross(ua, ub)), float(ua @ ub)))


def _rolled_up(forward: np.ndarray, a: View, b: View, s: float, near: float | None) -> np.ndarray:
    """The picture's up for a camera looking along ``forward`` a share ``s``
    of the way from the orientation of ``a`` to that of ``b``: ``a``'s up
    carried to the line of sight, turned about it by ``s`` of the roll
    between the two (``roll_change``). With ``near`` (degrees) the roll goes
    whichever way round is nearest it: a blend keeps turning the picture the
    way it began to (``Director.turns``), so it never flips over when the
    two ups come to stand opposite each other."""
    fa, _, ua = a.basis()
    up = _carried(ua, fa, forward)
    roll = roll_change(forward, a, b)
    if near is not None:
        roll = near + _turn(near, roll)
    return _unit(_rotate(up, forward, math.radians(s * roll)))


def _turn(ba: float | None, bb: float | None) -> float:
    """Bearing change from ``ba`` to ``bb``, degrees, the short way (-180 to 180)."""
    if ba is None or bb is None:
        return 0.0
    return (bb - ba + 180.0) % 360.0 - 180.0


def blend_views(
    a: View, b: View, s: float, near: float | None = None, roll: float | None = None
) -> View:
    """The view a share ``s`` (0 to 1) of the way from ``a`` to ``b``.

    - The target moves on the straight line between the two targets.
    - The eye moves about the moving target in spherical coordinates:
      bearing the short way round, height angle linearly, distance
      geometrically. So it never passes through the target, stays at least
      as high above the target as the lower of the two height angles, and
      is kept above the ground in any case. A camera looking straight down
      has no bearing; it takes the other view's. With ``near`` (degrees),
      the bearing turns by whichever of the two ways round is nearest it
      instead: a blend passes the turn it took at the previous moment, so
      the eye does not swap sides when the two shots come to stand
      opposite each other (``Director.blend_view``).
    - When both views keep the world's up at the top of the picture, so
      does the blend: the horizon stays level. Otherwise (a view looking
      straight down has north, a bearing or a heading as its up) the
      picture turns about the blend's own line of sight: each view's up is
      carried to it without rolling and the picture rolls from the one to
      the other, the short way or, with ``roll`` (degrees), the way nearest
      it (``_rolled_up``): the whole camera frame turns continuously, even
      when the two ups stand opposite each other.
    - The field of view changes linearly.
    """
    if s <= 0:
        return a
    if s >= 1:
        return b
    target = a.target + s * (b.target - a.target)
    ra, ba, ea = _spherical(a.eye - a.target)
    rb, bb, eb = _spherical(b.eye - b.target)
    ba = bb if ba is None else ba
    bb = ba if bb is None else bb
    turn = _turn(ba, bb)
    if near is not None:
        turn = near + _turn(near, turn)
    bearing = 0.0 if ba is None else ba + s * turn
    eye = target + ra ** (1 - s) * rb**s * direction(bearing, ea + s * (eb - ea))
    eye = above_ground(eye)
    if np.allclose(a.up, b.up):
        up = np.asarray(a.up, dtype=np.float64)
    else:
        up = _rolled_up(_unit(target - eye), a, b, s, roll)
    return View(eye, target, up, a.fov + s * (b.fov - a.fov))


# --- keeping the aircraft in view during a blend -------------------------------------

KEEP_MARGIN = 0.25  # share of the frame kept free while keeping (fit's default margin)
KEEP_RAMP = 0.5  # share of a blend (eased) over which an aircraft of one shot joins or leaves
KEEP_FOV_LIMIT = 120.0  # never wider than this, degrees
KEEP_EASE = 0.2  # share of a blend over which keeping's move back eases in and out
KEEP_STEP = 0.01  # share of a blend between the samples of that move
BLEND_TURN_STEP_S = 0.05  # flight time between the samples of a blend's turn


def tan_needed(
    view: View, points: np.ndarray, radius: np.ndarray, aspect: float, margin: float = KEEP_MARGIN
) -> float:
    """tan(vertical fov / 2) that a camera with this eye, target and up needs
    to show every sphere (``points`` (A, 3), ``radius`` (A,)) inside the frame
    less ``margin``. Infinite when a sphere is not in front of the camera;
    spheres without a position are left out."""
    points = np.atleast_2d(points)
    ok = np.isfinite(points).all(axis=-1)
    if not ok.any():
        return 0.0
    f, r, u = (b[None] for b in view.basis())
    rad = np.asarray(radius, dtype=np.float64)[ok]
    need = _tans(view.eye, f, r, u, points[ok][:, None], rad, aspect)
    return float(np.max(need) / (1 - margin))


def keep_weights(e: float, in_a: Sequence[bool], in_b: Sequence[bool]) -> np.ndarray:
    """How much each aircraft is kept in view a share ``e`` (eased, 0 to 1)
    of the way through a blend. An aircraft of both shots: fully throughout.
    One of the first shot only: fully over the first half, then less and
    less; one of the second shot only: more and more over the first half,
    then fully. So nothing is asked of a shot where it does not show an
    aircraft, and the blend ends on the shots' own views."""
    grow = ease(e / KEEP_RAMP)
    fade = ease((1 - e) / KEEP_RAMP)
    return np.array(
        [(1.0 if a else grow) * (1.0 if b else fade) for a, b in zip(in_a, in_b, strict=True)]
    )


def keep_in_view(
    view: View,
    points: np.ndarray,
    radius: np.ndarray,
    weight: np.ndarray,
    aspect: float,
    margin: float = KEEP_MARGIN,
    slack: float = 1.0,
    at_least: float = 0.0,
) -> View:
    """``view`` (a blend between two shots) changed just enough to show the
    spheres ``points`` with ``radius``, each kept by its ``weight``, and
    moved back at least ``at_least`` (``Director.pulls``).

    A sphere kept partly (weight w below 1) stands in for one a share w of
    the way from the point looked at to the aircraft, w times its size: as
    the weight grows the stand-in moves out to the aircraft, at the blend's
    own pace, so the camera follows smoothly. To show them the eye moves
    back along the line of sight, as far as needed; only where the ground
    stops it does the field of view widen (to ``KEEP_FOV_LIMIT`` at most).
    Moving back changes the picture the way the blend itself does (the
    distance changes anyway), where a quick zoom would draw attention.
    Target, up and field of view are kept. Every step is continuous in the
    positions and weights, and nothing changes where the view already shows
    them, so a blend that needs no help is the plain blend.

    ``margin`` is the share of the frame kept free; ``slack`` (1 or more)
    lets the frame be that much fuller than ``margin`` asks, so a blend
    asks no more of the picture at its ends than the shots themselves do
    (``Director.blend_view``)."""
    w = np.asarray(weight, dtype=np.float64)
    points = view.target + w[:, None] * (np.atleast_2d(points) - view.target)
    radius = np.asarray(radius, dtype=np.float64) * w
    cap_deg = view.fov
    cap = math.tan(math.radians(cap_deg) / 2) * slack
    f = view.basis()[0]

    def pulled(d: float) -> View:
        return View(above_ground(view.eye - f * d), view.target, view.up, cap_deg)

    if not tan_needed(view, points, radius, aspect, margin) > cap:
        return view if at_least <= 0 else pulled(at_least)

    def fits(d: float) -> bool:
        return tan_needed(pulled(d), points, radius, aspect, margin) <= cap

    reach = float(np.nanmax(np.linalg.norm(points - view.eye, axis=-1)))
    hi = max(reach, 1.0)
    while not fits(hi) and hi < 1e6:
        hi *= 2
    lo = 0.0
    for _ in range(32):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
    v = pulled(max(hi, at_least))
    need = tan_needed(v, points, radius, aspect, margin)
    if need > cap:  # the ground stopped the eye
        limit = math.tan(math.radians(KEEP_FOV_LIMIT) / 2)
        widest = math.degrees(2 * math.atan(min(need / slack, limit)))
        v = View(v.eye, v.target, v.up, max(widest, cap_deg))
    return v


def _hermite(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """``ys`` over the evenly spaced ``xs`` at ``x``, by cubic Hermite
    interpolation with Catmull-Rom slopes: unlike straight lines between the
    samples its slope has no steps, so a move read from it has no jolts."""
    n = len(xs) - 1
    h = (xs[-1] - xs[0]) / n
    u = min(max((x - xs[0]) / h, 0.0), float(n))
    k = min(int(u), n - 1)
    f = u - k
    slope = np.gradient(ys) if len(ys) > 2 else np.diff(ys).repeat(2)
    p0, p1, m0, m1 = ys[k], ys[k + 1], slope[k], slope[k + 1]
    f2, f3 = f * f, f * f * f
    return float((2 * f3 - 3 * f2 + 1) * p0 + (f3 - 2 * f2 + f) * m0 + (-2 * f3 + 3 * f2) * p1
                 + (f3 - f2) * m1)  # fmt: skip


class Director:
    """Owns the shots and gives the view for any time.

    With a ``TimeMap`` (``scene/tempo.py``) the director also knows the
    clip's slow motion and holds: ``view_pace`` gives the view of a frame
    by its pace, which adds what runs on video time (a blend counted in
    video seconds, a circling camera's turn, a hold's camera move) to the
    shot's view at the frame's flight time. ``view(t)`` keeps meaning the
    view at flight time ``t`` (at a hold: its first frame)."""

    def __init__(self, shots: Sequence[Shot], tempo=None) -> None:
        from flight_replay.scene.tempo import TimeMap

        if not shots:
            raise ValueError("at least one shot is needed")
        starts = [s.start for s in shots]
        if any(b <= a for a, b in itertools.pairwise(starts)):
            raise ValueError(f"shots must start in order, each later than the last: {starts}")
        self.shots = tuple(shots)
        self._starts = starts
        self.tempo = tempo if tempo is not None else TimeMap()
        self._turns: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._pulls: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._rolls: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def single(cls, camera: CameraMode) -> Director:
        return cls([Shot(0.0, camera)])

    def active(self, t: float) -> int:
        """Index of the shot at time ``t``; the first also covers earlier times."""
        return max(0, bisect.bisect_right(self._starts, t) - 1)

    def blending(self, t: float, pace: float | None = None) -> float | None:
        """Share of the active shot's blend done at flight time ``t`` (and
        pace ``pace``, default the first at ``t``), or None when not blending."""
        i = self.active(t)
        shot = self.shots[i]
        if i == 0 or shot.blend <= 0:
            return None
        if shot.clock == "video":
            if pace is None:
                pace = self.tempo.pace(t)
            done = pace - self.tempo.pace(shot.start, "left")
            length = shot.blend * self.tempo.speed
        else:
            done, length = t - shot.start, shot.blend
        if done >= length:
            return None
        return done / length

    def blend_end(self, i: int) -> float:
        """Flight time at which the blend into shot ``i`` ends."""
        shot = self.shots[i]
        if shot.clock != "video" or shot.blend <= 0:
            return shot.start + shot.blend
        return float(self.tempo.flight(self.blend_span(i)[1]))

    def kept(self, i: int, s: float, tracks: Tracks) -> tuple[list[int], np.ndarray]:
        """Aircraft (indices) a share ``s`` (before easing) through the blend
        into shot ``i`` that the blend keeps in view, and how much
        (``keep_weights``)."""
        fa = self.shots[i - 1].camera.framed(tracks)
        fb = self.shots[i].camera.framed(tracks)
        idx = list(dict.fromkeys(fa + fb))
        return idx, keep_weights(ease(s), [k in fa for k in idx], [k in fb for k in idx])

    def blend_span(self, i: int) -> tuple[float, float]:
        """Pace where the blend into shot ``i`` starts and where it ends."""
        shot = self.shots[i]
        tm = self.tempo
        p0 = tm.pace(shot.start, "left")
        if shot.clock == "video":
            return p0, p0 + shot.blend * tm.speed
        return p0, tm.pace(shot.start + shot.blend, "left")

    def _along(self, i: int, pace: float) -> float:
        """How far (0 to 1) through the blend into shot ``i`` pace ``pace``
        is, by pace: what the blend's turn and pull-back are tabled by, so
        they follow a camera that keeps moving while the flight is slowed
        or held."""
        p0, p1 = self.blend_span(i)
        return min(max((pace - p0) / (p1 - p0), 0.0), 1.0) if p1 > p0 else 1.0

    def _sample(self, i: int, u: float) -> tuple[float, float, float]:
        """Flight time, pace and share of the blend (before easing) a share
        ``u`` of the way through the blend into shot ``i`` by pace: the one
        way the blend's tables sample it, as the frames do."""
        p0, p1 = self.blend_span(i)
        pace = p0 + u * (p1 - p0)
        t = float(self.tempo.flight(pace))
        share = self.blending(t, pace) if self.active(t) == i else None
        return t, pace, (share if share is not None else (0.0 if u <= 0 else 1.0))

    def _video(self, pace: float) -> float:
        """Video seconds at pace ``pace`` (pace over the speed), the clock
        camera modes count their video-time motion on (``view_at``)."""
        return pace / self.tempo.speed

    def turns(self, i: int, tracks: Tracks) -> tuple[np.ndarray, np.ndarray]:
        """Shares (K,) through the blend into shot ``i`` by pace (``_along``)
        and the bearing change (K,) from the one shot's eye to the other's
        there, degrees, unwrapped from the short way at the blend's start:
        which way round the blend turns at each moment. Worked out once per
        blend from the views the frames show (``view_at`` at each sample's
        flight time and pace), ``BLEND_TURN_STEP_S`` of pace apart, so it is
        a function of time alone and turns with the views through slow
        motion and holds."""
        hit = self._turns.get(i)
        if hit is not None:
            return hit
        p0, p1 = self.blend_span(i)
        k = max(2, math.ceil((p1 - p0) / BLEND_TURN_STEP_S)) + 1
        shares = np.linspace(0.0, 1.0, k)
        turns, rolls = np.zeros(k), np.zeros(k)
        prev = roll = None
        for j, u in enumerate(shares):
            t, pace, s = self._sample(i, float(u))
            video = self._video(pace)
            a = self.shots[i - 1].camera.view_at(t, video, tracks)
            b = self.shots[i].camera.view_at(t, video, tracks)
            raw = _turn(_spherical(a.eye - a.target)[1], _spherical(b.eye - b.target)[1])
            prev = raw if prev is None else prev + _turn(prev, raw)
            turns[j] = prev
            v = blend_views(a, b, ease(s), prev)
            raw = roll_change(_unit(v.target - v.eye), a, b)
            roll = raw if roll is None else roll + _turn(roll, raw)
            rolls[j] = roll
        self._turns[i] = (shares, turns)
        self._rolls[i] = (shares, rolls)
        return shares, turns

    def rolls(self, i: int, tracks: Tracks) -> tuple[np.ndarray, np.ndarray]:
        """Shares (K,) through the blend into shot ``i`` by pace and how far
        (degrees) the picture rolls about the line of sight from the one
        shot's orientation to the other's there (``roll_change``), unwrapped
        from the short way at the blend's start like ``turns``: the picture
        keeps turning the way it began to. Made with ``turns``."""
        if i not in self._rolls:
            self.turns(i, tracks)
        return self._rolls[i]

    def blend_view(
        self, i: int, t: float, s: float, tracks: Tracks, pace: float | None = None
    ) -> View:
        """The view of the blend into shot ``i`` at flight time ``t``, a
        share ``s`` (0 to 1, before easing) of the way through it, at pace
        ``pace`` (``scene/tempo.py``; ``t`` without tempo).

        The eye turns the way the blend has turned so far (``turns``). When
        keeping the aircraft in view, the margin goes from the one shot's to
        the other's, and the frame may be as full as each shot itself has
        it at that moment, eased between them: so keeping changes nothing
        at either end, and nothing where both shots already show them. The
        eye moves back at least as far as ``pulls`` says, so it starts and
        stops moving back smoothly."""
        if pace is None:
            pace = t if self.tempo.identity else self.tempo.pace(t)
        at_least = 0.0
        if self.shots[i].keep and 0 < s < 1:
            shares, pulls = self.pulls(i, tracks)
            at_least = max(0.0, _hermite(self._along(i, pace), shares, pulls))
        return self._blend_view(i, t, s, tracks, pace, at_least)

    def _blend_view(
        self, i: int, t: float, s: float, tracks: Tracks, pace: float, at_least: float = 0.0
    ) -> View:
        cam_a, cam_b = self.shots[i - 1].camera, self.shots[i].camera
        video = self._video(pace)
        a, b = cam_a.view_at(t, video, tracks), cam_b.view_at(t, video, tracks)
        e = ease(s)
        u = self._along(i, pace)
        near = float(np.interp(u, *self.turns(i, tracks)))
        roll = float(np.interp(u, *self.rolls(i, tracks)))
        v = blend_views(a, b, e, near, roll)
        if self.shots[i].keep and 0 < s < 1:
            idx, w = self.kept(i, s, tracks)
            points = tracks.positions(idx, np.array([t]))[:, 0]
            ma = getattr(cam_a, "margin", KEEP_MARGIN)
            mb = getattr(cam_b, "margin", KEEP_MARGIN)
            margin = ma + e * (mb - ma)

            def fullness(end: View, cam: CameraMode) -> float:
                own = [k for k, j in enumerate(idx) if j in cam.framed(tracks)]
                need = tan_needed(end, points[own], tracks.radius[idx][own], tracks.aspect, margin)
                return max(1.0, need / math.tan(math.radians(end.fov) / 2))

            ka, kb = fullness(a, cam_a), fullness(b, cam_b)
            slack = max(ka, kb) if math.isinf(ka) or math.isinf(kb) else ka + e * (kb - ka)
            v = keep_in_view(v, points, tracks.radius[idx], w, tracks.aspect, margin, slack,
                             at_least)  # fmt: skip
        return v

    def pulls(self, i: int, tracks: Tracks) -> tuple[np.ndarray, np.ndarray]:
        """Shares (K,) through the blend into shot ``i`` by pace (``_along``)
        and how far (m) the eye moves back there at least to keep the
        aircraft in view.

        Keeping moves the eye back only as far as needed, so on its own it
        starts and stops moving back abruptly, at full speed, where an
        aircraft comes to the frame's edge. This is that move worked out
        through the whole blend, raised to its running maximum and smoothed
        (``smooth_upper``) over ``KEEP_EASE`` of the blend and eased to 0 at
        the blend's ends, so it eases in before it is needed and out after.
        A function of time alone, worked out once per blend, sampled as
        ``turns`` is."""
        hit = self._pulls.get(i)
        if hit is not None:
            return hit
        shares = np.linspace(0.0, 1.0, max(2, round(1.0 / KEEP_STEP)) + 1)
        need = np.zeros(len(shares))
        for j, u in enumerate(shares[1:-1], start=1):
            t, pace, s = self._sample(i, float(u))
            video = self._video(pace)
            a = self.shots[i - 1].camera.view_at(t, video, tracks)
            b = self.shots[i].camera.view_at(t, video, tracks)
            near = float(np.interp(float(u), *self.turns(i, tracks)))
            roll = float(np.interp(float(u), *self.rolls(i, tracks)))
            plain = blend_views(a, b, ease(s), near, roll)
            kept = self._blend_view(i, t, s, tracks, pace)
            need[j] = float(np.linalg.norm(kept.eye - plain.eye))
        n = max(1, round(KEEP_EASE / KEEP_STEP / 2))
        padded = np.concatenate([np.zeros(2 * n), need, np.zeros(2 * n)])
        upper = smooth_upper(padded, n)
        ends = np.minimum(shares, 1.0 - shares) / KEEP_EASE
        taper = np.array([ease(min(1.0, float(x))) for x in ends])
        self._pulls[i] = (shares, upper * taper)
        return self._pulls[i]

    def view(self, t: float, tracks: Tracks) -> View:
        """The view at flight time ``t``."""
        if self.tempo.identity:
            return self.view_at(t, t, tracks)
        return self.view_at(t, self.tempo.pace(t), tracks)

    def view_pace(self, pace: float, tracks: Tracks) -> View:
        """The view of the frame at pace ``pace``."""
        return self.view_at(float(self.tempo.flight(pace)), pace, tracks)

    def view_at(self, t: float, pace: float, tracks: Tracks) -> View:
        """The view at flight time ``t`` and pace ``pace`` (which must belong
        together: ``tempo.flight(pace) == t``)."""
        i = self.active(t)
        share = self.blending(t, pace)
        if share is None:
            v = self.shots[i].camera.view_at(t, self._video(pace), tracks)
        else:
            v = self.blend_view(i, t, share, tracks, pace)
        if self.tempo.identity:
            return v
        return self._hold_move(v, t, pace)

    def _hold_move(self, v: View, t: float, pace: float) -> View:
        """The holds' camera moves about the point looked at: turned by
        ``orbit`` degrees and brought to ``push`` of the distance, eased over
        each hold and back over its release. A cut after a hold ends its
        move. Moves that overlap (a hold starting while the last one's move
        returns) add their turns and multiply their pushes, so the camera
        goes on from where it is."""
        angle, push = 0.0, 1.0
        for hold, amount in self.tempo.camera_moves(pace):
            if amount <= 0:
                continue
            if any(hold.at < s.start <= t and s.blend <= 0 for s in self.shots):
                continue
            angle += math.radians(hold.orbit * amount)
            push *= 1.0 + (hold.push - 1.0) * amount
        if angle == 0.0 and push == 1.0:
            return v
        c, s = math.cos(angle), math.sin(angle)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])  # about down: clockwise
        offset = turn @ (v.eye - v.target)
        offset *= push
        up = turn @ v.up if abs(float(v.up[2])) < 0.999 else v.up
        return View(above_ground(v.target + offset), v.target, up, v.fov)


def describe_cameras() -> list[dict]:
    """Every camera mode with its options, for ``flight-replay scene cameras``."""
    import inspect

    from flight_replay.hud.catalogue import describe_options

    out = []
    for name in sorted(CAMERAS):
        cls = CAMERAS[name]
        doc = inspect.getdoc(cls) or ""
        out.append(
            {
                "camera": name,
                "summary": " ".join(doc.split("\n\n")[0].split()),
                "options": describe_options(cls),
            }
        )
    return out

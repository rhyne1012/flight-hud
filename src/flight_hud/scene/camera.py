"""Where the scene is seen from: camera modes, shots and the blends between them.

A camera mode turns the aircraft tracks into a ``View`` for one flight time:
the eye point, the point looked at and the picture's up direction, all in NED
metres from the scene's origin on the ground, and the vertical field of
view. Modes are pydantic models registered by name (``@register``), so a
scene file's ``[[shot]]`` names one and gives its options, and
``flight-hud scene cameras`` lists them with the comment after each option.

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

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    name: ClassVar[str] = ""

    def view(self, t: float, tracks: Tracks) -> View:
        raise NotImplementedError

    def view_at(self, t: float, pace: float, tracks: Tracks) -> View:
        """The view at flight time ``t`` and pace ``pace`` (``scene/tempo.py``:
        video time in flight seconds at the normal rate). Only what runs on
        video time (a circling camera) reads the pace; without tempo the two
        are equal."""
        return self.view(t, tracks)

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

    def view_at(self, t: float, pace: float, tracks: Tracks) -> View:
        target = tracks.positions([tracks.index(self.target)], np.array([t]))[0, 0]
        turned = self.turn_rate * (pace if self.turn_clock == "video" else t)
        offset = self.range_m * direction(self.bearing + turned, self.elevation)
        return View(above_ground(target + offset), target, UP, self.fov)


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
        return View(above_ground(centre + dist * u), centre, UP, self.fov)


@register
class Top(_Framing):
    """Looks straight down on the chosen aircraft, framing them as fit does.

    North is at the top of the picture, or the heading of one aircraft
    (``up = "heading"``, smoothed like the framing). Replaces a 2D map view.
    """

    name: ClassVar[str] = "top"

    up: Literal["north", "heading", "track"] = "north"  # picture top: north, heading or track
    target: str | None = None  # whose heading or track is up (default: the first framed aircraft)

    def view(self, t: float, tracks: Tracks) -> View:
        if self.up == "north":

            def up_of(times: np.ndarray) -> np.ndarray:
                return NORTH

        else:
            who = tracks.select([self.target] if self.target else self.aircraft)[0]
            times, n = window(t, self.smooth, reach=3)
            heading = _unit(lowpass(tracks.headings(who, times, self.up), n))  # (4n + 1, 3)

            def up_of(times: np.ndarray) -> np.ndarray:
                return heading

        centre, dist, _, up = self._framed(t, tracks, lambda times: UP, up_of)
        return View(centre + dist * UP, centre, up, self.fov)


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

    def view_at(self, t: float, pace: float, tracks: Tracks) -> View:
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
        bearing = self.bearing + self.turn_rate * (pace if self.turn_clock == "video" else t)
        if self.bearing_from == "track":
            bearing = psi + 180.0 + bearing
        eye = target + self.range_m * direction(bearing, self.elevation)
        return View(above_ground(eye), target, UP, self.fov)


def _nearest_finite(tracks: Tracks, idx: list[int], t: float, how: str) -> np.ndarray:
    """The group's middle at the time nearest ``t`` when anything is drawn."""
    for dt in np.concatenate([[0.0], np.geomspace(0.05, 60.0, 40)]):
        for s in (-1.0, 1.0):
            c = group_centre(tracks.positions(idx, np.array([t + s * dt])), how)[0]
            if np.isfinite(c).all():
                return c
    return np.zeros(3)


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
        return View(above_ground(target + offset), target, UP, self.fov)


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
        aim = lowpass((np.nanmin(p, axis=0) + np.nanmax(p, axis=0)) / 2, n)
        if not self.zoom:
            return View(eye, aim[0], UP, self.fov)
        mid = slice(n, len(times) - n)
        need = fov_needed(eye, aim, p[:, mid], tracks.radius[idx], self.margin, tracks.aspect)
        tan_half = smooth_upper(need, n)[0]
        fov = math.degrees(2 * math.atan(tan_half)) if np.isfinite(tan_half) else self.fov_max
        return View(eye, aim[2 * n], UP, float(np.clip(fov, self.fov_min, self.fov_max)))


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
    (N, 3). Infinite when one is behind the camera."""
    f = _unit(aims - eye)
    r = _unit(np.cross(f, UP))
    u = np.cross(r, f)
    q = points - eye
    z = np.einsum("anj,nj->an", q, f)
    dist = np.linalg.norm(q, axis=-1)
    pad = np.arcsin(np.clip(np.asarray(radius, dtype=np.float64)[:, None] / dist, 0, 1))
    ax = np.arctan2(np.abs(np.einsum("anj,nj->an", q, r)), z) + pad
    ay = np.arctan2(np.abs(np.einsum("anj,nj->an", q, u)), z) + pad
    with np.errstate(invalid="ignore"):
        tx = np.where(ax < np.pi / 2, np.tan(np.minimum(ax, np.pi / 2 - 1e-9)), np.inf) / aspect
        ty = np.where(ay < np.pi / 2, np.tan(np.minimum(ay, np.pi / 2 - 1e-9)), np.inf)
    need = np.maximum(tx, ty) / (1 - margin)
    return np.nanmax(need, axis=0)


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


def ease(s: float) -> float:
    """0 to 1 with zero slope and zero curvature at both ends (smootherstep),
    so a blend starts and ends without a jolt in speed or acceleration."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (6 * s - 15) + 10)


def _quat(m: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] of a rotation matrix (Shepperd's method:
    divide by the largest of the four, so half turns come out right)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > max(m[0, 0], m[1, 1], m[2, 2]):
        k = 2 * math.sqrt(1 + tr)
        q = [k / 4, (m[2, 1] - m[1, 2]) / k, (m[0, 2] - m[2, 0]) / k, (m[1, 0] - m[0, 1]) / k]
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        k = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / k, k / 4, (m[0, 1] + m[1, 0]) / k, (m[0, 2] + m[2, 0]) / k]
    elif m[1, 1] >= m[2, 2]:
        k = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / k, (m[0, 1] + m[1, 0]) / k, k / 4, (m[1, 2] + m[2, 1]) / k]
    else:
        k = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / k, (m[0, 2] + m[2, 0]) / k, (m[1, 2] + m[2, 1]) / k, k / 4]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _slerp(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    """Spherical interpolation of unit quaternions, the short way."""
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 1 - 1e-9:
        return _unit(a + s * (b - a))
    theta = math.acos(dot)
    return (math.sin((1 - s) * theta) * a + math.sin(s * theta) * b) / math.sin(theta)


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


def _turned_up(forward: np.ndarray, a: View, b: View, s: float) -> np.ndarray:
    """The picture's up for a camera looking along ``forward``, a share ``s``
    of the way from the orientation of ``a`` to that of ``b``.

    The two orientations are interpolated spherically (so the picture turns
    the short way and never flips); the result is then turned by the
    smallest rotation that takes its line of sight onto ``forward``, which
    keeps the up at right angles to the actual line of sight."""
    q = _slerp(_quat(_orientation(a)), _quat(_orientation(b)), s)
    m = _rotation(q)
    right, up, f = m[:, 0], m[:, 1], -m[:, 2]
    axis = np.cross(f, forward)
    sin, cos = float(np.linalg.norm(axis)), float(f @ forward)
    if sin > 1e-9:
        k = axis / sin
        up = up * cos + np.cross(k, up) * sin + k * (k @ up) * (1 - cos)
    elif cos < 0:  # looking the opposite way: keep the right side
        up = np.cross(right, forward)
    return _unit(up - (up @ forward) * forward)


def blend_views(a: View, b: View, s: float) -> View:
    """The view a share ``s`` (0 to 1) of the way from ``a`` to ``b``.

    - The target moves on the straight line between the two targets.
    - The eye moves about the moving target in spherical coordinates:
      bearing the short way round, height angle linearly, distance
      geometrically. So it never passes through the target, stays at least
      as high above the target as the lower of the two height angles, and
      is kept above the ground in any case. A camera looking straight down
      has no bearing; it takes the other view's.
    - When both views keep the world's up at the top of the picture, so
      does the blend: the horizon stays level. Otherwise (a view looking
      straight down has north or a heading as its up) the picture turns by
      spherical interpolation of the two orientations, the short way, and
      never flips (``_turned_up``).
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
    turn = 0.0 if ba is None else (bb - ba + 180.0) % 360.0 - 180.0
    bearing = 0.0 if ba is None else ba + s * turn
    eye = target + ra ** (1 - s) * rb**s * direction(bearing, ea + s * (eb - ea))
    eye = above_ground(eye)
    if np.allclose(a.up, b.up):
        up = np.asarray(a.up, dtype=np.float64)
    else:
        up = _turned_up(_unit(target - eye), a, b, s)
    return View(eye, target, up, a.fov + s * (b.fov - a.fov))


# --- keeping the aircraft in view during a blend -------------------------------------

KEEP_MARGIN = 0.25  # share of the frame kept free while keeping (fit's default margin)
KEEP_RAMP = 0.5  # share of a blend (eased) over which an aircraft of one shot joins or leaves
KEEP_FOV_LIMIT = 120.0  # never wider than this, degrees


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
    f, r, u = view.basis()
    q = points[ok] - view.eye
    z, x, y = q @ f, np.abs(q @ r), np.abs(q @ u)
    rad = np.asarray(radius, dtype=np.float64)[ok]
    # In the plane of the line of sight and one picture axis, a sphere is
    # inside the edge plane at angle a when a >= its centre's angle plus
    # asin(radius / its distance within that plane).
    ax = np.arctan2(x, z) + np.arcsin(np.clip(rad / np.maximum(np.hypot(x, z), 1e-9), 0, 1))
    ay = np.arctan2(y, z) + np.arcsin(np.clip(rad / np.maximum(np.hypot(y, z), 1e-9), 0, 1))
    with np.errstate(invalid="ignore"):
        tx = np.where(ax < np.pi / 2, np.tan(np.minimum(ax, np.pi / 2 - 1e-9)), np.inf) / aspect
        ty = np.where(ay < np.pi / 2, np.tan(np.minimum(ay, np.pi / 2 - 1e-9)), np.inf)
    return float(np.max(np.maximum(tx, ty)) / (1 - margin))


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
    view: View, points: np.ndarray, radius: np.ndarray, weight: np.ndarray, aspect: float
) -> View:
    """``view`` (a blend between two shots) changed just enough to show the
    spheres ``points`` with ``radius``, each kept by its ``weight``.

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
    them, so a blend that needs no help is the plain blend."""
    w = np.asarray(weight, dtype=np.float64)
    points = view.target + w[:, None] * (np.atleast_2d(points) - view.target)
    radius = np.asarray(radius, dtype=np.float64) * w
    cap_deg = view.fov
    cap = math.tan(math.radians(cap_deg) / 2)
    if not tan_needed(view, points, radius, aspect) > cap:
        return view
    f = view.basis()[0]

    def pulled(d: float) -> View:
        return View(above_ground(view.eye - f * d), view.target, view.up, cap_deg)

    def fits(d: float) -> bool:
        return tan_needed(pulled(d), points, radius, aspect) <= cap

    reach = float(np.nanmax(np.linalg.norm(points - view.eye, axis=-1)))
    hi = max(reach, 1.0)
    while not fits(hi) and hi < 1e6:
        hi *= 2
    lo = 0.0
    for _ in range(32):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
    v = pulled(hi)
    need = tan_needed(v, points, radius, aspect)
    if need > cap:  # the ground stopped the eye
        limit = math.tan(math.radians(KEEP_FOV_LIMIT) / 2)
        v = View(v.eye, v.target, v.up, math.degrees(2 * math.atan(min(need, limit))))
    return v


class Director:
    """Owns the shots and gives the view for any time.

    With a ``TimeMap`` (``scene/tempo.py``) the director also knows the
    clip's slow motion and holds: ``view_pace`` gives the view of a frame
    by its pace, which adds what runs on video time (a blend counted in
    video seconds, a circling camera's turn, a hold's camera move) to the
    shot's view at the frame's flight time. ``view(t)`` keeps meaning the
    view at flight time ``t`` (at a hold: its first frame)."""

    def __init__(self, shots: Sequence[Shot], tempo=None) -> None:
        from flight_hud.scene.tempo import TimeMap

        if not shots:
            raise ValueError("at least one shot is needed")
        starts = [s.start for s in shots]
        if any(b <= a for a, b in itertools.pairwise(starts)):
            raise ValueError(f"shots must start in order, each later than the last: {starts}")
        self.shots = tuple(shots)
        self._starts = starts
        self.tempo = tempo if tempo is not None else TimeMap()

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
        tm = self.tempo
        return float(tm.flight(tm.pace(shot.start, "left") + shot.blend * tm.speed))

    def kept(self, i: int, s: float, tracks: Tracks) -> tuple[list[int], np.ndarray]:
        """Aircraft (indices) a share ``s`` (before easing) through the blend
        into shot ``i`` that the blend keeps in view, and how much
        (``keep_weights``)."""
        fa = self.shots[i - 1].camera.framed(tracks)
        fb = self.shots[i].camera.framed(tracks)
        idx = list(dict.fromkeys(fa + fb))
        return idx, keep_weights(ease(s), [k in fa for k in idx], [k in fb for k in idx])

    def blend_view(
        self, i: int, t: float, s: float, tracks: Tracks, pace: float | None = None
    ) -> View:
        """The view of the blend into shot ``i`` at flight time ``t``, a
        share ``s`` (0 to 1, before easing) of the way through it."""
        pace = t if pace is None else pace
        a = self.shots[i - 1].camera.view_at(t, pace, tracks)
        b = self.shots[i].camera.view_at(t, pace, tracks)
        v = blend_views(a, b, ease(s))
        if self.shots[i].keep and 0 < s < 1:
            idx, w = self.kept(i, s, tracks)
            points = tracks.positions(idx, np.array([t]))[:, 0]
            v = keep_in_view(v, points, tracks.radius[idx], w, tracks.aspect)
        return v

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
            v = self.shots[i].camera.view_at(t, pace, tracks)
        else:
            v = self.blend_view(i, t, share, tracks, pace)
        if self.tempo.identity:
            return v
        return self._hold_move(v, t, pace)

    def _hold_move(self, v: View, t: float, pace: float) -> View:
        """A hold's camera move about the point looked at: turned by
        ``orbit`` degrees and brought to ``push`` of the distance, eased over
        the hold and back over its release. A cut after the hold ends it."""
        move = self.tempo.camera_move(pace)
        if move is None:
            return v
        hold, amount = move
        if amount <= 0:
            return v
        if any(hold.at < s.start <= t and s.blend <= 0 for s in self.shots):
            return v
        angle = math.radians(hold.orbit * amount)
        c, s = math.cos(angle), math.sin(angle)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])  # about down: clockwise
        offset = turn @ (v.eye - v.target)
        offset *= 1.0 + (hold.push - 1.0) * amount
        up = turn @ v.up if abs(float(v.up[2])) < 0.999 else v.up
        return View(above_ground(v.target + offset), v.target, up, v.fov)


def describe_cameras() -> list[dict]:
    """Every camera mode with its options, for ``flight-hud scene cameras``."""
    import inspect

    from flight_hud.hud.catalogue import describe_options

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

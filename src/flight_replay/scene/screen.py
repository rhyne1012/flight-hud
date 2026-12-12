"""Where each aircraft is in the picture: what the 2D layer needs from the 3D one.

``Projector`` works from the camera's ``View`` and the aircraft poses alone
(no GPU), so the overlay can plan its labels over the whole flight before a
frame is drawn. For each aircraft at a time it gives the projected reference
point (the logged position), the projected silhouette (a fixed set of the
model's vertices: the extremes in 200 directions, which give the outline,
plus an even sample of the rest), and from those the bounding box, the size
on screen and the support function (how far the drawn aircraft reaches in a
screen direction). ``CoveragePass`` renders which pixels the aircraft cover,
on the GPU, so 2D marks can be drawn under them.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from flight_replay.scene.camera import View

NEAR_M = 0.3  # points nearer the camera than this are not drawn (the renderer's near plane)
# The graphics library's own field of view (the mean of width and height,
# ``renderer.library_fov``) is kept within these degrees: below 1 it is
# raised to 1 (0.5 and below: no perspective at all), above 179 lowered.
LIBRARY_FOV_RANGE = (1.0, 179.0)
OUTLINE_DIRECTIONS = 200
INTERIOR_POINTS = 200
POSITIONS_KEPT = 20_000  # per aircraft (``Projector.positions``)


def drawn_fov(vertical_deg: float, aspect: float) -> float:
    """The vertical field of view (degrees) the renderer draws when asked for
    ``vertical_deg`` in a frame of ``aspect`` (width / height): the same,
    unless the library's field of view would leave ``LIBRARY_FOV_RANGE``.
    In a portrait frame (9:16) the narrowest is then about 1.28 degrees."""
    k = (1 + aspect) / 2  # tan(library / 2) = k tan(vertical / 2), see library_fov
    lo, hi = (math.tan(math.radians(a) / 2) / k for a in LIBRARY_FOV_RANGE)
    t = min(max(math.tan(math.radians(vertical_deg) / 2), lo), hi)
    return math.degrees(2 * math.atan(t))


def drawn(view: View, aspect: float) -> View:
    """``view`` with the field of view the renderer can draw (``drawn_fov``),
    so the overlay projects the aircraft where the 3D frame shows them."""
    fov = drawn_fov(view.fov, aspect)
    return view if fov == view.fov else dataclasses.replace(view, fov=fov)


def camera_view(director, pace: float, tracks, size: tuple[int, int]) -> View:
    """The camera's view for the frame at ``pace`` as the renderer draws it
    (``drawn``). The renderer and the GPU-free projector both take their view
    here, so a plan made without a renderer is the plan made with one."""
    return drawn(director.view_pace(pace, tracks), size[0] / size[1])


def model_points(model, outline: int = OUTLINE_DIRECTIONS, interior: int = INTERIOR_POINTS):
    """Model vertices (N, 3), metres from the model's origin, in model axes:
    the farthest vertex in each of ``outline`` directions spread over the
    sphere, plus ``interior`` vertices taken at even steps."""
    verts = np.concatenate([p.positions for p in model.parts]).astype(np.float64) - model.origin
    k = np.arange(outline) + 0.5
    z = 1 - 2 * k / outline
    r = np.sqrt(1 - z * z)
    phi = k * math.pi * (3 - math.sqrt(5))
    dirs = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    extreme = np.unique(np.argmax(verts @ dirs.T, axis=0))
    step = max(1, len(verts) // interior)
    keep = np.union1d(extreme, np.arange(0, len(verts), step))
    return verts[keep]


@dataclass(frozen=True)
class OnScreen:
    """One aircraft in the picture at one time, in pixels (y down)."""

    key: str
    xy: np.ndarray  # projected reference point (2,)
    depth: float  # metres along the line of sight; NaN without data
    points: np.ndarray  # projected silhouette points (N, 2), only those in front
    radius: float = 0.0  # the drawn model's bounding sphere seen at its distance, px

    @property
    def visible(self) -> bool:
        return bool(np.isfinite(self.depth) and self.depth > NEAR_M and len(self.points))

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        if not len(self.points):
            x, y = self.xy
            return (x, y, x, y)
        lo, hi = self.points.min(0), self.points.max(0)
        return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    @property
    def size(self) -> float:
        """Diagonal of the bounding box, pixels."""
        x0, y0, x1, y1 = self.bbox
        return math.hypot(x1 - x0, y1 - y0)

    def support(self, u) -> float:
        """How far the drawn aircraft reaches from its reference point along
        the unit screen direction ``u``, pixels (at least 0)."""
        if not len(self.points):
            return 0.0
        return max(0.0, float(((self.points - self.xy) @ np.asarray(u, float)).max()))

    def support_many(self, dirs: np.ndarray) -> np.ndarray:
        """``support`` for directions (K, 2)."""
        if not len(self.points):
            return np.zeros(len(dirs))
        return np.maximum(0.0, ((self.points - self.xy) @ np.asarray(dirs, float).T).max(0))


class Projector:
    """The aircraft of a scene as the camera sees them.

    ``aircraft`` are ``renderer.Aircraft``; ``view`` maps a time to the
    camera's ``View``; ``origin`` is the scene's (lat, lon, ground).
    """

    def __init__(
        self,
        aircraft: Sequence,
        origin,
        size: tuple[int, int],
        view: Callable[[float], View],
        keys: Sequence[str] | None = None,
    ) -> None:
        self.aircraft = list(aircraft)
        self.origin = origin
        self.size = size
        self.view = view
        if keys is None:
            keys = [a.key or str(i) for i, a in enumerate(aircraft)]
        self.keys = list(keys)
        self._points = {}
        self._positions: dict[int, dict[float, np.ndarray]] = {}

    def _model_points(self, ac) -> np.ndarray:
        key = id(ac.model)
        if key not in self._points:
            self._points[key] = model_points(ac.model)
        return self._points[key]

    def project(self, view: View, ned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """NED points (N, 3) -> pixels (N, 2) and depth (N,); NaN pixels behind."""
        w, h = self.size
        xy, z = view.project(ned, w / h)
        px = np.stack([(xy[:, 0] + 1) / 2 * w, (1 - xy[:, 1]) / 2 * h], axis=-1)
        px[~(z > NEAR_M)] = np.nan
        return px, z

    def poses(self, i: int, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.aircraft[i].poses(np.asarray(times, float), self.origin)

    def at(self, t: float, view: View | None = None) -> list[OnScreen]:
        view = view or self.view(t)
        out = []
        for i in range(len(self.aircraft)):
            ned, rot = self.poses(i, np.array([t]))
            out.append(self.place(i, ned[0], rot[0], view))
        return out

    def place(self, i: int, ned: np.ndarray, rot: np.ndarray, view: View) -> OnScreen:
        ac = self.aircraft[i]
        key = self.keys[i]
        if not np.isfinite(ned).all():
            return OnScreen(key, np.full(2, np.nan), math.nan, np.zeros((0, 2)))
        body = self._model_points(ac) @ (ac.model.to_body.T * ac.scale)
        pts_ned = ned + body @ rot.T
        px, z = self.project(view, np.vstack([ned[None], pts_ned]))
        front = np.isfinite(px[1:]).all(axis=1)
        depth = float(z[0])
        focal = self.size[1] / 2 / math.tan(math.radians(view.fov) / 2)
        radius = ac.model.radius * ac.scale * focal / depth if depth > NEAR_M else 0.0
        return OnScreen(key, px[0], depth, px[1:][front], radius)

    def arrays(self, times: np.ndarray, views: Sequence[View]):
        """``at`` for many times at once, as arrays: reference points (A, T, 2),
        silhouette points (A, T, N, 2) and model radius (A, T), NaN where an
        aircraft is not drawn (no data, behind the camera) and, among the
        points, where a point is behind the camera. ``views[k]`` is the view
        at ``times[k]``. Each element equals what ``at`` gives."""
        times = np.asarray(times, float)
        t_n = len(times)
        bodies = [self._model_points(ac) @ (ac.model.to_body.T * ac.scale) for ac in self.aircraft]
        n_max = max((len(b) for b in bodies), default=0)
        a_n = len(self.aircraft)
        xy = np.full((a_n, t_n, 2), np.nan)
        pts = np.full((a_n, t_n, n_max, 2), np.nan)
        radius = np.full((a_n, t_n), np.nan)
        h = self.size[1]
        for i, ac in enumerate(self.aircraft):
            ned, rot = self.poses(i, times)
            body = bodies[i]
            world = ned[:, None, :] + np.einsum("nj,tkj->tnk", body, rot)  # (T, N, 3)
            for k, view in enumerate(views):
                if not np.isfinite(ned[k]).all():
                    continue
                px, z = self.project(view, np.vstack([ned[k][None], world[k]]))
                depth = float(z[0])
                front = np.isfinite(px[1:]).all(axis=1)
                if not (np.isfinite(depth) and depth > NEAR_M and front.any()):
                    continue
                xy[i, k] = px[0]
                pts[i, k, : len(body)] = px[1:]
                focal = h / 2 / math.tan(math.radians(view.fov) / 2)
                radius[i, k] = ac.model.radius * ac.scale * focal / depth
        return xy, pts, radius

    def reference_points(self, times: np.ndarray, views: Sequence[View]) -> np.ndarray:
        """Each aircraft's projected reference point at ``times`` (each seen
        with its own view): (A, T, 2), NaN without data or behind the camera."""
        times = np.asarray(times, float)
        out = np.full((len(self.aircraft), len(times), 2), np.nan)
        for i in range(len(self.aircraft)):
            ned, _ = self.poses(i, times)
            for k, view in enumerate(views):
                out[i, k] = self.project(view, ned[k][None])[0][0]
        return out

    def track(self, i: int, times: np.ndarray, view: View) -> np.ndarray:
        """Positions of aircraft ``i`` at ``times`` as pixels (N, 2); NaN
        where there is no data or the point is behind the camera."""
        px, _ = self.project(view, self.positions(i, times))
        return px

    def positions(self, i: int, times: np.ndarray) -> np.ndarray:
        """Positions NED (N, 3) of aircraft ``i`` at ``times``. Each time's
        position is kept: a trail samples the same flight times frame after
        frame, so a frame works out only the few that are new."""
        known = self._positions.setdefault(i, {})
        keys = np.asarray(times, float).tolist()
        new = list(dict.fromkeys(k for k in keys if k not in known))
        if new:
            if len(known) + len(new) > POSITIONS_KEPT:
                known.clear()
                new = list(dict.fromkeys(keys))
            ned, _ = self.poses(i, np.array(new))
            known.update(zip(new, ned, strict=True))
        if not keys:
            return np.zeros((0, 3))
        return np.array([known[k] for k in keys])


class CoveragePass:
    """Renders which pixels the aircraft cover: a second, small scene of
    plain copies of the aircraft meshes (sharing their geometry) drawn with
    the main camera, without supersampling. Alpha (H, W) uint8."""

    def __init__(self, renderer) -> None:
        import pygfx as gfx

        from flight_replay.scene.readback import Target

        self._renderer = renderer
        self._target = Target(renderer.size, "rgba8unorm")
        self._gfx = gfx.WgpuRenderer(self._target.texture, pixel_scale=1)
        self.scene = gfx.Scene()
        self._pairs = []
        material = gfx.MeshBasicMaterial(color="#ffffff")
        for ac in renderer.aircraft:
            group = gfx.Group()
            for mesh in ac._mesh.children:
                group.add(gfx.Mesh(mesh.geometry, material))
            self.scene.add(group)
            self._pairs.append((ac._mesh, group))
        w, h = renderer.size
        self._alpha = np.empty((h, w), np.uint8)
        self._submitted = False

    def submit(self) -> None:
        """Start the pass for the time the main renderer last drew, without
        waiting for it."""
        for source, copy in self._pairs:
            copy.visible = source.visible
            copy.local.matrix = source.local.matrix
        self._gfx.render(self.scene, self._renderer.camera)
        self._target.request()
        self._submitted = True

    def render(self) -> np.ndarray:
        """Coverage for the time the main renderer last drew (valid until the
        next call): the pass ``submit`` started, or a new one."""
        if not self._submitted:
            self.submit()
        self._submitted = False
        return self._target.read(self._alpha, channel=3)

"""Renders one picture of a fleet: many aircraft sharing one model.

**Instancing.** pygfx 0.18's ``InstancedMesh`` draws one geometry many
times in one call, each copy with its own matrix; it has no per-copy colour.
So the aircraft are sorted into bins of equal colour and opacity (colour
steps of 1/64 per channel, opacity steps of 0.05): each bin is one
``InstancedMesh`` (from a pool reused every frame, its material's colour
set to the bin's) with one material, holding as many copies as the fleet
has aircraft and drawing only the first ``count`` of them
(``instance_buffer.draw_range``). Every frame the matrices of the aircraft
of a bin are written to its buffer. Draw calls = bins in use, never more
than the aircraft; a fleet in group colours needs one per group.

**Trails** are one line (gaps between aircraft as NaN points) or, as
ribbons, one triangle mesh, both with a colour per point, rewritten every
frame. **Shadows** are one ``InstancedMesh`` per shadow layer with the
flattening matrix applied to each aircraft's matrix (``scene/shadow.py``).
"""

from __future__ import annotations

import numpy as np

from flight_replay.scene.camera import Director, Subject, Tracks, View
from flight_replay.scene.environment import Environment
from flight_replay.scene.frames import NED_TO_WORLD, ned_to_world, quat_to_dcm_many, srgb_to_linear
from flight_replay.scene.renderer import GpuError, _gpu_help, library_fov
from flight_replay.scene.shadow import GroundShadows

COLOR_STEPS = 64  # colour levels per channel of the bins
ALPHA_STEP = 0.05  # opacity step of the bins
TRAIL_RATE = 30.0  # trail points per second of trail
TRAIL_MIN_POINTS = 12


def held_positions(tracks, times: np.ndarray, rows=None) -> np.ndarray:
    """Positions (n, K, 3) at ``times``, the last one held after a flight's
    data ends (NaN before it starts). ``rows`` picks flights (default all)."""
    rows = np.arange(tracks.count) if rows is None else np.asarray(rows, dtype=np.int64)
    p, _ = tracks.sample(times, rows)
    if not np.isnan(p).any():
        return p
    for r in np.flatnonzero(np.isnan(p).any(axis=(1, 2))):
        i = rows[r]
        k = np.flatnonzero(np.isfinite(tracks.position[i]).all(axis=-1))
        if len(k):
            p[r, times > tracks.t[k[-1]]] = tracks.position[i, k[-1]]
    return p


def held_quats(tracks, times: np.ndarray, rows=None) -> np.ndarray:
    """Attitudes (n, K, 4) at ``times``, the last one held after a flight's
    data ends; level where unknown."""
    rows = np.arange(tracks.count) if rows is None else np.asarray(rows, dtype=np.int64)
    _, q = tracks.sample(times, rows)
    if np.isnan(q).any():
        for r in np.flatnonzero(np.isnan(q).any(axis=(1, 2))):
            i = rows[r]
            k = np.flatnonzero(np.isfinite(tracks.quat[i]).all(axis=-1))
            if len(k):
                q[r, times > tracks.t[k[-1]]] = tracks.quat[i, k[-1]]
    return np.where(np.isfinite(q), q, np.array([1.0, 0.0, 0.0, 0.0]))


def is_drawn(opacity: np.ndarray) -> np.ndarray:
    """Whether an aircraft of this opacity is drawn: its opacity bin is not
    empty (the renderer leaves out what rounds to nothing)."""
    return np.round(np.asarray(opacity) / ALPHA_STEP) > 0


def drawn_positions(panel, times, rows=None) -> np.ndarray:
    """Positions (n, K, 3) of a panel's flights at ``times`` as the renderer
    draws them at those very times, NaN where it does not draw them (before
    their data, faded out, lost and hidden, below the ground, invisible by
    their channel). The renderer, the cameras and the labels all use this."""
    times = np.atleast_1d(np.asarray(times, dtype=np.float64))
    rows = np.arange(panel.tracks.count) if rows is None else np.asarray(rows, dtype=np.int64)
    p = held_positions(panel.tracks, times, rows)
    p[~is_drawn(panel.style.opacity(times)[rows])] = np.nan
    return p


def instance_matrices(
    pos_ned: np.ndarray, quat: np.ndarray, to_body: np.ndarray, scale: float, origin: np.ndarray
) -> np.ndarray:
    """(N, 4, 4) matrices placing model-axes vertices (metres, relative to
    the model's origin already subtracted) at the aircraft poses."""
    rot = quat_to_dcm_many(quat)  # (N, 3, 3) body to NED
    m = np.zeros((len(pos_ned), 4, 4))
    m[:, :3, :3] = np.einsum("ij,njk,kl->nil", NED_TO_WORLD, rot, to_body) * scale
    m[:, :3, 3] = ned_to_world(pos_ned)
    m[:, 3, 3] = 1.0
    return m


class FleetTracks(Tracks):
    """``Tracks`` whose flights' positions are read for many flights at once
    (the camera asks for every flight at many times per frame), from the
    same sampler as the renderer (``drawn_positions``)."""

    def __init__(self, subjects, aspect, default, panel) -> None:
        super().__init__(subjects, aspect, default)
        self._panel = panel
        t = panel.tracks.t
        self._span = (float(t[0]), float(t[-1]))

    def positions(self, indices, times: np.ndarray) -> np.ndarray:
        indices = list(indices)
        n = self._panel.tracks.count
        times = np.clip(np.asarray(times, dtype=np.float64), *self._span)
        out = np.empty((len(indices), len(times), 3))
        flights = [k for k, i in enumerate(indices) if i < n]
        if flights:
            out[flights] = drawn_positions(self._panel, times, [indices[k] for k in flights])
        for k, i in enumerate(indices):
            if i >= n:
                out[k] = self.poses(i, times)[0]
        return out


def camera_tracks(panel, radius: float, aspect: float) -> Tracks:
    """The flights as the cameras see them: where they are drawn at the
    time asked, NaN where they are not (before their data, faded out, lost
    and hidden, below the ground), so a camera follows only what is shown.
    Reference paths are added as subjects that a shot can name; shots that
    name nothing frame the flights."""
    tracks = panel.tracks
    t = tracks.t
    subjects = []
    span = (float(t[0]), float(t[-1]))
    for i, key in enumerate(tracks.ids):

        def pose(times, i=i):
            p = drawn_positions(panel, times, [i])[0]
            q = held_quats(tracks, np.atleast_1d(np.asarray(times, dtype=np.float64)), [i])[0]
            return p, quat_to_dcm_many(q)

        subjects.append(Subject(key, pose, radius, span))
    for key, (rpos, rt) in panel.references.items():

        def ref_pose(times, rpos=rpos, rt=rt):
            times = np.asarray(times, dtype=np.float64)
            p = np.stack([np.interp(times, rt, rpos[:, k]) for k in range(3)], axis=-1)
            return p, np.repeat(np.eye(3)[None], len(times), axis=0)

        subjects.append(Subject(key, ref_pose, 0.0, span))
    return FleetTracks(subjects, aspect, list(range(tracks.count)), panel)


class FleetRenderer:
    """One picture of a fleet panel at ``size`` pixels.

    ``panel`` is a ``config.FleetPanel``; ``model`` the fleet's model (one
    part, already simplified); ``env`` the scene's ``[environment]``.
    """

    def __init__(self, panel, model, scale: float, size, env, supersample: float = 2.0) -> None:
        import pygfx as gfx
        from rendercanvas.offscreen import RenderCanvas

        self._gfx = gfx
        self.panel = panel
        self.tracks = panel.tracks
        self.style = panel.style
        self.model = model
        self.scale = scale
        self.size = (int(size[0]), int(size[1]))
        fc = panel.config.fleet
        self.trail = fc.trail
        self.director = Director(panel.shots)
        self.camera_tracks = camera_tracks(panel, model.radius * scale, size[0] / size[1])
        self._canvas = RenderCanvas(size=self.size, pixel_ratio=1)
        try:
            self._renderer = gfx.WgpuRenderer(
                self._canvas, pixel_scale=supersample, enable_stencil=True
            )
        except Exception as e:
            raise GpuError(_gpu_help(e)) from e
        self.scene = gfx.Scene()
        self.environment = Environment(env.palette, env.ground_style, env.grid.grid())
        self.scene.add(*self.environment.objects)
        self.scene.add(gfx.AmbientLight(intensity=0.55))
        softness = env.shadow_softness
        strength = env.shadow if fc.shadows else 0.0
        self.shadows = GroundShadows(env.sun_azimuth, env.sun_elevation, strength, softness)
        sun = gfx.DirectionalLight(intensity=2.2)
        sun.local.position = self.shadows.sun * 1000.0
        self.scene.add(sun)
        self.camera = gfx.PerspectiveCamera(50, size[0] / size[1], depth_range=(0.3, 200_000.0))
        part = model.parts[0]
        self._geometry = gfx.Geometry(
            positions=(part.positions - model.origin).astype(np.float32),
            indices=part.indices.astype(np.uint32),
            normals=part.normals.astype(np.float32),
        )
        self.n = self.tracks.count
        self._pool: dict[str, list] = {"solid": [], "blend": []}
        self._drawn = 0
        self._shadow_layers = []
        if self.shadows.enabled:
            shadow_geometry = gfx.Geometry(
                positions=self._geometry.positions.data.copy(),
                indices=self._geometry.indices.data.copy(),
            )
            for k, material in enumerate(self.shadows._materials, start=1):
                layer = gfx.InstancedMesh(shadow_geometry, material, max(self.n, 1))
                layer.render_order = k
                layer.instance_buffer.draw_range = (0, 0)
                self.scene.add(layer)
                self._shadow_layers.append(layer)
        self._trail_obj = None
        self._trail_points = 0
        if self.trail.length > 0 and self.n:
            self._trail_points = max(TRAIL_MIN_POINTS, int(self.trail.length * TRAIL_RATE) + 1)
            self._make_trail()
        self._canvas.request_draw(lambda: self._renderer.render(self.scene, self.camera))
        self.last_view: View | None = None
        self.last_opacity: np.ndarray | None = None
        self.last_positions: np.ndarray | None = None

    # --- trails ---------------------------------------------------------------------

    def _make_trail(self) -> None:
        gfx = self._gfx
        n, p = self.n, self._trail_points
        if self.trail.style == "line":
            count = n * (p + 1)  # a NaN point after each aircraft's trail
            self._trail_obj = gfx.Line(
                gfx.Geometry(
                    positions=np.full((count, 3), np.nan, np.float32),
                    colors=np.zeros((count, 4), np.float32),
                ),
                gfx.LineMaterial(
                    thickness=self.trail.width, color_mode="vertex", aa=True, alpha_mode="blend",
                    depth_write=False,
                ),
            )  # fmt: skip
        else:
            seg = np.arange(p - 1)
            base = (np.arange(n) * 2 * p)[:, None]
            a, b = base + 2 * seg, base + 2 * seg + 1
            c, d = a + 2, b + 2
            tri = np.concatenate([np.stack([a, b, c], -1), np.stack([b, d, c], -1)], axis=1)
            self._trail_obj = gfx.Mesh(
                gfx.Geometry(
                    positions=np.zeros((n * 2 * p, 3), np.float32),
                    colors=np.zeros((n * 2 * p, 4), np.float32),
                    indices=tri.reshape(-1, 3).astype(np.uint32),
                ),
                gfx.MeshBasicMaterial(
                    color_mode="vertex", side="both", alpha_mode="blend", depth_write=False,
                ),
            )  # fmt: skip
        self.scene.add(self._trail_obj)

    def _update_trail(self, t: float, opacity: np.ndarray) -> None:
        tr = self.trail
        n, p = self.n, self._trail_points
        times = np.linspace(t - tr.length, t, p)
        pos, _ = self.tracks.sample(times)  # (N, P, 3); NaN outside each flight's data
        pos[pos[..., 2] > 0.0] = np.nan  # nothing below the ground
        ramp = np.linspace(0.0, 1.0, p) ** 0.7 if tr.fade else np.ones(p)
        alpha = tr.opacity * ramp[None, :] * opacity[:, None]
        if tr.color == "history":
            rgb = self.style.colors(times)  # (N, P, 3)
        else:
            rgb = np.repeat(self.style.colors(t)[:, None], p, axis=1)
        lin = srgb_to_linear(rgb)
        geo = self._trail_obj.geometry
        if tr.style == "line":
            out = np.full((n, p + 1, 3), np.nan)
            out[:, :p] = ned_to_world(pos)
            out[opacity <= 0] = np.nan
            col = np.zeros((n, p + 1, 4))
            col[:, :p, :3] = lin
            col[:, :p, 3] = alpha
            geo.positions.data[:] = out.reshape(-1, 3)
            geo.colors.data[:] = col.reshape(-1, 4)
        else:
            _, q = self.tracks.sample(times)
            q = np.where(np.isfinite(q), q, np.array([1.0, 0.0, 0.0, 0.0]))
            right = quat_to_dcm_many(q.reshape(-1, 4))[:, :, 1].reshape(n, p, 3)
            width = tr.ribbon_width or self.model.span * self.scale
            ok = np.isfinite(pos).all(axis=-1) & (opacity[:, None] > 0)
            filled = _fill_along(np.where(ok[..., None], pos, np.nan))
            filled_r = _fill_along(np.where(ok[..., None], right, np.nan))
            filled = np.nan_to_num(filled)
            filled_r = np.nan_to_num(filled_r)
            sides = np.stack([filled - filled_r * width / 2, filled + filled_r * width / 2], 2)
            col = np.zeros((n, p, 2, 4))
            col[..., :3] = lin[:, :, None]
            col[..., 3] = np.where(ok, alpha, 0.0)[:, :, None]
            geo.positions.data[:] = ned_to_world(sides).reshape(-1, 3)
            geo.colors.data[:] = col.reshape(-1, 4)
        geo.positions.update_full()
        geo.colors.update_full()

    # --- aircraft ---------------------------------------------------------------------

    def _mesh(self, kind: str, k: int):
        """The ``k``-th pooled mesh of ``kind`` (solid or blend). Meshes are
        reused frame to frame with their colour changed: a new material
        would compile a new pipeline, which costs far more than a frame."""
        pool = self._pool[kind]
        while len(pool) <= k:
            gfx = self._gfx
            solid = kind == "solid"
            material = gfx.MeshPhongMaterial(
                shininess=20, specular="#333333", alpha_mode="solid" if solid else "blend",
                depth_write=solid,
            )  # fmt: skip
            mesh = gfx.InstancedMesh(self._geometry, material, max(self.n, 1))
            mesh.instance_buffer.draw_range = (0, 0)
            self.scene.add(mesh)
            pool.append(mesh)
        return pool[k]

    def _update_aircraft(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        times = np.array([t])
        pos = held_positions(self.tracks, times)[:, 0]
        quat = held_quats(self.tracks, times)[:, 0]
        opacity = self.style.opacity(t)
        rgb = self.style.colors(t)
        shown = is_drawn(opacity) & np.isfinite(pos).all(axis=-1)
        mats = instance_matrices(
            np.nan_to_num(pos), quat, self.model.to_body, self.scale, self.model.origin
        )
        qc = np.clip(np.round(rgb * (COLOR_STEPS - 1)), 0, COLOR_STEPS - 1).astype(int)
        qa = np.clip(np.round(opacity / ALPHA_STEP), 0, round(1 / ALPHA_STEP)).astype(int)
        groups: dict[tuple, list[int]] = {}
        for i in np.flatnonzero(shown & (qa > 0)):
            groups.setdefault((*qc[i], qa[i]), []).append(i)
        used = {"solid": 0, "blend": 0}
        full = round(1 / ALPHA_STEP)
        for key, rows in groups.items():
            kind = "solid" if key[3] >= full else "blend"
            mesh = self._mesh(kind, used[kind])
            used[kind] += 1
            mesh.visible = True
            mesh.material.color = tuple(float(c) / (COLOR_STEPS - 1) for c in key[:3])
            mesh.material.opacity = min(1.0, key[3] * ALPHA_STEP)
            buf = mesh.instance_buffer
            k = len(rows)
            buf.data["matrix"][:k] = mats[rows].transpose(0, 2, 1)
            buf.update_range(0, k)
            buf.draw_range = (0, k)
        for kind, pool in self._pool.items():
            for mesh in pool[used[kind] :]:
                mesh.visible = False
        self._drawn = len(groups)
        if self._shadow_layers:
            cast = shown & (opacity >= 0.5) & (pos[:, 2] <= 0.0)
            rows = np.flatnonzero(cast)
            for layer, flatten in zip(self._shadow_layers, self.shadows._flatten, strict=True):
                buf = layer.instance_buffer
                k = len(rows)
                if k:
                    m = np.einsum("ij,njk->nik", flatten, mats[rows])
                    buf.data["matrix"][:k] = m.transpose(0, 2, 1)
                    buf.update_range(0, k)
                buf.draw_range = (0, k)
        return pos, opacity

    # --- frame ---------------------------------------------------------------------

    def view(self, t: float) -> View:
        return self.director.view(t, self.camera_tracks)

    def _aim(self, view: View) -> None:
        eye_w = ned_to_world(view.eye)
        self.camera.local.position = tuple(eye_w)
        self.camera.world.reference_up = tuple(ned_to_world(view.basis()[2]))
        self.camera.look_at(tuple(ned_to_world(view.target)))
        self.camera.fov = library_fov(view.fov, self.camera.aspect, self.size[0] / self.size[1])
        self.environment.place(eye_w)

    def render(self, t: float) -> np.ndarray:
        """The picture at scene time ``t``, (H, W, 4) uint8 RGBA."""
        pos, opacity = self._update_aircraft(t)
        if self._trail_obj is not None:
            self._update_trail(t, opacity)
        view = self.view(t)
        self._aim(view)
        self.last_view, self.last_opacity, self.last_positions = view, opacity, pos
        return np.asarray(self._canvas.draw())

    @property
    def draw_calls(self) -> int:
        """Aircraft bins drawn in the last frame."""
        return self._drawn


def _fill_along(a: np.ndarray) -> np.ndarray:
    """NaN points (N, P, 3) replaced by the nearest finite point of the same
    row (forward, then backward), so a ribbon folds to nothing there."""
    out = a.copy()
    ok = np.isfinite(out).all(axis=-1)
    _n, p = ok.shape
    idx = np.where(ok, np.arange(p)[None], -1)
    fwd = np.maximum.accumulate(idx, axis=1)
    rev = np.where(ok, np.arange(p)[None], p)
    bwd = np.minimum.accumulate(rev[:, ::-1], axis=1)[:, ::-1]
    pick = np.where(fwd >= 0, fwd, np.where(bwd < p, bwd, 0))
    return np.take_along_axis(out, pick[..., None], axis=1)

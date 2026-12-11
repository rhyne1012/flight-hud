"""The scoring cone of a one-on-one dogfight, as a translucent volume.

The rule (the duel referee): an aircraft scores while its opponent is

- within ``half_angle_deg`` (strictly less) of its nose, the body x axis,
  which depends on pitch and heading only, not on roll; and
- at a straight-line distance from ``near_m`` to ``far_m`` (both included).

So the zone is a cone with its apex at the aircraft, cut by two spheres
round the apex: its ends are spherical caps, not flat discs. Nearer than
``near_m`` does not score and is not drawn. Scoring time adds up while the
condition holds; one second of it wins.

The volume is drawn by a small shader of its own: for every pixel it
follows the view ray through the zone and adds up a density along it, so
the picture depends on how much of the zone the eye looks through. Each
*look* (``LOOKS``) is a set of densities, colours and thin lines; they are
candidates of a look study and are chosen by name.

Every ray is split into a front half, drawn by the near side of the
enclosing shape, and a back half, drawn by its far side. Both are depth
tested, so an aircraft inside the zone hides the back half and is covered by
the front half only. The camera may be inside the zone. The ground clips the
zone where the two meet.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import ClassVar

import numpy as np

from flight_hud.scene.frames import NED_TO_WORLD, ned_to_world, srgb_to_linear

SEGMENTS = 96  # sides of the enclosing shape
RING_POINTS = 129
GREEN = "#3fbf6a"  # scoring now: the flight-deck colour for an engaged mode
WIN_WHITE = "#ffffff"


@dataclass(frozen=True)
class ConeGeometry:
    """The zone, in metres and degrees (the referee's ``ang_max``, ``d_min``,
    ``d_max``). ``caps`` is ``"sphere"`` (the rule) or ``"flat"`` (end discs
    at those distances along the axis, as the old replay add-on drew them)."""

    half_angle_deg: float = 10.0
    near_m: float = 20.0
    far_m: float = 40.0
    caps: str = "sphere"

    def __post_init__(self) -> None:
        if not 0 < self.half_angle_deg < 60:
            raise ValueError("half_angle_deg must be between 0 and 60")
        if not 0 < self.near_m < self.far_m:
            raise ValueError("need 0 < near_m < far_m")
        if self.caps not in ("sphere", "flat"):
            raise ValueError("caps must be 'sphere' or 'flat'")

    @property
    def half_angle(self) -> float:
        return float(np.radians(self.half_angle_deg))

    def rim(self, distance: float) -> tuple[float, float]:
        """Axial position and radius of the zone's edge circle at a distance."""
        a = self.half_angle
        if self.caps == "flat":
            return distance, distance * np.tan(a)
        return distance * np.cos(a), distance * np.sin(a)


# --- the rule ---------------------------------------------------------------


def nose_axis(r_body_earth: np.ndarray) -> np.ndarray:
    """Unit nose direction(s), NED, from body-to-earth rotation(s) (..., 3, 3)."""
    return np.asarray(r_body_earth, dtype=np.float64)[..., :, 0]


def off_angle(apex: np.ndarray, axis: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Angle (rad) between the axis and the line from the apex to the point."""
    los = np.asarray(point, dtype=np.float64) - np.asarray(apex, dtype=np.float64)
    d = np.linalg.norm(los, axis=-1)
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax, axis=-1, keepdims=True)
    c = np.sum(los * ax, axis=-1) / np.maximum(d, 1e-6)
    return np.arccos(np.clip(c, -1.0, 1.0))


def in_zone(
    apex: np.ndarray, axis: np.ndarray, point: np.ndarray, geometry: ConeGeometry | None = None
) -> np.ndarray:
    """Whether the point is in the zone, by the referee's test (any one frame
    of axes, the same for all three arguments)."""
    g = geometry or ConeGeometry()
    los = np.asarray(point, dtype=np.float64) - np.asarray(apex, dtype=np.float64)
    off = off_angle(apex, axis, point)
    if g.caps == "flat":
        ax = np.asarray(axis, dtype=np.float64)
        ax = ax / np.linalg.norm(ax, axis=-1, keepdims=True)
        d = np.sum(los * ax, axis=-1)
    else:
        d = np.linalg.norm(los, axis=-1)
    return (off < g.half_angle) & (d >= g.near_m) & (d <= g.far_m)


def scoring_level(flight, t: float, ramp_s: float = 0.15) -> float:
    """How far the scoring state has changed at time ``t``, 0 to 1: the mean
    of the ``user.Scoring`` channel over the last ``ramp_s`` seconds, so a
    change takes that long and needs no memory of earlier frames."""
    if not flight.has("user.Scoring"):
        return 0.0
    times = np.linspace(t - ramp_s, t, 16) if ramp_s > 0 else np.array([t])
    v = flight.sample_many(times, ("user.Scoring",))["user.Scoring"]
    v = np.where(np.isfinite(v), v, 0.0)
    return float(np.clip(np.mean(v > 0.5), 0.0, 1.0))


def has_won(flight, t: float, win_s: float = 1.0) -> bool:
    """Whether the summed scoring time (``user.ScoreTime``) has reached a win."""
    if not flight.has("user.ScoreTime"):
        return False
    v = flight.sample_many(np.array([t]), ("user.ScoreTime",))["user.ScoreTime"][0]
    return bool(np.isfinite(v) and v >= win_s - 0.05)


# --- looks -------------------------------------------------------------------


@dataclass(frozen=True)
class ConeLook:
    """How the zone is drawn. Densities are per metre of view ray (an optical
    depth of 1 lets 37 % of the light behind through).

    - ``body``: density inside the zone; seen through, the opacity grows with
      the length of the ray inside it (thickest through the middle, nothing
      at the silhouette). ``core`` > 0 thins it towards the wall as
      (1 - u^2)^core, u = angle off the axis / half angle.
    - ``shell``: density in a layer ``shell_width`` (fraction of the half
      angle) inside the wall; seen edge-on it is thick, so it draws a rim.
    - ``far_fade``: density at the far end relative to the near end.
    - ``soft``: edge softness: radial (fraction of the half angle), near and
      far (metres).
    - ``cap``: density in a layer ``cap_width`` metres thick just inside each
      end cap (the far one times ``cap_far``), so the two ends read as
      surfaces.
    - ``band``: opacity of a soft outline where the view ray only grazes
      the side wall (closest to the axis beyond 1 - ``band_width`` of the
      half angle), in the edge colour; it depends on the view, so it marks
      the silhouette without clouding the inside as a shell does face-on.
    - ``tint``: 0 neutral white, 1 the owner's colour; ``scoring_gain``
      multiplies the densities while scoring, when the colour turns green.
    - ``edge``: colour of the shell and the cap layers ("" = the fill
      colour); a grey-blue darker than the fill dims a bright sky or haze
      behind the outline instead of whitening it. ``edge_tint`` mixes the
      owner's colour into it.
    - lines (screen pixels wide; alpha 0 = none): rings round the zone at
      ``rings`` (metres), the two silhouette lines along its side, and a
      faint axis from the nose to the near end.
    """

    body: float = 0.0
    core: float = 0.0
    shell: float = 0.0
    shell_width: float = 0.15
    far_fade: float = 0.5
    cap: float = 0.0
    cap_width: float = 0.8
    cap_far: float = 0.7
    band: float = 0.0
    band_width: float = 0.12
    soft: tuple[float, float, float] = (0.04, 0.3, 1.5)
    tint: float = 0.0
    neutral: str = "#f4f6f8"
    edge: str = ""
    edge_tint: float = 0.0
    scoring_gain: float = 1.5
    green_mix: float = 0.75
    rings: tuple[float, ...] = (20.0, 40.0)
    ring_alpha: float = 0.0
    ring_width: float = 1.2
    ring_back: float = 0.35  # alpha of the far side of a ring relative to the near side
    silhouette_alpha: float = 0.0
    axis_alpha: float = 0.0
    steps: int = 48
    note: str = ""


LOOKS: dict[str, ConeLook] = {
    "veil": ConeLook(
        body=0.026,
        far_fade=0.5,
        soft=(0.03, 0.25, 1.0),
        tint=0.15,
        neutral="#e4e8ec",
        rings=(20.0, 40.0),
        ring_alpha=0.6,
        ring_width=1.1,
        steps=24,
        note="quiet neutral veil, opacity from the path length; thin rings at 20 and 40 m",
    ),
    "mist": ConeLook(
        body=0.06,
        core=0.8,
        far_fade=0.35,
        soft=(0.06, 1.0, 5.0),
        tint=0.2,
        neutral="#eceeed",
        scoring_gain=1.3,
        rings=(20.0, 40.0),
        ring_alpha=0.28,
        ring_width=1.0,
        ring_back=0.2,
        steps=32,
        note="soft core thinning to nothing at the wall and the far end; faint end rings",
    ),
    "tinted": ConeLook(
        body=0.03,
        far_fade=0.45,
        soft=(0.03, 0.25, 1.5),
        tint=0.55,
        rings=(20.0, 30.0, 40.0),
        ring_alpha=0.5,
        ring_width=1.0,
        axis_alpha=0.5,
        steps=24,
        note="owner colour at low saturation, path-length opacity; rings at 20/30/40 m "
        "and a faint axis from the nose",
    ),
    "outline": ConeLook(
        body=0.01,
        far_fade=0.6,
        soft=(0.02, 0.2, 0.8),
        tint=0.35,
        rings=(20.0, 40.0),
        ring_alpha=0.75,
        ring_width=1.2,
        silhouette_alpha=0.6,
        steps=16,
        note="technical outline: silhouette lines and end rings over a faint fill",
    ),
    "rim": ConeLook(
        body=0.003,
        shell=0.35,
        shell_width=0.06,
        far_fade=0.5,
        soft=(0.03, 0.3, 1.5),
        tint=0.5,
        rings=(20.0, 40.0),
        ring_alpha=0.35,
        ring_width=1.0,
        note="Fresnel-like shell, clear centre and dense silhouette (for comparison)",
    ),
    # Round two: misty like veil, but the shape reads in one still.
    "haze": ConeLook(
        body=0.028,
        far_fade=0.9,
        cap=0.035,
        cap_width=1.0,
        band=0.16,
        band_width=0.16,
        soft=(0.03, 0.25, 1.0),
        tint=0.3,
        neutral="#d4dbe2",
        edge="#8e9aa8",
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.6,
        ring_width=1.2,
        steps=32,
        note="veil made clearer: even mist along the length, a faint grey-blue outline and caps",
    ),
    "capped": ConeLook(
        body=0.024,
        far_fade=0.9,
        cap=0.12,
        cap_width=1.0,
        band=0.2,
        band_width=0.14,
        soft=(0.03, 0.25, 1.0),
        tint=0.35,
        neutral="#d4dbe2",
        edge="#7d8a99",
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.75,
        ring_width=1.5,
        ring_back=0.3,
        steps=40,
        note="even mist with denser layers at the 20 and 40 m caps and firmer end rings",
    ),
    "contour": ConeLook(
        body=0.022,
        far_fade=0.9,
        cap=0.07,
        cap_width=1.0,
        band=0.3,
        band_width=0.1,
        soft=(0.03, 0.25, 1.0),
        tint=0.35,
        neutral="#d4dbe2",
        edge="#718091",
        edge_tint=0.15,
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.7,
        ring_width=1.3,
        silhouette_alpha=0.3,
        steps=40,
        note="mist with a soft grey-blue outline, cap layers, rings and faint silhouette lines",
    ),
    "sheath": ConeLook(
        body=0.01,
        far_fade=0.85,
        cap=0.05,
        cap_width=1.0,
        band=0.42,
        band_width=0.22,
        soft=(0.03, 0.3, 1.0),
        tint=0.3,
        neutral="#dde2e7",
        edge="#8d99a6",
        edge_tint=0.12,
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.55,
        ring_width=1.2,
        steps=40,
        note="rim made soft: a broad grey outline instead of a bright shell, a clear inside",
    ),
}


def _linear(color: str) -> np.ndarray:
    c = color.lstrip("#")
    srgb = np.array([int(c[i : i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return srgb_to_linear(srgb)


def edge_color(look: ConeLook, owner: str, level: float) -> np.ndarray:
    """Colour (linear RGB) of the shell and the cap layers."""
    if not look.edge:
        return look_colors(look, owner, level)[0]
    base = _linear(look.edge)
    idle = np.clip(base + (_linear(owner) - base) * look.edge_tint, 0.0, 1.0)
    green = base + (_linear(GREEN) - base) * look.green_mix
    return idle + (green - idle) * level


def look_colors(look: ConeLook, owner: str, level: float, won: bool = False):
    """Fill colour and line colour (linear RGB) and the density gain."""
    neutral = _linear(look.neutral)
    # Low saturation: the owner's colour mixed into a light neutral.
    idle = neutral + (_linear(owner) * 1.6 - neutral) * look.tint * 0.6
    idle = np.clip(idle, 0.0, 1.0)
    green = neutral + (_linear(GREEN) - neutral) * look.green_mix
    fill = idle + (green - idle) * level
    line_idle = neutral + (_linear(owner) - neutral) * min(1.0, look.tint * 1.2)
    line = line_idle + (_linear(GREEN) - line_idle) * level
    gain = 1.0 + (look.scoring_gain - 1.0) * level
    return fill, line, gain


# --- the scene object ----------------------------------------------------------


def _basis(axis_world: np.ndarray) -> np.ndarray:
    """Rotation whose third column is the axis (local z -> axis)."""
    z = np.asarray(axis_world, dtype=np.float64)
    z = z / np.linalg.norm(z)
    helper = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class ScoringCone:
    """One aircraft's zone: the volume plus its thin lines, in one group.

    Add ``cone.group`` to a scene, then per frame call ``set_pose`` (apex and
    axis in world axes), ``set_state`` and ``set_camera``.
    """

    def __init__(
        self,
        owner_color: str,
        look: str | ConeLook = "veil",
        geometry: ConeGeometry | None = None,
        ground_y: float = 0.0,
    ) -> None:
        import pygfx as gfx

        if isinstance(look, str):
            if look not in LOOKS:
                raise ValueError(f"unknown cone look {look!r}; choose from {', '.join(LOOKS)}")
            look = LOOKS[look]
        self.look = look
        self.geometry = geometry or ConeGeometry()
        self.owner_color = owner_color
        self.ground_y = ground_y
        self._rot = np.eye(3)
        self._apex = np.zeros(3)
        self._level = 0.0
        self._won = False
        Volume, Material = _gfx_classes()
        self.material = Material()
        self.volume = Volume(self.material)
        # Drawn after the other see-through objects (the trails), which do
        # not write depth: a trail inside or behind the zone is seen through it.
        self.group = gfx.Group()
        self.group.render_order = 1
        self.group.add(self.volume)
        line = {"aa": True, "alpha_mode": "blend", "depth_write": False}
        g = self.geometry

        self._rings = []
        if look.ring_alpha > 0:
            phi = np.linspace(0, 2 * np.pi, RING_POINTS)
            self._ring_phi = phi
            for dist in look.rings:
                z, r = g.rim(dist)
                pos = np.stack([r * np.cos(phi), r * np.sin(phi), np.full_like(phi, z)], -1)
                obj = gfx.Line(
                    gfx.Geometry(
                        positions=pos.astype(np.float32),
                        colors=np.ones((len(phi), 4), np.float32),
                    ),
                    gfx.LineMaterial(thickness=look.ring_width, color_mode="vertex", **line),
                )
                self._rings.append((dist, obj))
                self.group.add(obj)
        self._silhouette = None
        if look.silhouette_alpha > 0:
            self._silhouette = gfx.Line(
                gfx.Geometry(
                    positions=np.zeros((4, 3), np.float32),
                    colors=np.ones((4, 4), np.float32),
                ),
                gfx.LineSegmentMaterial(thickness=look.ring_width, color_mode="vertex", **line),
            )
            self.group.add(self._silhouette)
        self._axis = None
        if look.axis_alpha > 0:
            n = 24
            pos = np.zeros((n, 3), np.float32)
            pos[:, 2] = np.linspace(0.0, g.rim(g.near_m)[0], n)
            self._axis = gfx.Line(
                gfx.Geometry(positions=pos, colors=np.ones((n, 4), np.float32)),
                gfx.LineMaterial(thickness=1.0, color_mode="vertex", **line),
            )
            self.group.add(self._axis)
        self._apply()

    # -- per frame

    def set_pose(self, apex_world: np.ndarray, axis_world: np.ndarray) -> None:
        self._apex = np.asarray(apex_world, dtype=np.float64)
        self._rot = _basis(axis_world)
        m = np.eye(4)
        m[:3, :3] = self._rot
        m[:3, 3] = self._apex
        self.group.local.matrix = m

    def set_state(self, level: float, won: bool = False) -> None:
        """``level`` 0 = not scoring, 1 = scoring (in between while it changes)."""
        level = float(np.clip(level, 0.0, 1.0))
        if level != self._level or won != self._won:
            self._level, self._won = level, won
            self._apply()

    def set_camera(self, eye_world: np.ndarray) -> None:
        """Shade the far side of the rings and place the silhouette lines."""
        local = self._rot.T @ (np.asarray(eye_world, dtype=np.float64) - self._apex)
        _, line, _ = look_colors(self.look, self.owner_color, self._level, self._won)
        lk = self.look
        if self._rings:
            phi_c = np.arctan2(local[1], local[0])
            rho_c = np.hypot(local[0], local[1])
            for dist, obj in self._rings:
                r = self.geometry.rim(dist)[1]
                # The near side of the ring faces the camera: the ring point's
                # outward normal has a positive component towards the eye.
                facing = rho_c * np.cos(self._ring_phi - phi_c) - r
                front = np.clip(0.5 + facing / max(abs(rho_c), r, 1e-3) * 4.0, 0.0, 1.0)
                if rho_c < r * 0.999 and local[2] > 0:
                    front[:] = 1.0  # looking from inside the cone: all of it is near
                alpha = lk.ring_alpha * (lk.ring_back + (1 - lk.ring_back) * front)
                col = line
                if self._won and dist == max(lk.rings):
                    col, alpha = _linear(WIN_WHITE), np.maximum(alpha, 0.9)
                buf = obj.geometry.colors
                buf.data[:, :3] = col
                buf.data[:, 3] = alpha
                buf.update_full()
        if self._silhouette is not None:
            self._place_silhouette(local, line)
        if self._axis is not None:
            buf = self._axis.geometry.colors
            n = len(buf.data)
            buf.data[:, :3] = line
            buf.data[:, 3] = lk.axis_alpha * np.linspace(0.15, 1.0, n) ** 1.5
            buf.update_full()

    def _place_silhouette(self, eye_local: np.ndarray, color: np.ndarray) -> None:
        g, lk = self.geometry, self.look
        rho = np.hypot(eye_local[0], eye_local[1])
        c = np.tan(g.half_angle) * eye_local[2] / max(rho, 1e-6)
        pos = self._silhouette.geometry.positions
        cols = self._silhouette.geometry.colors
        if abs(c) >= 1.0:  # seen along the axis: no side outline
            cols.data[:, 3] = 0.0
            cols.update_full()
            return
        phi_c = np.arctan2(eye_local[1], eye_local[0])
        zn, rn = g.rim(g.near_m)
        zf, rf = g.rim(g.far_m)
        for k, sign in enumerate((1.0, -1.0)):
            phi = phi_c + sign * np.arccos(c)
            u = np.array([np.cos(phi), np.sin(phi), 0.0])
            pos.data[2 * k] = u * rn + np.array([0, 0, zn])
            pos.data[2 * k + 1] = u * rf + np.array([0, 0, zf])
        pos.update_full()
        cols.data[:, :3] = color
        cols.data[:, 3] = lk.silhouette_alpha * np.array([1.0, 0.55, 1.0, 0.55])
        cols.update_full()

    def _apply(self) -> None:
        lk, g = self.look, self.geometry
        fill, _, gain = look_colors(lk, self.owner_color, self._level, self._won)
        m = self.material
        m.set(
            geo=(np.tan(g.half_angle), g.near_m, g.far_m, 1.0 if g.caps == "flat" else 0.0),
            soft=(*lk.soft, self.ground_y),
            dens=(lk.body * gain, lk.shell * gain, lk.shell_width, lk.far_fade),
            prof=(lk.core, float(lk.steps), lk.band_width, 0.0),
            caps=(lk.cap * gain, lk.cap_width, lk.cap_far, lk.band),
            color=(*fill, 1.0),
            edge=(*edge_color(lk, self.owner_color, self._level), 1.0),
        )


def attach_cones(
    renderer,
    look: str | ConeLook = "veil",
    geometry: ConeGeometry | None = None,
    colors: list[str] | None = None,
    ramp_s: float = 0.15,
) -> list[ScoringCone]:
    """A cone for every aircraft of a ``SceneRenderer``, kept up to date at
    every frame (the renderer's ``updaters``). The state comes from the
    aircraft's ``user.Scoring`` and ``user.ScoreTime`` channels, if any.
    The ground is the renderer's world height zero."""
    cones = []
    for i, ac in enumerate(renderer.aircraft):
        cone = ScoringCone(colors[i] if colors else ac.color, look, geometry, 0.0)
        renderer.scene.add(cone.group)
        cones.append(cone)

    def update(t: float) -> None:
        eye = np.asarray(renderer.camera.local.position, dtype=np.float64)
        for ac, cone in zip(renderer.aircraft, cones, strict=True):
            ned, rot = ac.poses(np.array([t]), renderer.origin)
            ok = bool(np.isfinite(ned).all())
            cone.group.visible = ok
            if not ok:
                continue
            cone.set_pose(ned_to_world(ned[0]), NED_TO_WORLD @ nose_axis(rot[0]))
            cone.set_state(scoring_level(ac.flight, t, ramp_s), has_won(ac.flight, t))
            cone.set_camera(eye)

    renderer.updaters.append(update)
    return cones


def with_look(name: str, **changes) -> ConeLook:
    """A named look with some fields changed (for trying variants)."""
    return replace(LOOKS[name], **changes)


# --- the GPU side ----------------------------------------------------------------


@lru_cache(maxsize=1)
def _gfx_classes():
    """The world object, material and shader of the volume. Made on first
    use so that this module can be imported without the graphics library."""
    import pygfx as gfx
    import wgpu
    from pygfx.renderers.wgpu import BaseShader, Binding, register_wgpu_render_function

    class ConeVolumeMaterial(gfx.Material):
        """Uniforms of the volume; blended with premultiplied colour."""

        uniform_type: ClassVar[dict[str, str]] = dict(
            gfx.Material.uniform_type,
            geo="4xf4",  # tan(half angle), near, far, flat caps
            soft="4xf4",  # radial, near (m), far (m), ground height (world y)
            dens="4xf4",  # body, shell, shell width, far fade
            prof="4xf4",  # core, steps, outline band width
            caps="4xf4",  # cap layer density, width (m), far cap share, band alpha
            color="4xf4",  # linear RGB of the body
            edge="4xf4",  # linear RGB of the shell and the cap layers
        )

        def __init__(self) -> None:
            super().__init__(
                alpha_config={
                    "method": "blended",
                    "color_src": "one",
                    "color_dst": "one-minus-src-alpha",
                    "alpha_src": "one",
                    "alpha_dst": "one-minus-src-alpha",
                },
                depth_test=True,
                depth_write=False,
                render_queue=3000,
            )

        def set(self, **values) -> None:
            for k, v in values.items():
                self.uniform_buffer.data[k] = v
            self.uniform_buffer.update_full()

    class ConeVolume(gfx.WorldObject):
        """The enclosing shape is made in the vertex shader; no geometry."""

        def __init__(self, material) -> None:
            super().__init__(None, material)

    @register_wgpu_render_function(ConeVolume, ConeVolumeMaterial)
    class ConeVolumeShader(BaseShader):
        type = "render"

        def get_bindings(self, wobject, shared, scene):
            bindings = {
                0: Binding("u_stdinfo", "buffer/uniform", shared.uniform_buffer),
                1: Binding("u_wobject", "buffer/uniform", wobject.uniform_buffer),
                2: Binding("u_material", "buffer/uniform", wobject.material.uniform_buffer),
            }
            self.define_bindings(0, bindings)
            return {0: bindings}

        def get_pipeline_info(self, wobject, shared):
            return {
                "primitive_topology": wgpu.PrimitiveTopology.triangle_list,
                "cull_mode": wgpu.CullMode.none,
            }

        def get_render_info(self, wobject, shared):
            return {"indices": (SEGMENTS * 12, 1)}

        def get_code(self):
            return _WGSL.replace("SEGMENTS_U", f"{SEGMENTS}u")

    return ConeVolume, ConeVolumeMaterial


_WGSL = """
{$ include 'pygfx.std.wgsl' $}

struct VertexInput {
    @builtin(vertex_index) index : u32,
};

// The enclosing shape in cone axes (apex at 0, axis +z): a truncated cone
// a little larger than the zone, its sides circumscribing the round shape.
fn shape() -> vec4<f32> {
    let tan_a = u_material.geo.x * (1.0 + 2.0 * u_material.soft.x);
    let near = max(u_material.geo.y - 2.0 * u_material.soft.y, 0.05);
    let far = u_material.geo.z + 2.0 * u_material.soft.z;
    let cos_a = inverseSqrt(1.0 + tan_a * tan_a);
    let zn = near * cos_a;
    let grow = 1.0 / cos(PI / f32(SEGMENTS_U));
    return vec4<f32>(zn, zn * tan_a * grow, far, far * tan_a * grow);
}

@vertex
fn vs_main(in: VertexInput) -> Varyings {
    // Per side: a near cap triangle, two side triangles, a far cap triangle.
    var ring = array<u32, 12>(0u, 1u, 1u, 1u, 1u, 2u, 1u, 2u, 2u, 3u, 2u, 2u);
    var next = array<u32, 12>(0u, 1u, 0u, 0u, 1u, 1u, 0u, 1u, 0u, 0u, 0u, 1u);
    let seg = in.index / 12u;
    let k = in.index % 12u;
    let s = shape();
    let a = 2.0 * PI * f32(seg + next[k]) / f32(SEGMENTS_U);
    var p = vec3<f32>(0.0, 0.0, s.x);
    let r = ring[k];
    if (r == 1u) {
        p = vec3<f32>(s.y * cos(a), s.y * sin(a), s.x);
    } else if (r == 2u) {
        p = vec3<f32>(s.w * cos(a), s.w * sin(a), s.z);
    } else if (r == 3u) {
        p = vec3<f32>(0.0, 0.0, s.z);
    }
    let world = u_wobject.world_transform * vec4<f32>(p, 1.0);
    let ndc = u_stdinfo.projection_transform * u_stdinfo.cam_transform * world;
    var varyings: Varyings;
    varyings.position = vec4<f32>(ndc);
    varyings.world_pos = vec3<f32>(world.xyz / world.w);
    return varyings;
}

fn inside_shape(p: vec3<f32>, k: f32) -> bool {
    return p.z > 0.0 && dot(p.xy, p.xy) <= k * p.z * p.z;
}

// Density per metre at a point (cone axes): x = body, y = shell and caps.
fn density(p: vec3<f32>) -> vec2<f32> {
    let tan_a = u_material.geo.x;
    let near = u_material.geo.y;
    let far = u_material.geo.z;
    let rho = length(p.xy);
    let u = atan2(rho, p.z) / atan(tan_a);
    var dist = length(p);
    if (u_material.geo.w > 0.5) {
        dist = p.z;
    }
    let sn = max(u_material.soft.y, 1e-3);
    let sf = max(u_material.soft.z, 1e-3);
    let su = max(u_material.soft.x, 1e-3);
    let window = smoothstep(near - sn, near + sn, dist)
        * (1.0 - smoothstep(far - sf, far + sf, dist));
    let along = mix(1.0, u_material.dens.w, clamp((dist - near) / (far - near), 0.0, 1.0));
    let inside = 1.0 - smoothstep(1.0 - su, 1.0 + su, u);
    var body = inside;
    if (u_material.prof.x > 0.0) {
        body = pow(max(1.0 - u * u, 0.0), u_material.prof.x);
    }
    let w = u_material.dens.z;
    let x = (u - (1.0 - w)) / w;
    let shell = exp(-x * x) * (1.0 - smoothstep(1.0, 1.0 + su, u));
    // Thin layers just inside the two end caps.
    let cw = max(u_material.caps.y, 1e-3);
    let xn = (dist - near - 0.5 * cw) / (0.5 * cw);
    let xf = (dist - far + 0.5 * cw) / (0.5 * cw);
    let layers = u_material.caps.x * (exp(-xn * xn) + u_material.caps.z * exp(-xf * xf)) * inside;
    return vec2<f32>(
        u_material.dens.x * body * window * along,
        u_material.dens.y * shell * window * along + layers,
    );
}

@fragment
fn fs_main(varyings: Varyings) -> FragmentOutput {
    let cam_w = u_stdinfo.cam_transform_inv[3].xyz;
    let to_frag = varyings.world_pos - cam_w;
    let t_frag = length(to_frag);
    let dir_w = to_frag / t_frag;
    let inv = u_wobject.world_transform_inv;
    let o = (inv * vec4<f32>(cam_w, 1.0)).xyz;
    let d = normalize((inv * vec4<f32>(dir_w, 0.0)).xyz);

    // The ray inside the enclosing shape (exact, not the polygon): the slab
    // between the end planes, then the part of it inside the cone.
    let s = shape();
    let tan_b = s.y / s.x / (1.0 / cos(PI / f32(SEGMENTS_U)));
    let k = tan_b * tan_b;
    var lo = -1e9;
    var hi = 1e9;
    if (abs(d.z) > 1e-7) {
        let ta = (s.x - o.z) / d.z;
        let tb = (s.z - o.z) / d.z;
        lo = min(ta, tb);
        hi = max(ta, tb);
    } else if (o.z < s.x || o.z > s.z) {
        discard;
    }
    let qa = dot(d.xy, d.xy) - k * d.z * d.z;
    let qb = 2.0 * (dot(o.xy, d.xy) - k * o.z * d.z);
    let qc = dot(o.xy, o.xy) - k * o.z * o.z;
    var r1 = lo;
    var r2 = lo;
    if (abs(qa) > 1e-9) {
        let disc = qb * qb - 4.0 * qa * qc;
        if (disc >= 0.0) {
            let sq = sqrt(disc);
            r1 = (-qb - sq) / (2.0 * qa);
            r2 = (-qb + sq) / (2.0 * qa);
            if (r1 > r2) { let tmp = r1; r1 = r2; r2 = tmp; }
        }
    } else if (abs(qb) > 1e-9) {
        r1 = -qc / qb;
        r2 = r1;
    }
    var pts = array<f32, 4>(lo, clamp(r1, lo, hi), clamp(r2, lo, hi), hi);
    var a = 1e9;
    var b = -1e9;
    for (var i = 0; i < 3; i = i + 1) {
        if (pts[i + 1] > pts[i]) {
            let mid = 0.5 * (pts[i] + pts[i + 1]);
            if (inside_shape(o + mid * d, k)) {
                a = min(a, pts[i]);
                b = max(b, pts[i + 1]);
            }
        }
    }
    a = max(a, 0.0);
    // The ground hides what is below it.
    if (dir_w.y < 0.0) {
        b = min(b, (u_material.soft.w - cam_w.y) / dir_w.y);
    }
    if (b <= a) {
        discard;
    }
    // This fragment's half of the ray: the near side of the shape draws the
    // first half, the far side the second (all of it when the camera is
    // inside the shape and there is no near side).
    let m = 0.5 * (a + b);
    var t0 = m;
    var t1 = b;
    if (t_frag < m) {
        t0 = a;
        t1 = m;
    } else if (a <= 0.5) {
        t0 = a;
    }
    let n = max(i32(u_material.prof.y), 4);
    let dt = (t1 - t0) / f32(n);
    var tau = vec2<f32>(0.0, 0.0);
    var u_min = 9.0;
    let tan_a = u_material.geo.x;
    for (var i = 0; i < n; i = i + 1) {
        let t = t0 + (f32(i) + 0.5) * dt;
        let p = o + t * d;
        tau = tau + density(p) * dt;
        var dist = length(p);
        if (u_material.geo.w > 0.5) {
            dist = p.z;
        }
        if (dist >= u_material.geo.y && dist <= u_material.geo.z) {
            u_min = min(u_min, atan2(length(p.xy), p.z) / atan(tan_a));
        }
    }
    // The outline band: rays that pass the zone only near its wall (closest
    // to the axis at more than 1 - width of the half angle) are the
    // silhouette; drawn once, by the half that starts the ray.
    var band = 0.0;
    let bw = max(u_material.prof.z, 1e-3);
    if (t0 == a && u_min <= 1.0) {
        let xb = (u_min - (1.0 - 0.5 * bw)) / (0.5 * bw);
        band = u_material.caps.w * exp(-xb * xb);
    }
    let total = tau.x + tau.y;
    let vol = 1.0 - exp(-total);
    let alpha = 1.0 - (1.0 - vol) * (1.0 - band);
    if (alpha < 1.0 / 1024.0) {
        discard;
    }
    let rgb = (u_material.color.rgb * tau.x + u_material.edge.rgb * tau.y) / max(total, 1e-9);
    var out: FragmentOutput;
    out.color = vec4<f32>(rgb * vol * (1.0 - band) + u_material.edge.rgb * band, alpha);
    return out;
}
"""

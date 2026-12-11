"""Builds the 3D scene and renders it for one flight time.

Rendering is offscreen on the GPU (pygfx on wgpu); no window or display is
needed. ``SceneRenderer.render(t)`` returns the frame as an RGBA array.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from flight_hud.hud.background import Palette
from flight_hud.scene.camera import Orbit
from flight_hud.scene.environment import Environment
from flight_hud.scene.frames import (
    geodetic_to_ned,
    ned_to_world,
    object_matrix,
    quat_to_dcm_many,
)
from flight_hud.scene.model import Model
from flight_hud.scene.shadow import GroundShadows
from flight_hud.timeline import FlightData

TRAIL_POINTS = 240
POSE_CHANNELS = ("lat", "lon", "alt.amsl", "attitude.q")


@dataclass
class Aircraft:
    """One aircraft of the scene.

    ``scale`` enlarges the model on screen without changing the flight path:
    a 2 m aircraft seen from 100 m is a few pixels wide at true size.
    """

    flight: FlightData
    model: Model
    name: str = ""
    color: str = "#2f7bd6"
    scale: float = 1.0
    trail_s: float = 10.0
    trail_width: float = 3.0
    _mesh: object = field(default=None, repr=False)
    _trail: object = field(default=None, repr=False)
    _shadow: object = field(default=None, repr=False)

    def poses(self, times: np.ndarray, origin) -> tuple[np.ndarray, np.ndarray]:
        """Position NED (N, 3) and body-to-earth rotation (N, 3, 3); NaN = no data."""
        s = self.flight.sample_many(np.asarray(times, dtype=np.float64), POSE_CHANNELS)
        ned = geodetic_to_ned(s["lat"], s["lon"], s["alt.amsl"], origin)
        q = s["attitude.q"]
        level = ~np.isfinite(q).all(axis=1)
        q = np.where(level[:, None], np.array([1.0, 0.0, 0.0, 0.0]), q)
        return ned, quat_to_dcm_many(q)


class GpuError(ValueError):
    """No graphics adapter the scene can render on."""


def _gpu_help(cause: Exception) -> str:
    import wgpu

    try:
        found = "; ".join(a.summary for a in wgpu.gpu.enumerate_adapters_sync()) or "none"
    except Exception:
        found = "none"
    return (
        f"the 3D scene could not start on a graphics adapter ({cause}). It needs Vulkan, "
        f"Metal or DX12; an OpenGL adapter lacks features it uses. Adapters found: {found}. "
        "Set WGPUPY_WGPU_ADAPTER_NAME to part of the name of the one to use (for "
        "example NVIDIA, or llvmpipe for Mesa's software Vulkan driver)."
    )


def _library_fov(camera, vertical_deg: float) -> float:
    """The library's ``fov`` value that gives this vertical field of view.

    The library spreads its angle over both sides of the frame in its own way,
    so the value is found from the projection matrix it actually builds.
    """
    want = 1.0 / np.tan(np.radians(vertical_deg) / 2)
    lo, hi = 0.5, 175.0
    for _ in range(50):
        camera.fov = mid = (lo + hi) / 2
        if camera.projection_matrix[1, 1] > want:  # too narrow
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class SceneRenderer:
    """``origin`` is (lat, lon, ground altitude): the world's zero point.

    The sun stands at ``sun_azimuth`` (degrees from north, clockwise) and
    ``sun_elevation`` (degrees above the horizon); it lights the aircraft and
    casts their shadows on the ground. ``shadow_strength`` is the share of
    light a shadow takes from the ground (0 switches shadows off);
    ``shadow_softness`` is the sun's angular radius in degrees, which blurs
    the shadow's edge more the higher the aircraft (0 = hard edge).
    """

    def __init__(
        self,
        aircraft: list[Aircraft],
        origin: tuple[float, float, float],
        size: tuple[int, int] = (1920, 1080),
        palette: str | Palette = "clear",
        camera: Orbit | None = None,
        supersample: float = 2.0,
        sun_azimuth: float = 222.0,
        sun_elevation: float = 53.2,
        shadow_strength: float = 0.65,
        shadow_softness: float = 0.25,
    ) -> None:
        import pygfx as gfx
        from rendercanvas.offscreen import RenderCanvas

        self._gfx = gfx
        self.aircraft = aircraft
        self.origin = origin
        self.size = size
        self.camera_mode = camera or Orbit()
        self._canvas = RenderCanvas(size=size, pixel_ratio=1)
        try:
            # The shadows need a stencil buffer.
            self._renderer = gfx.WgpuRenderer(
                self._canvas, pixel_scale=supersample, enable_stencil=True
            )
        except Exception as e:
            raise GpuError(_gpu_help(e)) from e
        self.scene = gfx.Scene()
        self.environment = Environment(palette)
        self.scene.add(*self.environment.objects)
        self.scene.add(gfx.AmbientLight(intensity=0.55))
        self.shadows = GroundShadows(sun_azimuth, sun_elevation, shadow_strength, shadow_softness)
        sun = gfx.DirectionalLight(intensity=2.2)
        sun.local.position = self.shadows.sun * 1000.0  # it shines towards the world origin
        self.scene.add(sun)
        self.camera = gfx.PerspectiveCamera(50, size[0] / size[1], depth_range=(0.3, 200_000.0))
        for ac in aircraft:
            self._add(ac)
        self._canvas.request_draw(lambda: self._renderer.render(self.scene, self.camera))
        # The first draw tells the camera the frame's shape; only then does its
        # projection matrix show what a ``fov`` value means.
        self._canvas.draw()
        self.camera.fov = _library_fov(self.camera, self.camera_mode.fov)

    def _add(self, ac: Aircraft) -> None:
        gfx = self._gfx
        group = gfx.Group()
        for part in ac.model.parts:
            mesh = gfx.Mesh(
                gfx.Geometry(
                    positions=(part.positions - ac.model.origin).astype(np.float32),
                    indices=part.indices,
                    normals=part.normals,
                ),
                gfx.MeshPhongMaterial(color=ac.color, shininess=20, specular="#333333"),
            )
            group.add(mesh)
        ac._mesh = group
        self.scene.add(group)
        ac._shadow = self.shadows.make(group)
        if ac._shadow is not None:
            self.scene.add(ac._shadow)
        if ac.trail_s > 0:
            fade = np.linspace(0.0, 1.0, TRAIL_POINTS, dtype=np.float32) ** 0.7
            colors = np.empty((TRAIL_POINTS, 4), np.float32)
            colors[:, :3] = np.array(gfx.Color(ac.color).to_physical(), np.float32)
            colors[:, 3] = fade
            ac._trail = gfx.Line(
                gfx.Geometry(positions=np.zeros((TRAIL_POINTS, 3), np.float32), colors=colors),
                gfx.LineMaterial(
                    thickness=ac.trail_width, color_mode="vertex", aa=True, alpha_mode="blend",
                    depth_write=False,
                ),
            )  # fmt: skip
            self.scene.add(ac._trail)

    def _update(self, t: float) -> None:
        positions = []
        for ac in self.aircraft:
            ned, rot = ac.poses(np.array([t]), self.origin)
            visible = bool(np.isfinite(ned).all())
            ac._mesh.visible = visible
            positions.append(ned[0])
            matrix = None
            if visible:
                matrix = object_matrix(ned_to_world(ned[0]), rot[0], ac.model.to_body, ac.scale)
                ac._mesh.local.matrix = matrix
            self.shadows.place(ac._shadow, matrix)
            if ac._trail is not None:
                times = np.linspace(t - ac.trail_s, t, TRAIL_POINTS)
                trail, _ = ac.poses(times, self.origin)
                buf = ac._trail.geometry.positions
                buf.data[:] = ned_to_world(trail)
                buf.update_full()
        eye, target = self.camera_mode.view(t, positions)
        eye_w = ned_to_world(eye)
        self.camera.local.position = tuple(eye_w)
        self.camera.look_at(tuple(ned_to_world(target)))
        self.environment.place(eye_w)

    def render(self, t: float) -> np.ndarray:
        """The frame at flight time ``t`` (seconds), (H, W, 4) uint8 RGBA."""
        self._update(t)
        return np.asarray(self._canvas.draw())

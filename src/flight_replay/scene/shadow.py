"""Shadows of the aircraft on the ground: a cue for height and for where an
aircraft is over the ground.

A shadow is the aircraft's own meshes drawn a second time, flattened onto the
ground plane (world y = 0) along the sun direction by a projection matrix
applied after the aircraft's matrix. It is therefore the shadow of the model as
drawn, display scale included, and it lies where the sun puts the shadow of
the aircraft's true position. It is drawn after the ground and before the haze
(``environment.SHADOW_QUEUE``), without depth testing, so the haze fades it
with the ground, and the aircraft, trails and everything drawn later cover it.

One uniform tone: the flattened triangles of a model overlap many times (top
and bottom skin, wing over fuselage, several parts). Each shadow layer passes
the stencil test only where the stencil is still below the layer's number and
then writes that number, so a pixel is darkened at most once per layer
whatever the overlap, and also once where the shadows of two aircraft meet.

Soft edge: with a softness above zero the sun is a disc instead of a point.
The shadow is drawn ``SOFT_LAYERS`` times, each along a direction spread over
the disc, with an opacity chosen so that a pixel inside all of them gets the
full strength. Where only some layers cover a pixel, it is lighter: a
penumbra whose width grows with the height above the ground (about
2 x height x tan(softness)), itself a height cue. The cost is one extra draw
of the model per layer (its parts merged into one geometry). A softness much
wider than the model's thin parts shows the layers as separate outlines; a
few tenths of a degree suits a display scale of about 6.
"""

from __future__ import annotations

import numpy as np

from flight_replay.scene.environment import SHADOW_QUEUE
from flight_replay.scene.frames import ned_to_world

SOFT_LAYERS = 12  # shadow layers when the softness is above zero
SQUASH = 1e-3  # vertical scale left in the flattened shadow; keeps its matrix invertible
FADE_ELEVATION = (5.0, 15.0)  # sun elevation, degrees: no shadow below, full strength above
_GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))


def sun_direction(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector towards the sun in world axes (x east, y up, z south).
    ``azimuth_deg`` is where the sun stands, degrees from north, clockwise."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return ned_to_world(np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)]))


def flatten_matrix(sun: np.ndarray) -> np.ndarray:
    """4x4 matrix that moves world points along ``sun`` onto the ground (y = 0).

    A point at height y moves by -y / sun_y along the sun direction. Its
    height is kept times ``SQUASH`` (centimetres), so the matrix can be inverted.
    """
    sun = np.asarray(sun, dtype=np.float64)
    m = np.eye(4)
    m[0, 1] = -sun[0] / sun[1]
    m[1, 1] = SQUASH
    m[2, 1] = -sun[2] / sun[1]
    return m


def sun_disc(sun: np.ndarray, radius_deg: float, n: int) -> np.ndarray:
    """``n`` unit directions spread evenly over a disc of angular radius
    ``radius_deg`` around ``sun`` (a sunflower pattern), (n, 3)."""
    sun = np.asarray(sun, dtype=np.float64)
    sun = sun / np.linalg.norm(sun)
    if n <= 1 or radius_deg <= 0:
        return sun[None]
    u = np.cross(sun, [0.0, 1.0, 0.0] if abs(sun[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(sun, u)
    i = np.arange(n)
    r = np.tan(np.radians(radius_deg)) * np.sqrt((i + 0.5) / n)
    a = i * _GOLDEN_ANGLE
    d = sun + r[:, None] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def elevation_fade(elevation_deg: float) -> float:
    """Shadow strength factor for a sun this high: a low sun stretches the
    shadow far from the aircraft, where it no longer helps."""
    lo, hi = FADE_ELEVATION
    x = float(np.clip((elevation_deg - lo) / (hi - lo), 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class GroundShadows:
    """Shadow layers of every aircraft of a scene.

    ``strength`` is the share of light the shadow takes away from the ground
    (0 = no shadow, 1 = black); ``softness`` is the angular radius of the sun
    disc in degrees (0 = hard edge). The renderer needs a stencil buffer.
    """

    def __init__(
        self, azimuth_deg: float, elevation_deg: float, strength: float, softness: float
    ) -> None:
        if not 0.0 < elevation_deg <= 90.0:
            raise ValueError(f"sun elevation must be in (0, 90] degrees, got {elevation_deg}")
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"shadow strength must be from 0 to 1, got {strength}")
        if not 0.0 <= softness <= 10.0:
            raise ValueError(f"shadow softness must be from 0 to 10 degrees, got {softness}")
        self.sun = sun_direction(azimuth_deg, elevation_deg)
        self.strength = strength * elevation_fade(elevation_deg)
        layers = SOFT_LAYERS if softness > 0 else 1
        # Keep the edge directions above the horizon: the disc is at most as
        # wide as the sun is high.
        radius = min(softness, 0.5 * elevation_deg)
        self._flatten = [flatten_matrix(d) for d in sun_disc(self.sun, radius, layers)]
        self._materials = []
        self._geometries = {}
        if self.enabled:
            import pygfx as gfx

            # Darkening by (1 - a) per layer, n layers: (1 - a)^n = 1 - strength.
            alpha = 1.0 - (1.0 - self.strength) ** (1.0 / layers)
            for k in range(1, layers + 1):
                # Passes where the stored value is below k ("greater": k > stored),
                # then stores k: each layer darkens a pixel once.
                once = {"compare": "greater", "pass_op": "replace"}
                self._materials.append(
                    gfx.MeshBasicMaterial(
                        color="#000000", opacity=alpha, alpha_mode="blend", side="both",
                        depth_test=False, depth_write=False, render_queue=SHADOW_QUEUE,
                        stencil_front_state=once, stencil_back_state=once, stencil_value=k,
                    )
                )  # fmt: skip

    @property
    def enabled(self) -> bool:
        return self.strength > 0.0

    def make(self, aircraft):
        """The shadow of an aircraft's group of meshes, or None when shadows
        are off. Add it to the scene."""
        if not self.enabled:
            return None
        import pygfx as gfx

        geometry = self._merged(aircraft.children)
        root = gfx.Group(visible=False)
        for k, material in enumerate(self._materials, start=1):
            # Layers are drawn in their render order, so layer k of every
            # aircraft comes before layer k + 1 of any.
            layer = gfx.Mesh(geometry, material)
            layer.render_order = k
            layer.local.state_basis = "matrix"  # the matrix has shear; keep it whole
            root.add(layer)
        return root

    def _merged(self, meshes):
        """All parts in one geometry (one draw per layer instead of one per
        part), kept for every aircraft with the same parts."""
        import pygfx as gfx

        if len(meshes) == 1:
            return meshes[0].geometry  # with its normals: none to work out
        key = tuple(id(m.geometry) for m in meshes)
        if key not in self._geometries:
            positions, indices, start = [], [], 0
            for m in meshes:
                p = np.asarray(m.geometry.positions.data, dtype=np.float32)
                positions.append(p)
                indices.append(np.asarray(m.geometry.indices.data, dtype=np.uint32) + start)
                start += len(p)
            self._geometries[key] = gfx.Geometry(
                positions=np.concatenate(positions), indices=np.concatenate(indices)
            )
        return self._geometries[key]

    def place(self, shadow, model_matrix: np.ndarray | None) -> None:
        """Put a shadow under the aircraft drawn with ``model_matrix``; None,
        a matrix that is not finite or an aircraft below the ground hide it."""
        if shadow is None:
            return
        m = None if model_matrix is None else np.asarray(model_matrix, dtype=np.float64)
        visible = m is not None and bool(np.isfinite(m).all()) and m[1, 3] >= 0.0
        shadow.visible = visible
        if visible:
            for layer, flatten in zip(shadow.children, self._flatten, strict=True):
                layer.local.matrix = flatten @ m

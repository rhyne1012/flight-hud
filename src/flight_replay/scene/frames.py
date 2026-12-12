"""Axes of the scene.

Flight data is north-east-down (NED) with body axes forward-right-down (FRD),
as everywhere in flight-replay. The 3D world is x east, y up, z south:
right-handed with y up, the graphics library's default, so cameras and lights
need no special set-up. A model file keeps the axes of its CAD system; two
axis names say which way its nose and its top point.
"""

from __future__ import annotations

import numpy as np

# world = NED_TO_WORLD @ ned
NED_TO_WORLD = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])

# The scene puts positions on a sphere of the mean earth radius. Simulators
# that write ACMI from local metres do the same (with 6371000 m, a difference
# of 1.4 parts in a million), so distances in the scene are the simulator's.
# ``source.acmi.local_ned`` uses the WGS-84 ellipsoid instead, which is right
# for real positions and differs from the sphere by up to 0.5 %.
EARTH_RADIUS_M = 6_371_008.8

_AXES = {
    "+x": (1, 0, 0), "-x": (-1, 0, 0),
    "+y": (0, 1, 0), "-y": (0, -1, 0),
    "+z": (0, 0, 1), "-z": (0, 0, -1),
}  # fmt: skip


def ned_to_world(ned: np.ndarray) -> np.ndarray:
    """Points (..., 3) north-east-down to world x east, y up, z south."""
    ned = np.asarray(ned, dtype=np.float64)
    return np.stack([ned[..., 1], -ned[..., 2], -ned[..., 0]], axis=-1)


def geodetic_to_ned(
    lat: np.ndarray, lon: np.ndarray, alt: np.ndarray, origin: tuple[float, float, float]
) -> np.ndarray:
    """Positions (N, 3) in metres on the plane tangent at ``origin`` (lat, lon
    in degrees, altitude in metres). Good to centimetres over a few kilometres."""
    lat0, lon0, alt0 = origin
    north = np.radians(np.asarray(lat, dtype=np.float64) - lat0) * EARTH_RADIUS_M
    east = (
        np.radians(np.asarray(lon, dtype=np.float64) - lon0)
        * EARTH_RADIUS_M
        * np.cos(np.radians(lat0))
    )
    return np.stack([north, east, -(np.asarray(alt, dtype=np.float64) - alt0)], axis=-1)


def model_to_body(nose: str = "+x", up: str = "+z") -> np.ndarray:
    """Rotation from a model's own axes to body FRD: ``v_frd = M @ v_model``.

    ``nose`` and ``up`` name the model axes that point to the nose and to the
    top of the aircraft, for example ``"-x"`` and ``"+z"``.
    """
    try:
        f = np.array(_AXES[nose], dtype=np.float64)
        u = np.array(_AXES[up], dtype=np.float64)
    except KeyError as e:
        raise ValueError(f"axis must be one of {', '.join(_AXES)}, got {e.args[0]!r}") from None
    if abs(f @ u) > 0:
        raise ValueError(f"nose {nose!r} and up {up!r} must be different axes")
    d = -u
    r = np.cross(d, f)
    return np.stack([f, r, d])


def quat_to_dcm_many(q: np.ndarray) -> np.ndarray:
    """Body-to-earth rotation matrices (N, 3, 3) from quaternions (N, 4) [w, x, y, z]."""
    w, x, y, z = np.asarray(q, dtype=np.float64).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


POSE_CHANNELS = ("lat", "lon", "alt.amsl", "attitude.q")


def flight_poses(
    flight, times: np.ndarray, origin, method: str = "smooth"
) -> tuple[np.ndarray, np.ndarray]:
    """Position NED (N, 3) from ``origin`` and body-to-earth rotation (N, 3, 3)
    of a ``FlightData`` at ``times``; NaN positions where there is no data,
    level where there is no attitude. ``method`` is how poses between samples
    are found, ``smooth`` or ``linear`` (``scene/poses.py``). Everything that
    places an aircraft goes through here."""
    from flight_replay.scene.poses import sample_pose

    s = sample_pose(flight, np.asarray(times, dtype=np.float64), POSE_CHANNELS, method)
    ned = geodetic_to_ned(s["lat"], s["lon"], s["alt.amsl"], origin)
    q = s["attitude.q"]
    level = ~np.isfinite(q).all(axis=1)
    q = np.where(level[:, None], np.array([1.0, 0.0, 0.0, 0.0]), q)
    return ned, quat_to_dcm_many(q)


def object_matrix(
    position_world: np.ndarray, r_body_earth: np.ndarray, model_body: np.ndarray, scale: float
) -> np.ndarray:
    """4x4 matrix that places model-axes vertices (metres) in the world."""
    m = np.eye(4)
    m[:3, :3] = NED_TO_WORLD @ r_body_earth @ model_body * scale
    m[:3, 3] = position_world
    return m


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Colour values 0 to 1 from display (sRGB) to linear light. Per-vertex
    colours are taken as linear by the graphics library; textures and named
    colours are not."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

"""Where a direction in the world falls on the image.

Frames: earth north-east-down (NED); body forward-right-down (FRD); camera
optical frame x right, y down, z forward. A camera is mounted on the body
with yaw, pitch (up positive) and roll angles. Stage 2 uses a pinhole lens;
a calibrated lens model replaces ``_lens`` later without changing callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Body-to-earth rotation matrix from a unit quaternion [w, x, y, z]."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def euler_to_dcm(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation Rz(yaw) Ry(pitch) Rx(roll), the aerospace ZYX convention."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def earth_direction(azimuth: np.ndarray | float, elevation: np.ndarray | float) -> np.ndarray:
    """Unit vectors in NED for azimuth (from north, clockwise) and elevation (up)."""
    az = np.asarray(azimuth, dtype=np.float64)
    el = np.asarray(elevation, dtype=np.float64)
    az, el = np.broadcast_arrays(az, el)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)], axis=-1)


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    hfov_deg: float = 90.0
    mount_yaw_deg: float = 0.0
    mount_pitch_deg: float = 0.0
    mount_roll_deg: float = 0.0
    _r_body_cam: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        r = euler_to_dcm(
            np.radians(self.mount_roll_deg),
            np.radians(self.mount_pitch_deg),
            np.radians(self.mount_yaw_deg),
        )
        object.__setattr__(self, "_r_body_cam", r)

    @property
    def focal(self) -> float:
        return (self.width / 2) / np.tan(np.radians(self.hfov_deg) / 2)

    @property
    def center(self) -> tuple[float, float]:
        return (self.width / 2, self.height / 2)

    def scaled(self, width: int, height: int) -> Camera:
        return Camera(
            width,
            height,
            self.hfov_deg,
            self.mount_yaw_deg,
            self.mount_pitch_deg,
            self.mount_roll_deg,
        )

    def body_to_optical(self, v_body: np.ndarray) -> np.ndarray:
        frd = v_body @ self._r_body_cam  # camera FRD = R^T v
        return frd[..., [1, 2, 0]]

    def optical_to_body(self, v_opt: np.ndarray) -> np.ndarray:
        frd = v_opt[..., [2, 0, 1]]
        return frd @ self._r_body_cam.T

    def _lens(self, v_opt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = v_opt[..., 2]
        visible = z > 1e-6
        safe = np.where(visible, z, 1.0)
        f = self.focal
        cx, cy = self.center
        px = np.stack([cx + f * v_opt[..., 0] / safe, cy + f * v_opt[..., 1] / safe], axis=-1)
        return px, visible

    def rays_optical(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Optical-frame directions (not normalised) through pixel centres."""
        f = self.focal
        cx, cy = self.center
        return np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u, dtype=np.float64)], axis=-1)


class View:
    """A camera at one attitude: projects earth and body directions to pixels."""

    def __init__(self, camera: Camera, q: np.ndarray) -> None:
        self.camera = camera
        self.r_body_earth = quat_to_dcm(np.asarray(q, dtype=np.float64))

    def project_body(self, v_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.camera._lens(self.camera.body_to_optical(np.asarray(v_body, float)))

    def project_earth(self, v_earth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_body = np.asarray(v_earth, float) @ self.r_body_earth  # R^T v
        return self.project_body(v_body)

    def boresight_azimuth(self) -> float:
        """Azimuth of the camera's optical axis."""
        axis_body = self.camera.optical_to_body(np.array([0.0, 0.0, 1.0]))
        e = self.r_body_earth @ axis_body
        return float(np.arctan2(e[1], e[0]))

    def earth_rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Unit earth-frame directions through the given pixels."""
        body = self.camera.optical_to_body(self.camera.rays_optical(u, v))
        e = body @ self.r_body_earth.T
        return e / np.linalg.norm(e, axis=-1, keepdims=True)

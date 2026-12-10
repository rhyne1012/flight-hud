"""Where a direction in the world falls on the image.

Frames: earth north-east-down (NED); body forward-right-down (FRD); camera
optical frame x right, y down, z forward. A camera is mounted on the body
with yaw, pitch (up positive) and roll angles.

Two lens models: a pinhole (straight lines stay straight) and a fisheye where
a ray at angle theta from the optical axis lands at radius
``r = f (theta + k1 theta^3 + k2 theta^5)`` from the principal point (the
equidistant fisheye when k1 = k2 = 0). ``hfov`` is the angle seen across the
full image width; the principal point may sit off the image centre.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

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


LENSES = ("pinhole", "fisheye")


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    hfov_deg: float = 90.0
    mount_yaw_deg: float = 0.0
    mount_pitch_deg: float = 0.0
    mount_roll_deg: float = 0.0
    lens: str = "pinhole"
    k1: float = 0.0
    k2: float = 0.0
    center_x: float = 0.0  # principal point right of the image centre, fraction of the width
    center_y: float = 0.0  # principal point below the image centre, fraction of the width
    _r_body_cam: np.ndarray = field(init=False, repr=False, compare=False)
    _theta_max: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.lens not in LENSES:
            raise ValueError(f"unknown lens {self.lens!r}; known: {', '.join(LENSES)}")
        if self.lens == "pinhole" and not 0 < self.hfov_deg < 180:
            raise ValueError("a pinhole lens needs a field of view below 180 degrees")
        r = euler_to_dcm(
            np.radians(self.mount_roll_deg),
            np.radians(self.mount_pitch_deg),
            np.radians(self.mount_yaw_deg),
        )
        object.__setattr__(self, "_r_body_cam", r)
        object.__setattr__(self, "_theta_max", self._max_angle())
        if self.lens == "fisheye" and np.radians(self.hfov_deg) / 2 >= self._theta_max:
            raise ValueError(
                f"the fisheye distortion (k1 {self.k1:g}, k2 {self.k2:g}) does not reach "
                f"a field of view of {self.hfov_deg:g} degrees"
            )

    def _max_angle(self) -> float:
        """Largest angle off the axis the lens can image (where r stops growing)."""
        if self.lens == "pinhole":
            return np.pi / 2
        th = np.linspace(0, np.pi, 3601)
        bad = np.flatnonzero(np.diff(self._radius(th)) <= 0)
        return float(th[bad[0]]) if len(bad) else np.pi

    def _radius(self, theta: np.ndarray) -> np.ndarray:
        """Fisheye image radius per unit focal length."""
        t2 = theta * theta
        return theta * (1 + t2 * (self.k1 + t2 * self.k2))

    @property
    def focal(self) -> float:
        """Pixels per radian at the principal point (the pinhole focal length)."""
        half = np.radians(self.hfov_deg) / 2
        if self.lens == "pinhole":
            return (self.width / 2) / np.tan(half)
        return (self.width / 2) / float(self._radius(np.array(half)))

    @property
    def center(self) -> tuple[float, float]:
        """The principal point in pixels."""
        return (
            self.width / 2 + self.center_x * self.width,
            self.height / 2 + self.center_y * self.width,
        )

    @property
    def max_angle(self) -> float:
        """Largest angle from the optical axis that reaches the image plane."""
        return self._theta_max

    def scaled(self, width: int, height: int) -> Camera:
        return replace(self, width=width, height=height)

    def nose(self) -> tuple[float, float]:
        """Where the aircraft's nose (body x axis) is in the image; the image
        centre when the camera does not see it."""
        px, ok = self._lens(self.body_to_optical(np.array([1.0, 0.0, 0.0])))
        if not ok:
            return (self.width / 2, self.height / 2)
        return (float(px[0]), float(px[1]))

    def body_to_optical(self, v_body: np.ndarray) -> np.ndarray:
        frd = v_body @ self._r_body_cam  # camera FRD = R^T v
        return frd[..., [1, 2, 0]]

    def optical_to_body(self, v_opt: np.ndarray) -> np.ndarray:
        frd = v_opt[..., [2, 0, 1]]
        return frd @ self._r_body_cam.T

    def _lens(self, v_opt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = v_opt[..., 0], v_opt[..., 1], v_opt[..., 2]
        f = self.focal
        cx, cy = self.center
        if self.lens == "pinhole":
            visible = z > 1e-6
            safe = np.where(visible, z, 1.0)
            px = np.stack([cx + f * x / safe, cy + f * y / safe], axis=-1)
            return px, visible
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        visible = theta < self._theta_max - 1e-6
        r = f * self._radius(theta)
        k = np.where(rho > 1e-12, r / np.where(rho > 1e-12, rho, 1.0), f / np.maximum(z, 1e-12))
        px = np.stack([cx + k * x, cy + k * y], axis=-1)
        return px, visible

    def rays_optical(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Optical-frame directions (not normalised) through pixel centres.

        Fisheye pixels beyond the lens's largest angle get that angle's ray.
        """
        f = self.focal
        cx, cy = self.center
        dx = np.asarray(u, dtype=np.float64) - cx
        dy = np.asarray(v, dtype=np.float64) - cy
        if self.lens == "pinhole":
            return np.stack([dx / f, dy / f, np.ones_like(dx)], axis=-1)
        r = np.hypot(dx, dy) / f
        theta = self.angle_at(r)
        s = np.where(r > 1e-12, np.sin(theta) / np.where(r > 1e-12, r * f, 1.0), 1 / f)
        return np.stack([dx * s, dy * s, np.cos(theta)], axis=-1)

    def angle_at(self, r: np.ndarray) -> np.ndarray:
        """Fisheye: angle off the axis for image radius ``r`` (in focal lengths)."""
        r = np.asarray(r, dtype=np.float64)
        top = self._theta_max
        r = np.minimum(r, self._radius(np.array(top)))
        theta = np.minimum(r, top)
        for _ in range(12):  # Newton; the radius grows monotonically up to top
            t2 = theta * theta
            g = theta * (1 + t2 * (self.k1 + t2 * self.k2)) - r
            dg = 1 + t2 * (3 * self.k1 + 5 * self.k2 * t2)
            theta = np.clip(theta - g / np.maximum(dg, 1e-9), 0.0, top)
        return theta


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

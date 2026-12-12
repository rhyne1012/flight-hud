"""Find the horizon in a video frame from the picture alone.

The horizon is a great circle on the sphere of view directions: the ones
perpendicular to "up". Through any lens model the finder tries many "up"
directions and keeps the one whose circle best splits the picture into two
regions of different colour, the brighter one being the sky (the split that
maximises the between-region colour variance, as Otsu's threshold does for
grey levels). Searching in directions, not pixels, makes the curved horizon
of a fisheye no harder than a straight one.

Pixels that never show the outside world (the black border around a fisheye
image, parts of the aircraft) are left out with a mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flight_replay.hud.projection import Camera

DEG = np.pi / 180
ANALYSIS_WIDTH = 320  # frames are scaled to this width before searching
MIN_SIDE = 0.03  # each region must hold at least this share of the pixels
COARSE_PIXELS = 3000
COARSE_STEP = 4.0  # degrees
PITCH_LIMIT = 76.0  # degrees: horizons further from the optical axis are not searched
REFINE = ((3.0, 1.0), (1.0, 0.25))  # (half span, step) in degrees, full resolution


def up_vector(roll: np.ndarray | float, pitch: np.ndarray | float) -> np.ndarray:
    """Unit "up" in camera optical axes (x right, y down, z forward) for a
    camera rolled right by ``roll`` and pitched up by ``pitch`` (radians)."""
    roll, pitch = np.broadcast_arrays(np.asarray(roll, float), np.asarray(pitch, float))
    return np.stack(
        [-np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch), np.sin(pitch)], axis=-1
    )


@dataclass(frozen=True)
class Horizon:
    up: np.ndarray  # unit vector to the zenith, camera optical axes
    score: float  # colour separation of sky and ground; 0 when no split was found

    @property
    def roll(self) -> float:
        """Bank of the camera relative to the horizon, radians, right positive."""
        return float(np.arctan2(-self.up[0], -self.up[1]))

    @property
    def pitch(self) -> float:
        """Elevation of the optical axis above the horizon, radians."""
        return float(np.arcsin(np.clip(self.up[2], -1, 1)))


def separation(rays: np.ndarray, colours: np.ndarray, ups: np.ndarray) -> np.ndarray:
    """Score of each candidate "up" (m, 3): between-region colour variance,
    0 where a region is too small or the "sky" side is the darker one.

    ``rays`` (n, 3) are unit view directions of the pixels, ``colours`` (n, k).
    """
    return _scores((rays @ ups.T > 0).astype(np.float32), colours)


def _scores(sky: np.ndarray, colours: np.ndarray, ns: np.ndarray | None = None) -> np.ndarray:
    """``separation`` for a sky mask (n pixels, m candidates) already made."""
    n = len(sky)
    ns = sky.sum(axis=0) if ns is None else ns
    ng = n - ns
    sum_s = sky.T @ colours  # (m, k)
    sum_g = colours.sum(axis=0) - sum_s
    mean_s = sum_s / np.maximum(ns, 1)[:, None]
    mean_g = sum_g / np.maximum(ng, 1)[:, None]
    score = ns * ng / (n * n) * ((mean_s - mean_g) ** 2).sum(axis=1)
    ok = (ns >= MIN_SIDE * n) & (ng >= MIN_SIDE * n) & (mean_s.sum(1) > mean_g.sum(1))
    return np.where(ok, score, 0.0)


class HorizonFinder:
    """Finds the horizon in frames of one camera at one analysis size.

    ``camera`` must be sized like the frames given to ``find``; ``valid``
    (H, W) marks the pixels that see the outside world (default: all pixels
    the lens images).
    """

    def __init__(self, camera: Camera, valid: np.ndarray | None = None) -> None:
        w, h = camera.width, camera.height
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        rays = camera.rays_optical(u, v)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        seen = np.arccos(np.clip(rays[..., 2], -1, 1)) < camera.max_angle - DEG
        if valid is not None:
            if valid.shape != (h, w):
                raise ValueError(f"mask is {valid.shape[1]}x{valid.shape[0]}, frames are {w}x{h}")
            seen &= valid
        if seen.sum() < 1000:
            raise ValueError("fewer than 1000 pixels to search; check the mask and the lens")
        self.camera = camera
        self.valid = seen
        self.rays = rays[seen].astype(np.float32)
        step = max(1, len(self.rays) // COARSE_PIXELS)
        self._coarse = slice(None, None, step)
        r = np.arange(-180, 180, COARSE_STEP) * DEG
        p = np.arange(-PITCH_LIMIT, PITCH_LIMIT + 1e-9, COARSE_STEP) * DEG
        rr, pp = np.meshgrid(r, p)
        self._grid = (rr.ravel(), pp.ravel())
        # Which side of each coarse candidate every coarse pixel is on does
        # not depend on the frame: made once (about 40 MB), used for every frame.
        ups = up_vector(*self._grid).astype(np.float32)
        self._coarse_sky = (self.rays[self._coarse] @ ups.T > 0).astype(np.float32)
        self._coarse_ns = self._coarse_sky.sum(axis=0)

    def colours(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[:2] != self.valid.shape:
            raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, expected "
                             f"{self.valid.shape[1]}x{self.valid.shape[0]}")  # fmt: skip
        return frame[self.valid].astype(np.float32) / 255

    def find(self, frame: np.ndarray) -> Horizon:
        """The horizon in one RGB frame (H, W, 3)."""
        c = self.colours(frame)
        s = _scores(self._coarse_sky, c[self._coarse], self._coarse_ns)
        k = int(s.argmax())
        if s[k] <= 0:
            return Horizon(up_vector(0.0, 0.0), 0.0)
        roll, pitch = self._grid[0][k], self._grid[1][k]
        best = 0.0
        for half, step in REFINE:
            d = np.arange(-half, half + 1e-9, step) * DEG
            rr, pp = np.meshgrid(roll + d, pitch + d)
            rr, pp = rr.ravel(), pp.ravel()
            s = separation(self.rays, c, up_vector(rr, pp).astype(np.float32))
            k = int(s.argmax())
            roll, pitch, best = rr[k], pp[k], float(s[k])
        return Horizon(up_vector(roll, pitch), best)

"""Where the scene is seen from.

A camera mode turns the aircraft positions at one time into an eye point and
a target, both in NED metres. Modes are small classes with one method, so
more can be added (chase, fixed point, fit all aircraft).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Orbit:
    """Look at one aircraft from a fixed bearing, elevation and distance.

    ``bearing`` is where the camera stands as seen from the aircraft, degrees
    from north, clockwise; ``elevation`` is its height angle above the
    aircraft's level, degrees; ``turn_rate`` makes it circle, degrees per
    second of flight time. ``fov`` is the vertical field of view, degrees.
    """

    target: int = 0
    range_m: float = 30.0
    bearing: float = 200.0
    elevation: float = 20.0
    fov: float = 40.0
    turn_rate: float = 0.0

    def view(self, t: float, positions_ned: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        target = np.asarray(positions_ned[self.target], dtype=np.float64)
        b = np.radians(self.bearing + self.turn_rate * t)
        e = np.radians(self.elevation)
        offset = self.range_m * np.array([np.cos(e) * np.cos(b), np.cos(e) * np.sin(b), -np.sin(e)])
        eye = target + offset
        eye[2] = min(eye[2], -1.0)  # stay above the ground
        return eye, target

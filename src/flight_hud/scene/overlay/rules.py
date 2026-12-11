"""The scoring rule of the duel: the only place it is written.

An aircraft scores while the other one is inside its zone: off its nose by
less than the cone's half angle and between the near and far ranges (a
shell between two spheres cut by a cone). The nose is taken from pitch and
heading only, as the game's referee does (roll does not matter to a round
cone): ``bx = cos(pitch) (cos(heading) rN + sin(heading) rE) - sin(pitch) rD``
and ``off = acos(bx / d)``. The test is strict on the angle and inclusive on
the ranges. The game is won at a summed time in the zone of ``win_s``.

Kept small and free of anything else so it can be joined with the 3D
scoring cone (``scene/cone.py`` on another branch) when the two meet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScoringRule:
    half_angle_deg: float = 10.0
    min_range_m: float = 20.0
    max_range_m: float = 40.0
    win_s: float = 1.0


def nose_axis(pitch: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Unit nose vectors (..., 3) NED from pitch and heading (radians)."""
    pitch = np.asarray(pitch, dtype=np.float64)
    heading = np.asarray(heading, dtype=np.float64)
    cp = np.cos(pitch)
    return np.stack([cp * np.cos(heading), cp * np.sin(heading), -np.sin(pitch)], axis=-1)


def off_angle(nose: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Angle (degrees) between the nose (..., 3) and the line (..., 3) to the
    other aircraft; NaN where the line has no length."""
    line = np.asarray(line, dtype=np.float64)
    d = np.linalg.norm(line, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.sum(np.asarray(nose) * line, axis=-1) / d
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def in_zone(off_deg: np.ndarray, distance: np.ndarray, rule: ScoringRule) -> np.ndarray:
    """True where the other aircraft is inside the zone; NaN counts as outside."""
    off = np.asarray(off_deg, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (off < rule.half_angle_deg) & (d >= rule.min_range_m) & (d <= rule.max_range_m)

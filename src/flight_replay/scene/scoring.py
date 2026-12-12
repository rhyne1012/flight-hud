"""The duel's scoring: the one rule and the one resolved timeline of a scene.

The rule (``ScoringRule``): an aircraft scores while the other one is inside
its zone: off its nose by less than the half angle and between the near and
far ranges (a shell between two spheres cut by a cone). The nose is taken
from pitch and heading only, as the game's referee does (roll does not
matter to a round cone): ``bx = cos(pitch) (cos(heading) rN + sin(heading)
rE) - sin(pitch) rD`` and ``off = acos(bx / d)``. The test is strict on the
angle and inclusive on the ranges. With ``caps = "flat"`` the range limits
are planes across the nose axis (distance along the axis), as an old replay
add-on drew them; the referee's are spheres. The game is won at a summed
time in the zone of ``win_s``.

The timeline (``ScoringTimeline``): for the scene's chosen pair, on one time
grid over the whole file (``grid``, with the pair's appearances and
removals added: both exist from the later appearance until the earlier
removal, and nothing is measured or summed outside it), whether each one scores and its summed
time on target, from the file's ``user.Scoring`` and ``user.ScoreTime`` when
both aircraft have them (unless told to compute), else computed from the
rule. Resolved once per scene and read by the overlay, the cones and `scene
events`, so the three always agree; a cone only smooths how a change looks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

GRID_S = 0.05
WON_TOLERANCE_S = 1e-3  # a summed time written as 0.9999 has won

Caps = Literal["sphere", "flat"]
ScoreSource = Literal["auto", "file", "computed"]
Poses = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class ScoringRule:
    half_angle_deg: float = 10.0
    min_range_m: float = 20.0
    max_range_m: float = 40.0
    win_s: float = 1.0
    caps: Caps = "sphere"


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
    """True where the other aircraft is inside the zone; NaN counts as outside.
    ``distance`` is the straight-line range; with flat caps the limits apply
    to its part along the nose axis."""
    off = np.asarray(off_deg, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    if rule.caps == "flat":
        d = d * np.cos(np.radians(off))
    with np.errstate(invalid="ignore"):
        return (off < rule.half_angle_deg) & (d >= rule.min_range_m) & (d <= rule.max_range_m)


def grid(duration: float, grid_s: float = GRID_S) -> np.ndarray:
    """Times 0, grid_s, 2 grid_s ... and the end of the recording itself as
    the last one (the last step may be shorter): nothing is measured or
    summed past the end."""
    duration = float(duration)
    if duration <= 0:
        return np.array([0.0, grid_s])
    n = math.floor(duration / grid_s + 1e-9)
    t = np.arange(n + 1) * grid_s
    t = t[t < duration - 1e-9]
    return np.append(t, duration)


def lifetime(flight) -> tuple[float, float]:
    """When an aircraft exists: its first and last position sample (an ACMI
    object ends at its removal, with one sample there); unbounded when the
    flight does not tell."""
    try:
        t = np.asarray(flight["lat"].t, dtype=np.float64)
        return (float(t[0]), float(t[-1])) if len(t) else (-math.inf, math.inf)
    except (KeyError, AttributeError, TypeError, IndexError):
        return (-math.inf, math.inf)


def with_boundaries(t: np.ndarray, times, tol: float = 1e-6) -> np.ndarray:
    """The grid ``t`` with ``times`` inside it added (a grid time within
    ``tol`` of one is replaced by it): a removal between grid samples is
    itself a sample, so nothing is measured or summed across it."""
    t = np.asarray(t, dtype=np.float64)
    for b in times:
        if not (math.isfinite(b) and t[0] < b < t[-1] + tol):
            continue
        k = int(np.argmin(np.abs(t - b)))
        if abs(t[k] - b) <= tol:
            t[k] = b
        else:
            t = np.insert(t, int(np.searchsorted(t, b)), b)
    return t


def resolve_pair(keys: Sequence[str], chosen: Sequence[str] | None) -> tuple[int, int] | None:
    """The duel's two aircraft by their place in ``keys``: the chosen ACMI ids,
    else the first two (None with fewer than two). The scene file, the
    command line and callers alike: ValueError unless the chosen are two
    different aircraft of ``keys``."""
    keys = list(keys)
    if chosen is None:
        return (0, 1) if len(keys) >= 2 else None
    chosen = [str(k) for k in chosen]
    if len(chosen) != 2 or chosen[0] == chosen[1]:
        raise ValueError(f"pair: give two different ACMI ids, got {', '.join(chosen) or 'none'}")
    missing = [k for k in chosen if k not in keys]
    if missing:
        raise ValueError(f"pair: no aircraft {', '.join(missing)}; aircraft: {', '.join(keys)}")
    return keys.index(chosen[0]), keys.index(chosen[1])


def _has_file_scoring(flight) -> bool:
    return flight.has("user.Scoring") and flight.has("user.ScoreTime")


class ScoringTimeline:
    """Who scores when, for one pair, on one grid (``t``).

    ``range`` (N,), and per aircraft (K, N): ``off`` (degrees off its nose to
    the other), ``zone`` (the other inside its zone by the rule), ``scoring``
    (it scores: the file's flag or the zone) and ``score`` (summed time on
    target, never going down). Aircraft outside the pair never score.
    ``source`` is "file", "computed" or "none" (no pair).
    """

    def __init__(
        self,
        keys: Sequence[str],
        flights: Sequence,
        poses: Sequence[Poses],
        duration: float,
        pair: tuple[int, int] | None,
        rule: ScoringRule | None = None,
        source: ScoreSource = "auto",
        grid_s: float = GRID_S,
    ) -> None:
        self.keys = list(keys)
        self.rule = rule or ScoringRule()
        self.pair = pair
        self.grid_s = grid_s
        self.t = grid(duration, grid_s)
        lives = {}
        if pair is not None:  # the pair's appearances and removals are samples too
            lives = {i: lifetime(flights[i]) for i in pair}
            self.t = with_boundaries(self.t, [b for i in pair for b in lives[i]])
        k, n = len(self.keys), len(self.t)
        self.range = np.full(n, np.nan)
        self.off = np.full((k, n), np.nan)
        self.zone = np.zeros((k, n), bool)
        self.scoring = np.zeros((k, n), bool)
        self.score = np.zeros((k, n))
        self.source = "none"
        if pair is None:
            return
        a, b = pair
        # Both exist from the later appearance until (not at) the earlier removal.
        both = np.ones(n, bool)
        for lo, hi in lives.values():
            both &= (self.t >= lo - 1e-9) & ((self.t < hi - 1e-9) | (hi >= duration - 1e-9))
        ned = {i: poses[i](self.t) for i in pair}
        line = ned[b][0] - ned[a][0]
        self.range = np.linalg.norm(line, axis=-1)
        for me, other in ((a, b), (b, a)):
            self.off[me] = off_angle(ned[me][1][:, :, 0], ned[other][0] - ned[me][0])
            self.zone[me] = in_zone(self.off[me], self.range, self.rule) & both
        have = all(_has_file_scoring(flights[i]) for i in pair)
        if source == "file" and not have:
            missing = [self.keys[i] for i in pair if not _has_file_scoring(flights[i])]
            raise ValueError(
                f"scoring source 'file': aircraft {', '.join(missing)} have no user.Scoring and "
                'user.ScoreTime channels; use source = "computed" or "auto"'
            )
        if have and source != "computed":
            self.source = "file"
            for i in pair:
                s = flights[i].sample_many(self.t, ("user.Scoring", "user.ScoreTime"))
                self.scoring[i] = (np.nan_to_num(s["user.Scoring"]) > 0.5) & both
                self.score[i] = np.maximum.accumulate(np.nan_to_num(s["user.ScoreTime"]))
        else:
            self.source = "computed"
            dt = np.diff(self.t)
            for i in pair:
                self.scoring[i] = self.zone[i]
                # Each step counts while it starts in the zone, for its own length.
                self.score[i] = np.concatenate([[0.0], np.cumsum(self.zone[i][:-1] * dt)])

    # --- reading ---------------------------------------------------------------

    def opponent(self, i: int) -> int | None:
        if self.pair is None or i not in self.pair:
            return None
        return self.pair[1] if self.pair[0] == i else self.pair[0]

    def index(self, t: float) -> int:
        """Grid sample at or before ``t``."""
        return int(np.clip(np.searchsorted(self.t, t + 1e-9, side="right") - 1, 0, len(self.t) - 1))

    def scoring_at(self, i: int, t: float | np.ndarray) -> bool | np.ndarray:
        """Whether aircraft ``i`` scores at ``t`` (the grid sample at or before)."""
        if np.ndim(t) == 0:
            return bool(self.scoring[i, self.index(float(t))])
        idx = np.clip(np.searchsorted(self.t, np.asarray(t) + 1e-9, side="right") - 1, 0,
                      len(self.t) - 1)  # fmt: skip
        return self.scoring[i, idx]

    def score_at(self, i: int, t: float) -> float:
        """Summed time on target of aircraft ``i`` at ``t`` (linear between
        grid samples, held beyond them)."""
        return float(np.interp(t, self.t, self.score[i]))

    def won(self, i: int, t: float) -> bool:
        return self.score_at(i, t) >= self.rule.win_s - WON_TOLERANCE_S

    def win_time(self, i: int) -> float | None:
        """When aircraft ``i`` reaches the winning time, within its grid step;
        None if it never does."""
        target = self.rule.win_s - WON_TOLERANCE_S
        s = self.score[i]
        reached = np.nonzero(s >= target)[0]
        if not len(reached):
            return None
        k = int(reached[0])
        if k == 0 or s[k] <= s[k - 1]:
            return float(self.t[k])
        f = (target - s[k - 1]) / (s[k] - s[k - 1])
        return float(self.t[k - 1] + f * (self.t[k] - self.t[k - 1]))

    def winner(self) -> tuple[int, float] | None:
        """The first aircraft to win and when, or None."""
        if self.pair is None:
            return None
        won = [(w, i) for i in self.pair if (w := self.win_time(i)) is not None]
        if not won:
            return None
        w, i = min(won)
        return i, w


def scene_timeline(
    keys: Sequence[str],
    flights: Sequence,
    poses: Sequence[Poses],
    duration: float,
    chosen: Sequence[str] | None,
    rule: ScoringRule,
    source: ScoreSource = "auto",
) -> ScoringTimeline:
    """The timeline of a set of aircraft: the chosen pair (or the first two)
    by ``resolve_pair``, then ``ScoringTimeline``."""
    return ScoringTimeline(keys, flights, poses, duration, resolve_pair(keys, chosen), rule,
                           source)  # fmt: skip

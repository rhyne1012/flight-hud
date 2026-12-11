"""What the overlay shows, measured from the tracks: one tested place.

Every quantity is worked out once, on a fixed grid over the whole file
(``GRID_S``), so that a single frame and the clip's frame at the same time
read the same numbers. Positions and attitudes are the scene's own (the
aircraft's ``poses``: metres from the scene's origin on the ground, so height
is height above the scene's ground).

- speed: length of the velocity, m/s (the file's ``vel.n/e/d`` when it has
  them, else differences of position), or the file's airspeed (``speed``:
  ground, air, or auto = air when the file has it);
- height above the scene's ground, m, or the file's height above ground;
- load factor from the trajectory (``load_factor``), NaN near the ends of
  the data and across gaps, where it cannot be measured, or the file's;
- throttle and control surface positions, only from the file (``controls``).

File channels come first, computed values second: ``FILE_CHANNELS`` lists,
per quantity, the channels taken in this order (standard ACMI properties,
then custom ones; docs/ACMI.md), and ``sources`` says what each aircraft's
quantities come from.
- for the two aircraft of the duel: range, closure rate (positive while the
  range shrinks), each one's off-nose angle to the other and whether the
  other is in its zone (``rules.py``), whether it scores and its summed time
  on target: from the file's ``user.Scoring`` and ``user.ScoreTime`` when
  both aircraft have them (unless told to compute), else computed from the
  rule.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from flight_hud.scene.overlay.rules import ScoringRule, in_zone, off_angle

G0 = 9.80665
GRID_S = 0.05
KT_MS = 1852.0 / 3600.0
FT_M = 0.3048
KMH_MS = 1.0 / 3.6
WON_TOLERANCE_S = 1e-3  # a summed time written as 0.9999 has won

Poses = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
ScoreSource = Literal["auto", "file", "computed"]
SpeedSource = Literal["ground", "air", "auto"]

# Quantity -> channels that carry it in a file, in order of preference, with
# the factor to SI units.
FILE_CHANNELS: dict[str, tuple[tuple[str, float], ...]] = {
    "g": (("nz", 1.0), ("user.Nz", 1.0), ("user.G", 1.0), ("user.LoadFactor", 1.0)),
    "airspeed": (
        ("airspeed.ias", 1.0), ("airspeed.cas", 1.0), ("airspeed.tas", 1.0), ("user.Kts", KT_MS),
    ),
    "height": (("alt.agl", 1.0), ("user.AglFt", FT_M)),
    "throttle": (("throttle", 1.0),),
    "flaps": (("flaps", 1.0),),
    "aileron.left": (("aileron.left", 1.0),),
    "aileron.right": (("aileron.right", 1.0),),
    "elevator": (("elevator", 1.0),),
    "rudder": (("rudder", 1.0),),
}  # fmt: skip
CONTROLS = ("throttle", "flaps", "aileron.left", "aileron.right", "elevator", "rudder")


def file_channel(flight, quantity: str) -> tuple[str, float] | None:
    """The channel of ``flight`` that carries ``quantity`` (FILE_CHANNELS), if any."""
    for name, scale in FILE_CHANNELS[quantity]:
        if flight.has(name):
            return name, scale
    return None


def sources(flight, speed: SpeedSource = "auto") -> dict[str, str]:
    """Where the shown speed, height and load factor of ``flight`` come from."""
    air = file_channel(flight, "airspeed")
    if speed == "air" and air is None:
        names = ", ".join(n for n, _ in FILE_CHANNELS["airspeed"])
        raise ValueError(f"speed 'air': the file has no airspeed ({names}); use ground or auto")
    out = {}
    if air is not None and speed != "ground":
        out["speed"] = f"file {air[0]} (airspeed)"
    elif all(flight.has(f"vel.{a}") for a in "ned"):
        out["speed"] = "ground speed from the velocity channels"
    else:
        out["speed"] = "ground speed from positions"
    h = file_channel(flight, "height")
    out["height"] = f"file {h[0]}" if h else "computed above the scene's ground"
    g = file_channel(flight, "g")
    out["g"] = f"file {g[0]}" if g else "computed from the trajectory"
    for q in CONTROLS:
        c = file_channel(flight, q)
        if c is not None:
            out[q] = f"file {c[0]}"
    return out


def load_factor(t: np.ndarray, ned: np.ndarray, rot: np.ndarray, half_s: float = 0.4) -> np.ndarray:
    """Normal load factor n_z (G) from a trajectory.

    The acceleration is the second derivative of a quadratic fitted, per
    axis, to the NED positions within ``half_s`` of each sample (a local
    least-squares fit, so noise is averaged over the window). The specific
    force is ``f = a - g`` (g is 9.81 m/s^2 down); the load factor is its
    part along the body's -z axis (up through the canopy):
    ``n_z = -f . z_body / g0``, so level flight reads 1.0.

    NaN where the window is not complete: within ``half_s`` of the first or
    last sample, and where a gap inside the window is more than twice the
    usual step. A wrong number there would look as sure as a right one.
    """
    t = np.asarray(t, dtype=np.float64)
    ned = np.asarray(ned, dtype=np.float64)
    out = np.full(len(t), np.nan)
    ok = np.isfinite(ned).all(axis=1) & np.isfinite(t)
    if ok.sum() < 5:
        return out
    idx = np.nonzero(ok)[0]
    tt = t[idx]
    step = float(np.median(np.diff(tt)))
    eps = 1e-6
    lo = np.searchsorted(tt, tt - half_s - eps, side="left")
    hi = np.searchsorted(tt, tt + half_s + eps, side="right")
    gaps = np.diff(tt) > 2.0 * step
    gap_count = np.concatenate([[0], np.cumsum(gaps)])
    z_body = np.asarray(rot, dtype=np.float64)[idx, :, 2]
    for n, i in enumerate(idx):
        a, b = lo[n], hi[n]
        if tt[n] - tt[0] < half_s - eps or tt[-1] - tt[n] < half_s - eps:
            continue
        if gap_count[b - 1] - gap_count[a] > 0 or b - a < 4:
            continue
        if tt[a] > tt[n] - half_s + 1.5 * step or tt[b - 1] < tt[n] + half_s - 1.5 * step:
            continue  # the window runs past the data on one side (a gap next to it)
        tau = tt[a:b] - tt[n]
        design = np.stack([np.ones_like(tau), tau, tau * tau], axis=1)
        coef, *_ = np.linalg.lstsq(design, ned[idx[a:b]], rcond=None)
        acc = 2.0 * coef[2]
        f = acc - np.array([0.0, 0.0, G0])
        out[i] = -float(f @ z_body[n]) / G0
    return out


@dataclass(frozen=True)
class Craft:
    """One aircraft as the measurement sees it."""

    key: str
    flight: object  # FlightData
    poses: Poses  # times -> (NED (N, 3), body-to-earth (N, 3, 3)), the scene's own


class Measures:
    """Every quantity of every aircraft on one time grid over the file.

    ``pair`` names the two aircraft of the duel by their place in ``crafts``
    (None: no duel quantities). ``source`` chooses where scoring comes from.
    """

    def __init__(
        self,
        crafts: Sequence[Craft],
        duration: float,
        pair: tuple[int, int] | None = None,
        rule: ScoringRule | None = None,
        source: ScoreSource = "auto",
        grid_s: float = GRID_S,
        speed: SpeedSource = "auto",
    ) -> None:
        self.crafts = list(crafts)
        self.keys = [c.key for c in self.crafts]
        self.rule = rule or ScoringRule()
        self.pair = pair
        self.grid_s = grid_s
        n = max(2, math.ceil(duration / grid_s - 1e-9) + 1)
        self.t = np.arange(n) * grid_s
        k = len(self.crafts)
        self.ned = np.full((k, n, 3), np.nan)
        self.nose = np.full((k, n, 3), np.nan)
        self.vel = np.full((k, n, 3), np.nan)
        self.g = np.full((k, n), np.nan)
        for i, c in enumerate(self.crafts):
            ned, rot = c.poses(self.t)
            self.ned[i] = ned
            self.nose[i] = rot[:, :, 0]  # body x: depends on pitch and heading only
            self.vel[i] = self._velocity(c, ned)
            self.g[i] = self._load_factor(c)
        self.ground_speed = np.linalg.norm(self.vel, axis=-1)
        self.speed = self.ground_speed.copy()
        self.height = -self.ned[:, :, 2]
        self.sources = [sources(c.flight, speed) for c in self.crafts]
        self.controls: list[dict[str, np.ndarray]] = [{} for _ in self.crafts]
        for i, c in enumerate(self.crafts):
            self._from_file(i, c, speed)
        self.range = np.full(n, np.nan)
        self.closure = np.full(n, np.nan)
        self.off = np.full((k, n), np.nan)
        self.zone = np.zeros((k, n), bool)
        self.scoring = np.zeros((k, n), bool)
        self.score = np.zeros((k, n))
        self.score_source = "none"
        if pair is not None:
            self._duel(pair, source)

    # --- per aircraft --------------------------------------------------------

    def _velocity(self, c: Craft, ned: np.ndarray) -> np.ndarray:
        fl = c.flight
        if all(fl.has(f"vel.{a}") for a in "ned"):
            s = fl.sample_many(self.t, ("vel.n", "vel.e", "vel.d"))
            vel = np.stack([s["vel.n"], s["vel.e"], s["vel.d"]], axis=-1)
            return np.where(np.isfinite(ned).all(axis=1)[:, None], vel, np.nan)
        return np.gradient(ned, self.t, axis=0)

    def _from_file(self, i: int, c: Craft, speed: SpeedSource) -> None:
        """The file's values where it has them (``sources``)."""

        def read(quantity):
            ch = file_channel(c.flight, quantity)
            if ch is None:
                return None
            return c.flight.sample_many(self.t, (ch[0],))[ch[0]] * ch[1]

        if speed != "ground" and (v := read("airspeed")) is not None:
            self.speed[i] = v
        if (v := read("height")) is not None:
            self.height[i] = v
        if (v := read("g")) is not None:
            self.g[i] = v
        for q in CONTROLS:
            if (v := read(q)) is not None:
                self.controls[i][q] = v

    def _load_factor(self, c: Craft) -> np.ndarray:
        fl = c.flight
        if not fl.has("lat"):
            return np.full(len(self.t), np.nan)
        times = np.asarray(fl["lat"].t, dtype=np.float64)
        ned, rot = c.poses(times)
        g = load_factor(times, ned, rot)
        return _interp(self.t, times, g)

    # --- the duel ---------------------------------------------------------------

    def _duel(self, pair: tuple[int, int], source: ScoreSource) -> None:
        a, b = pair
        line = self.ned[b] - self.ned[a]
        self.range = np.linalg.norm(line, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.closure = -np.sum(line * (self.vel[b] - self.vel[a]), axis=-1) / self.range
        for me, other in ((a, b), (b, a)):
            to_other = self.ned[other] - self.ned[me]
            self.off[me] = off_angle(self.nose[me], to_other)
            self.zone[me] = in_zone(self.off[me], self.range, self.rule)
        have = all(
            self.crafts[i].flight.has(c) for i in pair for c in ("user.Scoring", "user.ScoreTime")
        )
        if source == "file" and not have:
            missing = [self.keys[i] for i in pair if not self.crafts[i].flight.has("user.Scoring")
                       or not self.crafts[i].flight.has("user.ScoreTime")]  # fmt: skip
            raise ValueError(
                f"scoring source 'file': aircraft {', '.join(missing)} have no user.Scoring and "
                'user.ScoreTime channels; use source = "computed" or "auto"'
            )
        if have and source != "computed":
            self.score_source = "file"
            for i in pair:
                s = self.crafts[i].flight.sample_many(self.t, ("user.Scoring", "user.ScoreTime"))
                self.scoring[i] = np.nan_to_num(s["user.Scoring"]) > 0.5
                self.score[i] = np.maximum.accumulate(np.nan_to_num(s["user.ScoreTime"]))
        else:
            self.score_source = "computed"
            for i in pair:
                self.scoring[i] = self.zone[i]
                self.score[i] = np.concatenate([[0.0], np.cumsum(self.zone[i][:-1]) * self.grid_s])

    def opponent(self, i: int) -> int | None:
        if self.pair is None or i not in self.pair:
            return None
        return self.pair[1] if self.pair[0] == i else self.pair[0]

    # --- reading ----------------------------------------------------------------

    def index(self, t: float) -> int:
        """Grid sample at or before ``t``."""
        return int(np.clip(math.floor(t / self.grid_s + 1e-9), 0, len(self.t) - 1))

    def at(self, series: np.ndarray, t: float) -> float:
        """A continuous quantity (N,) at time ``t`` (linear between samples)."""
        return float(_interp(np.array([t]), self.t, series)[0])

    def flag(self, series: np.ndarray, t: float) -> bool:
        return bool(series[self.index(t)])

    def won(self, i: int, t: float) -> bool:
        return self.at(self.score[i], t) >= self.rule.win_s - WON_TOLERANCE_S


def _interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation that keeps NaN where either neighbour is NaN and
    gives NaN outside ``xp``."""
    x = np.asarray(x, dtype=np.float64)
    xp = np.asarray(xp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if len(xp) == 0:
        return np.full(len(x), np.nan)
    j = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, max(len(xp) - 2, 0))
    if len(xp) == 1:
        return np.where(np.isclose(x, xp[0]), fp[0], np.nan)
    x0, x1 = xp[j], xp[j + 1]
    w = np.clip((x - x0) / np.where(x1 > x0, x1 - x0, 1.0), 0.0, 1.0)
    out = fp[j] * (1 - w) + fp[j + 1] * w
    out = np.where(w == 0, fp[j], np.where(w == 1, fp[j + 1], out))
    out[(x < xp[0] - 1e-9) | (x > xp[-1] + 1e-9)] = np.nan
    return out

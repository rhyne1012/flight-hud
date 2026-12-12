"""What each aircraft's block says at a time: held readouts and scoring states.

States follow the flight-deck colour meanings (FAA AC 25-11B): green is an
engaged state (this aircraft scores now), amber a caution (the opponent
scores on this aircraft now), a white box a changed state (won). Nothing
flashes. Colour is never the only cue: scoring also shows as a growing AIM
time and the target-designator square, being scored on as a growing HIT
time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from flight_replay.scene.overlay.hold import Held, counter
from flight_replay.scene.overlay.measure import FT_M, KMH_MS, KT_MS, Measures, _interp

RGBA = tuple[int, int, int, int]
GREEN: RGBA = (40, 200, 90, 255)  # engaged: a little darker than pure green, for white text
GREEN_TEXT: RGBA = (120, 235, 150, 255)  # green that reads on a dark plate
AMBER: RGBA = (255, 190, 0, 255)  # caution, as the HUD's; far yellower and lighter than vermillion
WHITE: RGBA = (255, 255, 255, 255)
MINUS = "\u2212"  # the true minus sign


@dataclass(frozen=True)
class CraftState:
    """Scoring state of one aircraft of the duel at one time."""

    scoring: bool  # it scores now and has not yet won
    won: bool  # its time on target has reached the winning time
    hit: bool  # the opponent scores on it now and has not yet won: time against it grows
    aim: float  # own time on target as shown, s
    against: float  # the opponent's time on target (time against this aircraft) as shown, s
    on_target: bool = False  # the opponent is in its zone now, won or not (designator square)


def craft_state(scoring: bool, won: bool, opp_scoring: bool, opp_won: bool, aim, against):
    """The state from the raw flags: after a win the colours stop (scoring
    and being scored on end), the designator stays while the zone holds."""
    return CraftState(scoring and not won, won, opp_scoring and not opp_won, aim, against, scoring)


def bar_colors(state: CraftState | None, identity: RGBA) -> list[RGBA]:
    """Colours of the identity bar, top to bottom: green while scoring, amber
    while being scored on, both (split) when both, else the identity colour."""
    if state is None:
        return [identity]
    colors = []
    if state.scoring:
        colors.append(GREEN)
    if state.hit:
        colors.append(AMBER)
    return colors or [identity]


@dataclass(frozen=True)
class Units:
    speed: tuple[float, str]  # metres per second per shown unit, label
    height: tuple[float, str]
    range: tuple[float, str]
    speed_step: float
    height_step: float
    range_step: float


def units(system: str, range_unit: str) -> Units:
    if system == "metric":
        speed, height, s_step, h_step = (KMH_MS, "KM/H"), (1.0, "M"), 1.0, 1.0
    else:
        speed, height, s_step, h_step = (KT_MS, "KT"), (FT_M, "FT"), 1.0, 5.0
    rng, r_step = ((FT_M, "FT"), 5.0) if range_unit == "ft" else ((1.0, "M"), 1.0)
    return Units(speed, height, rng, s_step, h_step, r_step)


def signed(v: float) -> str:
    """+3, 0, or 3 after a true minus sign (U+2212)."""
    if not math.isfinite(v):
        return "--"
    r = round(v)
    if r == 0:
        return "0"
    return ("+" if r > 0 else MINUS) + f"{abs(r):d}"


def decimal(v: float, digits: int = 1) -> str:
    if not math.isfinite(v):
        return "--"
    text = f"{abs(v):.{digits}f}"
    return (MINUS + text) if v < 0 and float(text) != 0 else text


def whole(v: float) -> str:
    return f"{round(v):d}" if math.isfinite(v) else "--"


class Readouts:
    """Held, formatted readouts of every aircraft and of the duel."""

    def __init__(self, m: Measures, u: Units, rate: float = 4.0, tempo=None) -> None:
        """``tempo``: the clip's ``TimeMap``. Digits change on ticks of pace
        (video time at the normal rate), so they keep their pace in slow
        motion; each tick reads the flight at its pace. The ``field``,
        ``range_text`` and ``closure_text`` times are paces; ``state``'s a
        flight time."""
        self.m = m
        self.u = u
        dur = float(m.t[-1])
        flight = (lambda p: p) if tempo is None or tempo.identity else tempo.flight
        if tempo is not None and not tempo.identity:
            dur = tempo.pace(dur, "right")
        if tempo is not None:
            rate = rate / tempo.speed  # per second of video -> per second of pace

        def held(series, scale, step, fast=4.0):
            return Held(lambda ps: _interp(flight(ps), m.t, series) / scale, dur, step,
                        rate=rate, fast=fast)  # fmt: skip

        k = len(m.crafts)
        self.speed = [held(m.speed[i], u.speed[0], u.speed_step) for i in range(k)]
        self.height = [held(m.height[i], u.height[0], u.height_step) for i in range(k)]
        self.g = [held(m.g[i], 1.0, 0.1) for i in range(k)]
        self.off = [held(m.off[i], 1.0, 1.0) for i in range(k)]
        self.range = held(m.range, u.range[0], u.range_step)
        self.closure = held(m.closure, u.speed[0], u.speed_step)

    def field(self, name: str, i: int, t: float) -> str:
        if name == "speed":
            return whole(self.speed[i].at(t))
        if name == "height":
            return whole(self.height[i].at(t))
        if name == "g":
            return decimal(self.g[i].at(t))
        if name == "off_angle":
            return whole(self.off[i].at(t))
        raise KeyError(name)

    def unit(self, name: str) -> str:
        return {"speed": self.u.speed[1], "height": self.u.height[1], "g": "G",
                "off_angle": "° ATA"}[name]  # fmt: skip

    def template(self, name: str) -> str:
        """Widest text the field shows anywhere in the flight (rendering is
        offline, so it is known), so a block keeps its width as values change
        and its digits stay in their columns."""
        held = {"speed": self.speed, "height": self.height, "g": self.g, "off_angle": self.off}
        return _widest([h.shown for h in held[name]], 1 if name == "g" else 0)

    def range_template(self) -> str:
        return _widest([self.range.shown], 0)

    def closure_template(self) -> str:
        return "+" + _widest([np.abs(self.closure.shown)], 0)

    def range_text(self, t: float) -> str:
        return whole(self.range.at(t))

    def closure_text(self, t: float) -> str:
        return signed(self.closure.at(t))

    def state(self, i: int, t: float) -> CraftState | None:
        m = self.m
        o = m.opponent(i)
        if o is None:
            return None
        return craft_state(
            m.flag(m.scoring[i], t), m.won(i, t), m.flag(m.scoring[o], t), m.won(o, t),
            counter(m.at(m.score[i], t)), counter(m.at(m.score[o], t)),
        )  # fmt: skip

    def states(self, t: float) -> list[CraftState | None]:
        return [self.state(i, t) for i in range(len(self.m.crafts))]


def _widest(series: list[np.ndarray], digits: int) -> str:
    """A text as wide as the widest of these values when shown: zeros, a
    minus sign if any is negative."""
    values = np.concatenate([np.asarray(v, float).ravel() for v in series])
    values = values[np.isfinite(values)]
    big = float(np.abs(values).max()) if len(values) else 0.0
    whole_digits = max(1, len(f"{round(big):d}"))
    text = "0" * whole_digits + ("." + "0" * digits if digits else "")
    if len(values) and (values < 0).any() and decimal(float(values.min()), digits) != "0.0":
        text = MINUS + text
    return text


def shooters(states: list[CraftState | None]) -> list[int]:
    """Aircraft that have the opponent in their zone now (a designator goes
    round the opponent)."""
    return [i for i, s in enumerate(states) if s is not None and s.on_target]


def series_has(values: np.ndarray) -> bool:
    return bool(np.isfinite(values).any())

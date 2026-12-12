"""Slow motion and holds: how the clip's video time maps to flight time.

A scene may play stretches of the flight at another rate (``[[tempo]]``:
from, to, rate, ease) and freeze it at chosen moments (``[[hold]]``: at,
hold, ease). ``TimeMap`` turns that into one monotonic function from video
time to flight time; every frame is made from it.

Three clocks:

- **Flight time** ``t``: seconds of the file. Everything measured from the
  flight is a function of it (poses, trails, cones, scoring, the clock).
- **Pace** ``p``: video time measured in flight seconds at the normal rate,
  that is video seconds times ``[output] speed``, counted so that pace and
  flight time agree before the first change of rate. It runs on through a
  hold. Things that are animations for the viewer rather than facts of the
  flight run on it: label moves, digit changes, camera moves in a hold.
  Without tempo or holds, pace is flight time, so a scene without them is
  made exactly as before.
- **Video time** ``tau``: seconds of the clip from its first frame,
  ``(p - p_start) / speed``.

How the map is built (all in closed form or by Gauss-Legendre quadrature,
no tables):

1. The rate ``r(t)`` (flight seconds per pace second) is 1 outside the
   ranges, ``rate`` inside ``from`` to ``to``, and changes over ``ease``
   flight seconds before ``from`` and after ``to`` along a smootherstep,
   so the rate and its first two derivatives never jump. ``base(t)``, the
   integral of ``1 / r``, is pace without holds.
2. A hold at flight time ``at`` stops the flight for ``hold`` video
   seconds. With an ``ease`` (video seconds) the flight slows to a stop
   over that time before the hold and starts again over it after, along
   the same curve, so the rate (relative to the rate there) falls from 1
   to 0 and rises again without a jump; each ease takes in half its length
   of flight at the rate there. A hold is a warp ``w(p)`` of pace before
   ``base`` is inverted: ``t = base^-1(w(p))``.

At a hold, one flight time has many paces; ``pace(t, "left")`` is where
the hold begins, ``pace(t, "right")`` where it ends.

Frame times. Every way of addressing a frame comes down to one rule, so a
frame of the clip and a single frame (``scene frame``, ``scene preview``,
the frame pool's workers) at the same address are the same picture:

- the clip's origin is ``P0 = on_grid(pace(from, "left"))``;
- frame ``k`` is at pace ``on_grid(P0 + (k / fps) * speed)`` and video
  time ``tau`` at ``on_grid(P0 + tau * speed)``: the same number when
  ``tau`` is ``k / fps`` (``video_to_pace``);
- the flight time of pace ``p`` is ``flight(p)``, on the grid (in a hold
  exactly its ``at``);
- flight time ``t`` addresses the first frame whose flight time is ``t``
  (``flight_to_pace``; ``pace(t, "left")`` when none lands there).

``on_grid`` rounds to the nanosecond, so a frame meant to be at 0.8 s is at
the 0.8 a scene file writes, not at 0.7999999999999999 before a cut there,
however it was added up or mapped back; a hold's first and last frames
(``hold_span``) are on the grid too.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import numpy as np

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
MIN_RATE = 0.02
MAX_RATE = 50.0
FADE_S = 0.25  # video seconds a hold's cue takes to appear and go when the hold has no ease
TIME_DECIMALS = 9  # frame times are kept to the nanosecond


def on_grid(x):
    """``x`` (seconds, a number or an array) rounded to the nanosecond: the
    one rounding every frame time goes through (see the module's notes)."""
    if np.ndim(x):
        return np.round(np.asarray(x, dtype=np.float64), TIME_DECIMALS)
    return float(np.round(float(x), TIME_DECIMALS))


def smootherstep(x: float) -> float:
    """0 to 1 with zero slope and curvature at both ends."""
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def _rise(s: float) -> float:
    """Integral of smootherstep from 0 to ``s`` (0 to 1/2)."""
    s = min(max(s, 0.0), 1.0)
    return s**4 * (s * (s - 3.0) + 2.5)


def _fall(s: float) -> float:
    """Integral of 1 - smootherstep from 0 to ``s`` (0 to 1/2)."""
    s = min(max(s, 0.0), 1.0)
    return s - _rise(s)


def _solve(f, target: float) -> float:
    """``s`` in 0 to 1 with ``f(s) == target`` for a rising ``f`` (bisection,
    then Newton by secants; to 1e-14)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Tempo:
    """Flight time ``start`` to ``end`` played at ``rate`` (0.25: four times
    slower), reached over ``ease`` flight seconds before ``start`` and left
    over ``ease`` after ``end``."""

    start: float
    end: float
    rate: float
    ease: float = 0.5
    caption: str = ""


@dataclass(frozen=True)
class Hold:
    """The flight stopped at flight time ``at`` for ``length`` video seconds.

    ``ease``: video seconds of slowing to the stop before it and of starting
    again after it (0: a plain freeze). ``orbit`` (degrees, + clockwise seen
    from above) and ``push`` (the distance at the end of the hold as a share
    of the shot's) move the camera about the point it looks at while the
    flight stands still; the move returns over ``release`` video seconds
    after the hold. ``caption``: a line the overlay shows during the hold.
    """

    at: float
    length: float
    ease: float = 0.0
    orbit: float = 0.0
    push: float = 1.0
    release: float = 1.0
    caption: str = ""

    @property
    def moves(self) -> bool:
        return self.orbit != 0.0 or self.push != 1.0


@dataclass(frozen=True)
class _Piece:
    """A stretch of flight time where the rate is constant (r0 == r1) or
    eases from r0 to r1; ``b0`` is pace without holds at ``t0``."""

    t0: float
    t1: float
    r0: float
    r1: float
    b0: float = 0.0

    def rate(self, t: float) -> float:
        if self.r0 == self.r1:
            return self.r0
        return self.r0 + (self.r1 - self.r0) * smootherstep((t - self.t0) / (self.t1 - self.t0))

    def integral(self, t: float) -> float:
        """Pace from ``t0`` to ``t``: the integral of 1 / rate."""
        h = t - self.t0
        if self.r0 == self.r1:
            return h / self.r0
        if h <= 0:
            return 0.0
        nodes = self.t0 + (_GL_X + 1.0) * 0.5 * h
        x = np.clip((nodes - self.t0) / (self.t1 - self.t0), 0.0, 1.0)
        r = self.r0 + (self.r1 - self.r0) * x * x * x * (x * (6 * x - 15) + 10)
        return float(np.sum(_GL_W / r) * 0.5 * h)

    @property
    def length(self) -> float:
        return self.integral(self.t1)

    def invert(self, b: float) -> float:
        """Flight time at which the pace from ``t0`` is ``b``."""
        if self.r0 == self.r1:
            return self.t0 + b * self.r0
        if b <= 0.0:
            return self.t0
        lo, hi = self.t0, self.t1
        t = self.t0 + (self.t1 - self.t0) * min(max(b / self.length, 0.0), 1.0)
        for _ in range(60):
            f = self.integral(t) - b
            if f == 0.0:
                return t
            if f > 0:
                hi = t
            else:
                lo = t
            step = f * self.rate(t)
            nt = t - step
            if not lo < nt < hi:
                nt = 0.5 * (lo + hi)
            if abs(nt - t) < 1e-14:
                return nt
            t = nt
        return t


@dataclass(frozen=True)
class _HoldPlan:
    hold: Hold
    b: float  # pace without holds at ``at``
    e: float  # ease, pace seconds
    h: float  # length, pace seconds
    a: float  # pace where the approach starts
    h0: float  # pace where the flight stops
    h1: float  # pace where it starts again
    d1: float  # pace where the departure ends
    shift: float  # pace added by the holds before this one
    g0: float = 0.0  # h0 on the frame-time grid: the first frame of the hold
    g1: float = 0.0  # h1 on it: the last


@dataclass(frozen=True)
class Cue:
    """What the overlay shows of the tempo at one pace."""

    strength: float  # 0 to 1: how far the cue has come in
    rate: float  # the rate the cue names (the range's, not the eased one); 0 in a hold
    hold: int | None  # index of the hold being approached, held or left
    caption: str  # the range's or hold's caption ("" for none)
    caption_alpha: float = 0.0  # how visible the caption is, 0 to 1


class TimeMap:
    """Video time to flight time and back for a scene's ``[[tempo]]`` and
    ``[[hold]]`` tables. ``speed`` is ``[output] speed`` (flight seconds per
    video second at the normal rate); hold lengths and eases are video
    seconds. With neither tempo nor holds it is the identity."""

    def __init__(self, tempos=(), holds=(), speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.speed = float(speed)
        self.tempos = tuple(sorted(tempos, key=lambda x: x.start))
        self.holds = tuple(sorted(holds, key=lambda x: x.at))
        _check(self.tempos, self.holds)
        self.identity = not self.tempos and not self.holds
        self._pieces = self._build_pieces()
        self._piece_starts = [p.t0 for p in self._pieces]
        self._plans = self._build_holds()
        self._plan_starts = [h.a for h in self._plans]
        self._held_starts = [h.g0 for h in self._plans]

    # --- the rate without holds ---------------------------------------------------

    def _build_pieces(self) -> list[_Piece]:
        raw: list[tuple[float, float, float, float]] = []
        for tp in self.tempos:
            if tp.ease > 0:
                raw.append((tp.start - tp.ease, tp.start, 1.0, tp.rate))
            raw.append((tp.start, tp.end, tp.rate, tp.rate))
            if tp.ease > 0:
                raw.append((tp.end, tp.end + tp.ease, tp.rate, 1.0))
        pieces: list[_Piece] = []
        if not raw:
            return pieces
        lo = min(0.0, raw[0][0])
        b = lo  # pace at lo, counted from flight time 0 below
        cursor = lo
        for t0, t1, r0, r1 in raw:
            if t0 > cursor:
                pieces.append(_Piece(cursor, t0, 1.0, 1.0, b))
                b += t0 - cursor
            piece = _Piece(t0, t1, r0, r1, b)
            pieces.append(piece)
            b += piece.length
            cursor = t1
        # count pace from flight time 0
        zero = self._base_with(pieces, 0.0)
        return [_Piece(p.t0, p.t1, p.r0, p.r1, p.b0 - zero) for p in pieces]

    @staticmethod
    def _base_with(pieces: list[_Piece], t: float) -> float:
        for p in pieces:
            if p.t0 <= t <= p.t1:
                return p.b0 + p.integral(t)
        if t < pieces[0].t0:
            return pieces[0].b0 + (t - pieces[0].t0)
        last = pieces[-1]
        return last.b0 + last.length + (t - last.t1)

    def base(self, t: float) -> float:
        """Pace without holds at flight time ``t``."""
        if not self._pieces:
            return t
        k = bisect.bisect_right(self._piece_starts, t) - 1
        if k < 0:
            first = self._pieces[0]
            return t if first.t0 >= 0 else first.b0 + (t - first.t0)
        p = self._pieces[k]
        if t <= p.t1:
            return p.b0 + p.integral(t)
        return p.b0 + p.length + (t - p.t1)

    def base_inverse(self, b: float) -> float:
        """Flight time at which pace without holds is ``b``."""
        if not self._pieces:
            return b
        first = self._pieces[0]
        if b < first.b0:
            return b if first.t0 >= 0 else first.t0 + (b - first.b0)
        lo, hi = 0, len(self._pieces) - 1
        while lo < hi:  # last piece starting at or before b
            mid = (lo + hi + 1) // 2
            if self._pieces[mid].b0 <= b:
                lo = mid
            else:
                hi = mid - 1
        p = self._pieces[lo]
        length = p.length
        if b - p.b0 <= length:
            return p.invert(b - p.b0)
        return p.t1 + (b - p.b0 - length)

    def base_rate(self, t: float) -> float:
        """Flight seconds per pace second at ``t`` outside holds."""
        if not self._pieces:
            return 1.0
        k = bisect.bisect_right(self._piece_starts, t) - 1
        if k < 0 or t > self._pieces[k].t1:
            return 1.0
        return self._pieces[k].rate(t)

    # --- holds ------------------------------------------------------------------

    def _build_holds(self) -> list[_HoldPlan]:
        plans = []
        shift = 0.0
        prev_end = -math.inf
        for i, h in enumerate(self.holds):
            b = self.base(h.at)
            e = h.ease * self.speed
            ln = h.length * self.speed
            if b - e / 2 < prev_end - 1e-12:
                raise ValueError(
                    f"hold[{i}]: the hold at {h.at:g} s is too close to the one before for "
                    "their eases (each ease takes in half its length of flight at the rate "
                    "there); move them apart or shorten the eases"
                )
            a = b - e / 2 + shift
            h0 = a + e
            h1 = h0 + ln
            plans.append(_HoldPlan(h, b, e, ln, a, h0, h1, h1 + e, shift, on_grid(h0), on_grid(h1)))
            shift += ln + e
            prev_end = b + e / 2
        return plans

    def _warp(self, p: float) -> tuple[float, float, int | None]:
        """Pace without holds for pace ``p``, its slope, and the hold whose
        approach, hold or departure ``p`` is in (or None)."""
        k = bisect.bisect_right(self._plan_starts, p) - 1
        if k < 0:
            return p, 1.0, None
        h = self._plans[k]
        if p < h.h0:
            s = (p - h.a) / h.e
            return h.b - h.e / 2 + h.e * _fall(s), 1.0 - smootherstep(s), k
        if p <= h.h1:
            return h.b, 0.0, k
        if p < h.d1:
            s = (p - h.h1) / h.e
            return h.b + h.e * _rise(s), smootherstep(s), k
        return p - (h.shift + h.h + h.e), 1.0, None

    # --- the map ---------------------------------------------------------------------

    def flight(self, p):
        """Flight time at pace ``p`` (a number or an array), on the frame-time
        grid (``on_grid``); in a hold exactly its ``at``."""
        if self.identity:
            return on_grid(p)
        if np.ndim(p):
            return np.array([self._flight(float(x)) for x in np.ravel(p)]).reshape(np.shape(p))
        return self._flight(float(p))

    def _flight(self, p: float) -> float:
        k = self.held(p)
        if k is not None:
            return self._plans[k].hold.at  # exactly the held moment
        w, _, _ = self._warp(p)
        return on_grid(self.base_inverse(w))

    def pace(self, t: float, side: str = "left") -> float:
        """Pace at flight time ``t``; at a hold, its first frame (``left``) or
        its last (``right``) on the frame-time grid."""
        if self.identity:
            return t
        b = self.base(t)
        for h in self._plans:
            if t == h.hold.at:
                return h.g0 if side == "left" else h.g1
            if b < h.b - h.e / 2:
                return b + h.shift
            if b < h.b:
                x = (b - (h.b - h.e / 2)) / h.e
                return h.a + h.e * _solve(_fall, x)
            if b == h.b:
                return h.g0 if side == "left" else h.g1
            if b < h.b + h.e / 2:
                x = (b - h.b) / h.e
                return h.h1 + h.e * _solve(_rise, x)
        if self._plans:
            last = self._plans[-1]
            return b + last.shift + last.h + last.e
        return b

    def pace_many(self, times, side: str = "left") -> np.ndarray:
        return np.array([self.pace(float(t), side) for t in np.ravel(times)])

    def rate(self, p: float) -> float:
        """Flight seconds per pace second at pace ``p`` (0 in a hold)."""
        if self.identity:
            return 1.0
        if self.held(p) is not None:
            return 0.0
        _, slope, _ = self._warp(p)
        return self.base_rate(self._flight(p)) * slope

    def held(self, p: float) -> int | None:
        """Index of the hold that stops the flight at pace ``p``, or None:
        from its first frame to its last on the frame-time grid."""
        k = bisect.bisect_right(self._held_starts, p) - 1
        if k >= 0 and self._plans[k].g0 <= p <= self._plans[k].g1:
            return k
        return None

    def hold_span(self, k: int) -> tuple[float, float]:
        """Pace of hold ``k``'s first and last frame (where it stops the
        flight and starts it again, on the frame-time grid)."""
        return self._plans[k].g0, self._plans[k].g1

    # --- clips ------------------------------------------------------------------------

    def clip_span(self, start: float, end: float) -> tuple[float, float]:
        """Pace of a clip from flight time ``start`` to ``end``: a hold at
        ``start`` or at ``end`` is inside the clip."""
        return self.pace(start, "left"), self.pace(end, "right")

    def video_length(self, start: float, end: float) -> float:
        """Seconds of video of a clip from flight time ``start`` to ``end``."""
        a, b = self.clip_span(start, end)
        return (b - a) / self.speed

    def frame_paces(self, start: float, end: float, fps: float) -> np.ndarray:
        """Pace of each frame of a clip from flight time ``start`` to ``end``:
        frame ``k`` at video time ``k / fps`` (``video_to_pace``). With
        neither tempo nor holds these are the flight times."""
        if not end > start:
            raise ValueError("the clip must end after it starts")
        a, b = self.clip_span(start, end)
        n = max(1, round((b - a) / self.speed * fps))
        return on_grid(on_grid(a) + (np.arange(n) / fps) * self.speed)

    def video_to_pace(self, tau: float, start: float) -> float:
        """Pace at ``tau`` seconds of video into a clip starting at flight
        ``start``: frame ``k`` of ``frame_paces`` when ``tau`` is ``k / fps``."""
        return on_grid(on_grid(self.pace(start, "left")) + tau * self.speed)

    def flight_to_pace(self, t: float, start: float, end: float, fps: float) -> float:
        """Pace of the frame at flight time ``t`` (``scene frame --at``): the
        first frame of the clip from ``start`` to ``end`` whose flight time is
        ``t`` (in a hold, the first frame of the hold), so the picture is
        that frame's; ``pace(t, "left")`` when no frame lands on ``t``."""
        t = on_grid(t)
        p = self.pace(t, "left")
        if not end > start:
            return p
        a, b = self.clip_span(start, end)
        a = on_grid(a)
        n = max(1, round((b - a) / self.speed * fps))
        k = math.floor((p - a) / self.speed * fps)
        for j in range(max(0, k - 2), min(n, k + 3)):
            pj = on_grid(a + (j / fps) * self.speed)
            if self.flight(pj) == t:
                return pj
        return p

    # --- what moves with the tempo ------------------------------------------------------

    def cue(self, p: float) -> Cue:
        """How far the tempo cue has come in at pace ``p``, and what it names."""
        if self.identity:
            return Cue(0.0, 1.0, None, "")
        t = self._flight(p)
        strength, rate, caption, alpha = 0.0, 1.0, "", 0.0
        fade = FADE_S * self.speed
        for tp in self.tempos:
            lo, hi = tp.start - tp.ease, tp.end + tp.ease
            if lo <= t <= hi:
                if t < tp.start:
                    w = smootherstep((t - lo) / tp.ease)
                    a = w
                elif t > tp.end:
                    w = 1.0 - smootherstep((t - tp.end) / tp.ease)
                    # the caption belongs to the range itself: it goes soon after ``to``
                    a = 1.0 - smootherstep((p - self.pace(tp.end, "left")) / fade)
                else:
                    w = a = 1.0
                if w > strength:
                    strength, rate, caption, alpha = w, tp.rate, tp.caption, a
        k = self.held(p)
        if k is None:
            _, _, k = self._warp(p)
        if k is not None:
            h = self._plans[k]
            if p < h.g0:
                w = smootherstep((p - h.a) / h.e)
            elif p <= h.g1:
                f = min(FADE_S * self.speed, h.h / 3)
                w = 1.0
                if h.e <= 0 and f > 0:
                    w = smootherstep(min(p - h.h0, h.h1 - p) / f)
            else:
                w = 1.0 - smootherstep((p - h.h1) / h.e)
            if h.g0 <= p <= h.g1:
                # in the hold the hold's own cue: the range's (if any) hands over to it
                return Cue(max(w, strength), 0.0, k, h.hold.caption, self.caption_alpha(p, k))
            if w >= strength:
                return Cue(w, 0.0, k, "")
        return Cue(strength, rate, None, caption, alpha if caption else 0.0)

    def caption_alpha(self, p: float, k: int) -> float:
        """How visible hold ``k``'s caption is at pace ``p``: in over
        ``FADE_S`` after the stop, out over it before the restart."""
        h = self._plans[k]
        if not h.g0 <= p <= h.g1:
            return 0.0
        f = min(FADE_S * self.speed, h.h / 3)
        if f <= 0:
            return 1.0
        return smootherstep(min(p - h.h0, h.h1 - p) / f)

    def camera_moves(self, p: float) -> list[tuple[Hold, float]]:
        """Every hold whose camera move applies at pace ``p``, and how far it
        has gone (0 to 1): eased over the hold, back over ``release`` after.
        A move still returning when the next hold starts its own is not cut
        short: the camera carries both (``Director``), each continuous."""
        out = []
        for h in self._plans:
            if not h.hold.moves or p < h.g0:
                continue
            if p <= h.g1:
                span = h.g1 - h.g0
                out.append((h.hold, smootherstep((p - h.g0) / span) if span > 0 else 1.0))
                continue
            r = h.hold.release * self.speed
            if r > 0 and p < h.g1 + r:
                out.append((h.hold, 1.0 - smootherstep((p - h.g1) / r)))
        return out

    def camera_move(self, p: float) -> tuple[Hold, float] | None:
        """The latest hold whose camera move applies at pace ``p`` and how far
        it has gone (``camera_moves``), or None."""
        moves = self.camera_moves(p)
        return moves[-1] if moves else None

    # --- text -------------------------------------------------------------------------

    def describe(self, start: float, end: float) -> list[str]:
        """Lines for ``scene check``: each range and hold with its video length."""
        lines = []
        for tp in self.tempos:
            a, b = self.base(tp.start - tp.ease), self.base(tp.end + tp.ease)  # holds left out
            lines.append(
                f"tempo     {tp.start:6.2f} - {tp.end:6.2f} s at {rate_text(tp.rate)} "
                f"(x{tp.rate:g}), ease {tp.ease:g} s: {tp.end - tp.start + 2 * tp.ease:.2f} s "
                f"of flight with its eases -> {(b - a) / self.speed:.2f} s of video"
                + (f'; caption "{tp.caption}"' if tp.caption else "")
            )
        for h in self.holds:
            move = []
            if h.orbit:
                move.append(f"orbit {h.orbit:g} deg")
            if h.push != 1.0:
                move.append(f"push to {h.push:g}")
            if move:
                move.append(f"back over {h.release:g} s")
            lines.append(
                f"hold      at {h.at:6.2f} s for {h.length:g} s of video, ease {h.ease:g} s"
                + (f", camera {', '.join(move)}" if move else "")
                + (f'; caption "{h.caption}"' if h.caption else "")
            )
        return lines


def rate_text(rate: float, style: str = "fraction") -> str:
    """A rate as shown: ``1/4\u00d7`` (fraction, when it is 1/n), ``2\u00d7``, or ``\u00d70.3``."""
    if rate <= 0:
        return "0\u00d7"
    if style == "fraction":
        n = 1.0 / rate
        if rate < 1 and abs(n - round(n)) < 1e-6:
            return f"1/{round(n)}\u00d7"
        if rate >= 1 and abs(rate - round(rate)) < 1e-6:
            return f"{round(rate)}\u00d7"
    return f"\u00d7{rate:.3g}"


def _check(tempos: tuple[Tempo, ...], holds: tuple[Hold, ...]) -> None:
    problems = []
    for i, tp in enumerate(tempos):
        if not tp.end > tp.start:
            problems.append(f"tempo: to ({tp.end:g}) must be later than from ({tp.start:g})")
        if not MIN_RATE <= tp.rate <= MAX_RATE:
            problems.append(
                f"tempo at {tp.start:g} s: rate {tp.rate:g} is out of range "
                f"({MIN_RATE:g} to {MAX_RATE:g}; 0.25 plays four times slower; a stop is a hold)"
            )
        if tp.ease < 0:
            problems.append(f"tempo at {tp.start:g} s: ease must not be negative")
        if i > 0:
            prev = tempos[i - 1]
            if tp.start - tp.ease < prev.end + prev.ease - 1e-12:
                problems.append(
                    f"tempo at {tp.start:g} s overlaps the one at {prev.start:g} s with their "
                    f"eases ({prev.end + prev.ease:g} s > {tp.start - tp.ease:g} s); join them "
                    "into one range or shorten the eases"
                )
    seen = set()
    for h in holds:
        if h.length <= 0:
            problems.append(f"hold at {h.at:g} s: hold must be positive (video seconds)")
        if h.ease < 0 or h.release < 0:
            problems.append(f"hold at {h.at:g} s: ease and release must not be negative")
        if h.push <= 0:
            problems.append(f"hold at {h.at:g} s: push must be positive (1: no push)")
        if h.at in seen:
            problems.append(f"hold at {h.at:g} s: two holds at the same time; make one longer")
        seen.add(h.at)
    if problems:
        raise ValueError("\n".join(problems))

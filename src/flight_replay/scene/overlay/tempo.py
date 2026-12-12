"""The tempo cue: how slow motion and holds show in the overlay.

Options of one element, ``[overlay.tempo]`` (``style``); all are kept so the
look can be chosen by eye:

- ``readout``: the rate (``1/4\u00d7``, ``FREEZE`` in a hold) next to the clock,
  in the clock's face. The clock keeps showing flight time, so it visibly
  runs slow and stops.
- ``boxed``: the readout, and a white box round the clock while the
  flight is slowed, as a flight display boxes a changed value.
- ``bars``: the readout, and thin dark bars easing in at the top and
  bottom of the picture.
- ``desaturate``: the readout, and the ground and sky losing part of their
  colour; the aircraft (the renderer's coverage) and the overlay keep
  theirs.
- ``vignette``: the readout, and the picture's corners darkening a little.
- ``tape``: the readout, and a time tape at the bottom of the picture: a
  scale of flight seconds moving past a fixed index at the pace of the
  video. As the flight slows its ticks spread apart; in a hold they stand
  still and a gap of the hold's length passes the index. It reads as an
  instrument (a recorder's time base), not as an effect.
- ``none``: nothing but the captions.

Each comes in and goes with the cue's strength (``TimeMap.cue``): the eased
rate of a ``[[tempo]]`` range, or a hold's ease. Captions (a ``caption`` of
a range or hold, written by whoever directs the clip) sit centred above the
bottom of the safe area, in the clock's face and treatment.

The picture treatments change the 3D frame's pixels before anything of the
overlay is drawn; the marks go through ``hud/draw.py`` like every other.
"""

from __future__ import annotations

import math

import numpy as np

from flight_replay.hud.draw import Pen, Rect, Shadow
from flight_replay.hud.typeset import Face
from flight_replay.scene.overlay.elements import rgba, scale_rect
from flight_replay.scene.overlay.look import PLATE
from flight_replay.scene.tempo import TimeMap, rate_text

WHITE = (255, 255, 255)
READOUT_GAP = 18.0  # between the readout and the clock, px at 1080 lines
BOX_PAD = 8.0  # the clock's box, round its text
BOX_LINE = 1.6
BOX_OUTLINE = 1.2
BAR_HEIGHT = 0.045  # share of the frame's height of each bar at full cue
BAR_ALPHA = 0.92
DESATURATE = 0.55  # share of colour taken from ground and sky at full cue
VIGNETTE = 0.28  # darkening of the far corners at full cue
TAPE_WIDTH = 0.34  # share of the frame's width
TAPE_PX_PER_S = 150.0  # px at 1080 lines per second of video at speed 1
TAPE_FROM_BOTTOM = 46.0  # its line above the bottom of the safe area
TAPE_PLATE = (-14.0, -24.0, 14.0, 44.0)  # its plate round the line: left, top, right, bottom
CAPTION_GAP = 16.0  # between a caption and the tape's plate under it


class TempoCue:
    """The tempo cue of one scene: ``options`` ([overlay.tempo]), the
    scene's ``TimeMap``, and the clock it stands next to."""

    def __init__(self, options, tempo: TimeMap, clock, style) -> None:
        self.o = options
        self.tempo = tempo
        self.clock = clock
        self.style = style
        look = clock.look
        self.look = look
        self.face = Face(look.font, options.cap, tabular=True)
        self.caption_face = Face(look.font, options.caption_cap)
        self.tick_face = Face("B612-Regular.ttf", 15.0, tabular=True)
        texts = [rate_text(tp.rate, options.format) for tp in tempo.tempos]
        if tempo.holds:
            texts.append(options.hold_text)
        self.width = max((self.face.width(x) for x in texts), default=0.0)
        self._vignette: tuple[tuple[int, int], np.ndarray] | None = None

    @property
    def needs_coverage(self) -> bool:
        return self.o.style == "desaturate"

    @property
    def readout(self) -> bool:
        return self.o.readout and self.o.style != "none"

    # --- where it goes (reference px) -------------------------------------------------

    def _readout_right(self, x1: float, clock_shown: bool) -> float:
        if not clock_shown:
            return x1
        return self.clock.box(x1, 0.0)[0] - READOUT_GAP

    def _baseline(self, y0: float) -> float:
        """The clock's baseline (the readout shares it)."""
        lk = self.look
        return y0 + self.clock.face.cap + (lk.pad_y if lk.plate is not None else 0.0)

    def _tape(self, safe: Rect, frame: Rect) -> tuple[float, float, float]:
        """Centre x, half width and the line's y of the tape."""
        cx = (frame[0] + frame[2]) / 2
        half = (frame[2] - frame[0]) * TAPE_WIDTH / 2
        return cx, half, safe[3] - TAPE_FROM_BOTTOM

    def _tape_plate(self, safe: Rect, frame: Rect) -> Rect:
        cx, half, y = self._tape(safe, frame)
        a, b, c, d = TAPE_PLATE
        return (cx - half + a, y + b, cx + half + c, y + d)

    def _caption_baseline(self, safe: Rect, frame: Rect) -> float:
        if self.o.style == "tape":
            return self._tape(safe, frame)[2] + TAPE_PLATE[1] - CAPTION_GAP
        return safe[3]

    def boxes(self, safe: Rect, frame: Rect, y0: float, clock_shown: bool) -> list[Rect]:
        """What labels must keep off: the readout, the tape, the captions."""
        out = []
        if self.readout:
            right = self._readout_right(safe[2], clock_shown)
            out.append((right - self.width, y0, right, self._baseline(y0)))
        if self.o.style == "tape":
            out.append(self._tape_plate(safe, frame))
        captions = [x.caption for x in (*self.tempo.tempos, *self.tempo.holds) if x.caption]
        if self.o.captions and captions:
            w = max(self.caption_face.width(c) for c in captions)
            cx = (frame[0] + frame[2]) / 2
            bl = self._caption_baseline(safe, frame)
            out.append((cx - w / 2, bl - self.o.caption_cap, cx + w / 2, bl + 4.0))
        return out

    # --- the picture ---------------------------------------------------------------

    def picture(self, frame: np.ndarray, p: float, coverage: np.ndarray | None) -> None:
        """Change the 3D frame (H, W, 4) in place for the picture styles."""
        style = self.o.style
        if style not in ("bars", "desaturate", "vignette"):
            return
        k = self.tempo.cue(p).strength * self.o.amount
        if k <= 1e-4:
            return
        h, w = frame.shape[:2]
        if style == "bars":
            bar = BAR_HEIGHT * h * min(k, 1.0)
            _darken_rows(frame, 0.0, bar, BAR_ALPHA)
            _darken_rows(frame, h - bar, float(h), BAR_ALPHA)
        elif style == "desaturate":
            rgb = frame[..., :3].astype(np.float32)
            luma = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            amount = DESATURATE * k
            if coverage is not None:
                weight = amount * (1.0 - coverage.astype(np.float32) / 255.0)
            else:
                weight = np.full((h, w), amount, np.float32)
            rgb += (luma[..., None] - rgb) * weight[..., None]
            frame[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
        else:
            mask = self._vignette_mask(w, h)
            scale = 1.0 - VIGNETTE * k * mask
            frame[..., :3] = np.clip(frame[..., :3] * scale[..., None] + 0.5, 0, 255).astype(
                np.uint8
            )

    def _vignette_mask(self, w: int, h: int) -> np.ndarray:
        if self._vignette is None or self._vignette[0] != (w, h):
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            # distance from the centre, 1 at the corners
            r = np.hypot((x + 0.5 - w / 2) / (w / 2), (y + 0.5 - h / 2) / (h / 2)) / math.sqrt(2)
            s = np.clip((r - 0.45) / 0.55, 0.0, 1.0)
            self._vignette = ((w, h), (s * s * (3 - 2 * s)).astype(np.float32))
        return self._vignette[1]

    # --- the marks ---------------------------------------------------------------------

    def draw(self, pen: Pen, u: float, p: float, safe: Rect, x1: float, y0: float,
             clock_shown: bool) -> None:  # fmt: skip
        cue = self.tempo.cue(p)
        k = cue.strength
        frame = (0.0, 0.0, safe[0] + safe[2], safe[1] + safe[3])
        if k > 1e-3 and self.o.style != "none":
            if self.readout:
                text = self.o.hold_text if cue.rate == 0 else rate_text(cue.rate, self.o.format)
                right = self._readout_right(x1, clock_shown)
                rgb = rgba(self.o.color)[:3]
                face = self.face.with_cap(self.face.cap * u)
                bl = self._baseline(y0)
                pen.write(right * u, bl * u, text, face, _alpha(rgb, k), "right",
                          outline=self.look.outline * u, edge=(0, 0, 0, round(200 * k)),
                          shadow=self._shadow(u, k))  # fmt: skip
            if self.o.style == "boxed" and clock_shown:
                b = self.clock.box(x1, y0)
                box = (b[0] - BOX_PAD, b[1] - BOX_PAD, b[2] + BOX_PAD, b[3] + BOX_PAD)
                pen.rect(scale_rect(box, u), _alpha(WHITE, k), BOX_LINE * u,
                         outline=BOX_OUTLINE * u, edge=(0, 0, 0, round(150 * k)))  # fmt: skip
            if self.o.style == "tape":
                self._draw_tape(pen, u, p, safe, frame, k)
        if self.o.captions:
            text, alpha = cue.caption, cue.caption_alpha
            if text and alpha > 1e-3:
                cx = (frame[0] + frame[2]) / 2
                bl = self._caption_baseline(safe, frame)
                face = self.caption_face.with_cap(self.caption_face.cap * u)
                pen.write(cx * u, bl * u, text, face, _alpha(WHITE, alpha), "center",
                          outline=self.look.outline * u, edge=(0, 0, 0, round(200 * alpha)),
                          shadow=self._shadow(u, alpha))  # fmt: skip

    def _shadow(self, u: float, k: float) -> Shadow | None:
        sh = self.look.shadow
        if sh is None:
            return None
        c = sh.color
        return Shadow((c[0], c[1], c[2], round(c[3] * k)), sh.sigma * u)

    def _draw_tape(self, pen: Pen, u: float, p: float, safe: Rect, frame: Rect, k: float):
        """Flight-second ticks placed by their pace about a fixed index."""
        tm = self.tempo
        cx, half, y = self._tape(safe, frame)
        per_s = TAPE_PX_PER_S / tm.speed  # px per pace second
        reach = half / per_s
        lo, hi = float(tm.flight(max(p - reach, 0.0))), float(tm.flight(p + reach))
        color = _alpha(WHITE, 0.9 * k)
        edge = (0, 0, 0, round(140 * k))
        pen.plate(scale_rect(self._tape_plate(safe, frame), u), (*PLATE[:3], round(PLATE[3] * k)))

        def x_of(pace: float) -> float:
            return cx + (pace - p) * per_s

        def fade(x: float) -> float:
            d = 1.0 - abs(x - cx) / half
            return min(max(d / 0.25, 0.0), 1.0)

        # the line, broken where a hold stands (no flight passes there)
        gaps = []
        for k_h in range(len(tm.holds)):
            a, b = tm.hold_span(k_h)
            if b > p - reach and a < p + reach:
                gaps.append((max(x_of(a), cx - half), min(x_of(b), cx + half)))
        start = cx - half
        for a, b in [*sorted(gaps), (cx + half, cx + half)]:
            if a > start:
                pen.line((start * u, y * u), (a * u, y * u), color, 1.6 * u, outline=1.0 * u,
                         edge=edge)  # fmt: skip
            if b > a:  # the hold: a thin double line
                for dy in (-3.0, 3.0):
                    pen.line((a * u, (y + dy) * u), (b * u, (y + dy) * u), _alpha(WHITE, 0.6 * k),
                             1.0 * u, outline=0.6 * u, edge=edge)  # fmt: skip
            start = max(start, b)
        first = math.ceil(lo * 10 - 1e-9)
        for n in range(first, math.floor(hi * 10 + 1e-9) + 1):
            tick = n / 10
            if tick < 0:
                continue
            sides = ("left", "right") if any(h.at == tick for h in tm.holds) else ("left",)
            for side in sides:
                x = x_of(tm.pace(tick, side))
                if not cx - half <= x <= cx + half:
                    continue
                f = fade(x)
                if f <= 0:
                    continue
                size = 16.0 if n % 10 == 0 else (11.0 if n % 5 == 0 else 7.0)
                c = _alpha(WHITE, 0.9 * k * f)
                pen.line((x * u, y * u), (x * u, (y + size) * u), c, 1.6 * u, outline=1.0 * u,
                         edge=(0, 0, 0, round(140 * k * f)))  # fmt: skip
                if n % 10 == 0 and side == "left":
                    face = self.tick_face.with_cap(self.tick_face.cap * u)
                    pen.write(x * u, (y + size + 19.0) * u, f"{n // 10:d}", face, c, "center",
                              outline=1.0 * u, edge=(0, 0, 0, round(160 * k * f)))  # fmt: skip
        # the index: a short mark above the line at the middle
        pen.line((cx * u, (y - 16.0) * u), (cx * u, (y + 3.0) * u), _alpha(WHITE, k), 2.4 * u,
                 outline=1.2 * u, edge=edge)  # fmt: skip


def _alpha(rgb: tuple[int, int, int], a: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], round(255 * min(max(a, 0.0), 1.0)))


def _darken_rows(frame: np.ndarray, top: float, bottom: float, alpha: float) -> None:
    """Darken rows ``top`` to ``bottom`` (fractional, px) towards black by
    ``alpha``; a row cut by an edge is darkened by its covered share."""
    h = frame.shape[0]
    top, bottom = max(top, 0.0), min(bottom, float(h))
    if bottom <= top:
        return
    r0, r1 = math.floor(top), math.ceil(bottom)
    rows = np.arange(r0, r1)
    cover = np.clip(np.minimum(bottom, rows + 1) - np.maximum(top, rows), 0.0, 1.0)
    scale = (1.0 - alpha * cover).astype(np.float32)
    frame[r0:r1, :, :3] = (frame[r0:r1, :, :3] * scale[:, None, None] + 0.5).astype(np.uint8)

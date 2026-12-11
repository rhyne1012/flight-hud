"""The overlay over one rendered frame: measurement, plan and drawing together.

``Overlay`` is built once per scene: it measures the whole flight, holds the
readouts and plans the labels over the whole file (not only the clip), so
every frame depends on its time alone and ``scene frame --at T`` equals the
clip's frame at T. ``draw(frame, t, coverage)`` then draws over a rendered
RGBA frame in place:

1. under the aircraft (a layer cut by the aircraft coverage and by the
   plates): the 2D trails;
2. the line of sight and the target designator; the readout;
3. each label (plate, identity bar, leader, rows);
4. title, clock and strip.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import skia

from flight_hud.hud.draw import Layer, Pen
from flight_hud.hud.style import Style, StyleConfig
from flight_hud.scene.overlay.config import OverlayConfig
from flight_hud.scene.overlay.elements import (
    BlockLabel,
    ChipLabel,
    Clock,
    Content,
    Readout,
    TitleBlock,
    draw_designator,
    draw_dots_trail,
    draw_line_of_sight,
    draw_line_trail,
    draw_ribbon_trail,
    rgba,
    scale_rect,
)
from flight_hud.scene.overlay.look import (
    BLOCK_LOOKS,
    CHIP,
    READOUT_LOOKS,
    SAFE_GAP,
    clock_look,
    title_look,
)
from flight_hud.scene.overlay.measure import Craft, Measures
from flight_hud.scene.overlay.placement import (
    Moment,
    Plan,
    label_box,
    los_segment,
    plan,
    plan_times,
    readout_box,
    unit_vector,
)
from flight_hud.scene.overlay.state import Readouts, shooters, units
from flight_hud.scene.screen import OnScreen, Projector

REFERENCE_HEIGHT = 1080.0
TRAIL_STEP_S = 0.1  # trail line sample spacing
AVOID_S = 2.0  # seconds of trail that labels keep off


@dataclass(frozen=True)
class Member:
    """One aircraft as the overlay knows it."""

    key: str  # ACMI id
    callsign: str  # shown first in its label
    role: str  # shown after the callsign
    color: str  # identity colour "#rrggbb"
    trail_s: float  # seconds of trail


def scaled(o: OnScreen, k: float) -> OnScreen:
    return OnScreen(o.key, o.xy * k, o.depth, o.points * k, o.radius * k)


class Overlay:
    def __init__(
        self,
        config: OverlayConfig,
        members: list[Member],
        projector: Projector,
        flights: list,
        duration: float,
        cuts: list[float] = (),
    ) -> None:
        self.config = config
        self.members = members
        self.projector = projector
        self.duration = float(duration)
        self.cuts = [c for c in cuts if 0 < c < duration]
        w, h = projector.size
        self.size = (w, h)
        self.u = h / REFERENCE_HEIGHT
        m = config.placement.safe_area
        self.safe = (w * m / self.u, h * m / self.u, w * (1 - m) / self.u, h * (1 - m) / self.u)
        self.style = Style.resolve(StyleConfig(outline_alpha=200), h)
        keys = [mb.key for mb in members]
        self.pair = None
        if config.pair is not None:
            missing = [k for k in config.pair if k not in keys]
            if missing:
                raise ValueError(
                    f"overlay.pair: no aircraft {', '.join(missing)} shown; aircraft: "
                    f"{', '.join(keys)}"
                )
            self.pair = (keys.index(config.pair[0]), keys.index(config.pair[1]))
        elif len(members) >= 2:
            self.pair = (0, 1)
        crafts = [
            Craft(mb.key, fl, lambda times, i=i: projector.poses(i, times))
            for i, (mb, fl) in enumerate(zip(members, flights, strict=True))
        ]
        sc = config.scoring
        self.measures = Measures(
            crafts, duration, self.pair, sc.rule(), sc.source, speed=config.label.speed
        )
        self.units = units(config.units, config.range_unit)
        self.readouts = Readouts(self.measures, self.units, config.digit_rate)
        lab = config.label
        if lab.style == "chip":
            self.label = ChipLabel(CHIP)
            self.lengths = CHIP.lengths
        else:
            ro = self.readouts
            fields = list(lab.rows)
            if self.pair is None:
                fields = [f for f in fields if f != "off_angle"]
            self.label = BlockLabel(
                BLOCK_LOOKS[lab.style], fields, {f: ro.unit(f) for f in fields},
                {f: ro.template(f) for f in fields}, lab.score, lab.hit, sc.win_time,
            )  # fmt: skip
            self.lengths = tuple(lab.leaders)
        los = config.line_of_sight
        self.readout = Readout(
            READOUT_LOOKS[los.style], self.units.range[1], self.units.speed[1],
            self.readouts.range_template(), self.readouts.closure_template(),
        )  # fmt: skip
        t = config.title
        self.title = TitleBlock(title_look(t.style, t.font), t.text, t.subtitle, t.cap,
                                t.subtitle_cap)  # fmt: skip
        c = config.clock
        self.clock = Clock(clock_look(c.style, c.font), c.cap, c.decimals)
        self.keepouts = []
        x0, y0, x1, _ = self.safe
        if t.show and not self.title.empty:
            self.keepouts.append(_grow(self.title.box(x0, y0), SAFE_GAP))
        if c.show:
            self.clock_y0 = y0
            if t.show and not self.title.empty:  # first baselines level with each other
                self.clock_y0 = (
                    self.title.first_baseline(y0)
                    - self.clock.face.cap
                    - (self.clock.look.pad_y if self.clock.look.plate is not None else 0.0)
                )
            self.keepouts.append(_grow(self.clock.box(x1, self.clock_y0), SAFE_GAP))
        self._plan: Plan | None = None
        self.plan_seconds = 0.0

    # --- what is drawn --------------------------------------------------------------

    @property
    def needs_coverage(self) -> bool:
        return self.config.trail.style in ("dots", "line", "ribbon")

    @property
    def draws_trails(self) -> bool:
        return self.config.trail.style in ("dots", "line", "ribbon", "none")

    def _has_readout(self) -> bool:
        los = self.config.line_of_sight
        return self.pair is not None and los.show and los.readout

    def content(self, i: int, t: float) -> Content:
        mb = self.members[i]
        role = {"pilot": mb.role, "name": mb.callsign, "none": ""}[self.config.label.role]
        if role == mb.callsign and self.config.label.role != "name":
            role = ""
        values = {}
        if isinstance(self.label, BlockLabel):
            for row in self.label.rows:
                for f in row:
                    values[f] = self.readouts.field(f, i, t)
        return Content(mb.callsign, role, rgba(mb.color), values, self.readouts.state(i, t))

    # --- planning ----------------------------------------------------------------------

    def moment(self, t: float) -> Moment:
        p = self.projector
        k = 1.0 / self.u
        view = p.view(t)
        on = [scaled(o, k) for o in p.at(t, view)]
        dt = 0.1
        before = [scaled(o, k).xy for o in p.at(max(t - dt, 0.0))]
        after = [scaled(o, k).xy for o in p.at(min(t + dt, self.duration))]
        span = min(t + dt, self.duration) - max(t - dt, 0.0)
        vel = [np.nan_to_num((b - a) / max(span, 1e-6)) for a, b in zip(before, after, strict=True)]
        specs = {}
        if self.config.label.show:
            for i in range(len(self.members)):
                if on[i].visible:
                    specs[i] = self.label.spec(self.content(i, t))
        los = None
        if self.pair is not None and self.config.line_of_sight.show:
            los = los_segment(on[self.pair[0]], on[self.pair[1]], self.config.label.gap)
        avoid = []
        if self.draws_trails and self.config.trail.style != "none":
            times = np.arange(max(0.0, t - AVOID_S), t, 0.25)
            for i in range(len(self.members)):
                avoid.append(p.track(i, times, view) * k)
        avoid = np.concatenate(avoid) if avoid else np.zeros((0, 2))
        avoid = avoid[np.isfinite(avoid).all(axis=1)]
        readout = self.readout.size if self._has_readout() else None
        return Moment(t, on, vel, specs, los, self.pair, readout, self.keepouts, self.safe, avoid,
                      self.lengths, self.config.label.gap)  # fmt: skip

    def plan(self) -> Plan:
        """Plan labels and readout over the whole file (once)."""
        if self._plan is None:
            t0 = time.perf_counter()
            times = plan_times(self.duration, self.cuts)
            moments = [self.moment(float(t)) for t in times]
            pl = self.config.placement
            self._plan = plan(moments, pl.dwell, pl.ease, self.cuts)
            self.plan_seconds = time.perf_counter() - t0
        return self._plan

    def placed(self, t: float, on: list[OnScreen]):
        """Label boxes, leaders and the readout box at ``t`` (ref px)."""
        pl = self.plan()
        labels = {}
        for i, track in pl.labels.items():
            if i >= len(on) or not on[i].visible:
                continue
            angle, length = track.at(t)
            reach = on[i].support(unit_vector(angle))
            spec = self.label.spec(self.content(i, t))
            box, start, end = label_box(on[i].xy, reach, angle, length, spec,
                                        self.config.label.gap)  # fmt: skip
            labels[i] = (box, start, end, float(unit_vector(angle)[0]) >= 0)
        rbox = None
        if pl.readout is not None and self._has_readout():
            a, b = on[self.pair[0]], on[self.pair[1]]
            if a.visible and b.visible:
                along, level = pl.readout.at(t)
                rbox = readout_box(a.xy, b.xy, along, level, self.readout.size)
        return labels, rbox

    # --- drawing ---------------------------------------------------------------------

    def draw(self, frame: np.ndarray, t: float, coverage: np.ndarray | None = None) -> np.ndarray:
        """Draw the overlay over ``frame`` (H, W, 4) uint8 RGBA at flight time ``t``."""
        if not frame.flags.writeable or not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame).copy()
        u = self.u
        cfg = self.config
        view = self.projector.view(t)
        on_px = self.projector.at(t, view)
        on = [scaled(o, 1.0 / u) for o in on_px]
        labels, rbox = self.placed(t, on)
        states = self.readouts.states(t)
        surface = skia.Surface(frame)
        canvas = surface.getCanvas()
        plates = [scale_rect(b, u) for b, *_ in labels.values()]
        if rbox is not None and self.readout.look.plate is not None:
            plates.append(scale_rect(rbox, u))
        if cfg.trail.style in ("dots", "line", "ribbon"):
            self._trails(canvas, t, view, coverage, plates)
        pen = Pen(canvas, self.style)
        seg = None
        if self.pair is not None and cfg.line_of_sight.show:
            seg = los_segment(on[self.pair[0]], on[self.pair[1]], cfg.label.gap)
            draw_line_of_sight(pen, u, seg, rbox, self.readout.look)
        if self.pair is not None and cfg.designator.show:
            for i in shooters(states):
                target = self.measures.opponent(i)
                if target is not None and on_px[target].visible:
                    draw_designator(pen, u, on_px[target].xy, on_px[target].radius,
                                    cfg.designator.pad)  # fmt: skip
        pen.flush()
        if rbox is not None:
            self.readout.draw(pen, u, rbox, self.readouts.range_text(t),
                              self.readouts.closure_text(t))  # fmt: skip
            pen.flush()
        if cfg.label.show:
            for i, (box, start, end, bar_left) in labels.items():
                self.label.draw(pen, u, box, bar_left, start, end, self.content(i, t))
                pen.flush()
        x0, y0, x1, _ = self.safe
        if cfg.title.show and not self.title.empty:
            self.title.draw(pen, u, x0, y0)
        if cfg.clock.show:
            self.clock.draw(pen, u, x1, self.clock_y0, t)
        pen.flush()
        return frame

    def _trails(self, canvas, t, view, coverage, plates) -> None:
        cfg = self.config.trail
        u = self.u
        w, h = self.size
        marks = []
        for i, mb in enumerate(self.members):
            length = mb.trail_s if cfg.length is None else cfg.length
            if length <= 0:
                continue
            # samples at fixed flight times (not relative to t), so the line
            # does not shimmer as it is redrawn frame after frame
            step = TRAIL_STEP_S
            grid = np.arange(np.ceil(max(0.0, t - length) / step - 1e-9), np.floor(t / step) + 1)
            times = np.unique(np.concatenate([[max(0.0, t - length)], grid * step, [t]]))
            times = times[(times >= max(0.0, t - length)) & (times <= t)]
            line = self.projector.track(i, times, view)
            dots = dot_t = None
            if cfg.style == "dots":
                first = np.ceil((t - length) / cfg.every - 1e-9) * cfg.every
                dot_t = np.arange(first, t + 1e-9, cfg.every)
                dot_t = dot_t[(dot_t >= 0) & (dot_t > t - length)]
                dots = self.projector.track(i, dot_t, view)
            marks.append((i, mb, length, line, dots, dot_t))
        points = [m[3] for m in marks] + [m[4] for m in marks if m[4] is not None]
        points = np.concatenate(points) if points else np.zeros((0, 2))
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return
        m = 12 * u
        lo, hi = points.min(axis=0) - m, points.max(axis=0) + m
        box = (math.floor(max(lo[0], 0)), math.floor(max(lo[1], 0)),
               math.ceil(min(hi[0], w)), math.ceil(min(hi[1], h)))  # fmt: skip
        layer = Layer(w, h, self.style, box)
        if layer.empty:
            return
        for _, mb, length, line, dots, dot_t in marks:
            color = rgba(mb.color)
            if cfg.style == "dots":
                draw_dots_trail(layer.pen, u, line, dots, t - dot_t, length, color)
            elif cfg.style == "line":
                draw_line_trail(layer.pen, u, line, color)
            else:
                draw_ribbon_trail(layer.pen, u, line, color)
        layer.pen.flush()
        if coverage is not None:
            layer.cut(coverage)
        fixed = [scale_rect(_grow(r, -SAFE_GAP + 6), u) for r in self.keepouts]
        if plates or fixed:
            layer.cut_rects([_grow(r, 6 * u) for r in plates] + fixed)
        layer.draw_onto(canvas)


def _grow(r, d):
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)

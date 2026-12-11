"""A contact sheet of a scene's clip: `flight-hud scene preview`.

Small frames rendered cheaply (one sample per pixel), each captioned with
its flight time and the shot it shows, laid out in rows under a timeline of
the shots. The sheet is for checking the shots in seconds, not for judging
image quality: every panel is exactly the clip's frame at that time, only
smaller.

- Each shot has a colour; the caption bar of a panel and the shot's stretch
  of the timeline carry it. Within a blend the bar is split in the two
  shots' colours by the share of the blend done, and the caption says
  ``blend 2>3 40%``.
- A panel whose shot differs from the previous panel's is marked ``CUT``
  (the shot changed without a blend in between) or ``NEW`` (it changed
  through a blend), at the left of its caption.
- The timeline shows each panel's time as a white tick, over a scale in
  seconds of flight; under it, the fight's facts (``scene events``): each
  scoring interval as a bar in the scoring aircraft's colour, each merge
  and the win as a tick.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import skia

from flight_hud.hud.style import load_typeface
from flight_hud.preview import to_image

# Okabe-Ito colours, told apart by most readers.
SHOT_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442"]
BACKGROUND = (24, 24, 24)
GAP = 6


@dataclass(frozen=True)
class PanelInfo:
    t: float
    shot: int  # index
    blend: float | None  # share of the blend into ``shot`` done, or None
    mark: str  # "", "CUT" or "NEW"


@dataclass(frozen=True)
class Mark:
    """A fact of the fight on the timeline: a stretch (``start`` < ``end``,
    drawn as a bar, e.g. a scoring interval) or a moment (a tick with
    ``text``, e.g. a merge or the win)."""

    start: float
    end: float
    color: str
    text: str = ""


def event_marks(ev: dict, colors: dict[str, str]) -> list[Mark]:
    """Timeline marks from ``scene.events.fight_events``: each scoring
    interval in the scoring aircraft's colour, each merge, and the win."""
    d = ev.get("duel")
    if not d:
        return []
    names = {a["key"]: a["name"] for a in ev["aircraft"]}
    out = [Mark(s["start"], s["end"], colors.get(s["aircraft"], "#ffffff")) for s in d["scoring"]]
    out += [Mark(m["t"], m["t"], "#ffffff", "merge") for m in d["merges"]]
    w = d.get("winner")
    if w:
        out.append(Mark(w["t"], w["t"], colors.get(w["aircraft"], "#ffffff"),
                        f"{names.get(w['aircraft'], w['aircraft'])} wins"))  # fmt: skip
    return out


@dataclass(frozen=True)
class SheetTimes:
    setup_s: float  # renderer, models, overlay set-up
    plan_s: float  # overlay planning over the file
    first_s: float  # the first panel: the GPU's pipelines are made then
    render_s: float  # the other panels
    panels: int

    @property
    def total_s(self) -> float:
        return self.setup_s + self.plan_s + self.first_s + self.render_s


def sheet_times(
    start: float, end: float, count: int | None = None, every: float | None = None
) -> list[float]:
    """Panel times from ``start`` to ``end``: every ``every`` seconds, or
    ``count`` evenly spread with both ends included (default 12)."""
    if not end > start:
        raise ValueError("the sheet must end after it starts")
    if every is not None:
        if every <= 0:
            raise ValueError("--every must be positive")
        n = math.floor((end - start) / every + 1e-9)
        return [start + k * every for k in range(n + 1)]
    n = count or 12
    if n < 1:
        raise ValueError("--count must be at least 1")
    if n == 1:
        return [start]
    return [float(x) for x in np.linspace(start, end, n)]


def strip_times(around: float, step: float, count: int, low: float, high: float) -> list[float]:
    """``count`` times ``step`` apart, centred on ``around``, kept within
    ``low`` to ``high`` (moved as a block when they would run past an end)."""
    if step <= 0 or count < 1:
        raise ValueError("a strip needs a positive step and at least one frame")
    first = around - (count - 1) / 2 * step
    first = min(max(first, low), max(low, high - (count - 1) * step))
    times = [first + k * step for k in range(count)]
    return [t for t in times if low - 1e-9 <= t <= high + 1e-9]


def panel_infos(director, times: Sequence[float]) -> list[PanelInfo]:
    out = []
    prev = None
    for t in times:
        i = director.active(t)
        share = director.blending(t)
        mark = ""
        if prev is not None and i != prev:
            changed = director.shots[prev + 1 : i + 1]
            mark = "NEW" if all(s.blend > 0 for s in changed) else "CUT"
        out.append(PanelInfo(float(t), i, share, mark))
        prev = i
    return out


def _color(hexcode: str, alpha: int = 255) -> int:
    h = hexcode.lstrip("#")
    return skia.ColorSetARGB(alpha, int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def shot_color(i: int) -> str:
    return SHOT_COLORS[i % len(SHOT_COLORS)]


def compose(
    frames: Sequence[np.ndarray],
    infos: Sequence[PanelInfo],
    shots: Sequence[tuple[float, float, float, str]],
    span: tuple[float, float],
    columns: int,
    title: str = "",
    marks: Sequence[Mark] = (),
) -> np.ndarray:
    """Lay the panels out in rows under a title and a timeline. ``shots`` are
    (start, blend, end, camera name) of every shot; ``span`` is the time the
    timeline covers; ``marks``, if any, get a lane under the timeline."""
    ph, pw = frames[0].shape[:2]
    cols = max(1, min(columns, len(frames)))
    rows = -(-len(frames) // cols)
    cap = max(16, round(pw / 22))
    width = cols * pw + (cols + 1) * GAP
    head = header_height(cap, bool(marks))
    height = head + rows * (ph + cap) + (rows + 1) * GAP
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(*BACKGROUND))
    face = load_typeface("B612-Bold.ttf")
    font = skia.Font(face, cap * 0.68)
    small = skia.Font(face, cap * 0.55)
    white = skia.Paint(Color=skia.ColorSetRGB(235, 235, 235), AntiAlias=True)
    dark = skia.Paint(Color=skia.ColorSetRGB(15, 15, 15), AntiAlias=True)
    grey = skia.Paint(Color=skia.ColorSetRGB(150, 150, 150), AntiAlias=True)

    def fill(x, y, w, h, color):
        canvas.drawRect(skia.Rect.MakeXYWH(x, y, w, h), skia.Paint(Color=color))

    # Title and timeline.
    canvas.drawString(title, GAP, GAP + cap * 0.75, font, white)
    t0, t1 = span
    bar_x, bar_w = GAP, width - 2 * GAP
    bar_y, bar_h = GAP + cap, cap * 0.8

    def x_of(t: float) -> float:
        return bar_x + (min(max(t, t0), t1) - t0) / max(t1 - t0, 1e-9) * bar_w

    for i, (start, blend, end, name) in enumerate(shots):
        if end <= t0 or start >= t1:
            continue
        a, b = x_of(start), x_of(end)
        fill(a, bar_y, b - a, bar_h, _color(shot_color(i)))
        if blend > 0 and i > 0:
            c = x_of(start + blend)
            shader = skia.GradientShader.MakeLinear(
                [skia.Point(a, 0), skia.Point(c, 0)],
                [_color(shot_color(i - 1)), _color(shot_color(i))],
            )
            canvas.drawRect(
                skia.Rect.MakeLTRB(a, bar_y, c, bar_y + bar_h), skia.Paint(Shader=shader)
            )
        canvas.drawString(f"{i + 1} {name}", a + 3, bar_y + bar_h * 0.75, small, dark)
    for info in infos:
        x = x_of(info.t)
        fill(x - 1, bar_y - cap * 0.25, 2, bar_h + cap * 0.5, skia.ColorSetRGB(255, 255, 255))
    step = _nice_step(t1 - t0)
    k0 = math.ceil(t0 / step - 1e-9)
    for k in range(k0, math.floor(t1 / step + 1e-9) + 1):
        tick = k * step
        x = x_of(tick)
        fill(x, bar_y + bar_h + cap * 0.25, 1, cap * 0.25, skia.ColorSetRGB(150, 150, 150))
        text = f"{tick:g} s"
        tx = min(
            max(x - small.measureText(text) / 2, bar_x), bar_x + bar_w - small.measureText(text)
        )
        canvas.drawString(text, tx, bar_y + bar_h + cap * 1.05, small, grey)
    lane = bar_y + bar_h + cap * 1.3
    for m in marks:
        if m.end < t0 or m.start > t1:
            continue
        a, b = x_of(m.start), x_of(m.end)
        if m.end > m.start:
            fill(a, lane + cap * 0.1, max(b - a, 2.0), cap * 0.35, _color(m.color))
        else:
            fill(a - 1, lane, 2, cap * 0.95, _color(m.color))
            paint = skia.Paint(Color=_color(m.color), AntiAlias=True)
            tw = small.measureText(m.text)
            tx = a + 3 if a + 3 + tw <= bar_x + bar_w else a - 3 - tw  # keep it on the sheet
            canvas.drawString(m.text, tx, lane + cap * 0.95, small, paint)  # under the bars

    sampling = skia.SamplingOptions(skia.FilterMode.kLinear)
    for k, (frame, info) in enumerate(zip(frames, infos, strict=True)):
        r, c = divmod(k, cols)
        x = GAP + c * (pw + GAP)
        y = head + GAP + r * (ph + cap + GAP)
        color = shot_color(info.shot)
        if info.blend is not None and info.shot > 0:
            split = info.blend * pw
            fill(x, y, split, cap, _color(color))
            fill(x + split, y, pw - split, cap, _color(shot_color(info.shot - 1)))
        else:
            fill(x, y, pw, cap, _color(color))
        text_x = x + 4
        if info.mark:
            badge = font.measureText(info.mark) + 8
            fill(x, y, badge, cap, skia.ColorSetRGB(255, 255, 255))
            canvas.drawString(info.mark, x + 4, y + cap * 0.75, font, dark)
            text_x = x + badge + 4
        camera = shots[info.shot][3]
        left = f"{k + 1}  {info.t:.2f} s  shot {info.shot + 1} {camera}"
        canvas.drawString(left, text_x, y + cap * 0.75, font, dark)
        if info.blend is not None:
            right = f"blend {info.shot}>{info.shot + 1} {info.blend:.0%}"
            canvas.drawString(
                right, x + pw - font.measureText(right) - 4, y + cap * 0.75, font, dark
            )
        canvas.drawImageRect(to_image(frame), skia.Rect.MakeXYWH(x, y + cap, pw, ph), sampling)
    return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)


def header_height(cap: int, marks: bool) -> int:
    """Height of the title, the timeline and (with marks) its lane, pixels."""
    return cap * (4 if marks else 3) + GAP * 2


def _nice_step(span: float) -> float:
    """A round step that puts about 6 to 15 labels on ``span`` seconds."""
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300):
        if span / step <= 15:
            return float(step)
    return 600.0


def render_sheet(
    scene,
    times: Sequence[float],
    panel_width: int = 480,
    columns: int = 4,
    overlay: bool = True,
    supersample: float = 1.0,
    title: str = "",
    span: tuple[float, float] | None = None,
    events: bool = True,
) -> tuple[np.ndarray, SheetTimes]:
    """The contact sheet of ``scene`` (a resolved ``Scene``) at ``times``."""
    from flight_hud.scene.clip import render_frame

    w, h = scene.size
    ph = max(16, round(panel_width * h / w))
    out = scene.config.output.model_copy(update={"size": f"{panel_width}x{ph}"})
    scene.config = scene.config.model_copy(update={"output": out})
    t_start = time.perf_counter()
    renderer = scene.renderer(supersample=supersample)
    ov = scene.overlay(renderer) if overlay else None
    setup = time.perf_counter() - t_start
    plan_s = 0.0
    if ov is not None:
        t_plan = time.perf_counter()
        ov.plan()
        plan_s = time.perf_counter() - t_plan
    t_first = time.perf_counter()
    frames = [np.array(render_frame(renderer, float(times[0]), ov))]
    t_render = time.perf_counter()
    frames += [np.array(render_frame(renderer, float(t), ov)) for t in times[1:]]
    render_s = time.perf_counter() - t_render
    first_s = t_render - t_first
    director = renderer.director
    infos = panel_infos(director, times)
    shots = [
        (s.start if i else min(s.start, 0.0), s.blend, scene.shot_end(i), s.camera.name)
        for i, s in enumerate(scene.shots)
    ]
    marks: list[Mark] = []
    if events:
        from flight_hud.scene.events import fight_events, from_scene

        ev = fight_events(from_scene(scene))
        marks = event_marks(ev, {a.key: a.color for a in scene.aircraft})
    rgba = compose(frames, infos, shots, span or (scene.start, scene.end), columns, title, marks)
    return rgba, SheetTimes(setup, plan_s, first_s, render_s, len(frames))

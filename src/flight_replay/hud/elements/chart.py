"""Strip chart: channels against time in a window around the current moment.

Made for command versus response (command colour against white) but any
channels can be compared. The window shows the past on the left and, because
the video is rendered after the flight, the upcoming seconds on the right.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from flight_replay.hud.elements.base import (
    UNITS,
    Element,
    Frame,
    Options,
    check_quantity,
    register,
)
from flight_replay.hud.style import RGBA, Style


class SeriesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: str
    label: str = ""
    color: str | tuple[int, int, int] = "primary"  # primary, command, caution, warning or RGB

    @field_validator("color")
    @classmethod
    def _color(cls, v):
        if isinstance(v, str) and v not in ("primary", "command", "caution", "warning"):
            raise ValueError("color must be primary, command, caution, warning or [r, g, b]")
        return v

    def rgba(self, s: Style) -> RGBA:
        if isinstance(self.color, str):
            return getattr(s, self.color)
        return (*self.color, 255)


class PanelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    series: list[SeriesConfig] = Field(min_length=1)
    degrees: bool = False  # radians -> degrees
    quantity: str | None = None  # speed, altitude, vertical_speed: follow the layout's units
    scale: float = 1.0
    unit: str = ""
    decimals: int = 1
    range: tuple[float, float] | None = None  # fixed y range; default: fits the window

    _quantity = field_validator("quantity")(classmethod(lambda cls, v: check_quantity(v)))


def _default_panels() -> list[PanelConfig]:
    return [
        PanelConfig(
            label="ROLL",
            degrees=True,
            unit="°",
            series=[
                SeriesConfig(channel="cmd.roll", label="CMD", color="command"),
                SeriesConfig(channel="roll", label="ACT"),
            ],
        ),
        PanelConfig(
            label="PITCH",
            degrees=True,
            unit="°",
            series=[
                SeriesConfig(channel="cmd.pitch", label="CMD", color="command"),
                SeriesConfig(channel="pitch", label="ACT"),
            ],
        ),
    ]


def nice_range(lo: float, hi: float, min_span: float) -> tuple[float, float, float]:
    """Round a data range out to tidy ticks: (low, high, tick step)."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        lo, hi = -min_span / 2, min_span / 2
    if hi - lo < min_span:
        mid = (lo + hi) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
    # The largest 1/2/5 step that still gives four intervals, so labels remain
    # once the two edge labels are skipped.
    top = math.floor(math.log10(hi - lo))
    steps = sorted((m * 10.0**e for e in range(top - 2, top + 1) for m in (1, 2, 5)), reverse=True)
    step = next(st for st in steps if math.ceil(hi / st) - math.floor(lo / st) >= 4)
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    return round(lo, 9), round(hi, 9), step


@register
class StripChart(Element):
    """Panels of channels against time, with a line at the current moment."""

    name = "strip_chart"

    class Options(Options):
        past: float = Field(6.0, gt=0)  # seconds shown before now
        future: float = Field(6.0, ge=0)  # seconds shown after now; 0 hides them
        rate: float = Field(25.0, gt=0, le=200)  # samples per second
        tick: float = Field(2.0, gt=0)  # seconds between time labels
        panels: list[PanelConfig] = Field(default_factory=_default_panels)  # roll, pitch

    def missing(self, state) -> list[str]:
        return []

    def draw(self, f: Frame) -> None:
        if f.flight is None:
            return
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        x0, y0, x1, y1 = self.box
        left_margin, axis_h, gap = s.px(46), s.px(26), s.px(8)
        px0, px1 = x0 + left_margin, x1 - s.px(6)
        span = o.past + o.future

        def x_of(dt: float) -> float:
            return px0 + (dt + o.past) / span * (px1 - px0)

        now_x = x_of(0.0)
        offsets = np.arange(-o.past, o.future + 0.5 / o.rate, 1.0 / o.rate)
        times = st.t + offsets
        inside = (times >= 0.0) & (times <= f.flight.duration)
        names = {sr.channel for p in o.panels for sr in p.series if f.flight.has(sr.channel)}
        data = f.flight.sample_many(np.clip(times, 0.0, f.flight.duration), sorted(names))

        n = len(o.panels)
        panel_h = (y1 - y0 - axis_h - gap * (n - 1)) / n
        for i, panel in enumerate(o.panels):
            py0 = y0 + i * (panel_h + gap)
            py1 = py0 + panel_h
            self._panel(f, panel, data, inside, offsets, (px0, py0, px1, py1), x_of, now_x)

        # Time axis under the last panel.
        ty = y1 - axis_h / 2
        k = math.ceil(-o.past / o.tick)
        while k * o.tick <= o.future + 1e-9:
            dt = k * o.tick
            label = "now" if abs(dt) < 1e-9 else f"{dt:+g} s"
            pen.text(x_of(dt), ty, label, s.text_small * 0.85, align="center")
            k += 1
        pen.flush()

    def _panel(self, f, panel, data, inside, offsets, rect, x_of, now_x) -> None:
        s, pen = f.style, f.pen
        px0, py0, px1, py1 = rect
        if panel.quantity:
            k, unit = UNITS[f.units[panel.quantity]]
            unit = panel.unit or f" {unit}"
        else:
            k, unit = (math.degrees(1.0) if panel.degrees else panel.scale), panel.unit

        series = []
        for sr in panel.series:
            if sr.channel not in data:
                continue
            v = np.where(inside, data[sr.channel] * k, np.nan)
            series.append((sr, v))

        if panel.range is not None:
            lo, hi = panel.range
            _, _, step = nice_range(lo, hi, hi - lo)
        else:
            finite = [v[np.isfinite(v)] for _, v in series]
            finite = [a for a in finite if a.size]
            lo = min(float(a.min()) for a in finite) if finite else math.nan
            hi = max(float(a.max()) for a in finite) if finite else math.nan
            pad = 0.15 * (hi - lo) if math.isfinite(hi - lo) else 0.0  # room for the header
            lo, hi, step = nice_range(lo - pad, hi + pad, 10.0 if panel.degrees else 1.0)

        def y_of(v):
            return py1 - (v - lo) / (hi - lo) * (py1 - py0)

        # Background, future shading, grid (unoutlined fills), labels.
        pen.backing((px0, py0, px1, py1), radius=s.px(3))
        pen.backing((now_x, py0, px1, py1), color=(0, 0, 0, 45))
        size = s.text_small * 0.8
        gap = step / (hi - lo) * (py1 - py0)
        every = next(k for k in (1, 2, 5, 10) if k * gap >= 1.4 * size)  # labels apart
        for i in range(round(lo / step), round(hi / step) + 1):
            g = i * step
            y = y_of(g)
            pen.backing((px0, y - 0.6, px1, y + 0.6), color=(255, 255, 255, 110 if i == 0 else 50))
            edge = not py0 + s.px(8) < y < py1 - s.px(8)  # would meet the next panel's labels
            if not edge and i % every == 0:
                pen.text(px0 - s.px(6), y, f"{g:g}", size, align="right")
        pen.flush()

        # Lines: past normal width, upcoming thinner; a dot on each at now.
        now_i = int(np.argmin(np.abs(offsets)))
        with pen.clip((px0, py0 - s.px(2), px1, py1 + s.px(2))):
            for sr, v in series:
                xs = np.array([x_of(dt) for dt in offsets])
                ys = y_of(np.clip(v, lo - (hi - lo), hi + (hi - lo)))
                color = sr.rgba(s)
                for a, b, width in ((0, now_i + 1, s.thin), (now_i, len(v), s.thin * 0.6)):
                    for run in _runs(np.isfinite(v[a:b])):
                        pts = np.column_stack([xs[a:b][run], ys[a:b][run]])
                        pen.polyline(pts, color, width)
            pen.line((now_x, py0), (now_x, py1), width=s.thin)
            for sr, v in series:
                if np.isfinite(v[now_i]):
                    c = (now_x, y_of(v[now_i]))
                    pen.shape(_disc(c, s.px(5)), color=sr.rgba(s), fill=sr.rgba(s), width=s.thin)
        pen.flush()

        # Header: label, then each series' current value in its colour.
        hx, hy = px0 + s.px(8), py0 + s.text_small * 0.75
        size = s.text_small
        parts = [(panel.label, s.primary)]
        if not series:  # no source for any channel of this panel
            parts.append(("NO DATA", s.caution))
        for sr, v in series:
            now = v[now_i]
            value = "--" if not np.isfinite(now) else f"{now:.{panel.decimals}f}{unit}"
            parts.append((f"{sr.label} {value}".strip(), sr.rgba(s)))
        widths = [pen.text_width(t, size) for t, _ in parts]
        space = s.px(14)
        pen.backing(
            (
                hx - s.px(5),
                hy - size * 0.7,
                hx + sum(widths) + space * (len(parts) - 1) + s.px(5),
                hy + size * 0.7,
            ),
            color=s.box,
            radius=s.px(3),
        )
        for (text, color), w in zip(parts, widths, strict=True):
            pen.text(hx, hy, text, size, color)
            hx += w + space
        pen.flush()


def _runs(mask: np.ndarray) -> list[slice]:
    """Slices of consecutive True values (at least two long)."""
    runs, start = [], None
    for i, ok in enumerate(mask):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= 2:
                runs.append(slice(start, i))
            start = None
    if start is not None and len(mask) - start >= 2:
        runs.append(slice(start, len(mask)))
    return runs


def _disc(c: tuple[float, float], r: float, n: int = 16) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])

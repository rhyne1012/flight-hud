"""Moving tapes: airspeed, altitude, vertical speed, heading.

Vertical tapes follow the usual layout: speed on the left with its scale
facing the centre, altitude on the right mirrored. The current value is in a
boxed readout at the middle of the tape; the commanded value is a bug on the
scale and a readout above the tape, both in the command colour.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
from pydantic import Field, field_validator

from flight_replay.hud.elements.base import UNITS, Element, Frame, Options, check_unit, register

# Default tape scales per display unit: (span shown over the tape, minor tick, labelled tick).
TAPE_SCALES: dict[str, tuple[float, float, float]] = {
    "m/s": (30.0, 1.0, 5.0),
    "km/h": (100.0, 5.0, 10.0),
    "kt": (60.0, 2.0, 10.0),
    "m": (60.0, 2.0, 10.0),
    "ft": (200.0, 10.0, 50.0),
    "fpm": (2000.0, 100.0, 500.0),
}
# Default vertical speed scales per unit: (full-scale value, labelled marks, decimals).
VSI_SCALES: dict[str, tuple[float, tuple[float, ...], int]] = {
    "m/s": (5.0, (1, 2, 5), 1),
    "fpm": (1000.0, (200, 500, 1000), 0),
}


def _fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _signed(value: float, decimals: int) -> str:
    shown = round(value, decimals)
    sign = "+" if shown > 0 else ("-" if shown < 0 else "")
    return f"{sign}{abs(shown):.{decimals}f}"


class VerticalTape(Element):
    """Shared drawing for the speed and altitude tapes.

    With a second unit set in the layout, the readout box shows the value in
    both units (the first large, the second small underneath), and
    ``second_scale`` adds the second unit's scale on the outer edge.
    """

    quantity: ClassVar[str]

    class Options(Options):
        source: str  # channel shown
        command: str | None = None  # commanded value, drawn in cyan; null hides it
        unit: str | None = None  # default: from the layout's unit set
        span: float | None = None  # units shown over the tape height; default per unit
        minor: float | None = None  # units between small ticks; default per unit
        major: float | None = None  # units between labelled ticks; default per unit
        decimals: int = 0  # decimals in the readouts
        label: str = ""  # text under the tape
        side: str = "left"  # left tape: scale faces right; right tape: mirrored
        secondary: str | None = None  # channel shown under the tape, e.g. groundspeed
        secondary_label: str = ""  # text before the secondary value
        dual: bool = True  # show the layout's second unit set, if any
        second_scale: bool = False  # second unit's scale on the outer edge
        trend: float = Field(0.0, ge=0)  # arrow to the value this many seconds ahead; 0: off
        trend_window: float = Field(1.5, gt=0)  # seconds of history the rate is fitted over

        _unit = field_validator("unit")(classmethod(lambda cls, v: check_unit(v)))

    @property
    def needs(self) -> tuple[str, ...]:  # type: ignore[override]
        return (self.opt.source,)

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        unit_key = o.unit or f.units[self.quantity]
        k, unit = UNITS[unit_key]
        unit2_key = f.units2[self.quantity] if (o.dual and f.units2) else None
        if unit2_key == unit_key:
            unit2_key = None
        k2, unit2 = UNITS[unit2_key] if unit2_key else (1.0, "")
        d_span, d_minor, d_major = TAPE_SCALES[unit_key]
        span, minor, major = o.span or d_span, o.minor or d_minor, o.major or d_major
        si = st[o.source]
        value = si * k
        x0, y0, x1, y1 = self.box
        ym = (y0 + y1) / 2
        ppu = (y1 - y0) / span  # pixels per unit
        left = o.side == "left"
        line_x = x1 if left else x0
        edge_x = x0 if left else x1
        out = -1 if left else 1  # direction from the scale line into the tape
        minor_len, major_len = s.px(10), s.px(18)
        align_in = "right" if left else "left"

        def y_of(v: float) -> float:
            return ym - (v - value) * ppu

        # Readout box extent, so scale labels behind it can be left out.
        h = s.text_large * 1.35
        h2 = s.text_small * 1.45 if unit2_key else 0.0
        top, bottom = ym - h / 2, ym + h / 2 + h2
        pad = s.text_small * 0.6

        def visible(y: float) -> bool:
            return y0 + s.px(10) <= y <= y1 - s.px(10) and not (top - pad < y < bottom + pad)

        pen.backing(self.box, radius=s.px(4))
        pen.line((line_x, y0), (line_x, y1), width=s.thin)
        with pen.clip((x0 - s.px(4), y0, x1 + s.px(4), y1)):
            v = math.floor((value - span / 2) / minor) * minor
            while v <= value + span / 2 + minor:
                y = y_of(v)
                is_major = abs(v / major - round(v / major)) < 1e-6
                length = major_len if is_major else minor_len
                pen.line(
                    (line_x, y), (line_x + out * length, y), width=s.line if is_major else s.thin
                )
                if is_major and visible(y):
                    tx = line_x + out * (major_len + s.px(6))
                    pen.text(tx, y, _fmt(v, 0), s.text_small, align=align_in)
                v += minor
            if unit2_key and o.second_scale:
                _, minor2, major2 = TAPE_SCALES[unit2_key]
                value2 = si * k2
                half2 = span / 2 * k2 / k
                v2 = math.floor((value2 - half2) / minor2) * minor2
                while v2 <= value2 + half2 + minor2:
                    y = y_of(v2 * k / k2)
                    is_major = abs(v2 / major2 - round(v2 / major2)) < 1e-6
                    length = (major_len if is_major else minor_len) * 0.7
                    pen.line((edge_x, y), (edge_x - out * length, y), width=s.thin)
                    if is_major and visible(y):
                        tx = edge_x - out * (length + s.px(4))
                        pen.text(
                            tx,
                            y,
                            _fmt(v2, 0),
                            s.text_small * 0.8,
                            align="left" if left else "right",
                        )
                    v2 += minor2
        pen.flush()

        # Trend arrow just outside the scale: from the current value to the
        # value expected ``trend`` seconds ahead at the present rate of change.
        if o.trend > 0 and f.flight is not None:
            rate = _rate(f.flight, o.source, st.t, o.trend_window)
            if math.isfinite(rate):
                end = float(np.clip(y_of(value + rate * o.trend * k), y0, y1))
                head = s.px(9)
                if abs(end - ym) > head * 1.5:
                    x = line_x - out * s.px(17)  # clear of the scale line and command bug
                    d = 1.0 if end > ym else -1.0  # down the screen = decreasing
                    pen.line((x, ym), (x, end - d * head), width=s.line)
                    tip = [
                        (x, end),
                        (x - head * 0.6, end - d * head),
                        (x + head * 0.6, end - d * head),
                    ]
                    pen.shape(tip, fill=s.primary, width=s.thin)
                    pen.flush()

        # Command bug and readout above the tape (second unit smaller, underneath).
        if o.command and o.command in st:
            cmd_si = st[o.command]
            y = float(np.clip(y_of(cmd_si * k), y0, y1))
            b = s.px(9)
            pts = [
                (line_x, y - b),
                (line_x - out * b, y - b),
                (line_x - out * b, y + b),
                (line_x, y + b),
                (line_x + out * b * 0.6, y),
            ]
            pen.shape(pts, color=s.command, width=s.line)
            cx = (x0 + x1) / 2
            if unit2_key:
                pen.text(
                    cx,
                    y0 - s.px(46),
                    f"{_fmt(cmd_si * k, o.decimals)} {unit}",
                    s.text_normal,
                    s.command,
                    align="center",
                )
                pen.text(
                    cx,
                    y0 - s.px(20),
                    f"{_fmt(cmd_si * k2, o.decimals)} {unit2}",
                    s.text_small,
                    s.command,
                    align="center",
                )
            else:
                pen.text(
                    cx,
                    y0 - s.px(20),
                    _fmt(cmd_si * k, o.decimals),
                    s.text_normal,
                    s.command,
                    align="center",
                )
            pen.flush()

        # Readout box at the middle, pointing at the scale; wide enough for its text.
        tip = line_x - out * s.px(3)
        notch = line_x + out * s.px(14)
        tx = notch + out * s.px(6)
        number = _fmt(value, o.decimals)
        gap = s.px(4)
        if unit2_key:
            need = max(
                pen.text_width(number, s.text_large) + gap + pen.text_width(unit, s.text_small),
                pen.text_width(f"{_fmt(si * k2, o.decimals)} {unit2}", s.text_small),
            )
        else:
            need = pen.text_width(number, s.text_large)
        far = tx + out * (need + s.px(8))
        far = min(far, x0 - s.px(6)) if left else max(far, x1 + s.px(6))
        box = [
            (far, top),
            (notch, top),
            (notch, ym - h / 2),
            (tip, ym),
            (notch, ym + h / 2),
            (notch, bottom),
            (far, bottom),
        ]
        pen.shape(box, fill=s.box, width=s.line)
        if unit2_key:
            # Both lines carry their unit, so either reading is self-explanatory.
            uw = pen.text_width(unit, s.text_small)
            if left:
                pen.text(tx, ym + s.px(4), unit, s.text_small, align="right")
                pen.text(tx - uw - gap, ym, number, s.text_large, align="right")
            else:
                w = pen.text(tx, ym, number, s.text_large)
                pen.text(tx + w + gap, ym + s.px(4), unit, s.text_small)
            pen.text(
                tx,
                ym + h / 2 + h2 / 2,
                f"{_fmt(si * k2, o.decimals)} {unit2}",
                s.text_small,
                align=align_in,
            )
        else:
            pen.text(tx, ym, number, s.text_large, align=align_in)
        pen.flush()

        # Label and unit under the tape; secondary value below that.
        cx = (x0 + x1) / 2
        units_label = f"{unit} | {unit2}" if (unit2_key and o.second_scale) else unit
        pen.text(
            cx, y1 + s.px(18), f"{o.label} {units_label}".strip(), s.text_small, align="center"
        )
        if o.secondary and o.secondary in st:
            sv = st[o.secondary]
            text = f"{o.secondary_label} {_fmt(sv * k, o.decimals)}".strip()
            if unit2_key:
                text += f" {unit} · {_fmt(sv * k2, o.decimals)} {unit2}"
                pen.text(cx, y1 + s.px(44), text, s.text_small, align="center")
            else:
                pen.text(cx, y1 + s.px(46), text, s.text_normal, align="center")
        pen.flush()


def _rate(flight, channel: str, t: float, window: float) -> float:
    """Rate of change (SI per second) from a straight-line fit over the last ``window`` s."""
    times = np.linspace(max(0.0, t - window), t, 16)
    if times[-1] - times[0] < window * 0.5:
        return math.nan
    values = flight.sample_many(times, [channel])[channel]
    ok = np.isfinite(values)
    if ok.sum() < 8:
        return math.nan
    return float(np.polyfit(times[ok], values[ok], 1)[0])


@register
class SpeedTape(VerticalTape):
    """Airspeed tape: scale, readout in one or two units, command bug and
    readout in cyan, trend arrow, and ground speed underneath."""

    name = "speed_tape"
    quantity = "speed"

    class Options(VerticalTape.Options):
        source: str = "airspeed.ias"  # channel shown
        command: str | None = "cmd.airspeed"  # commanded value, drawn in cyan; null hides it
        decimals: int = 0  # decimals in the readouts
        label: str = "IAS"  # text under the tape
        side: str = "left"
        secondary: str | None = "groundspeed"
        secondary_label: str = "GS"  # text before the secondary value
        trend: float = 10.0  # arrow to the speed expected in 10 s, as on airliner tapes


@register
class AltitudeTape(VerticalTape):
    """Altitude tape: scale, readout in one or two units, and the commanded
    altitude in cyan."""

    name = "altitude_tape"
    quantity = "altitude"

    class Options(VerticalTape.Options):
        source: str = "alt.amsl"  # channel shown
        command: str | None = "cmd.alt"  # commanded value, drawn in cyan; null hides it
        decimals: int = 0  # decimals in the readouts
        label: str = "ALT"  # text under the tape
        side: str = "right"
        secondary: str | None = None


@register
class VerticalSpeed(Element):
    """Vertical speed scale beside the altitude tape, with a pointer, a
    numeric readout and the commanded vertical speed."""

    name = "vertical_speed"
    needs = ("vs",)

    class Options(Options):
        source: str = "vs"  # channel shown
        command: str | None = "cmd.vs"  # commanded value, drawn in cyan; null hides it
        unit: str | None = None  # default: from the layout's unit set
        range: float | None = None  # full-scale value; default per unit
        marks: tuple[float, ...] | None = None  # labelled values; default per unit
        decimals: int | None = None  # decimals in the readouts
        dual: bool = True  # show the layout's second unit set, if any

        _unit = field_validator("unit")(classmethod(lambda cls, v: check_unit(v)))

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        unit_key = o.unit or f.units["vertical_speed"]
        k, unit = UNITS[unit_key]
        d_range, d_marks, d_decimals = VSI_SCALES.get(
            unit_key, (5.0 * k, tuple(m * k for m in (1, 2, 5)), 1)
        )
        full = o.range or d_range
        marks = o.marks or d_marks
        decimals = d_decimals if o.decimals is None else o.decimals
        x0, y0, _x1, y1 = self.box
        ym = (y0 + y1) / 2
        half = (y1 - y0) / 2

        def y_of(v: float) -> float:
            # Linear inside +-1, compressed beyond, as on most vertical speed scales.
            a = abs(v) / full
            r = math.copysign(min(a, 1.0) ** 0.6, v)
            return ym - r * half

        pen.line((x0, y0), (x0, y1), width=s.thin)
        pen.line((x0, ym), (x0 + s.px(14), ym))
        for m in marks:
            for sign in (1, -1):
                y = y_of(sign * m)
                pen.line((x0, y), (x0 + s.px(9), y), width=s.thin)
                pen.text(x0 + s.px(24), y, f"{m:g}", s.text_small * 0.85)
        if o.command and o.command in st:
            y = y_of(st[o.command] * k)
            b = s.px(7)
            pen.shape(
                [
                    (x0 + s.px(3), y),
                    (x0 + s.px(3) + b * 1.4, y - b),
                    (x0 + s.px(3) + b * 1.4, y + b),
                ],
                color=s.command,
                fill=s.command,
            )
        v = st[o.source] * k
        y = y_of(v)
        t = s.px(9)
        pen.shape(
            [
                (x0 - s.px(3), y),
                (x0 - s.px(3) - t * 1.6, y - t * 0.8),
                (x0 - s.px(3) - t * 1.6, y + t * 0.8),
            ],
            fill=s.primary,
        )
        unit2_key = f.units2["vertical_speed"] if (o.dual and f.units2) else None
        if unit2_key and unit2_key != unit_key:
            k2, unit2 = UNITS[unit2_key]
            d2 = VSI_SCALES.get(unit2_key, (0, (), 1))[2]
            v2 = st[o.source] * k2
            pen.text(x0, y0 - s.px(64), _signed(v, decimals), s.text_normal, align="center")
            pen.text(x0, y0 - s.px(36), f"{_signed(v2, d2)} {unit2}", s.text_small, align="center")
        else:
            pen.text(x0, y0 - s.px(36), _signed(v, decimals), s.text_normal, align="center")
        pen.text(x0, y1 + s.px(18), f"VS {unit}", s.text_small, align="center")
        pen.flush()


@register
class HeadingTape(Element):
    """Horizontal heading tape with a boxed readout and the ground track."""

    name = "heading_tape"
    needs = ("heading",)

    class Options(Options):
        span: float = 60.0  # degrees shown over the tape width
        minor: float = 5.0  # degrees between small ticks
        major: float = 10.0  # degrees between labelled ticks
        track: bool = True  # show the ground track diamond
        command: str | None = None  # commanded value, drawn in cyan; null hides it

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        x0, y0, x1, y1 = self.box
        xm = (x0 + x1) / 2
        hdg = math.degrees(st["heading"]) % 360
        ppd = (x1 - x0) / o.span
        base = y1

        def x_of(deg: float) -> float:
            d = (deg - hdg + 180) % 360 - 180
            return xm + d * ppd

        with pen.clip((x0, y0 - s.px(30), x1, y1 + s.px(4))):
            pen.line((x0, base), (x1, base), width=s.thin)
            start = math.floor((hdg - o.span / 2) / o.minor) * o.minor
            d = start
            while d <= hdg + o.span / 2 + o.minor:
                x = x_of(d)
                major = abs(d / o.major - round(d / o.major)) < 1e-6
                pen.line(
                    (x, base),
                    (x, base - (s.px(16) if major else s.px(9))),
                    width=s.line if major else s.thin,
                )
                if major and x0 + s.px(14) <= x <= x1 - s.px(14):
                    pen.text(x, base - s.px(30), _heading_label(d), s.text_small, align="center")
                d += o.minor
        pen.flush()

        if o.track and "track" in st:
            x = x_of(math.degrees(st["track"]))
            if x0 <= x <= x1:
                t = s.px(7)
                pen.shape(
                    [
                        (x, base + s.px(2)),
                        (x - t, base + s.px(2) + t),
                        (x, base + s.px(2) + 2 * t),
                        (x + t, base + s.px(2) + t),
                    ]
                )
        if o.command and o.command in st:
            x = float(np.clip(x_of(math.degrees(st[o.command])), x0, x1))
            b = s.px(8)
            pen.shape(
                [
                    (x - b, y0 - s.px(4)),
                    (x + b, y0 - s.px(4)),
                    (x + b, y0 + b),
                    (x, y0 + b * 1.6),
                    (x - b, y0 + b),
                ],
                color=s.command,
            )
        pen.flush()

        # Readout box below the tape, pointing up at the scale.
        text = f"{round(hdg) % 360:03d}"
        w = pen.text_width("000", s.text_large) + s.px(18)
        h = s.text_large * 1.3
        top = base + s.px(4)
        box = [
            (xm, top),
            (xm + s.px(10), top + s.px(10)),
            (xm + w / 2, top + s.px(10)),
            (xm + w / 2, top + s.px(10) + h),
            (xm - w / 2, top + s.px(10) + h),
            (xm - w / 2, top + s.px(10)),
            (xm - s.px(10), top + s.px(10)),
        ]
        pen.shape(box, fill=s.box)
        pen.text(xm, top + s.px(10) + h / 2, text, s.text_large, align="center")
        pen.flush()


def _heading_label(deg: float) -> str:
    d = round(deg) % 360
    return {0: "N", 90: "E", 180: "S", 270: "W"}.get(d, f"{d // 10:02d}")

"""Text elements: flight mode annunciator and generic value readouts."""

from __future__ import annotations

import math

from pydantic import field_validator

from flight_replay.hud.elements.base import UNITS, Element, Frame, Options, check_quantity, register


@register
class ModeAnnunciator(Element):
    """A row of boxed status words at the top: flight mode, arming, VTOL state."""

    name = "mode_annunciator"
    needs = ("mode",)

    class Options(Options):
        show_armed: bool = True  # add ARMED or DISARMED
        show_vtol: bool = True  # add the VTOL state on VTOL aircraft

    def draw(self, f: Frame) -> None:
        st, s, pen = f.state, f.style, f.pen
        x, y0, _, y1 = self.box
        y = (y0 + y1) / 2
        words: list[tuple[str, tuple]] = [(st.label("mode") or "", s.primary)]
        if self.opt.show_armed and "armed" in st:
            armed = st["armed"] >= 0.5
            words.append(("ARMED" if armed else "DISARMED", s.primary if armed else s.caution))
        if self.opt.show_vtol and "vtol_state" in st:
            words.append((st.label("vtol_state") or "", s.primary))
        pad = s.px(9)
        h = s.text_normal * 1.5
        for text, color in words:
            w = pen.text_width(text, s.text_normal) + 2 * pad
            pen.shape(
                [(x, y - h / 2), (x + w, y - h / 2), (x + w, y + h / 2), (x, y + h / 2)],
                color=color,
                fill=s.box,
                width=s.thin,
            )
            pen.text(x + pad, y, text, s.text_normal, color)
            x += w + s.px(10)
        pen.flush()


@register
class Readout(Element):
    """One labelled value, e.g. load factor, throttle, battery, wind.

    ``channel`` may be ``@time`` for the log time in seconds. With ``quantity``
    (speed, altitude or vertical_speed) the value follows the layout's unit set
    and the unit is appended unless ``unit`` is given; with two unit sets the
    second follows in brackets.
    """

    name = "readout"

    class Options(Options):
        channel: str  # channel to show, or @time for the log time
        label: str = ""  # text before the value
        unit: str = ""  # text after the value
        scale: float = 1.0  # multiply the value (e.g. 100 for percent)
        offset: float = 0.0  # add to the value after scaling
        format: str = "{:.1f}"  # Python format for the value
        degrees: bool = False  # radians -> degrees, wrapped to 0..360
        align: str = "left"  # left or right, within the box
        size: str = "normal"  # small, normal or large
        quantity: str | None = None  # speed, altitude or vertical_speed: use the layout's units
        second: str | None = None  # optional second channel, e.g. wind speed
        second_format: str = "{:.1f}"  # Python format for the second value
        second_unit: str = ""  # text after the second value
        second_quantity: str | None = None  # speed, altitude or vertical_speed for the second value
        caution_below: float | None = None  # show in amber below this value
        caution_above: float | None = None  # show in amber above this value

        _quantity = field_validator("quantity", "second_quantity")(
            classmethod(lambda cls, v: check_quantity(v))
        )

    def missing(self, state) -> list[str]:
        if self.opt.channel == "@time":
            return []
        return [self.opt.channel] if self.opt.channel not in state else []

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        raw = st.t if o.channel == "@time" else st[o.channel]
        if o.quantity:
            v = raw * UNITS[f.units[o.quantity]][0]
            value_text = _with_units(raw, o.quantity, o.format, o.unit, f)
        else:
            v = (math.degrees(raw) % 360) if o.degrees else raw * o.scale + o.offset
            value_text = o.format.format(v) + o.unit
        text = f"{o.label} {value_text}".strip()
        if o.second and o.second in st:
            v2 = st[o.second]
            if o.second_quantity:
                text += " / " + _with_units(
                    v2, o.second_quantity, o.second_format, o.second_unit, f
                )
            else:
                text += " / " + o.second_format.format(v2) + o.second_unit
        color = s.primary
        if (o.caution_below is not None and v < o.caution_below) or (
            o.caution_above is not None and v > o.caution_above
        ):
            color = s.caution
        size = {"small": s.text_small, "normal": s.text_normal, "large": s.text_large}[o.size]
        x0, y0, x1, y1 = self.box
        x = {"left": x0, "center": (x0 + x1) / 2, "right": x1}[o.align]
        pen.text(x, (y0 + y1) / 2, text, size, color, align=o.align)
        pen.flush()


def _with_units(si: float, quantity: str, fmt: str, unit: str, f: Frame) -> str:
    """``12 km/h`` or, with a second unit set, ``12 km/h (6 kt)``."""
    k, name = UNITS[f.units[quantity]]
    text = fmt.format(si * k) + (unit or f" {name}")
    if f.units2 and f.units2[quantity] != f.units[quantity]:
        k2, name2 = UNITS[f.units2[quantity]]
        text += f" ({fmt.format(si * k2)} {name2})"
    return text

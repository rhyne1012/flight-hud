"""Example extension: a vertical throttle bar.

A layout loads it by naming this file (relative to the layout file):

    extensions = ["../elements/throttle_bar.py"]

    [[element]]
    type = "throttle_bar"
    box = [0.03, 0.62, 0.045, 0.76]

Any element works the same way: subclass ``Element``, give it a ``name``,
list the channels it ``needs``, describe its options in an ``Options`` class
with a comment after each option, draw through the ``Pen`` in ``f.pen`` (so
every stroke gets its outline), and decorate it with ``@register``.
``flight-replay hud elements --layout <layout>`` then lists it with the built-in ones.
"""

from __future__ import annotations

from pydantic import Field

from flight_replay.hud.elements.base import Element, Frame, Options, register


@register
class ThrottleBar(Element):
    """Throttle as a bar filling from the bottom, with the percentage above it."""

    name = "throttle_bar"
    needs = ("throttle",)

    class Options(Options):
        label: str = "THR"  # text under the bar
        caution_above: float = Field(0.9, ge=0, le=1)  # amber above this fraction

    def draw(self, f: Frame) -> None:
        s, pen, o = f.style, f.pen, self.opt
        x0, y0, x1, y1 = self.box
        value = min(max(float(f.state["throttle"]), 0.0), 1.0)
        color = s.caution if value > o.caution_above else s.primary
        pen.backing(self.box, radius=s.px(3))
        top = y1 - value * (y1 - y0)
        if value > 0:
            pen.shape([(x0, top), (x1, top), (x1, y1), (x0, y1)], color, fill=color, width=s.thin)
        pen.shape([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], width=s.thin)
        cx = (x0 + x1) / 2
        pen.text(cx, y0 - s.px(16), f"{value * 100:.0f}%", s.text_small, color, align="center")
        pen.text(cx, y1 + s.px(16), o.label, s.text_small, align="center")
        pen.flush()

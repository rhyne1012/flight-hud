"""Draw a whole HUD for one FlightState."""

from __future__ import annotations

import numpy as np
import skia

from flight_hud.hud.background import render_background
from flight_hud.hud.draw import Pen
from flight_hud.hud.elements.base import Frame
from flight_hud.hud.layout import Layout
from flight_hud.hud.projection import View
from flight_hud.hud.style import Style
from flight_hud.timeline import FlightData, FlightState


class Hud:
    def __init__(self, layout: Layout, width: int, height: int) -> None:
        self.layout = layout
        self.width = width
        self.height = height
        self.camera = layout.camera.camera(width, height)
        self.style = Style.resolve(layout.style, height)
        self.elements = layout.build(width, height)
        self.units, self.units2 = layout.unit_sets()

    def view(self, state: FlightState) -> View | None:
        q = state.get("attitude.q")
        return None if q is None else View(self.camera, q)

    def draw(
        self,
        canvas: skia.Canvas,
        state: FlightState,
        style: Style | None = None,
        flight: FlightData | None = None,
    ) -> None:
        """Draw every element; ``flight`` (the whole log) is needed by history elements."""
        style = style or self.style
        pen = Pen(canvas, style)
        frame = Frame(
            pen,
            state,
            style,
            self.view(state),
            self.width,
            self.height,
            self.units,
            self.units2,
            flight,
        )
        for element in self.elements:
            if element.missing(state):
                continue
            element.draw(frame)
            pen.flush()

    def render(
        self,
        state: FlightState,
        background: str | np.ndarray | None = None,
        style: Style | None = None,
        flight: FlightData | None = None,
    ) -> np.ndarray:
        """RGBA image (H, W, 4). ``background``: palette name, RGB array, or None."""
        surface = skia.Surface(self.width, self.height)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        if isinstance(background, str):
            view = self.view(state)
            if view is not None:
                h = max(20.0, float(state.get("alt.rel", 100.0)))
                background = render_background(view, background, height_m=h)
            else:
                background = None
        if background is not None:
            rgba = np.dstack([background, np.full(background.shape[:2], 255, np.uint8)])
            image = skia.Image.fromarray(
                np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType
            )
            canvas.drawImage(image, 0, 0)
        self.draw(canvas, state, style, flight)
        return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)

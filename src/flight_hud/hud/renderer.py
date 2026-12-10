"""Draw a whole HUD for one FlightState."""

from __future__ import annotations

import numpy as np
import skia

from flight_hud.hud.background import trace_background
from flight_hud.hud.draw import Pen
from flight_hud.hud.elements.base import Frame
from flight_hud.hud.layout import Layout
from flight_hud.hud.projection import View
from flight_hud.hud.style import Style
from flight_hud.timeline import FlightData, FlightState

BACKGROUND_SCALE = 2  # synthetic background rays per 2x2 frame pixels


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
            self.camera.nose(),
        )
        for element in self.elements:
            if element.missing(state):
                continue
            element.draw(frame)
            pen.flush()

    def draw_over(
        self, frame: np.ndarray, state: FlightState, flight: FlightData | None = None
    ) -> None:
        """Draw the HUD straight into ``frame``, an opaque (H, W, 4) uint8 RGBA
        array of this HUD's size: the fast path for video, with no copies."""
        if frame.shape != (self.height, self.width, 4) or frame.dtype != np.uint8:
            raise ValueError(f"frame must be uint8 ({self.height}, {self.width}, 4)")
        # Blending rounds a little differently from render() (a few levels of
        # 255 at the edges of lines), which cannot be seen.
        surface = skia.Surface(frame)  # draws into the array itself
        self.draw(surface.getCanvas(), state, flight=flight)

    def render(
        self,
        state: FlightState,
        background: str | np.ndarray | None = None,
        style: Style | None = None,
        flight: FlightData | None = None,
    ) -> np.ndarray:
        """RGBA image (H, W, 4).

        ``background``: a synthetic palette name, an RGB array (scaled to the
        frame if its size differs), or None for a transparent background.
        """
        surface = skia.Surface(self.width, self.height)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        traced = 0  # pixel size of a traced background, 0 for a given image
        if isinstance(background, str):
            view = self.view(state)
            if view is not None:
                h = max(20.0, float(state.get("alt.rel", 100.0)))
                traced = BACKGROUND_SCALE
                background = trace_background(view, background, height_m=h, scale=traced)
            else:
                background = None
        if background is not None:
            rgba = np.dstack([background, np.full(background.shape[:2], 255, np.uint8)])
            image = skia.Image.fromarray(
                np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType
            )
            if traced:  # keep the traced pixel grid; it may overhang by a pixel
                dst = skia.Rect.MakeWH(image.width() * traced, image.height() * traced)
            else:
                dst = skia.Rect.MakeWH(self.width, self.height)
            canvas.drawImageRect(image, dst, skia.SamplingOptions(skia.FilterMode.kLinear))
        self.draw(canvas, state, style, flight)
        return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)

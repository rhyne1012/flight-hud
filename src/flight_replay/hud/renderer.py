"""Draw a whole HUD for one FlightState."""

from __future__ import annotations

import numpy as np
import skia

from flight_replay.hud.background import trace_background
from flight_replay.hud.draw import Pen
from flight_replay.hud.elements.base import Frame
from flight_replay.hud.layout import Layout
from flight_replay.hud.projection import View
from flight_replay.hud.style import Style
from flight_replay.timeline import FlightData, FlightState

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

    def render_into(
        self,
        frame: np.ndarray,
        state: FlightState,
        background: str | None = None,
        flight: FlightData | None = None,
    ) -> None:
        """Draw into ``frame``, an opaque (H, W, 4) uint8 RGBA array of this
        HUD's size, in place: the fast path for video, with no copies.

        With ``background`` (a synthetic palette name) the frame is painted
        with it first; without, the frame's own picture is the background.
        """
        if frame.shape != (self.height, self.width, 4) or frame.dtype != np.uint8:
            raise ValueError(f"frame must be uint8 ({self.height}, {self.width}, 4)")
        # Blending rounds a little differently from render() (a few levels of
        # 255 at the edges of lines), which cannot be seen.
        surface = skia.Surface(frame)  # draws into the array itself
        canvas = surface.getCanvas()
        if background is not None:
            self._background(canvas, state, background)
        self.draw(canvas, state, flight=flight)

    def _background(self, canvas: skia.Canvas, state: FlightState, background) -> None:
        """Paint a synthetic palette (traced for the attitude) or an RGB array."""
        traced = 0  # pixel size of a traced background, 0 for a given image
        if isinstance(background, str):
            view = self.view(state)
            if view is None:
                return
            h = max(20.0, float(state.get("alt.rel", 100.0)))
            traced = BACKGROUND_SCALE
            background = trace_background(view, background, height_m=h, scale=traced)
        rgba = np.dstack([background, np.full(background.shape[:2], 255, np.uint8)])
        image = skia.Image.fromarray(
            np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType
        )
        if traced:  # keep the traced pixel grid; it may overhang by a pixel
            dst = skia.Rect.MakeWH(image.width() * traced, image.height() * traced)
        else:
            dst = skia.Rect.MakeWH(self.width, self.height)
        canvas.drawImageRect(image, dst, skia.SamplingOptions(skia.FilterMode.kLinear))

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
        if background is not None:
            self._background(canvas, state, background)
        self.draw(canvas, state, style, flight)
        return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)

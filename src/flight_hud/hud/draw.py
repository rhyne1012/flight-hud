"""Outlined drawing: the single way HUD elements put marks on the canvas.

Elements record primitives on a ``Pen``; ``Pen.flush`` draws them in two
passes, every dark outline first and every colour on top, so the outline
of one mark never cuts through another mark of the same group. Elements call
``flush`` to start a new group that must cover what came before (a readout
box over a tape scale).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import skia

from flight_hud.hud.style import RGBA, Style

Point = tuple[float, float]


def _color(c: RGBA) -> int:
    return skia.ColorSetARGB(c[3], c[0], c[1], c[2])


@dataclass
class _Prim:
    kind: str  # "stroke", "fill", "text", "backing", "image"
    path: skia.Path | None
    color: RGBA
    width: float
    dash: tuple[float, float] | None
    clip: skia.Rect | skia.Path | None
    fill: RGBA | None = None
    blob: skia.TextBlob | None = None
    pos: Point = (0.0, 0.0)
    outlined: bool = True
    image: skia.Image | None = None
    matrix: skia.Matrix | None = None


class Pen:
    def __init__(self, canvas: skia.Canvas, style: Style) -> None:
        self.canvas = canvas
        self.style = style
        self._prims: list[_Prim] = []
        self._clip: skia.Rect | skia.Path | None = None
        self._fonts: dict[float, skia.Font] = {}

    # --- state ------------------------------------------------------------

    @contextmanager
    def clip(self, rect: tuple[float, float, float, float]) -> Iterator[None]:
        """Clip subsequent marks to (x0, y0, x1, y1)."""
        previous = self._clip
        self._clip = skia.Rect.MakeLTRB(*rect)
        try:
            yield
        finally:
            self._clip = previous

    @contextmanager
    def clip_circle(self, center: Point, radius: float) -> Iterator[None]:
        """Clip subsequent marks to a circle."""
        previous = self._clip
        path = skia.Path()
        path.addCircle(center[0], center[1], radius)
        self._clip = path
        try:
            yield
        finally:
            self._clip = previous

    def font(self, size: float) -> skia.Font:
        f = self._fonts.get(size)
        if f is None:
            f = skia.Font(self.style.typeface, size)
            f.setEdging(skia.Font.Edging.kAntiAlias)
            f.setSubpixel(True)
            self._fonts[size] = f
        return f

    def text_width(self, text: str, size: float) -> float:
        return self.font(size).measureText(text)

    # --- primitives -------------------------------------------------------

    def line(
        self,
        p0: Point,
        p1: Point,
        color: RGBA | None = None,
        width: float | None = None,
        dash: tuple[float, float] | None = None,
    ) -> None:
        self.polyline([p0, p1], color, width, dash=dash)

    def polyline(
        self,
        points: Sequence[Point] | np.ndarray,
        color: RGBA | None = None,
        width: float | None = None,
        closed: bool = False,
        dash: tuple[float, float] | None = None,
    ) -> None:
        pts = np.asarray(points, dtype=float)
        if len(pts) < 2:
            return
        path = skia.Path()
        path.moveTo(*pts[0])
        for p in pts[1:]:
            path.lineTo(*p)
        if closed:
            path.close()
        self._stroke(path, color, width, dash)

    def shape(
        self,
        points: Sequence[Point] | np.ndarray,
        color: RGBA | None = None,
        fill: RGBA | None = None,
        width: float | None = None,
    ) -> None:
        """Closed polygon with an outlined border and an optional fill."""
        pts = np.asarray(points, dtype=float)
        path = skia.Path()
        path.moveTo(*pts[0])
        for p in pts[1:]:
            path.lineTo(*p)
        path.close()
        self._prims.append(
            _Prim(
                "fill",
                path,
                color or self.style.primary,
                width or self.style.line,
                None,
                self._clip,
                fill=fill,
            )
        )

    def circle(
        self, center: Point, radius: float, color: RGBA | None = None, width: float | None = None
    ) -> None:
        path = skia.Path()
        path.addCircle(center[0], center[1], radius)
        self._stroke(path, color, width, None)

    def arc(
        self,
        center: Point,
        radius: float,
        start_deg: float,
        sweep_deg: float,
        color: RGBA | None = None,
        width: float | None = None,
    ) -> None:
        """Arc; angles in degrees clockwise from the +x axis (skia convention)."""
        path = skia.Path()
        oval = skia.Rect.MakeXYWH(center[0] - radius, center[1] - radius, 2 * radius, 2 * radius)
        path.addArc(oval, start_deg, sweep_deg)
        self._stroke(path, color, width, None)

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float | None = None,
        color: RGBA | None = None,
        align: str = "left",
        valign: str = "middle",
    ) -> float:
        """Draw text; ``valign`` middle centres capital letters on ``y``. Returns width."""
        size = size or self.style.text_normal
        font = self.font(size)
        width = font.measureText(text)
        if align == "center":
            x -= width / 2
        elif align == "right":
            x -= width
        cap = font.getMetrics().fCapHeight
        if valign == "middle":
            y += cap / 2
        elif valign == "top":
            y += cap
        blob = skia.TextBlob.MakeFromString(text, font)
        self._prims.append(
            _Prim(
                "text",
                None,
                color or self.style.primary,
                0.0,
                None,
                self._clip,
                blob=blob,
                pos=(x, y),
            )
        )
        return width

    def backing(
        self,
        rect: tuple[float, float, float, float],
        color: RGBA | None = None,
        radius: float = 0.0,
    ) -> None:
        """Translucent fill behind a group of marks; no outline."""
        path = skia.Path()
        r = skia.Rect.MakeLTRB(*rect)
        if radius > 0:
            path.addRoundRect(r, radius, radius)
        else:
            path.addRect(r)
        self._prims.append(
            _Prim(
                "backing", path, color or self.style.backing, 0.0, None, self._clip, outlined=False
            )
        )

    def image(self, image: skia.Image, matrix: skia.Matrix, opacity: float = 1.0) -> None:
        """A picture (map tiles) placed by ``matrix``; drawn with the backings, under every mark."""
        alpha = round(255 * min(max(opacity, 0.0), 1.0))
        self._prims.append(
            _Prim(
                "image",
                None,
                (255, 255, 255, alpha),
                0.0,
                None,
                self._clip,
                outlined=False,
                image=image,
                matrix=matrix,
            )
        )

    def _stroke(
        self,
        path: skia.Path,
        color: RGBA | None,
        width: float | None,
        dash: tuple[float, float] | None,
    ) -> None:
        self._prims.append(
            _Prim(
                "stroke",
                path,
                color or self.style.primary,
                width or self.style.line,
                dash,
                self._clip,
            )
        )

    # --- output -----------------------------------------------------------

    def flush(self) -> None:
        prims, self._prims = self._prims, []
        if not prims:
            return
        s = self.style
        canvas = self.canvas
        for p in prims:  # backings and pictures first, under everything of this group
            if p.kind == "backing":
                with _clipped(canvas, p.clip):
                    canvas.drawPath(p.path, _fill_paint(p.color))
            elif p.kind == "image":
                with _clipped(canvas, p.clip):
                    canvas.save()
                    canvas.concat(p.matrix)
                    sampling = skia.SamplingOptions(
                        skia.FilterMode.kLinear, skia.MipmapMode.kLinear
                    )
                    canvas.drawImage(p.image, 0, 0, sampling, skia.Paint(Alphaf=p.color[3] / 255))
                    canvas.restore()
        for p in prims:  # outlines
            if not p.outlined:
                continue
            with _clipped(canvas, p.clip):
                if p.kind == "text":
                    paint = _stroke_paint(s.outline, 2 * s.outline_width, None)
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], paint)
                elif p.kind == "fill":
                    canvas.drawPath(
                        p.path, _stroke_paint(s.outline, p.width + 2 * s.outline_width, None)
                    )
                    if p.fill is not None:
                        canvas.drawPath(p.path, _fill_paint(p.fill))
                else:
                    canvas.drawPath(
                        p.path, _stroke_paint(s.outline, p.width + 2 * s.outline_width, p.dash)
                    )
        for p in prims:  # colours
            if p.kind in ("backing", "image"):
                continue
            with _clipped(canvas, p.clip):
                if p.kind == "text":
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], _fill_paint(p.color))
                else:
                    canvas.drawPath(p.path, _stroke_paint(p.color, p.width, p.dash))


@contextmanager
def _clipped(canvas: skia.Canvas, clip: skia.Rect | skia.Path | None) -> Iterator[None]:
    if clip is None:
        yield
        return
    canvas.save()
    if isinstance(clip, skia.Path):
        canvas.clipPath(clip, doAntiAlias=True)
    else:
        canvas.clipRect(clip, doAntiAlias=True)
    try:
        yield
    finally:
        canvas.restore()


def _fill_paint(color: RGBA) -> skia.Paint:
    return skia.Paint(Color=_color(color), AntiAlias=True, Style=skia.Paint.kFill_Style)


def _stroke_paint(color: RGBA, width: float, dash: tuple[float, float] | None) -> skia.Paint:
    paint = skia.Paint(
        Color=_color(color),
        AntiAlias=True,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=width,
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
    )
    if dash is not None:
        paint.setPathEffect(skia.DashPathEffect.Make(list(dash), 0.0))
    return paint


def rotate(points: np.ndarray, angle: float, origin: Point) -> np.ndarray:
    """Rotate points (n, 2) by ``angle`` radians clockwise on screen about ``origin``."""
    c, s = np.cos(angle), np.sin(angle)
    p = np.asarray(points, float) - origin
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], axis=1) + origin

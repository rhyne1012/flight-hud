"""Outlined drawing: the single way HUD elements put marks on the canvas.

Elements record primitives on a ``Pen``; ``Pen.flush`` draws them in two
passes, every dark outline first and every colour on top, so the outline
of one mark never cuts through another mark of the same group. Elements call
``flush`` to start a new group that must cover what came before (a readout
box over a tape scale).

The 3D scene's overlay uses a few more options of the same marks: an outline
width and colour per mark (``outline``, ``edge``; 0 = no outline), stroke
caps, a soft shadow under text instead of an outline, text in any ``Face``
(hud/typeset.py) placed by its baseline, solid fills and dots, and
``Layer``: a transparent layer that can be cut by a coverage mask before it
is laid over the frame. Their defaults leave the HUD's marks as they were.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import skia

from flight_replay.hud.style import RGBA, Style
from flight_replay.hud.typeset import Face

Point = tuple[float, float]
Rect = tuple[float, float, float, float]

_CAPS = {"round": skia.Paint.kRound_Cap, "butt": skia.Paint.kButt_Cap,
         "square": skia.Paint.kSquare_Cap}  # fmt: skip


@dataclass(frozen=True)
class Shadow:
    """A soft dark shadow under text, centred on it: ``sigma`` is the blur, pixels."""

    color: RGBA = (0, 0, 0, 150)
    sigma: float = 2.5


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
    outline: float | None = None  # outline width each side, px (None: the style's)
    edge: RGBA | None = None  # outline colour (None: the style's)
    cap: str = "round"
    shadow: Shadow | None = None


class Pen:
    def __init__(self, canvas: skia.Canvas, style: Style) -> None:
        self.canvas = canvas
        self.style = style
        self._prims: list[_Prim] = []
        self._clip: skia.Rect | skia.Path | None = None
        self._fonts: dict[float, skia.Font] = {}
        self._opacity = 1.0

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

    @contextmanager
    def opacity(self, alpha: float) -> Iterator[None]:
        """Marks flushed inside are laid over the canvas as one group at
        ``alpha`` (0 to 1): a fading element keeps its outlines under its
        colours instead of showing through them."""
        previous = self._opacity
        self._opacity = previous * min(max(alpha, 0.0), 1.0)
        try:
            yield
        finally:
            self._opacity = previous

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
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
    ) -> None:
        self.polyline([p0, p1], color, width, dash=dash, outline=outline, edge=edge, cap=cap)

    def polyline(
        self,
        points: Sequence[Point] | np.ndarray,
        color: RGBA | None = None,
        width: float | None = None,
        closed: bool = False,
        dash: tuple[float, float] | None = None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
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
        self._stroke(path, color, width, dash, outline=outline, edge=edge, cap=cap)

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
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        cap: str = "round",
    ) -> None:
        self._prims.append(
            _Prim(
                "stroke",
                path,
                color or self.style.primary,
                width or self.style.line,
                dash,
                self._clip,
                outline=outline,
                edge=edge,
                cap=cap,
            )
        )

    # --- overlay marks (3D scene) -------------------------------------------

    def write(
        self,
        x: float,
        baseline: float,
        text: str,
        face: Face,
        color: RGBA | None = None,
        align: str = "left",
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
        shadow: Shadow | None = None,
    ) -> float:
        """Text in ``face`` with its baseline at ``baseline``; returns its width.

        ``outline`` 0 draws no outline; ``shadow`` puts a soft shadow under it.
        """
        width = face.width(text)
        if align == "center":
            x -= width / 2
        elif align == "right":
            x -= width
        blob = face.blob(text)
        if blob is not None:
            self._prims.append(
                _Prim(
                    "text", None, color or self.style.primary, 0.0, None, self._clip, blob=blob,
                    pos=(x, baseline), outline=outline, edge=edge, shadow=shadow,
                )
            )  # fmt: skip
        return width

    def rect(
        self,
        rect: Rect,
        color: RGBA | None = None,
        width: float | None = None,
        *,
        outline: float | None = None,
        edge: RGBA | None = None,
    ) -> None:
        """An unfilled rectangle (x0, y0, x1, y1) with square corners."""
        path = skia.Path()
        path.addRect(skia.Rect.MakeLTRB(*rect))
        self._stroke(path, color, width, None, outline=outline, edge=edge, cap="square")

    def solid(
        self,
        path: skia.Path,
        color: RGBA,
        *,
        outline: float | None = 0.0,
        edge: RGBA | None = None,
    ) -> None:
        """A filled path in the colour pass; with ``outline`` > 0 an edge around it."""
        self._prims.append(
            _Prim("solid", path, color, 0.0, None, self._clip, outline=outline, edge=edge)
        )

    def fill_rect(
        self, rect: Rect, color: RGBA, *, outline: float | None = 0.0, edge: RGBA | None = None
    ) -> None:
        path = skia.Path()
        path.addRect(skia.Rect.MakeLTRB(*rect))
        self.solid(path, color, outline=outline, edge=edge)

    def dot(
        self,
        center: Point,
        radius: float,
        color: RGBA,
        *,
        outline: float | None = 0.0,
        edge: RGBA | None = None,
    ) -> None:
        path = skia.Path()
        path.addCircle(center[0], center[1], radius)
        self.solid(path, color, outline=outline, edge=edge)

    def plate(self, rect: Rect, color: RGBA) -> None:
        """A flat translucent plate behind a group of marks (square corners)."""
        self.backing(rect, color)

    # --- output -----------------------------------------------------------

    def flush(self) -> None:
        prims, self._prims = self._prims, []
        if not prims:
            return
        if self._opacity < 1.0:
            self.canvas.saveLayerAlpha(None, round(255 * self._opacity))
            try:
                self._flush(prims)
            finally:
                self.canvas.restore()
            return
        self._flush(prims)

    def _flush(self, prims: list[_Prim]) -> None:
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
        for p in prims:  # outlines (and shadows)
            if not p.outlined:
                continue
            ow = s.outline_width if p.outline is None else p.outline
            edge = s.outline if p.edge is None else p.edge
            with _clipped(canvas, p.clip):
                if p.shadow is not None and p.kind == "text":
                    paint = _fill_paint(p.shadow.color)
                    paint.setMaskFilter(
                        skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, p.shadow.sigma)
                    )
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], paint)
                if ow <= 0:
                    if p.kind == "fill" and p.fill is not None:
                        canvas.drawPath(p.path, _fill_paint(p.fill))
                    continue
                if p.kind == "text":
                    paint = _stroke_paint(edge, 2 * ow, None)
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], paint)
                elif p.kind == "fill":
                    canvas.drawPath(p.path, _stroke_paint(edge, p.width + 2 * ow, None))
                    if p.fill is not None:
                        canvas.drawPath(p.path, _fill_paint(p.fill))
                elif p.kind == "solid":
                    paint = _stroke_paint(edge, 2 * ow, None)
                    paint.setStrokeJoin(skia.Paint.kMiter_Join)
                    canvas.drawPath(p.path, paint)
                else:
                    canvas.drawPath(p.path, _stroke_paint(edge, p.width + 2 * ow, p.dash, p.cap))
        for p in prims:  # colours
            if p.kind in ("backing", "image"):
                continue
            with _clipped(canvas, p.clip):
                if p.kind == "text":
                    canvas.drawTextBlob(p.blob, p.pos[0], p.pos[1], _fill_paint(p.color))
                elif p.kind == "solid":
                    canvas.drawPath(p.path, _fill_paint(p.color))
                else:
                    canvas.drawPath(p.path, _stroke_paint(p.color, p.width, p.dash, p.cap))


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


def _stroke_paint(
    color: RGBA, width: float, dash: tuple[float, float] | None, cap: str = "round"
) -> skia.Paint:
    paint = skia.Paint(
        Color=_color(color),
        AntiAlias=True,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=width,
        StrokeCap=_CAPS[cap],
        StrokeJoin=skia.Paint.kRound_Join if cap == "round" else skia.Paint.kMiter_Join,
    )
    if dash is not None:
        paint.setPathEffect(skia.DashPathEffect.Make(list(dash), 0.0))
    return paint


def rotate(points: np.ndarray, angle: float, origin: Point) -> np.ndarray:
    """Rotate points (n, 2) by ``angle`` radians clockwise on screen about ``origin``."""
    c, s = np.cos(angle), np.sin(angle)
    p = np.asarray(points, float) - origin
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], axis=1) + origin


class Layer:
    """A transparent layer over part of a frame, with its own ``Pen``.

    Marks drawn on it (in frame pixels) can be cut away where a coverage mask
    of the whole frame is opaque (the 2D trails pass under the aircraft that
    way) before the layer is laid over the frame. ``box`` (x0, y0, x1, y1)
    limits the layer to the part of the frame the marks can reach: work on a
    layer costs in proportion to its area.

    A layer is made once for a frame size and used again for every frame:
    ``reset`` empties it and sets the next frame's box (making the pixels
    of a full frame costs more than drawing the marks).
    """

    def __init__(
        self, width: int, height: int, style: Style, box: tuple[int, int, int, int] | None = None
    ) -> None:
        self.width, self.height = int(width), int(height)
        # premultiplied BGRA, a raster surface's own layout: laid over a frame,
        # it blends to the same values as a surface skia makes itself
        self.pixels = np.zeros((self.height, self.width, 4), np.uint8)
        self._words = self.pixels.view(np.uint32)[..., 0]  # one per pixel: quicker to clear
        self.surface = skia.Surface(
            self.pixels, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType
        )
        self.pen = Pen(self.surface.getCanvas(), style)
        self.x0 = self.y0 = self.x1 = self.y1 = 0
        self.empty = True
        self.reset(box)

    def reset(self, box: tuple[int, int, int, int] | None = None) -> None:
        """Empty the layer (marks not yet drawn are dropped) and limit it to ``box``."""
        self.pen._prims = []
        if not self.empty:
            self._words[self.y0 : self.y1, self.x0 : self.x1] = 0
        x0, y0, x1, y1 = box if box is not None else (0, 0, self.width, self.height)
        self.x0, self.y0 = max(0, int(x0)), max(0, int(y0))
        self.x1, self.y1 = min(self.width, int(x1)), min(self.height, int(y1))
        self.empty = self.x1 <= self.x0 or self.y1 <= self.y0
        canvas = self.pen.canvas
        canvas.restoreToCount(1)
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(self.x0, self.y0, self.x1, self.y1))

    def cut(self, coverage: np.ndarray) -> None:
        """Clear the layer where ``coverage`` (frame H, W) uint8 is opaque, in proportion."""
        self.pen.flush()
        if self.empty:
            return
        part = coverage[self.y0 : self.y1, self.x0 : self.x1]
        rows = np.flatnonzero(part.any(axis=1))
        if not len(rows):
            return
        cols = np.flatnonzero(part[rows[0] : rows[-1] + 1].any(axis=0))
        # only where the mask is: drawing it costs in proportion to its area
        y0, y1 = self.y0 + int(rows[0]), self.y0 + int(rows[-1]) + 1
        x0, x1 = self.x0 + int(cols[0]), self.x0 + int(cols[-1]) + 1
        mask = np.ascontiguousarray(coverage[y0:y1, x0:x1])
        image = skia.Image.fromarray(mask, colorType=skia.kAlpha_8_ColorType)
        paint = skia.Paint(BlendMode=skia.BlendMode.kDstOut)
        self.pen.canvas.drawImage(image, x0, y0, skia.SamplingOptions(), paint)

    def cut_rects(self, rects) -> None:
        """Clear the layer inside rectangles (x0, y0, x1, y1), anti-aliased."""
        self.pen.flush()
        paint = skia.Paint(BlendMode=skia.BlendMode.kClear, AntiAlias=True)
        for r in rects:
            self.pen.canvas.drawRect(skia.Rect.MakeLTRB(*r), paint)

    def draw_onto(self, canvas: skia.Canvas) -> None:
        self.pen.flush()
        if self.empty:
            return
        image = skia.Image.fromarray(
            self.pixels, colorType=skia.kBGRA_8888_ColorType, alphaType=skia.kPremul_AlphaType,
            copy=False,
        )  # fmt: skip
        box = skia.Rect.MakeLTRB(self.x0, self.y0, self.x1, self.y1)
        canvas.drawImageRect(image, box, box, skia.SamplingOptions())

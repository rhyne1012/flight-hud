"""Corner map: the flown track, where the aircraft is and where it points.

Positions are Web Mercator pixels at ``WORLD_ZOOM`` (about 0.15 m each), so
the track, the aircraft and map tiles of any zoom share one grid. Everything
that depends only on the flight (track points, scale, tiles) is prepared
once per flight; each frame only moves and rotates it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import skia
from pydantic import Field, field_validator

from flight_replay.hud.draw import rotate
from flight_replay.hud.elements.base import Element, Frame, Options, register
from flight_replay.map import geo
from flight_replay.map.tiles import TileSource, cache_dir, mosaic, resolve_source

WORLD_ZOOM = 20
TRACK_STEP = 0.5  # seconds between track points
FIT = 0.9  # whole-flight view: the track fills this much of the map
MIN_SPAN = 100.0  # metres; a whole-flight view is never closer than this
MAX_TILES = 1024
CREDIT_SIZE = 12.0  # reference pixels, the attribution text
CREDIT_EM = 0.66  # average character width of the font, in em, rounded up
SLOW = 3.0  # m/s; below this the ground track is noise and heading is used


class MapError(RuntimeError):
    """The map cannot be drawn as configured (for example, tiles not downloaded)."""


@dataclass
class _Plan:
    """What the map needs for one flight: track, scale and tiles."""

    t: np.ndarray  # track times
    xy: np.ndarray  # (n, 2) track in world pixels
    lat: float  # reference latitude for distances
    scale: float  # screen pixels per world pixel
    centre: np.ndarray | None  # fixed centre (whole flight) or None (follows the aircraft)
    region: tuple[float, float, float, float]  # world pixels that may be shown
    zoom: int | None = None  # tile zoom, when there is a background
    tiles: tuple[int, int, int, int] | None = None  # tile x0, y0, x1, y1 at ``zoom``
    image: skia.Image | None = None
    image_matrix: skia.Matrix | None = None  # mosaic pixels -> world pixels


@register
class MovingMap(Element):
    """Map of the flight: the track flown so far, the aircraft's position and
    heading. North up, track up or heading up; the whole flight or a fixed
    range around the aircraft. Map tiles from the cache can be drawn under
    it, with the source's attribution; ``flight-replay hud tiles`` downloads them."""

    name = "map"
    needs = ("lat", "lon")

    class Options(Options):
        background: str | TileSource = "none"  # "none", a preset name, or a source table
        orientation: Literal["north_up", "track_up", "heading_up"] = "north_up"  # what is up
        range: float | None = Field(None, gt=0)  # metres across the map; null: whole flight
        zoom: int | None = Field(None, ge=0, le=24)  # tile zoom; null: chosen for the size
        shape: Literal["rect", "circle"] = "rect"  # outline of the map
        trail: float | None = Field(None, gt=0)  # seconds of track behind; null: all
        ahead: bool = False  # also draw the rest of the flight, dashed
        opacity: float = Field(0.85, ge=0, le=1)  # of the map tiles
        scale_bar: bool = True  # distance bar in the lower left corner
        size: float = 16.0  # reference pixels, the aircraft symbol

        @field_validator("background")
        @classmethod
        def _background(cls, v):
            resolve_source(v)
            return v

    def __init__(self, box, options) -> None:
        super().__init__(box, options)
        self.source = resolve_source(options.background)
        self._plan: _Plan | None = None
        self._plan_key: tuple | None = None

    # --- per flight ----------------------------------------------------------

    def plan(self, flight, height: int, load_tiles: bool = True) -> _Plan | None:
        """Track, scale and tile range for ``flight`` (cached for the flight).

        None when the log has no valid position at all. The track keeps NaN
        where the position is missing; scale and extent use the valid points.
        """
        key = (id(flight), height, load_tiles)
        if self._plan_key == key:
            return self._plan
        o = self.opt
        x0, y0, x1, y1 = self.content_box(height)
        w, h = x1 - x0, y1 - y0
        t0 = max(flight["lat"].t[0], flight["lon"].t[0])
        t1 = min(flight["lat"].t[-1], flight["lon"].t[-1])
        t = np.append(np.arange(t0, t1, TRACK_STEP), t1)
        ll = flight.sample_many(t, ["lat", "lon"])
        xs, ys = geo.to_pixels(ll["lat"], ll["lon"], WORLD_ZOOM)
        xy = np.stack([xs, ys], axis=1)
        valid = np.isfinite(xy).all(axis=1)
        if not valid.any():
            self._plan, self._plan_key = None, key
            return None
        lat = float(np.mean(ll["lat"][valid]))
        mpp = geo.metres_per_pixel(lat, WORLD_ZOOM)
        lo, hi = xy[valid].min(axis=0), xy[valid].max(axis=0)
        # The map is centred in the content box but fills the whole box
        # (under the credit too): how far the box reaches from that centre.
        bx0, by0, bx1, by1 = self.box
        mx0, my0 = (x0 + x1) / 2, (y0 + y1) / 2
        reach = max(math.hypot(px - mx0, py - my0) for px in (bx0, bx1) for py in (by0, by1))

        if o.range is not None:  # follows the aircraft
            scale = min(w, h) / (o.range / mpp)
            centre = None
            m = reach / scale
            region = (lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m)
        else:
            centre = (lo + hi) / 2
            span = np.maximum(hi - lo, MIN_SPAN / mpp)
            if o.orientation == "north_up":
                scale = FIT * min(w / span[0], h / span[1])
                region = (
                    centre[0] - (mx0 - bx0) / scale,
                    centre[1] - (my0 - by0) / scale,
                    centre[0] + (bx1 - mx0) / scale,
                    centre[1] + (by1 - my0) / scale,
                )
            else:  # the map turns about the centre: fit the circle around the track
                radius = max(float(np.max(np.hypot(*(xy[valid] - centre).T))), MIN_SPAN / mpp / 2)
                scale = FIT * min(w, h) / 2 / radius
                m = reach / scale
                region = (centre[0] - m, centre[1] - m, centre[0] + m, centre[1] + m)

        plan = _Plan(t, xy, lat, scale, centre, region)
        if self.source is not None:
            self._plan_tiles(plan, height, load_tiles)
        self._plan, self._plan_key = plan, key
        return plan

    def _plan_tiles(self, plan: _Plan, height: int, load: bool) -> None:
        src = self.source
        if self.opt.zoom is not None:
            z = self.opt.zoom
        else:  # about one tile pixel per screen pixel on a 1080-line frame
            metres_per_ref_px = geo.metres_per_pixel(plan.lat, WORLD_ZOOM) / plan.scale
            metres_per_ref_px *= height / 1080
            z = round(math.log2(geo.metres_per_pixel(plan.lat, 0) / metres_per_ref_px))
        z = int(min(max(z, src.min_zoom), src.max_zoom))
        k = 2.0 ** (z - WORLD_ZOOM)
        rng = geo.tile_range(tuple(v * k for v in plan.region), z)
        count = (rng[2] - rng[0] + 1) * (rng[3] - rng[1] + 1)
        if count > MAX_TILES:
            raise MapError(
                f"map needs {count} tiles at zoom {z}; set a lower zoom or a smaller range"
            )
        plan.zoom, plan.tiles = z, rng
        if not load:
            return
        m = mosaic(src, z, rng)
        if m.missing:
            raise MapError(
                f"{len(m.missing)} of {count} map tiles ({src.name}, zoom {z}) are not in "
                f"the cache {cache_dir() / src.name}; download them with "
                '`flight-replay hud tiles LOG --layout LAYOUT`, or set background = "none"'
            )
        plan.image = m.image.withDefaultMipmaps()
        matrix = skia.Matrix.Scale(1 / k, 1 / k)
        matrix.preTranslate(*m.origin)
        plan.image_matrix = matrix

    def credit_lines(self, height: int) -> int:
        """Lines the attribution may take; an upper bound, so the map can leave room."""
        if self.source is None:
            return 0
        u = height / 1080
        width = self.box[2] - self.box[0] - 12 * u
        chars = max(1, math.floor(width / (CREDIT_EM * CREDIT_SIZE * u)))
        lines, length = 1, 0
        for word in self.source.attribution.split():
            length = len(word) if length == 0 else length + 1 + len(word)
            if length > chars and length != len(word):
                lines, length = lines + 1, len(word)
        return lines

    def content_box(self, height: int) -> tuple[float, float, float, float]:
        """The box less the attribution band at the bottom: where the map is fitted."""
        u = height / 1080
        lines = self.credit_lines(height)
        reserve = lines * 1.3 * CREDIT_SIZE * u + 6 * u if lines else 0.0
        x0, y0, x1, y1 = self.box
        return x0, y0, x1, y1 - reserve

    def tiles_needed(self, flight, height: int) -> tuple[TileSource, int, list] | None:
        """Source, zoom and tiles (x, y) this map needs for ``flight``."""
        if self.source is None:
            return None
        p = self.plan(flight, height, load_tiles=False)
        if p is None:
            return None
        return self.source, p.zoom, geo.tiles_in(p.tiles)

    # --- per frame -----------------------------------------------------------

    def draw(self, f: Frame) -> None:
        if f.flight is None or not (f.flight.has("lat") and f.flight.has("lon")):
            return
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        p = self.plan(f.flight, f.height)
        if p is None:
            return
        x0, y0, x1, y1 = self.box
        cx0, cy0, cx1, cy1 = self.content_box(f.height)
        c = np.array([(cx0 + cx1) / 2, (cy0 + cy1) / 2])
        here = np.array(geo.to_pixels(st["lat"], st["lon"], WORLD_ZOOM), float)
        centre = here if p.centre is None else p.centre
        up = self._up(st)
        theta = -up if up is not None else 0.0  # rotate the world so ``up`` points up

        def screen(points: np.ndarray) -> np.ndarray:
            return rotate((points - centre) * p.scale, theta, (0.0, 0.0)) + c

        radius = min(cx1 - cx0, cy1 - cy0) / 2
        clip = pen.clip_circle(tuple(c), radius) if o.shape == "circle" else pen.clip(self.box)
        with clip:
            if o.shape == "circle":
                pen.backing(
                    (c[0] - radius, c[1] - radius, c[0] + radius, c[1] + radius), s.box, radius
                )
            else:
                pen.backing(self.box, s.box)
            if p.image is not None:
                m = skia.Matrix.Translate(*c)
                m.preRotate(math.degrees(theta))
                m.preScale(p.scale, p.scale)
                m.preTranslate(*(-centre))
                m.preConcat(p.image_matrix)
                pen.image(p.image, m, o.opacity)
            pen.flush()

            now = st.t
            past = p.t <= now
            if o.trail is not None:
                past &= p.t >= now - o.trail
            if o.ahead:
                future = np.vstack([here, p.xy[p.t > now]])
                for run in _runs(screen(future)):
                    pen.polyline(run, s.primary, width=s.thin, dash=(s.px(6), s.px(6)))
            for run in _runs(screen(np.vstack([p.xy[past], here]))):
                pen.polyline(run, s.primary, width=s.line)

            a = s.px(o.size)
            pos = screen(here[None])[0]
            heading = st.get("heading", st.get("track"))
            if heading is None:
                pen.circle(tuple(pos), a / 3, s.primary, width=s.line)
            else:
                symbol = np.array([(0, -1), (0.75, 0.8), (0, 0.4), (-0.75, 0.8)]) * a / 2
                pen.shape(rotate(symbol + pos, heading + theta, tuple(pos)), fill=s.primary)
            pen.flush()

        if o.shape == "circle":
            pen.circle(tuple(c), radius, s.primary, width=s.thin)
        else:
            pen.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], s.primary, s.thin, closed=True)
        if up is not None and theta != 0.0:
            self._north(f, theta)
        credit = self._attribution(f) if self.source is not None else 0.0
        if o.scale_bar:
            if o.shape == "circle":  # centred in the lower part of the circle
                self._scale_bar(f, p, y=c[1] + 0.6 * radius, centre=c[0])
            else:
                self._scale_bar(f, p, y=y1 - credit - s.px(12))

    def _attribution(self, f: Frame) -> float:
        """The source's required credit, wrapped to the map's width; returns its height."""
        s, pen = f.style, f.pen
        x0, _, x1, y1 = self.box
        size = s.px(CREDIT_SIZE)
        lines = _wrap_text(pen, self.source.attribution, size, x1 - x0 - s.px(12))
        step = 1.3 * size
        top = y1 - s.px(6) - step * self.credit_lines(f.height)
        pen.backing((x0, top, x1, y1), (0, 0, 0, 110))
        for i, line in enumerate(reversed(lines)):  # from the bottom up
            pen.text(x1 - s.px(6), y1 - s.px(6) - step * (i + 0.5), line, size, align="right")
        pen.flush()
        return y1 - top

    def _up(self, st) -> float | None:
        o = self.opt.orientation
        if o == "north_up":
            return None
        heading = st.get("heading")
        if o == "track_up" and st.get("groundspeed", 0.0) >= SLOW and "track" in st:
            return st["track"]
        return heading

    def _north(self, f: Frame, theta: float) -> None:
        s, pen = f.style, f.pen
        _, y0, x1, _ = self.box
        a = s.px(11)
        c = (x1 - 2.8 * a, y0 + 2.8 * a)  # arrow and "N" stay inside at any angle
        arrow = np.array([(0, -a), (0.45 * a, 0.5 * a), (0, 0.15 * a), (-0.45 * a, 0.5 * a)]) + c
        pen.shape(rotate(arrow, theta, c), fill=s.primary)
        tip = rotate(np.array([[c[0], c[1] - 1.75 * a]]), theta, c)[0]
        pen.text(tip[0], tip[1], "N", s.px(15), align="center")

    def _scale_bar(self, f: Frame, p: _Plan, y: float, centre: float | None = None) -> None:
        """A distance bar on the line ``y``: at the left, or centred on ``centre``."""
        s, pen = f.style, f.pen
        x0, _, x1, _ = self.box
        metres_per_px = geo.metres_per_pixel(p.lat, WORLD_ZOOM) / p.scale
        target = 0.3 * (x1 - x0) * metres_per_px
        length = _nice(target)
        px = length / metres_per_px
        bx = x0 + s.px(10) if centre is None else centre - px / 2
        by = y
        tick = s.px(5)
        pen.polyline(
            [(bx, by - tick), (bx, by), (bx + px, by), (bx + px, by - tick)], s.primary, s.thin
        )
        label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
        pen.text(bx + px / 2, by - s.px(13), label, s.px(13), align="center")


def _wrap_text(pen, text: str, size: float, width: float) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and pen.text_width(f"{lines[-1]} {word}", size) <= width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


def _runs(points: np.ndarray) -> list[np.ndarray]:
    """The pieces of a track between missing (NaN) points."""
    ok = np.isfinite(points).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    return [points[a:b] for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _nice(value: float) -> float:
    """Largest 1, 2 or 5 times a power of ten not above ``value``."""
    power = 10.0 ** math.floor(math.log10(value))
    for m in (5, 2, 1):
        if m * power <= value:
            return m * power
    return power

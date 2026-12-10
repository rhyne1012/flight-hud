"""Conformal attitude symbology: pitch ladder, horizon, flight path marker,
aircraft reference, roll scale."""

from __future__ import annotations

import numpy as np

from flight_hud.hud.draw import rotate
from flight_hud.hud.elements.base import Element, Frame, Options, register
from flight_hud.hud.projection import earth_direction

DEG = np.pi / 180


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


@register
class PitchLadder(Element):
    """Horizon line and pitch bars at every ``step`` degrees, drawn where those
    elevations are in the image. Positive bars are solid with ends turned
    towards the horizon; negative bars are dashed. Labels are upright."""

    name = "pitch_ladder"
    needs = ("attitude.q",)

    class Options(Options):
        step: float = 5.0
        label_every: float = 10.0
        bar_half_width: float = 95.0  # reference pixels, labelled bars
        short_half_width: float = 26.0  # reference pixels, unlabelled bars (no gap)
        gap: float = 34.0  # half gap in the middle of a labelled bar, reference pixels
        end_tick: float = 14.0
        radius: float = 290.0  # bars are drawn within this distance of the centre
        horizon_half_width: float = 0.0  # 0 = across the whole element box

    def draw(self, f: Frame) -> None:
        if f.view is None:
            return
        o, s, pen, view = self.opt, f.style, f.pen, f.view
        az0 = view.boresight_azimuth()
        centre = np.array([f.width / 2, f.height / 2])
        limit = s.px(o.radius)
        with pen.clip(self.box):
            self._horizon(f, az0)
        with pen.clip_circle(tuple(centre), limit + s.px(70)):
            for k in range(int(-90 / o.step), int(90 / o.step) + 1):
                el = k * o.step
                if el == 0 or abs(el) >= 89.0:
                    continue
                c, ok = view.project_earth(earth_direction(az0, el * DEG))
                if not ok or np.linalg.norm(c - centre) > limit:
                    continue
                along, up = self._axes(f, az0, el)
                labelled = abs(el) % o.label_every < 1e-6
                dash = None if el > 0 else (s.px(10), s.px(7))
                if not labelled:
                    half = s.px(o.short_half_width)
                    pen.line(
                        tuple(c - half * along),
                        tuple(c + half * along),
                        width=s.thin,
                        dash=dash and (s.px(6), s.px(5)),
                    )
                    continue
                half, gap, tick = s.px(o.bar_half_width), s.px(o.gap), s.px(o.end_tick)
                towards_horizon = -up if el > 0 else up
                for side in (-1, 1):
                    inner = c + side * gap * along
                    outer = c + side * half * along
                    pen.polyline([inner, outer, outer + tick * towards_horizon], dash=dash)
                    lx = outer + side * s.px(10) * along
                    pen.text(
                        lx[0],
                        lx[1],
                        f"{el:.0f}",
                        s.text_small,
                        align="left" if side > 0 else "right",
                    )
        pen.flush()

    def _axes(self, f: Frame, az0: float, el: float) -> tuple[np.ndarray, np.ndarray]:
        view = f.view
        d = 0.5
        p, _ = view.project_earth(
            earth_direction(
                np.array([az0 - d * DEG, az0 + d * DEG, az0]), np.array([el, el, el + d]) * DEG
            )
        )
        along = _unit(p[1] - p[0])
        up = _unit(p[2] - (p[0] + p[1]) / 2)
        return along, up

    def _horizon(self, f: Frame, az0: float) -> None:
        o, s, pen, view = self.opt, f.style, f.pen, f.view
        az = az0 + np.radians(np.linspace(-85, 85, 171))
        pts, ok = view.project_earth(earth_direction(az, np.zeros_like(az)))
        pts = pts[ok]
        if len(pts) < 2:
            return
        if o.horizon_half_width > 0:
            c, _ = view.project_earth(earth_direction(az0, 0.0))
            keep = np.linalg.norm(pts - c, axis=1) <= s.px(o.horizon_half_width)
            pts = pts[keep]
            if len(pts) < 2:
                return
        # Leave a gap around the aircraft reference so it stays readable.
        pen.polyline(pts, width=s.line)


@register
class AircraftReference(Element):
    """The fixed 'W' symbol where the camera looks (the aircraft's nose when the
    camera is aligned with the body)."""

    name = "aircraft_reference"

    class Options(Options):
        size: float = 26.0

    def draw(self, f: Frame) -> None:
        s, pen = f.style, f.pen
        cx, cy = f.width / 2, f.height / 2
        a = s.px(self.opt.size)
        pts = [
            (cx - 2.0 * a, cy),
            (cx - 0.9 * a, cy),
            (cx - 0.45 * a, cy + 0.5 * a),
            (cx, cy),
            (cx + 0.45 * a, cy + 0.5 * a),
            (cx + 0.9 * a, cy),
            (cx + 2.0 * a, cy),
        ]
        pen.polyline(pts)
        pen.flush()


@register
class FlightPathMarker(Element):
    """Where the aircraft is going: the velocity vector projected into the
    image. Hidden at low speed or when outside the element box."""

    name = "flight_path_marker"
    needs = ("attitude.q", "vel.n", "vel.e", "vel.d")

    class Options(Options):
        radius: float = 11.0
        wing: float = 22.0
        fin: float = 13.0
        min_speed: float = 3.0

    def draw(self, f: Frame) -> None:
        if f.view is None:
            return
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        v = np.array([st["vel.n"], st["vel.e"], st["vel.d"]])
        if np.linalg.norm(v) < o.min_speed:
            return
        p, ok = f.view.project_earth(v / np.linalg.norm(v))
        x0, y0, x1, y1 = self.box
        if not ok or not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1):
            return
        r, w, fin = s.px(o.radius), s.px(o.wing), s.px(o.fin)
        cx, cy = p
        pen.circle((cx, cy), r)
        pen.line((cx - r, cy), (cx - r - w, cy))
        pen.line((cx + r, cy), (cx + r + w, cy))
        pen.line((cx, cy - r), (cx, cy - r - fin))
        pen.flush()


@register
class RollScale(Element):
    """Fixed roll scale on an arc above the centre and a sky pointer that turns
    with the horizon; a slip indicator under the pointer when lateral
    acceleration is available."""

    name = "roll_scale"
    needs = ("roll",)

    class Options(Options):
        radius: float = 330.0  # reference pixels from the image centre
        marks: tuple[float, ...] = (10, 20, 30, 45, 60)
        long_marks: tuple[float, ...] = (30, 60)
        show_value: bool = True
        slip_gain: float = 9.0  # reference pixels per m/s^2 of lateral acceleration

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        c = np.array([f.width / 2, f.height / 2])
        r = s.px(o.radius)
        short, long_ = s.px(12), s.px(22)
        pen.arc(tuple(c), r, -90 - 60, 120, width=s.thin)
        for m in (*o.marks, *(-x for x in o.marks)):
            ang = np.radians(m)
            length = long_ if abs(m) in o.long_marks else short
            d = np.array([np.sin(ang), -np.cos(ang)])
            pen.line(tuple(c + d * r), tuple(c + d * (r + length)))
        # Fixed zero index, pointing down at the scale.
        t = s.px(13)
        top = c + np.array([0, -r])
        pen.shape(
            [top, top + np.array([-t * 0.7, -t]), top + np.array([t * 0.7, -t])], fill=s.primary
        )

        # Sky pointer: turns with the horizon (opposite to roll).
        roll = st["roll"]
        p = s.px(16)
        tri = (
            np.array([[0, -r + s.px(3)], [-p * 0.7, -r + p + s.px(3)], [p * 0.7, -r + p + s.px(3)]])
            + c
        )
        pen.shape(rotate(tri, -roll, tuple(c)), fill=s.primary)
        if "accel.y" in st:
            offset = float(np.clip(-st["accel.y"] * s.px(o.slip_gain), -2 * p, 2 * p))
            y = -r + p + s.px(8)
            bar = np.array(
                [
                    [offset - p * 0.7, y],
                    [offset + p * 0.7, y],
                    [offset + p * 0.85, y + s.px(7)],
                    [offset - p * 0.85, y + s.px(7)],
                ]
            )
            pen.shape(rotate(bar + c, -roll, tuple(c)))
        if o.show_value:
            deg = np.degrees(roll)
            pen.text(c[0], c[1] - r + s.px(56), f"{abs(deg):.0f}", s.text_small, align="center")
        pen.flush()

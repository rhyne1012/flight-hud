"""Conformal attitude symbology: pitch ladder, horizon, flight path marker,
aircraft reference, roll scale."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from flight_replay.hud.draw import rotate
from flight_replay.hud.elements.base import Element, Frame, Options, register
from flight_replay.hud.projection import earth_direction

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
        step: float = 5.0  # degrees between pitch bars
        label_every: float = 10.0  # degrees between labelled bars
        bar_half_width: float = 95.0  # reference pixels, labelled bars
        short_half_width: float = 26.0  # reference pixels, unlabelled bars (no gap)
        gap: float = 34.0  # half gap in the middle of a labelled bar, reference pixels
        end_tick: float = 14.0  # reference pixels, the turned-down ends of the bars
        radius: float = 290.0  # bars are drawn within this distance of the centre
        horizon_half_width: float = 0.0  # 0 = across the whole element box

    def draw(self, f: Frame) -> None:
        if f.view is None:
            return
        o, s, pen, view = self.opt, f.style, f.pen, f.view
        az0 = view.boresight_azimuth()
        centre = np.array(f.centre)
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
        # All the way round: a fisheye sees more than 180 degrees of horizon.
        az = az0 + np.radians(np.linspace(-179, 179, 359))
        pts, ok = view.project_earth(earth_direction(az, np.zeros_like(az)))
        if o.horizon_half_width > 0:
            c, _ = view.project_earth(earth_direction(az0, 0.0))
            ok &= np.linalg.norm(pts - c, axis=1) <= s.px(o.horizon_half_width)
        # One polyline per visible stretch (the samples are contiguous in azimuth).
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a >= 2:
                pen.polyline(pts[a:b], width=s.line)


@register
class AircraftReference(Element):
    """The fixed 'W' symbol on the aircraft's nose: the image centre when the
    camera is aligned with the body, else where the nose is in the image."""

    name = "aircraft_reference"

    class Options(Options):
        size: float = 26.0  # reference pixels, half the width of the symbol's centre part

    def draw(self, f: Frame) -> None:
        s, pen = f.style, f.pen
        cx, cy = f.centre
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
class FlightDirector(Element):
    """Where the controller wants the nose and the wings, relative to now.

    Drawn in the command colour around the aircraft symbol: up or down by the
    pitch the controller asks for beyond the present pitch, and tilted (or, as
    crossbars, shifted sideways) by the bank it asks for beyond the present
    bank. When the aircraft does what is commanded, it sits on the symbol.
    """

    name = "flight_director"
    needs = ("roll", "pitch", "cmd.roll", "cmd.pitch")

    class Options(Options):
        style: Literal["vbar", "crossbars", "aircraft"] = "vbar"  # V-bar; bars; ghost
        size: float = 26.0  # as the aircraft symbol
        roll_gain: float = 4.0  # crossbars: reference pixels per degree of bank error
        limit: float = 120.0  # reference pixels the director may move from the symbol

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        cx, cy = f.centre
        a = s.px(o.size)
        lim = s.px(o.limit)
        focal = f.view.camera.focal if f.view is not None else f.height
        dpitch = _wrap(st["cmd.pitch"] - st["pitch"])
        droll = _wrap(st["cmd.roll"] - st["roll"])
        dy = float(np.clip(-focal * math.tan(dpitch), -lim, lim))  # up on screen = nose up
        c = s.command

        if o.style == "crossbars":
            dx = float(np.clip(s.px(o.roll_gain) * math.degrees(droll), -lim, lim))
            half = 2.6 * a
            pen.line((cx - half, cy + dy), (cx + half, cy + dy), c, width=s.line)
            pen.line((cx + dx, cy - half), (cx + dx, cy + half), c, width=s.line)
            pen.flush()
            return

        if o.style == "aircraft":
            pts = [
                (-2.0 * a, 0.0), (-0.9 * a, 0.0), (-0.45 * a, 0.5 * a), (0.0, 0.0),
                (0.45 * a, 0.5 * a), (0.9 * a, 0.0), (2.0 * a, 0.0),
            ]  # fmt: skip
        else:  # vbar: a shallow inverted V over the symbol
            pts = [(-2.4 * a, 0.85 * a), (0.0, 0.0), (2.4 * a, 0.85 * a)]
        origin = (cx, cy + dy)
        shape = np.asarray(pts) + origin
        pen.polyline(rotate(shape, droll, origin), c, width=s.line)  # clockwise = right bank
        pen.flush()


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@register
class FlightPathMarker(Element):
    """Where the aircraft is going: the velocity vector projected into the
    image. Hidden at low speed or when outside the element box."""

    name = "flight_path_marker"
    needs = ("attitude.q", "vel.n", "vel.e", "vel.d")

    class Options(Options):
        radius: float = 11.0  # reference pixels, the circle
        wing: float = 22.0  # reference pixels, length of each wing
        fin: float = 13.0  # reference pixels, length of the fin
        min_speed: float = 3.0  # m/s; slower than this the marker is hidden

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
        radius: float = 330.0  # reference pixels from the centre (the nose)
        marks: tuple[float, ...] = (10, 20, 30, 45, 60)  # ticked bank angles, each side
        long_marks: tuple[float, ...] = (30, 60)  # bank angles with a long tick
        show_value: bool = True  # print the bank angle under the scale
        slip_gain: float = 9.0  # reference pixels per m/s^2 of lateral acceleration

    def draw(self, f: Frame) -> None:
        st, s, pen, o = f.state, f.style, f.pen, self.opt
        c = np.array(f.centre)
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

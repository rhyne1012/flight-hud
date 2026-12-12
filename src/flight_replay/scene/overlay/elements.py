"""Drawing of the overlay's elements, through hud/draw.py.

Layout is worked out in reference pixels (``LabelSpec`` and the readout's
size are what placement uses) and drawn at ``u`` pixels per reference pixel.
Every readout sits in a field of fixed width (the widest text it can show),
right-aligned, so a block keeps its size and its digits stay in place as the
values change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from flight_replay.hud.draw import Pen, Rect
from flight_replay.hud.typeset import Face
from flight_replay.scene.overlay.look import (
    CHIP,
    DESIGNATOR_LINE,
    DESIGNATOR_OUTLINE,
    TRAIL,
    BlockLook,
    ChipLook,
    ReadoutLook,
    TextLook,
)
from flight_replay.scene.overlay.placement import LabelSpec
from flight_replay.scene.overlay.state import (
    AMBER,
    GREEN,
    GREEN_TEXT,
    WHITE,
    CraftState,
    bar_colors,
)

RGBA = tuple[int, int, int, int]


def rgba(hex_color: str, alpha: int = 255) -> RGBA:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def scale_rect(r, u: float) -> Rect:
    return (r[0] * u, r[1] * u, r[2] * u, r[3] * u)


# --- data block (B "block" and A "outline") ------------------------------------------


@dataclass(frozen=True)
class Content:
    """What one block shows at one time."""

    callsign: str
    role: str
    identity: RGBA
    values: dict[str, str]  # field -> text
    state: CraftState | None


class BlockLabel:
    """A data block: callsign and role, readouts two to a row, then the state
    row (AIM: own time on target; HIT: time against it), each with a rule
    to the winning time."""

    def __init__(
        self, look: BlockLook, fields: list[str], units: dict[str, str], templates: dict[str, str],
        score: bool, hit: bool, win_s: float,
    ) -> None:  # fmt: skip
        self.look = look
        self.rows = [fields[i : i + 2] for i in range(0, len(fields), 2)]
        self.units = units
        self.templates = templates
        self.score = score
        self.hit = hit
        self.win_s = win_s
        lk = look
        self.value = Face(lk.value_font, lk.value_cap)
        self.small = Face(lk.small_font, lk.small_cap)
        self.head = Face(lk.head_font, lk.head_cap)
        self.role = Face(lk.role_font, lk.role_cap)
        ncols = max((len(r) for r in self.rows), default=0)
        self.cols = []  # (value width, unit width) per column, ref px
        for j in range(ncols):
            names = [r[j] for r in self.rows if j < len(r)]
            vw = max(self.value.width(templates[n]) for n in names)
            uw = max(self._unit_width(units[n]) for n in names)
            self.cols.append((vw, uw))
        aim_w = self._state_width("AIM", self.value)
        hit_w = self._state_width("HIT", self.small)
        widths = [vw + lk.unit_gap + uw for vw, uw in self.cols]
        if len(widths) < 2:
            widths += [0.0] * (2 - len(widths))
        widths[0] = max(widths[0], aim_w)
        widths[1] = max(widths[1], hit_w)
        self.col_w = widths
        self.body_w = widths[0] + lk.col_gap + widths[1] if widths[1] > 0 else widths[0]

    def _unit_width(self, unit: str) -> float:
        if unit.startswith("°"):
            rest = unit[1:].strip()
            w = 1 + self.value.width("°")
            return w + (self.look.unit_gap * 0.9 + self.small.width(rest) if rest else 0.0)
        return self.small.width(unit) + self.look.unit_gap

    def _state_width(self, name: str, value_face: Face) -> float:
        g = self.look.unit_gap
        return self.small.width(name) + g + value_face.width("0.0") + g + self.small.width("S")

    def head_width(self, c: Content) -> float:
        lk = self.look
        w = self.head.width(c.callsign)
        if lk.tick:
            w += lk.tick[0] + 10
        if c.role:
            w += 14 + self.role.width(c.role.upper() if lk.caps else c.role)
        return w

    def _state_row(self, c: Content) -> bool:
        s = c.state
        return s is not None and ((self.score and s.aim > 0) or (self.hit and s.against > 0))

    def spec(self, c: Content) -> LabelSpec:
        lk = self.look
        base = lk.pad_y + lk.head_cap + lk.head_pitch + lk.row_pitch * max(0, len(self.rows) - 1)
        if not self.rows:
            base = lk.pad_y + lk.head_cap
        height = base + lk.pad_y
        if self._state_row(c):
            height += lk.row_pitch + lk.rule_gap + lk.rule - lk.pad_y / 2
        width = max(self.body_w, self.head_width(c)) + 2 * lk.pad_x + lk.bar
        return LabelSpec(width, height, (base + lk.pad_y) / 2)

    def draw(self, pen: Pen, u: float, box: Rect, bar_left: bool, start, end, c: Content) -> None:
        lk = self.look
        x0, y0, x1, y1 = (v * u for v in box)
        s = c.state
        ink = WHITE
        o_val, o_small = lk.value_outline * u, lk.small_outline * u
        value, small, head, role = (f.with_cap(f.cap * u) for f in
                                    (self.value, self.small, self.head, self.role))  # fmt: skip
        pen.line(tuple(np.asarray(start) * u), tuple(np.asarray(end) * u), WHITE, lk.leader * u,
                 outline=lk.leader_outline * u, cap="butt")  # fmt: skip
        if lk.plate is not None:
            pen.plate((x0, y0, x1, y1), lk.plate)
        colors = bar_colors(s, c.identity)
        if lk.bar > 0:
            bx0 = x0 if bar_left else x1 - lk.bar * u
            n = len(colors)
            for k, col in enumerate(colors):
                ya = y0 + (y1 - y0) * k / n
                yb = y0 + (y1 - y0) * (k + 1) / n
                pen.fill_rect((bx0, ya, bx0 + lk.bar * u, yb), col)
        tx = x0 + lk.pad_x * u + (lk.bar * u if bar_left else 0.0)
        head_bl = y0 + (lk.pad_y + lk.head_cap) * u
        hx = tx
        if lk.tick:
            tw, th = lk.tick[0] * u, lk.tick[1] * u
            n = len(colors)
            for k, col in enumerate(colors):
                ya = head_bl - th + th * k / n
                pen.fill_rect((hx, ya, hx + tw, ya + th / n), col, outline=1.0 * u)
            hx += tw + 10 * u
        hx += pen.write(hx, head_bl, c.callsign, head, ink, outline=o_small)
        if c.role:
            text = c.role.upper() if lk.caps else c.role
            pen.write(hx + 14 * u, head_bl, text, role, lk.dim, outline=o_small)
        bl = head_bl + lk.head_pitch * u
        for row in self.rows:
            cx = tx
            for j, name in enumerate(row):
                vw, _ = self.cols[j]
                right = cx + vw * u
                pen.write(right, bl, c.values.get(name, "--"), value, ink, "right", outline=o_val)
                self._unit(pen, u, right, bl, self.units[name], value, small, ink, o_val, o_small)
                cx += (self.col_w[j] + lk.col_gap) * u
            bl += lk.row_pitch * u
        if self._state_row(c):
            self._state(pen, u, tx, bl, s, value, small, o_val, o_small)

    def _unit(self, pen, u, right, bl, unit, value, small, ink, o_val, o_small) -> None:
        lk = self.look
        if unit.startswith("°"):
            w = pen.write(right + 1 * u, bl, "°", value, ink, outline=o_val)
            rest = unit[1:].strip()
            if rest:
                pen.write(right + 1 * u + w + lk.unit_gap * 0.9 * u, bl, rest, small, lk.dim,
                          outline=o_small)  # fmt: skip
        else:
            pen.write(right + lk.unit_gap * u, bl, unit, small, lk.dim, outline=o_small)

    def _state(self, pen, u, tx, bl, s: CraftState, value, small, o_val, o_small) -> None:
        lk = self.look
        g = lk.unit_gap * u
        rule_y = bl + lk.rule_gap * u
        track = (255, 255, 255, 60)
        if self.score and s.aim > 0:
            col = GREEN_TEXT if s.scoring else WHITE
            name_col = GREEN_TEXT if s.scoring else lk.dim
            x = tx + pen.write(tx, bl, "AIM", small, name_col, outline=o_small) + g
            x += pen.write(x, bl, f"{s.aim:.1f}", value, col, outline=o_val) + g
            x += pen.write(x, bl, "S", small, name_col, outline=o_small)
            w = self.col_w[0] * u
            h = lk.rule * u
            pen.fill_rect((tx, rule_y, tx + w, rule_y + h), track, outline=self._rule_outline(u))
            fill = GREEN if s.scoring else WHITE
            pen.fill_rect((tx, rule_y, tx + w * min(1.0, s.aim / self.win_s), rule_y + h), fill)
            if s.won:
                pen.rect((tx - 6 * u, bl - lk.value_cap * u - 8 * u, x + 6 * u, bl + 8 * u), WHITE,
                         1.5 * u, outline=lk.small_outline * u)  # fmt: skip
        if self.hit and s.against > 0:
            hx = tx + (self.col_w[0] + lk.col_gap) * u
            col = AMBER if s.hit else WHITE
            name_col = AMBER if s.hit else lk.dim
            x = hx + pen.write(hx, bl, "HIT", small, name_col, outline=o_small) + g
            x += pen.write(x, bl, f"{s.against:.1f}", small, col, outline=o_small) + g
            pen.write(x, bl, "S", small, name_col, outline=o_small)
            w = self.col_w[1] * u
            h = lk.hit_rule * u
            ry = rule_y + (lk.rule - lk.hit_rule) * u
            pen.fill_rect((hx, ry, hx + w, ry + h), track, outline=self._rule_outline(u))
            pen.fill_rect((hx, ry, hx + w * min(1.0, s.against / self.win_s), ry + h),
                          AMBER if s.hit else WHITE)  # fmt: skip

    def _rule_outline(self, u: float) -> float:
        return 1.0 * u if self.look.plate is None else 0.0


class ChipLabel:
    """C: only the callsign in a chip of the identity colour; a frame round it
    shows the state (green scoring, amber being scored on)."""

    def __init__(self, look: ChipLook = CHIP) -> None:
        self.look = look
        self.face = Face(look.font, look.cap, tabular=True)

    def spec(self, c: Content) -> LabelSpec:
        s = self.look.chip + 8
        return LabelSpec(s, s, s / 2)

    def draw(self, pen: Pen, u, box, bar_left, start, end, c: Content) -> None:
        lk = self.look
        x0, y0, x1, y1 = (v * u for v in box)
        pen.line(tuple(np.asarray(start) * u), tuple(np.asarray(end) * u), (255, 255, 255, 230),
                 lk.leader * u, outline=1.0 * u, edge=(0, 0, 0, 120), cap="butt")  # fmt: skip
        cx0, cy0, cx1, cy1 = x0 + 4 * u, y0 + 4 * u, x1 - 4 * u, y1 - 4 * u
        pen.fill_rect((cx0, cy0, cx1, cy1), c.identity, outline=1.5 * u, edge=(0, 0, 0, 110))
        face = self.face.with_cap(lk.cap * u)
        pen.write((cx0 + cx1) / 2, (cy0 + cy1) / 2 + face.cap / 2, c.callsign, face, WHITE,
                  "center", outline=0.0)  # fmt: skip
        colors = [col for col in bar_colors(c.state, c.identity) if col != c.identity]
        for k, col in enumerate(colors):
            d = (4 + 4 * k) * u
            pen.rect((cx0 - d, cy0 - d, cx1 + d, cy1 + d), col, lk.frame * u, outline=0.0)


# --- line of sight -------------------------------------------------------------------


class Readout:
    """Range and closure on the line of sight."""

    def __init__(
        self, look: ReadoutLook, range_unit: str, speed_unit: str, range_template: str = "000",
        closure_template: str = "+000",
    ) -> None:  # fmt: skip
        self.look = look
        self.range_unit = range_unit
        self.speed_unit = speed_unit
        self.value = Face(look.value_font, look.value_cap)
        self.small = Face(look.small_font, look.small_cap)
        lk = look
        self.range_w = self.value.width(range_template)
        self.closure_w = self.value.width(closure_template)
        self.closure_small_w = self.small.width(closure_template)
        g = lk.gap
        self.part1 = self.small.width("R") + g + self.range_w + g + self.small.width(range_unit)
        self.part2 = self.small.width("VC") + g + self.closure_w + g + self.small.width(speed_unit)
        if lk.stacked:
            part2 = self.small.width("VC") + g + self.closure_small_w + g
            w = max(self.part1 - self.small.width("R") - g, part2 + self.small.width(speed_unit))
            h = lk.value_cap + 18 + lk.small_cap
        else:
            w = self.part1 + lk.group_gap + self.part2
            h = lk.value_cap
        self.size = (w + 2 * lk.pad_x, h + 2 * lk.pad_y)

    def draw(self, pen: Pen, u: float, box: Rect, rng: str, closure: str) -> None:
        lk = self.look
        x0, y0, x1, y1 = (v * u for v in box)
        value = self.value.with_cap(self.value.cap * u)
        small = self.small.with_cap(self.small.cap * u)
        ov, os_ = lk.outline * u, lk.small_outline * u
        dim = (205, 212, 220, 255) if lk.plate is not None else WHITE
        if lk.plate is not None:
            pen.plate((x0, y0, x1, y1), lk.plate)
        g = lk.gap * u
        x = x0 + lk.pad_x * u
        bl = y0 + (lk.pad_y + lk.value_cap) * u
        if not lk.stacked:
            x += pen.write(x, bl, "R", small, dim, outline=os_) + g
        pen.write(x + self.range_w * u, bl, rng, value, WHITE, "right", outline=ov)
        x += self.range_w * u + g
        x += pen.write(x, bl, self.range_unit, small, dim, outline=os_)
        if lk.stacked:
            x = x0 + lk.pad_x * u
            bl += (18 + lk.small_cap) * u
            face = small
        else:
            x += lk.group_gap * u
            face = value
        x += pen.write(x, bl, "VC", small, dim, outline=os_) + g
        cw = (self.closure_w if face is value else self.closure_small_w) * u
        pen.write(x + cw, bl, closure, face, WHITE, "right", outline=os_ if lk.stacked else ov)
        pen.write(x + cw + g, bl, self.speed_unit, small, dim, outline=os_)


def clip_segment(p0, p1, box: Rect, pad: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """The parts of segment p0-p1 outside ``box`` grown by ``pad`` (Liang-Barsky)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], p0[0] - x0), (d[0], x1 - p0[0]), (-d[1], p0[1] - y0),
                 (d[1], y1 - p0[1])):  # fmt: skip
        if abs(p) < 1e-12:
            if q < 0:
                return [(p0, p1)]
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
    if t0 >= t1:
        return [(p0, p1)]
    out = []
    if t0 > 1e-6:
        out.append((p0, p0 + d * t0))
    if t1 < 1 - 1e-6:
        out.append((p0 + d * t1, p1))
    return out


def draw_line_of_sight(pen: Pen, u: float, seg, readout_box: Rect | None, look: ReadoutLook):
    if seg is None:
        return
    a, b = np.asarray(seg[0]) * u, np.asarray(seg[1]) * u
    parts = [(a, b)]
    if readout_box is not None and look.plate is not None:
        parts = clip_segment(a, b, scale_rect(readout_box, u))
    elif readout_box is not None:
        parts = clip_segment(a, b, scale_rect(readout_box, u), pad=12 * u)
    dash = None if look.dash is None else (look.dash[0] * u, look.dash[1] * u)
    for p, q in parts:
        pen.line(tuple(p), tuple(q), WHITE, look.line * u, dash, outline=look.line_outline * u,
                 cap="butt")  # fmt: skip


def draw_designator(pen: Pen, u: float, center, radius_px: float, pad: float) -> None:
    """A plain square round the aircraft being scored on."""
    half = radius_px + pad * u
    x, y = center
    pen.rect((x - half, y - half, x + half, y + half), WHITE, DESIGNATOR_LINE * u,
             outline=DESIGNATOR_OUTLINE * u)  # fmt: skip


# --- title and clock -----------------------------------------------------------------


class TitleBlock:
    """Title and subtitle at the top left of the safe area."""

    def __init__(self, look: TextLook, text: str, subtitle: str, cap: float, sub_cap: float):
        self.look = look
        self.text = text.upper() if look.caps else text
        self.subtitle = subtitle.upper() if look.caps else subtitle
        self.face = Face(look.font, cap)
        self.sub = Face(look.sub_font, sub_cap, tracking=0.5 if look.outline else 0.0)

    @property
    def empty(self) -> bool:
        return not (self.text or self.subtitle)

    def box(self, x0: float, y0: float) -> Rect:
        """Ref px box (plate included) with its top left at the safe area's corner."""
        lk = self.look
        w = max(self.face.width(self.text), self.sub.width(self.subtitle))
        h = self.face.cap + (lk.line_gap + self.sub.cap if self.subtitle else 0.0)
        if lk.plate is not None:
            return (x0, y0, x0 + w + 2 * lk.pad_x, y0 + h + 2 * lk.pad_y)
        return (x0, y0, x0 + w, y0 + h)

    def first_baseline(self, y0: float) -> float:
        lk = self.look
        return y0 + (lk.pad_y if lk.plate is not None else 0.0) + self.face.cap

    def draw(self, pen: Pen, u: float, x0: float, y0: float) -> None:
        lk = self.look
        box = scale_rect(self.box(x0, y0), u)
        face = self.face.with_cap(self.face.cap * u)
        sub = self.sub.with_cap(self.sub.cap * u)
        x = x0 * u
        if lk.plate is not None:
            pen.plate(box, lk.plate)
            x += lk.pad_x * u
        bl = self.first_baseline(y0) * u
        if self.text:
            pen.write(x, bl, self.text, face, WHITE, outline=lk.outline * u, shadow=_shadow(lk, u))
        if self.subtitle:
            bl2 = bl + (lk.line_gap + self.sub.cap) * u
            pen.write(x, bl2, self.subtitle, sub, lk.sub_color, outline=lk.sub_outline * u,
                      shadow=_shadow(lk, u))  # fmt: skip


class Clock:
    """Flight time as mm:ss.s at the top right of the safe area."""

    def __init__(self, look: TextLook, cap: float, decimals: int) -> None:
        self.look = look
        self.face = Face(look.font, cap, tabular=True)
        self.decimals = decimals

    def text(self, t: float) -> str:
        step = 10.0**-self.decimals
        t = math.floor(max(t, 0.0) / step + 1e-6) * step
        minutes, seconds = divmod(t, 60.0)
        width = 3 + self.decimals if self.decimals else 2
        return f"{int(minutes):02d}:{seconds:0{width}.{self.decimals}f}"

    def box(self, x1: float, y0: float) -> Rect:
        lk = self.look
        w = self.face.width(self.text(0.0))
        if lk.plate is not None:
            return (x1 - w - 2 * lk.pad_x, y0, x1, y0 + self.face.cap + 2 * lk.pad_y)
        return (x1 - w, y0, x1, y0 + self.face.cap)

    def draw(self, pen: Pen, u: float, x1: float, y0: float, t: float) -> None:
        lk = self.look
        face = self.face.with_cap(self.face.cap * u)
        x = x1 * u
        bl = (y0 + self.face.cap) * u
        if lk.plate is not None:
            pen.plate(scale_rect(self.box(x1, y0), u), lk.plate)
            x -= lk.pad_x * u
            bl += lk.pad_y * u
        pen.write(x, bl, self.text(t), face, WHITE, "right", outline=lk.outline * u,
                  shadow=_shadow(lk, u))  # fmt: skip


def _shadow(look: TextLook, u: float):
    if look.shadow is None:
        return None
    from flight_replay.hud.draw import Shadow

    return Shadow(look.shadow.color, look.shadow.sigma * u)


# --- trails ----------------------------------------------------------------------------


def draw_dots_trail(pen: Pen, u: float, line_px: np.ndarray, dots_px: np.ndarray,
                    ages: np.ndarray, length: float, color: RGBA) -> None:  # fmt: skip
    """B: a faint line with one dot per second; dots shrink with age and fade
    in their last second, so none pops out of sight."""
    lk = TRAIL
    for seg in _finite_runs(line_px):
        pen.polyline(seg, (*color[:3], lk.line_alpha), lk.line * u, outline=lk.line_edge * u,
                     edge=(0, 0, 0, lk.line_edge_alpha), cap="butt")  # fmt: skip
    pen.flush()
    for p, age in zip(dots_px, ages, strict=True):
        if not np.isfinite(p).all():
            continue
        f = min(max(age / max(length, 1e-6), 0.0), 1.0)
        r = (lk.dot_radius[0] + (lk.dot_radius[1] - lk.dot_radius[0]) * f) * u
        fade = min(1.0, max(0.0, length - age))
        a = round(255 * fade)
        pen.dot(tuple(p), r, (*color[:3], a), outline=lk.dot_edge * u,
                edge=(0, 0, 0, round(170 * fade)))  # fmt: skip


def draw_line_trail(pen: Pen, u: float, line_px: np.ndarray, color: RGBA, chunks: int = 24):
    """A: a line whose colour and dark edge fade from now to the oldest point."""
    lk = TRAIL
    n = len(line_px)
    if n < 2:
        return
    bounds = np.linspace(0, n - 1, chunks + 1).round().astype(int)
    for k in range(chunks):
        i0, i1 = bounds[k], bounds[k + 1]
        if i1 <= i0:
            continue
        alpha = (k + 0.5) / chunks
        for seg in _finite_runs(line_px[i0 : i1 + 1]):
            pen.polyline(seg, (*color[:3], round(255 * alpha)), lk.outlined_line * u,
                         outline=lk.outlined_edge * u, edge=(0, 0, 0, round(140 * alpha)),
                         cap="butt")  # fmt: skip


def draw_ribbon_trail(pen: Pen, u: float, line_px: np.ndarray, color: RGBA, chunks: int = 30):
    """C: a band, ``ribbon`` wide now and 0 at its oldest end, fading with it."""
    import skia

    for seg in _finite_runs(line_px):
        n = len(seg)
        if n < 3:
            continue
        d = np.gradient(seg, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], -1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        half = 0.5 * TRAIL.ribbon * u * np.linspace(0, 1, n)
        left, right = seg + nrm * half[:, None], seg - nrm * half[:, None]
        bounds = np.linspace(0, n - 1, chunks + 1).round().astype(int)
        for j in range(chunks):
            i0, i1 = bounds[j], min(bounds[j + 1] + 1, n - 1)
            path = skia.Path()
            path.moveTo(*left[i0])
            for p in left[i0 + 1 : i1 + 1]:
                path.lineTo(*p)
            for p in right[i0 : i1 + 1][::-1]:
                path.lineTo(*p)
            path.close()
            a = round(235 * ((j + 0.5) / chunks) ** 0.8)
            pen.solid(path, (*color[:3], a))


def _finite_runs(points: np.ndarray) -> list[np.ndarray]:
    ok = np.isfinite(points).all(axis=1)
    out, start = [], None
    for i, good in enumerate(ok):
        if good and start is None:
            start = i
        if (not good or i == len(ok) - 1) and start is not None:
            end = i + 1 if good else i
            if end - start >= 2:
                out.append(points[start:end])
            start = None
    return out

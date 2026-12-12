"""Where labels and the line-of-sight readout go, planned over the whole flight.

Placement follows the ATC data-block conventions: a label sits at one of a
few rest positions around its aircraft (``ANGLES`` x leader lengths); its
leader runs from the aircraft to the nearest point of the box's border
(``leader``), so it never crosses its own box, and starts on the border of
a designator square round the aircraft when one is drawn. The readout sits
on the line of sight or beside it. Each position has a cost (``label_costs``,
``readout_costs``): overlapping any aircraft's exclusion circle or drawn
shape, the other label, a leader, the line of sight, the title or clock, a
designator square, or leaving the safe area costs a lot; long leaders,
labels ahead of their aircraft's motion or towards the other aircraft cost a
little.

Rendering is offline, so instead of a causal rule ("move once another place
has been better for 0.5 s") the whole flight is planned in one pass before
drawing (``plan``): on a grid of ``STEP_S`` the cheapest sequence of places
is found by dynamic programming (Viterbi), where each move costs
``SWITCH_COST``; then no place is kept for less than ``dwell`` (a shorter
stay is given to the cheaper neighbour). The plan knows what comes, so a
label starts moving ``ease`` seconds before its old place becomes bad and
arrives in time, instead of sitting over an aircraft for half a second
first. A move is eased (smootherstep) around the aircraft: the leader's
angle and length change, so the label never passes over its aircraft. At a
camera cut every element may change place at once, without easing.

The labels are planned one after another (each knowing where the earlier
ones are, as drawn: on their way between places too), then the readout,
then everything once more, knowing it all. Then every move is checked at
``CHECK_SUBSTEPS`` points between the grid's steps against everything else
as it is drawn there (``moving_faults``); a move that passes over another
element, a designator square or an aircraft, or leaves the safe area, is
made dearer and that element planned again (``REPAIR_ROUNDS``).

Whatever is still left (an aircraft that leaves the frame between two
steps, a frame with no free place at all) is settled at drawing time
(``settle``): every box is moved the least distance that puts it inside the
safe area, off the title and clock and off every other box.

An aircraft whose reference point is outside the frame (but in front of the
camera) keeps its label at the frame's edge, its leader pointing to where
the aircraft left (``offscreen = "edge"``), or loses it (``"hide"``).

All of it works on arrays over the planning grid (``Geometry``), so a plan
of a whole file takes a fraction of a second. Everything depends on the time
only, so a single frame equals the clip's. Coordinates here are reference
pixels (a frame 1080 high).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from flight_replay.scene.screen import OnScreen

ANGLES = (0.0, 30.0, 60.0, 120.0, 150.0, 180.0, 210.0, 240.0, 300.0, 330.0)  # deg, y up
STEP_S = 0.1
SWITCH_COST = 150.0
TURN_COST = 450.0  # more per 180 degrees a label turns round its aircraft
PATH_COST = 0.5  # with a speed limit: more per ref px a label's box travels moving
TURN_EASE_DEG = 30.0  # a label turning further than this eases for longer
READOUT_EASE_ALONG = 0.12  # a readout moving further along the line eases longer
SIDE_EASE = 4.0  # a box changing sides fully eases this many times longer
READOUT_ALONG = (0.0, -0.18, 0.18, -0.33, 0.33)  # share of the line's length from its middle
READOUT_EXTRA = 60.0  # second step off the line, ref px
CHECK_SUBSTEPS = 4  # moves are checked this many times per planning step
REPAIR_ROUNDS = 10  # most times a faulty move is made dearer and the element planned again
REPAIR_COST = 10000.0  # added to a move found passing over something
SETTLE_GAP = 4.0
HARD = 10000.0  # any covering of something that must stay clear, on top of its size
COVER_COST = 200.0  # per silhouette point of an aircraft under a box
SQUARE_COST = 3.0  # per px² of a box over a designator square

Rect = tuple[float, float, float, float]


def unit_vector(angle_deg) -> np.ndarray:
    """Screen direction (x right, y down) of an angle counted anticlockwise from +x."""
    a = np.radians(angle_deg)
    return np.stack([np.cos(a), -np.sin(a)], axis=-1)


def smootherstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (s * 6 - 15) + 10)


def cruise(x, r):
    """Share of a move done at share ``x`` of its time when its speed rises
    smoothly (along a smoothstep) over the first share ``r`` of the time,
    stays steady and falls again over the last ``r`` (``r`` at most 0.5:
    then it never cruises). The speed's peak is ``1 / (1 - r)`` times the
    mean; speed and acceleration never jump."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    r = np.clip(np.asarray(r, float), 1e-6, 0.5)
    peak = 1.0 / (1.0 - r)

    def ramp(y):  # how far the ramp has gone at share y of it, times r
        y = np.clip(y, 0.0, 1.0)
        return r * (y**3 - y**4 / 2)

    middle = peak * (r / 2 + (x - r))
    return np.where(x < r, peak * ramp(x / r),
                    np.where(x > 1 - r, 1 - peak * ramp((1 - x) / r), middle))  # fmt: skip


@dataclass(frozen=True)
class LabelSpec:
    """A label's box: size and the height on its near side it hangs from
    (``anchor_y`` from the top), reference px."""

    width: float
    height: float
    anchor_y: float


def box_side(angle):
    """0: the box hangs right of the leader's end; 1: left of it."""
    return np.clip((0.6 - np.cos(np.radians(angle))) / 1.2, 0.0, 1.0)


def label_box(
    xy: np.ndarray, reach: float, angle: float, length: float, spec: LabelSpec, gap: float,
    points: np.ndarray | None = None, square=None,
) -> tuple[Rect, np.ndarray, np.ndarray]:  # fmt: skip
    """Box, leader start and leader end of a label at ``angle`` and ``length``.

    The box hangs from a point ``length`` beyond ``reach`` + ``gap`` from
    ``xy`` (``reach``: how far the drawn aircraft extends that way), at its
    ``anchor_y``: to the right of that point when the direction points
    right and to the left when it points left, sliding smoothly between
    the two over a wide band of angles round the vertical, so an eased move
    never jumps. The leader is ``leader``'s, from ``xy`` to the box's
    nearest point (``points``: the aircraft's silhouette, ``square``: a
    designator square round it).
    """
    u = unit_vector(angle)
    hang = xy + u * (reach + gap + length)
    side = float(box_side(angle))
    x0 = hang[0] - side * spec.width
    y0 = hang[1] - spec.anchor_y
    box = (x0, y0, x0 + spec.width, y0 + spec.height)
    pts = np.zeros((0, 2)) if points is None else points
    start, end = leader(xy, pts, np.array(box), gap, square)
    return box, start, end


def leader(
    anchor: np.ndarray, points: np.ndarray, box: np.ndarray, gap: float, square=None
) -> tuple[np.ndarray, np.ndarray]:
    """Where a label's leader starts and ends (broadcast: ``anchor`` (..., 2),
    silhouette ``points`` (..., N, 2) with NaN for none, ``box`` (..., 4),
    ``square`` (..., 4) or None, NaN for none).

    It ends at the point of the box's border nearest to ``anchor`` (the
    aircraft's reference point, or the frame's edge for one outside it), so
    it never runs over its own box: the segment from a point to the nearest
    point of a rectangle meets the rectangle only there. It lies on the
    line from ``anchor`` to that point and starts ``gap`` beyond the drawn
    aircraft that way, or on the border of a designator ``square`` round
    the aircraft, whichever is further out; never past its end (a box
    against the aircraft has no leader).
    """
    anchor = np.asarray(anchor, float)
    box = np.asarray(box, float)
    end = np.stack([np.clip(anchor[..., 0], box[..., 0], box[..., 2]),
                    np.clip(anchor[..., 1], box[..., 1], box[..., 3])], axis=-1)  # fmt: skip
    v = end - anchor
    dist = np.linalg.norm(v, axis=-1)
    ok = dist > 1e-9
    d = np.where(ok[..., None], v / np.where(ok, dist, 1.0)[..., None], 0.0)
    points = np.asarray(points, float)
    if points.shape[-2]:
        along = ((points - anchor[..., None, :]) * d[..., None, :]).sum(axis=-1)
        along = np.where(np.isnan(along), -np.inf, along).max(axis=-1)
        r = np.maximum(along, 0.0)
    else:
        r = np.zeros(dist.shape)
    s = r + gap
    if square is not None:
        sq = np.asarray(square, float)
        inside = (
            (sq[..., 0] < anchor[..., 0]) & (anchor[..., 0] < sq[..., 2])
            & (sq[..., 1] < anchor[..., 1]) & (anchor[..., 1] < sq[..., 3])
        )  # fmt: skip
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d[..., 0] > 0, (sq[..., 2] - anchor[..., 0]) / d[..., 0],
                          np.where(d[..., 0] < 0, (sq[..., 0] - anchor[..., 0]) / d[..., 0],
                                   np.inf))  # fmt: skip
            ty = np.where(d[..., 1] > 0, (sq[..., 3] - anchor[..., 1]) / d[..., 1],
                          np.where(d[..., 1] < 0, (sq[..., 1] - anchor[..., 1]) / d[..., 1],
                                   np.inf))  # fmt: skip
        s = np.where(inside, np.maximum(s, np.minimum(tx, ty)), s)
    s = np.minimum(s, dist)
    start = anchor + d * s[..., None]
    return start, end


def own_square(xy: np.ndarray, squares) -> np.ndarray | None:
    """The designator square drawn round an aircraft at ``xy``, if any."""
    for q in squares:
        q = np.asarray(q, float)
        if np.hypot((q[0] + q[2]) / 2 - xy[0], (q[1] + q[3]) / 2 - xy[1]) < 0.5:
            return q
    return None


def reach(points: np.ndarray, origin: np.ndarray, u: np.ndarray) -> float:
    """How far ``points`` (N, 2) reach from ``origin`` along the unit
    direction ``u``, at least 0."""
    if not len(points):
        return 0.0
    return max(0.0, float(((points - origin) @ np.asarray(u, float)).max()))


def los_segment(a: OnScreen, b: OnScreen, gap: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The line of sight between two aircraft, starting ``gap`` outside each
    drawn aircraft; None when they are too close for it."""
    d = b.xy - a.xy
    n = float(np.linalg.norm(d))
    if not (n > 0 and a.visible and b.visible):
        return None
    u = d / n
    r0 = a.support(u) + gap
    r1 = b.support(-u) + gap
    if r0 + r1 > n - 4:
        return None
    return a.xy + u * r0, b.xy - u * r1


def clip_line(a, b, rect: Rect) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of segment a-b inside ``rect`` (Liang-Barsky), or None."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] - rect[0]), (d[0], rect[2] - a[0]), (-d[1], a[1] - rect[1]),
                 (d[1], rect[3] - a[1])):  # fmt: skip
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
    if not t0 < t1:
        return None
    return a + d * t0, a + d * t1


def edge_anchor(xy: np.ndarray, frame: Rect) -> np.ndarray:
    """Where a label's leader starts from: the aircraft's reference point,
    or, for one outside the frame, the nearest point of the frame."""
    return np.array([min(max(xy[0], frame[0]), frame[2]), min(max(xy[1], frame[1]), frame[3])])


READOUT_LEVELS = (0.0, 1.0, -1.0, 2.0, -2.0)


def readout_box(
    a: np.ndarray, b: np.ndarray, along: float, level: float, size: tuple[float, float]
) -> Rect:
    """The readout's box, centred ``along`` the line (share of its length from
    its middle) and ``level`` steps beside it: 0 on the line, 1 just clear of
    it, 2 a further step out; negative to the other side (seen from a to b,
    positive is to the left). Steps in between are in proportion, so an
    eased move is smooth."""
    box = readout_boxes(np.asarray(a, float)[None], np.asarray(b, float)[None],
                        np.array([[along, level]]), size)[0, 0]  # fmt: skip
    return tuple(float(v) for v in box)


def readout_boxes(a: np.ndarray, b: np.ndarray, params: np.ndarray, size) -> np.ndarray:
    """``readout_box`` for lines a-b (T, 2) and parameters (K, 2): (T, K, 4)."""
    d = b - a
    n = np.linalg.norm(d, axis=-1)
    safe_n = np.where(n > 0, n, 1.0)
    u = np.where((n > 0)[:, None], d / safe_n[:, None], np.array([1.0, 0.0]))
    normal = np.stack([u[:, 1], -u[:, 0]], axis=-1)
    w, h = size
    clear = 0.5 * (np.abs(normal[:, 0]) * w + np.abs(normal[:, 1]) * h) + 16  # (T,)
    along, level = params[:, 0], params[:, 1]
    mag = np.abs(level)
    off = np.where(mag[None] <= 1, mag[None] * clear[:, None],
                   clear[:, None] + (mag[None] - 1) * READOUT_EXTRA)  # fmt: skip
    off = np.copysign(off, level[None])
    c = ((a + b) / 2)[:, None] + u[:, None] * (along[None] * n[:, None])[..., None]
    c = c + normal[:, None] * off[..., None]
    return np.stack([c[..., 0] - w / 2, c[..., 1] - h / 2, c[..., 0] + w / 2, c[..., 1] + h / 2],
                    axis=-1)  # fmt: skip


READOUT_PARAMS = np.array([(al, lv) for al in READOUT_ALONG for lv in READOUT_LEVELS])


# --- geometry, vectorised over candidates (and over time) ------------------------------


def _grow(r, pad):
    r = np.asarray(r, dtype=np.float64)
    return np.concatenate([r[..., :2] - pad, r[..., 2:] + pad], axis=-1)


def rect_overlap_area(a: np.ndarray, b: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """Overlap area of boxes a (..., 4) and b (..., 4), b grown by ``pad``;
    0 where either is NaN."""
    a = np.asarray(a, dtype=np.float64)
    b = _grow(b, pad)
    w = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
    h = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
    return np.nan_to_num(np.maximum(w, 0) * np.maximum(h, 0))


def circle_depth(c: np.ndarray, r, boxes: np.ndarray) -> np.ndarray:
    """How far circles (centre c (..., 2), radius r (...)) reach into boxes
    (..., K, 4), px (0 = clear or no circle)."""
    c = np.asarray(c, float)[..., None, :]
    r = np.asarray(r, float)[..., None]
    nx = np.clip(c[..., 0], boxes[..., 0], boxes[..., 2])
    ny = np.clip(c[..., 1], boxes[..., 1], boxes[..., 3])
    d = np.hypot(nx - c[..., 0], ny - c[..., 1])
    inside = (
        (boxes[..., 0] <= c[..., 0])
        & (c[..., 0] <= boxes[..., 2])
        & (boxes[..., 1] <= c[..., 1])
        & (c[..., 1] <= boxes[..., 3])
    )
    return np.nan_to_num(np.where(inside, r + d, np.maximum(r - d, 0.0)))


def points_in(points: np.ndarray, boxes: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """How many of ``points`` ((N, 2), or (T, N, 2) with NaN for none) lie in
    each box ((K, 4), or (T, K, 4))."""
    points = np.asarray(points, float)
    boxes = np.asarray(boxes, float)
    if points.shape[-2] == 0:
        return np.zeros(boxes.shape[:-1])
    b = _grow(boxes, pad)[..., None, :]  # (..., K, 1, 4)
    x, y = points[..., None, :, 0], points[..., None, :, 1]  # (..., 1, N)
    inside = (x > b[..., 0]) & (x < b[..., 2]) & (y > b[..., 1]) & (y < b[..., 3])
    return inside.sum(axis=-1).astype(np.float64)


def segment_in_boxes(p0, p1, boxes, pad: float = 0.0):
    """Length of segments p0-p1 inside boxes, broadcast together ((..., 2)
    and (..., 4)); 0 where anything is NaN."""
    n = 24
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    s = np.linspace(0.0, 1.0, n)
    pts = p0[..., None, :] + (p1 - p0)[..., None, :] * s[:, None]  # (..., n, 2)
    b = _grow(np.asarray(boxes, float), pad)[..., None, :]
    inside = (
        (pts[..., 0] > b[..., 0]) & (pts[..., 0] < b[..., 2]) & (pts[..., 1] > b[..., 1])
        & (pts[..., 1] < b[..., 3])
    )  # fmt: skip
    return np.nan_to_num(inside.mean(axis=-1) * np.linalg.norm(p1 - p0, axis=-1))


def segments_cross(a0, a1, b0, b1) -> np.ndarray:
    """Whether segments a cross segments b (broadcast together)."""

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    a0, a1, b0, b1 = (np.asarray(v, float) for v in (a0, a1, b0, b1))
    d1, d2 = orient(b0, b1, a0), orient(b0, b1, a1)
    d3, d4 = orient(a0, a1, b0), orient(a0, a1, b1)
    return (d1 * d2 < 0) & (d3 * d4 < 0)


def outside(boxes: np.ndarray, safe: Rect) -> np.ndarray:
    """How far boxes (..., 4) reach out of the safe area, px summed over the sides."""
    x0, y0, x1, y1 = safe
    return np.nan_to_num(
        np.maximum(0, x0 - boxes[..., 0]) + np.maximum(0, boxes[..., 2] - x1)
        + np.maximum(0, y0 - boxes[..., 1]) + np.maximum(0, boxes[..., 3] - y1)
    )  # fmt: skip


def exclusion_radius(size):
    """Around each aircraft no label may come: its drawn size plus a margin,
    at least 60 px."""
    return np.maximum(60.0, 0.5 * np.asarray(size, float) + 18.0)


def support(points: np.ndarray, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """How far points (T, N, 2) (NaN: none) reach from ``origin`` (T, 2)
    along directions (K, 2): (T, K), at least 0."""
    d = np.einsum("tnj,kj->tkn", points - origin[:, None, :], dirs)
    d = np.where(np.isnan(d), -np.inf, d)
    if d.shape[-1] == 0:
        return np.zeros(d.shape[:2])
    return np.maximum(d.max(axis=-1), 0.0)


# --- the flight as placement sees it ----------------------------------------------------


@dataclass
class Geometry:
    """Everything placement looks at, on the planning grid (reference px).

    A aircraft, T steps. Arrays are NaN where there is nothing: an aircraft
    not drawn (behind the camera, no data), a step with no line of sight,
    no readout, no label.
    """

    times: np.ndarray  # (T,)
    free: np.ndarray  # (T,) bool: a camera cut at this step
    xy: np.ndarray  # (A, T, 2) each aircraft's reference point
    points: np.ndarray  # (A, T, N, 2) its silhouette points
    size: np.ndarray  # (A, T) diagonal of its drawn bounding box
    velocity: np.ndarray  # (A, T, 2) screen motion, px/s
    anchors: np.ndarray  # (A, T, 2) where its label's leader starts from
    specs: dict[int, np.ndarray]  # label of aircraft i: (T, 3) width, height, anchor_y
    los: np.ndarray  # (T, 2, 2) the drawn line of sight
    readout_line: np.ndarray  # (T, 2, 2) the line the readout sits on
    readout_size: tuple[float, float] | None
    pair: tuple[int, int] | None
    keepouts: np.ndarray  # (R, 4) title and clock, grown by their margin
    safe: Rect
    designators: np.ndarray  # (T, D, 4) designator squares
    avoid: np.ndarray  # (T, M, 2) recent trail points
    lengths: Sequence[float] = (70.0, 110.0, 150.0)
    gap: float = 8.0

    def shown(self, i: int) -> np.ndarray:
        return np.isfinite(self.specs[i][:, 0])

    def bbox(self, j: int) -> np.ndarray:
        """(T, 4) bounding box of aircraft j's silhouette."""
        p = self.points[j]
        if p.shape[1] == 0:
            return np.full((len(self.times), 4), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # steps without the aircraft
            lo, hi = np.nanmin(p, axis=1), np.nanmax(p, axis=1)
        return np.concatenate([lo, hi], axis=-1)

    def square(self, i: int) -> np.ndarray:
        """(T, 4) the designator square round aircraft i (NaN: none)."""
        out = np.full((len(self.times), 4), np.nan)
        q = self.designators
        centre = (q[..., :2] + q[..., 2:]) / 2  # (T, D, 2)
        with np.errstate(invalid="ignore"):
            near = np.hypot(*np.moveaxis(centre - self.xy[i][:, None], -1, 0)) < 0.5
        for k in range(q.shape[1]):
            out = np.where(near[:, k, None], q[:, k], out)
        return out

    def arrays(self) -> list[np.ndarray]:
        """Every number planning reads, for a key of the plan."""
        out = [self.times, self.free.astype(np.float64), self.xy, self.points, self.velocity,
               self.anchors, self.los, self.readout_line, self.keepouts, np.array(self.safe),
               self.designators, self.avoid, np.array(self.lengths, float),
               np.array([self.gap]), np.array(self.readout_size or (0.0, 0.0)),
               np.array(self.pair or (-1, -1), float)]  # fmt: skip
        out += [self.specs[i] for i in sorted(self.specs)]
        return out


@dataclass
class Candidates:
    params: np.ndarray  # (K, 2): angle, length
    boxes: np.ndarray  # (T, K, 4)
    starts: np.ndarray  # (T, K, 2)
    ends: np.ndarray  # (T, K, 2)


def label_params(angles: Sequence[float], lengths: Sequence[float]) -> np.ndarray:
    return np.array([(a, ln) for a in angles for ln in lengths], dtype=np.float64).reshape(-1, 2)


def label_candidates(g: Geometry, i: int, angles: Sequence[float] = ANGLES) -> Candidates:
    params = label_params(angles, g.lengths)
    u = unit_vector(params[:, 0])  # (K, 2)
    anchor = g.anchors[i]  # (T, 2)
    r = support(g.points[i], anchor, u)  # (T, K)
    hang = anchor[:, None] + u[None] * (r + g.gap + params[None, :, 1])[..., None]
    spec = g.specs[i]
    side = box_side(params[:, 0])[None]
    x0 = hang[..., 0] - side * spec[:, 0:1]
    y0 = hang[..., 1] - spec[:, 2:3]
    boxes = np.stack([x0, y0, x0 + spec[:, 0:1], y0 + spec[:, 1:2]], axis=-1)
    starts, ends = leader(anchor[:, None], g.points[i][:, None], boxes, g.gap,
                          g.square(i)[:, None])  # fmt: skip
    return Candidates(params, boxes, starts, ends)


Placed = tuple[np.ndarray, np.ndarray, np.ndarray]  # box (T, 4), leader start, end (T, 2)


def label_costs(
    g: Geometry, i: int, c: Candidates, others: Sequence[Placed] = (),
    readout: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """Cost (T, K) of each candidate place of label ``i``. ``others`` are the
    other labels as placed; ``readout`` its box (T, 4)."""
    return label_clash(g, i, c, others, readout) + _label_taste(g, i, c)


def label_clash(
    g: Geometry, i: int, c: Candidates, others: Sequence[Placed] = (),
    readout: np.ndarray | None = None, fixed: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """The part of the cost that marks a place as covering something: an
    aircraft, the line of sight, another label or the readout, the title or
    clock, a designator square, the safe area's edge. Also checked along the
    way when a label moves (``sweep_costs``). ``fixed``: ``fixed_clash``,
    when already worked out."""
    cost = fixed_clash(g, i, c) if fixed is None else fixed.copy()
    boxes = c.boxes
    for box, s, e in others:
        cost += 0.6 * rect_overlap_area(boxes, box[:, None], pad=24)
        cost += HARD * (rect_overlap_area(boxes, box[:, None]) > 0)
        cost += 500 * np.nan_to_num(segments_cross(c.starts, c.ends, s[:, None], e[:, None]))
        cost += 30 * segment_in_boxes(c.starts, c.ends, box[:, None], pad=8)
        cost += 30 * segment_in_boxes(s[:, None], e[:, None], boxes, pad=8)
    if readout is not None:
        cost += 0.6 * rect_overlap_area(boxes, readout[:, None], pad=24)
        cost += HARD * (rect_overlap_area(boxes, readout[:, None]) > 0)
        cost += 30 * segment_in_boxes(c.starts, c.ends, readout[:, None], pad=8)
    return cost


def fixed_clash(g: Geometry, i: int, c: Candidates) -> np.ndarray:
    """The part of ``label_clash`` that does not depend on the other labels
    and the readout."""
    boxes = c.boxes
    cost = np.zeros(boxes.shape[:2])
    for j in range(len(g.xy)):
        cost += 40 * circle_depth(g.xy[j], exclusion_radius(g.size[j]), boxes)
        cost += COVER_COST * points_in(g.points[j], boxes, pad=10)
        if j != i:
            cost += 6 * segment_in_boxes(c.starts, c.ends, g.bbox(j)[:, None], pad=12)
    cost += 30 * segment_in_boxes(g.los[:, None, 0], g.los[:, None, 1], boxes, pad=14)
    cost += 200 * outside(boxes, g.safe)
    for r in g.keepouts:
        cost += 0.6 * rect_overlap_area(boxes, r)
    for k in range(g.designators.shape[1]):
        cost += SQUARE_COST * rect_overlap_area(boxes, g.designators[:, None, k], pad=8)
    return cost + HARD * hard_faults(g, boxes)


def hard_faults(g: Geometry, boxes: np.ndarray) -> np.ndarray:
    """(T, K) whether boxes (T, K, 4) leave the safe area or cover the title
    or clock, a designator square or an aircraft."""
    bad = outside(boxes, g.safe) > 0.5
    for r in g.keepouts:
        bad |= rect_overlap_area(boxes, r) > 0
    for k in range(g.designators.shape[1]):
        bad |= rect_overlap_area(boxes, g.designators[:, None, k]) > 0
    for j in range(len(g.xy)):
        bad |= points_in(g.points[j], boxes) > 0
    return bad


def _label_taste(g: Geometry, i: int, c: Candidates) -> np.ndarray:
    """Preferences: well clear of the title and clock, off the recent trail,
    short leaders, behind the motion, away from (and square to) the opponent."""
    boxes = c.boxes
    cost = np.zeros(boxes.shape[:2])
    for r in g.keepouts:
        cost += 0.05 * rect_overlap_area(boxes, r, pad=24)
    cost += 2 * points_in(g.avoid, boxes)
    # how far the box hangs out (``length``); what its leader crosses is costed as drawn
    cost += 0.8 * c.params[None, :, 1]
    u = unit_vector(c.params[:, 0])  # (K, 2)
    v = g.velocity[i]
    speed = np.linalg.norm(v, axis=-1)
    moving = np.nan_to_num(speed) > 1e-6
    vdir = np.where(moving[:, None], v / np.where(moving, speed, 1.0)[:, None], 0.0)
    cost += 60 * (vdir @ u.T)  # trail behind the motion
    if g.pair is not None and i in g.pair:
        o = g.pair[1] if g.pair[0] == i else g.pair[0]
        d = g.xy[o] - g.xy[i]
        n = np.linalg.norm(d, axis=-1)
        ok = np.isfinite(n) & (np.nan_to_num(n) > 0)
        dn = np.where(ok[:, None], d / np.where(ok, n, 1.0)[:, None], 0.0)
        cost += 50 * (dn @ u.T)  # away from the other aircraft
        close = ok & (np.nan_to_num(n, nan=np.inf) < 150 + 0.5 * (g.size[i] + g.size[o]))
        perp = np.stack([-dn[:, 1], dn[:, 0]], axis=-1)
        cost += np.where(close[:, None], 120 * (1 - np.abs(perp @ u.T)), 0.0)  # square to it
    return cost


SWEEP_ANGLES = tuple(float(a) for a in range(0, 360, 15))


def _arcs() -> np.ndarray:
    """For each pair of ``ANGLES``, which ``SWEEP_ANGLES`` a label passes
    turning the short way from one to the other (ends included): (A, A, F)."""
    out = np.zeros((len(ANGLES), len(ANGLES), len(SWEEP_ANGLES)), bool)
    sweep = np.array(SWEEP_ANGLES)
    for p, a in enumerate(ANGLES):
        for q, b in enumerate(ANGLES):
            turn = (b - a + 180.0) % 360.0 - 180.0
            rel = (sweep - a) % 360.0 if turn >= 0 else (a - sweep) % 360.0
            out[p, q] = rel <= abs(turn) + 1e-9
    return out


ARCS = _arcs()


def sweep_costs(
    g: Geometry, i: int, others=(), readout=None, fine: Candidates | None = None,
    fixed: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """(T, K, K): the worst clash a label meets moving from one candidate
    place to another at each step, turning the short way round its aircraft
    at the longer of the two leader lengths. ``fine`` and ``fixed``: the
    candidates at ``SWEEP_ANGLES`` and their ``fixed_clash``, when known."""
    lengths = list(g.lengths)
    fine = fine if fine is not None else label_candidates(g, i, SWEEP_ANGLES)
    t_n = len(g.times)
    clash = label_clash(g, i, fine, others, readout, fixed)
    clash = clash.reshape(t_n, len(SWEEP_ANGLES), len(lengths))
    # worst over each arc, per length: (T, A, A, L)
    worst = np.where(ARCS[None, ..., None], clash[:, None, None], -np.inf).max(axis=3)
    k = len(ANGLES) * len(lengths)
    ang = np.repeat(np.arange(len(ANGLES)), len(lengths))
    ln = np.tile(np.arange(len(lengths)), len(ANGLES))
    longer = np.maximum(ln[:, None], ln[None, :])
    out = worst[:, ang[:, None], ang[None, :], longer]
    out[:, np.arange(k), np.arange(k)] = 0.0
    return out


def path_lengths(g: Geometry, fine: Candidates) -> np.ndarray:
    """(T, K, K): how far (ref px) a label's box goes moving from one
    candidate place to another at each step, turning the short way round its
    aircraft at the longer of the two leader lengths (along ``fine``, the
    candidates at ``SWEEP_ANGLES``), then out or in to the new length."""
    lengths = list(g.lengths)
    t_n, f_n, l_n = len(g.times), len(SWEEP_ANGLES), len(lengths)
    corner = fine.boxes[..., :2].reshape(t_n, f_n, l_n, 2)
    seg = np.linalg.norm(np.roll(corner, -1, axis=1) - corner, axis=-1)  # f to f + 1: (T, F, L)
    seg = np.nan_to_num(seg)
    both = ARCS & np.roll(ARCS, -1, axis=2)  # (A, A, F): the arc goes from f to f + 1
    arc = np.einsum("tfl,pqf->tpql", seg, both.astype(float))  # (T, A, A, L)
    k = len(ANGLES) * l_n
    ang = np.repeat(np.arange(len(ANGLES)), l_n)
    ln = np.tile(np.arange(l_n), len(ANGLES))
    longer = np.maximum(ln[:, None], ln[None, :])
    out = arc[:, ang[:, None], ang[None, :], longer]  # (T, K, K)
    at = np.array([SWEEP_ANGLES.index(a) for a in ANGLES])[ang]  # each candidate's sweep angle
    step = corner[:, at[None, :], ln[:, None]] - corner[:, at[None, :], ln[None, :]]
    radial = np.nan_to_num(np.linalg.norm(step, axis=-1))
    out = out + radial  # (T, from, to): out or in at the new angle
    out[:, np.arange(k), np.arange(k)] = 0.0
    return out


def readout_candidates(g: Geometry) -> np.ndarray:
    """(T, K, 4) boxes along ``READOUT_PARAMS`` (NaN where there is no readout)."""
    line = g.readout_line
    return readout_boxes(line[:, 0], line[:, 1], READOUT_PARAMS, g.readout_size)


def readout_costs(g: Geometry, boxes: np.ndarray, labels: Sequence[Placed] = ()) -> np.ndarray:
    line = g.readout_line
    centre = (line[:, 0] + line[:, 1]) / 2
    cx, cy = (boxes[..., 0] + boxes[..., 2]) / 2, (boxes[..., 1] + boxes[..., 3]) / 2
    cost = 0.6 * np.nan_to_num(np.hypot(cx - centre[:, None, 0], cy - centre[:, None, 1]))
    for j in range(len(g.xy)):
        cost += COVER_COST * points_in(g.points[j], boxes, pad=12)
        cost += 40 * circle_depth(g.xy[j], 0.5 * g.size[j] + 10, boxes)
    for r in g.keepouts:
        cost += 0.05 * rect_overlap_area(boxes, r, pad=24)
        cost += 0.6 * rect_overlap_area(boxes, r)
    for k in range(g.designators.shape[1]):
        cost += SQUARE_COST * rect_overlap_area(boxes, g.designators[:, None, k], pad=8)
    cost += 200 * outside(boxes, g.safe)
    cost += HARD * hard_faults(g, boxes)
    for box, s, e in labels:
        cost += 0.6 * rect_overlap_area(boxes, box[:, None], pad=40)
        cost += HARD * (rect_overlap_area(boxes, box[:, None]) > 0)
        cost += 30 * segment_in_boxes(s[:, None], e[:, None], boxes, pad=8)
    return cost


# --- over time --------------------------------------------------------------------


def viterbi(
    costs: np.ndarray,
    switch: float,
    free: np.ndarray,
    distance: np.ndarray | None = None,
    sweep: np.ndarray | None = None,
) -> np.ndarray:
    """Cheapest sequence of states for per-step costs (T, K); changing state
    costs ``switch`` plus ``distance[from, to]`` plus ``sweep[t, from, to]``
    (what the move passes over), except at steps marked ``free`` (camera
    cuts, where nothing moves: the picture changes at once)."""
    t_n, k = costs.shape
    value = costs[0].copy()
    back = np.zeros((t_n, k), dtype=np.int64)
    idx = np.arange(k)
    move_cost = switch + (np.zeros((k, k)) if distance is None else distance)
    np.fill_diagonal(move_cost, 0.0)
    free_step = np.zeros((k, k))  # a cut: any state may follow any other at no cost
    for t in range(1, t_n):
        step = free_step if free[t] else move_cost + (0.0 if sweep is None else sweep[t])
        total = value[:, None] + step  # (from, to)
        back[t] = np.argmin(total, axis=0)
        value = total[back[t], idx] + costs[t]
    path = np.zeros(t_n, dtype=np.int64)
    path[-1] = int(np.argmin(value))
    for t in range(t_n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def enforce_dwell(
    path: np.ndarray, costs: np.ndarray, times: np.ndarray, dwell: float, free: np.ndarray,
    move: Callable[[int, int, int], float] | None = None, after_cut: bool = False,
) -> np.ndarray:  # fmt: skip
    """Give every stay shorter than ``dwell`` (not at the ends of the flight,
    not ended by a cut, and not where both neighbours would cover something)
    to the cheaper of its neighbours. With ``move`` (how long the move from
    one state to another due at a step takes), a stay must also leave room
    for the move out of it: ``dwell`` + move, so an element rests at least
    ``dwell`` between arriving and setting off again. ``after_cut``: a
    stay that begins at a cut is held to that too (else it is left alone)."""
    path = path.copy()
    for _ in range(len(path)):
        runs = _runs(path)
        changed = False
        for n, (s, e) in enumerate(runs):
            if n == 0 or n == len(runs) - 1:
                continue
            if (free[s] and not after_cut) or (e < len(path) and free[e]):
                continue
            need = dwell + (move(int(path[s]), int(path[e]), e) if move is not None else 0.0)
            if times[e] - times[s] >= need - 1e-9:
                continue
            before, after = path[s - 1], path[e]
            c_before = costs[s:e, before].sum()
            c_after = costs[s:e, after].sum()
            if min(c_before, c_after) - costs[s:e, path[s]].sum() >= HARD / 2:
                continue  # either neighbour would cover something: the short stay is kept
            path[s:e] = before if c_before <= c_after else after
            changed = True
            break
        if not changed:
            break
    return path


def _runs(path: np.ndarray) -> list[tuple[int, int]]:
    edges = np.nonzero(np.diff(path))[0] + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(path)]])
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


@dataclass
class Track:
    """One element's planned places: per step a candidate index, with its
    parameters (label: angle, length; readout: along, off)."""

    times: np.ndarray
    states: np.ndarray
    params: np.ndarray  # (K, 2)
    free: np.ndarray
    ease: float
    angular: bool  # first parameter is an angle (eased the short way)
    cuts: list[float] = field(default_factory=list)
    # how long the move due at each step takes, worked out from what it sweeps
    # (``_Planner.move_time``); NaN or None: ``duration`` alone
    move_s: np.ndarray | None = None
    # seconds a move takes to gather speed and to lose it (``cruise``); 0: smootherstep
    ramp: float = 0.0

    def duration(self, here: np.ndarray, there: np.ndarray) -> float:
        """How long a move eases: ``ease``, longer for a label turning far
        round its aircraft or changing sides (it would sweep fast otherwise).
        A move never starts before the previous one has ended, so a short
        stay shortens it again."""
        if not self.angular:  # readout: along the line of sight, level off it
            along, level = abs(there[0] - here[0]), abs(there[1] - here[1])
            return self.ease * max(1.0, along / READOUT_EASE_ALONG, level)
        turn = abs((there[0] - here[0] + 180.0) % 360.0 - 180.0)
        side = abs(float(box_side(there[0])) - float(box_side(here[0])))
        return self.ease * max(1.0, turn / TURN_EASE_DEG, SIDE_EASE * side)

    def _runs(self) -> tuple[np.ndarray, np.ndarray]:
        """For each step: the first step of its stay and the step where the
        next place is due (len(states) if none)."""
        if getattr(self, "_run_cache", None) is None:
            t_n = len(self.states)
            first = np.zeros(t_n, np.int64)
            nxt = np.full(t_n, t_n, np.int64)
            for k in range(1, t_n):
                first[k] = first[k - 1] if self.states[k] == self.states[k - 1] else k
            for k in range(t_n - 2, -1, -1):
                nxt[k] = nxt[k + 1] if self.states[k + 1] == self.states[k] else k + 1
            self._run_cache = (first, nxt)
        return self._run_cache

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("_run_cache", None)
        return d

    def durations(self, here: np.ndarray, there: np.ndarray) -> np.ndarray:
        """``duration`` for parameters (M, 2) at once."""
        if not self.angular:
            along, level = np.abs(there[:, 0] - here[:, 0]), np.abs(there[:, 1] - here[:, 1])
            return self.ease * np.maximum.reduce(
                [np.ones(len(here)), along / READOUT_EASE_ALONG, level]
            )
        turn = np.abs((there[:, 0] - here[:, 0] + 180.0) % 360.0 - 180.0)
        side = np.abs(box_side(there[:, 0]) - box_side(here[:, 0]))
        return self.ease * np.maximum.reduce([np.ones(len(here)), turn / TURN_EASE_DEG,
                                              SIDE_EASE * side])  # fmt: skip

    def evaluate(self, ts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Parameters (M, 2) at times ``ts`` (M,), whether the element is on
        its way there, and the move under way: (M, 3) from state, to state,
        step where it ends (-1 while it rests)."""
        ts = np.atleast_1d(np.asarray(ts, float))
        t_n = len(self.states)
        first, nxt = self._runs()
        k = np.clip(np.searchsorted(self.times, ts + 1e-9, side="right") - 1, 0, t_n - 1)
        nx = nxt[k]
        nxc = np.minimum(nx, t_n - 1)
        here = self.params[self.states[k]]
        there = self.params[self.states[nxc]]
        valid = (nx < t_n) & ~self.free[nxc] & (self.ease > 0)
        due = self.times[nxc]
        length = self.durations(here, there)
        if self.move_s is not None:
            known = self.move_s[nxc]
            length = np.where(np.isfinite(known), known, length)
        begin = due - length
        cuts = np.sort(np.asarray(self.cuts, float))
        if len(cuts):
            j = np.searchsorted(cuts, ts + 1e-9, side="right") - 1
            last_cut = np.where(j >= 0, cuts[np.maximum(j, 0)], -np.inf)
        else:
            last_cut = np.full(len(ts), -np.inf)
        arrived = np.where(first[k] > 0, self.times[first[k]], -np.inf)  # the last move ended
        begin = np.maximum.reduce([begin, last_cut, arrived])
        moving = valid & (ts >= begin) & (due > begin)
        span = np.where(moving, due - begin, 1.0)
        s = np.clip(np.where(moving, (ts - begin) / span, 0.0), 0.0, 1.0)
        s = cruise(s, self.ramp / span) if self.ramp > 0 else s * s * s * (s * (s * 6 - 15) + 10)
        out = here + (there - here) * s[:, None]
        if self.angular:
            turn = (there[:, 0] - here[:, 0] + 180.0) % 360.0 - 180.0
            out[:, 0] = here[:, 0] + turn * s
        out = np.where(moving[:, None], out, here)
        move = np.where(moving[:, None], np.stack([self.states[k], self.states[nxc], nx], -1), -1)
        return out, moving, move

    def at(self, t: float) -> np.ndarray:
        """Parameters at time ``t``, eased into the next place before it is due."""
        return self.evaluate([t])[0][0].copy()


@dataclass
class Plan:
    labels: dict[int, Track]
    readout: Track | None
    repairs: int = 0  # moves made dearer after the check between steps
    faults: int = 0  # moves still passing over something after the last repair
    drawn: Drawn | None = None  # where blocks are drawn (correction = "steady")


class _Planner:
    """The state of one planning run (see ``plan``)."""

    def __init__(
        self, g: Geometry, dwell: float, ease: float, cuts: Sequence[float],
        switch: float = SWITCH_COST, speed: float = 0.0, ramp: float = 0.0,
    ) -> None:  # fmt: skip
        self.g = g
        self.dwell = dwell
        self.ease = ease
        self.cuts = list(cuts)
        self.switch = switch
        self.speed = speed  # fastest move, ref px per second of pace (0: no limit)
        self.ramp = ramp if speed > 0 else 0.0  # a move's speeding up and slowing down, s
        self._move_times: dict = {}
        self.keys = sorted(g.specs)
        t_n = len(g.times)
        self.label_params = label_params(ANGLES, g.lengths)
        a = self.label_params[:, 0]
        turn = np.abs((a[None, :] - a[:, None] + 180.0) % 360.0 - 180.0)
        self.turns = TURN_COST * turn / 180.0
        self.squares = {i: g.square(i) for i in self.keys}
        self.cands = {i: label_candidates(g, i) for i in self.keys}
        self.fine = {i: label_candidates(g, i, SWEEP_ANGLES) for i in self.keys}
        self.fixed = {i: fixed_clash(g, i, self.cands[i]) for i in self.keys}
        self.fixed_fine = {i: fixed_clash(g, i, self.fine[i]) for i in self.keys}
        # with a speed limit a long way takes long: moves are dearer the further they go
        self.paths_px = {i: PATH_COST * path_lengths(g, self.fine[i]) if speed > 0 else 0.0
                         for i in self.keys}  # fmt: skip
        self.taste = {i: _label_taste(g, i, self.cands[i]) for i in self.keys}
        # a label at rest stays off the line of sight (it may cross it moving)
        self.on_line = {
            i: HARD * (segment_in_boxes(g.los[:, None, 0], g.los[:, None, 1], self.cands[i].boxes)
                       > 0)
            for i in self.keys
        }  # fmt: skip
        self.has_readout = g.readout_size is not None and bool(
            np.isfinite(g.readout_line[:, 0, 0]).any()
        )
        self.rboxes = readout_candidates(g) if self.has_readout else None
        self.paths: dict[int, np.ndarray] = {}
        self.readout_path: np.ndarray | None = None
        self.costs: dict = {}
        self.sweeps: dict = {}
        k = len(self.label_params)
        self.extra = {i: np.zeros((t_n, k, k)) for i in self.keys}
        kr = len(READOUT_PARAMS)
        self.extra_readout = np.zeros((t_n, kr, kr))
        self.eased: dict[int, Placed] = {}
        self.eased_readout: np.ndarray | None = None

    def track(self, key, path: np.ndarray, timed: bool = True) -> Track:
        """The element's track along ``path``; ``timed``: with each move's
        length from what it sweeps (``move_time``)."""
        g = self.g
        move_s = None
        if timed and self.speed > 0:
            move_s = np.full(len(path), np.nan)
            for n in np.nonzero(np.diff(path))[0] + 1:
                if not g.free[n]:
                    move_s[n] = self.move_time(key, int(path[n - 1]), int(path[n]), int(n))
        if key == "readout":
            return Track(g.times, path, READOUT_PARAMS, g.free, self.ease, False, self.cuts,
                         move_s, self.ramp)  # fmt: skip
        return Track(g.times, path, self.label_params, g.free, self.ease, True, self.cuts, move_s,
                     self.ramp)  # fmt: skip

    def move_time(self, key, a: int, b: int, n: int) -> float:
        """How long element ``key``'s move from state a to b, due at step n,
        takes: its easing time (``Track.duration``), and with a speed limit at
        least long enough that the box (as drawn at step n) never moves
        faster than ``speed`` along the way: with ``cruise``'s profile, its
        greatest pace along the path (px per share of the move) over
        ``speed``, plus a ``ramp`` (or twice that over ``speed`` for a move
        too short to cruise)."""
        params = READOUT_PARAMS if key == "readout" else self.label_params
        shape = self.track(key, np.zeros(1, int), timed=False)
        here, there = params[a], params[b]
        base = shape.duration(here, there)
        if self.speed <= 0 or a == b:
            return base
        memo = (key, a, b, n)
        if memo not in self._move_times:
            s = np.linspace(0.0, 1.0, 33)
            p = here + (there - here) * s[:, None]
            if key != "readout":
                p[:, 0] = here[0] + ((there[0] - here[0] + 180.0) % 360.0 - 180.0) * s
                box = self._labels_at(key, p, np.full(len(s), n), np.zeros(len(s)))[0]
            else:
                box = self._readouts_at(p, np.full(len(s), n), np.zeros(len(s)))
            corner = box[:, :2]
            need = base
            if np.isfinite(corner).all():
                pace = float(np.linalg.norm(np.diff(corner, axis=0), axis=1).max()) * (len(s) - 1)
                cruising = pace / self.speed
                need = max(base, cruising + self.ramp if cruising >= self.ramp else 2 * cruising)
            self._move_times[memo] = need
        return self._move_times[memo]

    def label_move(self, i: int):
        return lambda a, b, n: self.move_time(i, a, b, n)

    def others(self, skip: int | None) -> list[Placed]:
        return [p for j, p in self.eased.items() if j != skip]

    def plan_label(self, i: int, recompute: bool = True) -> None:
        g = self.g
        shown = g.shown(i)
        if recompute or i not in self.costs:
            others, rbox = self.others(i), self.eased_readout
            costs = label_clash(g, i, self.cands[i], others, rbox, self.fixed[i]) + self.taste[i]
            costs += self.on_line[i]
            sweep = sweep_costs(g, i, others, rbox, self.fine[i], self.fixed_fine[i])
            costs[~shown] = 0.0
            sweep[~shown] = 0.0
            self.costs[i], self.sweeps[i] = costs, sweep
        costs = self.costs[i]
        path = viterbi(costs, self.switch, g.free, self.turns,
                       self.sweeps[i] + self.extra[i] + self.paths_px[i])  # fmt: skip
        self.paths[i] = enforce_dwell(path, costs, g.times, self.dwell, g.free, self.label_move(i),
                                      self.speed > 0)  # fmt: skip
        self.eased[i] = self.label_eased(i, self.paths[i])

    def plan_readout(self, recompute: bool = True) -> None:
        g = self.g
        if recompute or "readout" not in self.costs:
            costs = readout_costs(g, self.rboxes, self.others(None))
            costs[~np.isfinite(g.readout_line[:, 0, 0])] = 0.0
            self.costs["readout"] = costs
        costs = self.costs["readout"]
        path = viterbi(costs, self.switch, g.free, sweep=self.extra_readout)
        self.readout_path = enforce_dwell(path, costs, g.times, self.dwell, g.free,
                                          self.label_move("readout"), self.speed > 0)  # fmt: skip
        self.eased_readout = self.readout_eased(self.readout_path)

    def label_eased(self, i: int, path: np.ndarray) -> Placed:
        """Where label i is drawn at each step, on its way between places too."""
        g = self.g
        n = np.arange(len(g.times))
        params = self.track(i, path).evaluate(g.times)[0]
        return self._labels_at(i, params, n, np.zeros(len(n)))

    def readout_eased(self, path: np.ndarray) -> np.ndarray:
        g = self.g
        n = np.arange(len(g.times))
        params = self.track("readout", path).evaluate(g.times)[0]
        return self._readouts_at(params, n, np.zeros(len(n)))

    @staticmethod
    def _lerp(a: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
        """``a`` (T, ...) between steps n and n + 1 at shares w (M,)."""
        here = a[n]
        nb = a[np.minimum(n + 1, len(a) - 1)]
        w = w.reshape((-1,) + (1,) * (a.ndim - 1))
        return np.where(w > 0, here + (nb - here) * w, here)

    def _labels_at(self, i: int, params: np.ndarray, n: np.ndarray, w: np.ndarray) -> Placed:
        """Label i's boxes (M, 4), leader starts and ends at steps n (M,)
        and shares w toward the next step, with parameters (M, 2)."""
        g = self.g
        anchor = self._lerp(g.anchors[i], n, w)
        pts = self._lerp(g.points[i], n, w)
        angle, length = params[:, 0], params[:, 1]
        u = unit_vector(angle)
        d = np.einsum("mnj,mj->mn", pts - anchor[:, None], u)
        r = np.maximum(np.where(np.isnan(d), -np.inf, d).max(axis=1, initial=-np.inf), 0.0)
        hang = anchor + u * (r + g.gap + length)[:, None]
        spec = g.specs[i][n]
        x0 = hang[:, 0] - box_side(angle) * spec[:, 0]
        y0 = hang[:, 1] - spec[:, 2]
        box = np.stack([x0, y0, x0 + spec[:, 0], y0 + spec[:, 1]], axis=-1)
        start, end = leader(anchor, pts, box, g.gap, self._lerp(self.squares[i], n, w))
        ok = np.isfinite(spec[:, 0])
        box[~ok] = np.nan
        return box, start, end

    def _readouts_at(self, params: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
        g = self.g
        line = self._lerp(g.readout_line, n, w)
        a, b = line[:, 0], line[:, 1]
        d = b - a
        ln = np.linalg.norm(d, axis=-1)
        u = np.where((ln > 0)[:, None], d / np.where(ln > 0, ln, 1.0)[:, None], [1.0, 0.0])
        normal = np.stack([u[:, 1], -u[:, 0]], axis=-1)
        w_, h_ = g.readout_size
        clear = 0.5 * (np.abs(normal[:, 0]) * w_ + np.abs(normal[:, 1]) * h_) + 16
        along, level = params[:, 0], params[:, 1]
        mag = np.abs(level)
        off = np.copysign(np.where(mag <= 1, mag * clear, clear + (mag - 1) * READOUT_EXTRA),
                          level)  # fmt: skip
        c = (a + b) / 2 + u * (along * ln)[:, None] + normal * off[:, None]
        return np.stack([c[:, 0] - w_ / 2, c[:, 1] - h_ / 2, c[:, 0] + w_ / 2, c[:, 1] + h_ / 2],
                        axis=-1)  # fmt: skip

    def check_times(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Times between the grid's steps where moves are checked: (M,) times,
        steps and shares toward the next step (none across a cut)."""
        g = self.g
        t_n = len(g.times)
        ts, ns, ws = [], [], []
        for n in range(t_n):
            last = n + 1 >= t_n or g.free[n + 1]
            for j in range(1 if last else CHECK_SUBSTEPS):
                w = j / CHECK_SUBSTEPS
                ts.append(g.times[n] + (0.0 if last else (g.times[n + 1] - g.times[n]) * w))
                ns.append(n)
                ws.append(w)
        return np.array(ts), np.array(ns), np.array(ws)

    def moving_faults(self) -> dict:
        """Moves that pass over something between the grid's steps: element
        -> set of (from, to, step where the move ends)."""
        g = self.g
        ts, n, w = self.check_times()
        nb = np.minimum(n + 1, len(g.times) - 1)
        tracks = {i: self.track(i, p) for i, p in self.paths.items()}
        if self.readout_path is not None:
            tracks["readout"] = self.track("readout", self.readout_path)
        boxes, moves, moving = {}, {}, {}
        for key, tr in tracks.items():
            params, moving[key], moves[key] = tr.evaluate(ts)
            if key == "readout":
                ok = np.isfinite(g.readout_line[n, 0, 0]) & (
                    (w == 0) | np.isfinite(g.readout_line[nb, 0, 0])
                )
                box = self._readouts_at(params, n, w)
            else:
                ok = g.shown(key)[n] & ((w == 0) | np.isfinite(g.anchors[key][nb, 0]))
                box = self._labels_at(key, params, n, w)[0]
            box[~ok] = np.nan
            boxes[key] = box
        faults: dict = {}
        for key in tracks:
            b = boxes[key]
            bad = np.zeros(len(ts), bool)
            for k2, b2 in boxes.items():
                if k2 != key:
                    bad |= rect_overlap_area(b, b2) > 0
            bad |= outside(b, g.safe) > 0.5
            for r in g.keepouts:
                bad |= rect_overlap_area(b, r) > 0
            for d in range(g.designators.shape[1]):
                bad |= rect_overlap_area(b, g.designators[n, d]) > 0
            for j in range(len(g.xy)):
                pts = self._lerp(g.points[j], n, w)
                bad |= points_in(pts, b[:, None])[:, 0] > 0
            bad &= moving[key] & np.isfinite(b[:, 0])
            if bad.any():
                faults[key] = {tuple(int(v) for v in m) for m in moves[key][bad]}
        return faults


def plan(
    g: Geometry,
    dwell: float = 0.2,
    ease: float = 0.3,
    cuts: Sequence[float] = (),
    rounds: int = 2,
    repair: int = REPAIR_ROUNDS,
    switch: float = SWITCH_COST,
    speed: float = 0.0,
    ramp: float = 0.0,
) -> Plan:
    """Plan every label and the readout over the grid of ``g``: each rests
    at least ``dwell`` after arriving, moves in at least ``ease`` and, with
    a ``speed`` (ref px per second of pace), slowly enough never to pass it;
    a move costs ``switch`` and more for a longer turn. With a speed, moves
    gather and lose speed over ``ramp`` seconds (``cruise``)."""
    p = _Planner(g, dwell, ease, cuts, switch, speed, ramp)
    for _ in range(rounds):
        for i in p.keys:
            p.plan_label(i)
        if p.has_readout:
            p.plan_readout()
    repairs = 0
    faults: dict = {}
    for _ in range(repair):
        faults = p.moving_faults()
        if not faults:
            break
        for key, moves in faults.items():
            extra = p.extra_readout if key == "readout" else p.extra[key]
            for a, b, nxt in moves:
                extra[nxt, a, b] += REPAIR_COST
                repairs += 1
        # plan the faulty elements again, each knowing the others as they are now
        for key in sorted(faults, key=str):
            if key == "readout":
                p.plan_readout()
            else:
                p.plan_label(key)
    else:
        faults = p.moving_faults() if repair else {}
    labels = {i: p.track(i, path) for i, path in p.paths.items()}
    readout = None if p.readout_path is None else p.track("readout", p.readout_path)
    return Plan(labels, readout, repairs, sum(len(m) for m in faults.values()))


def plan_times(duration: float, cuts: Sequence[float] = (), step: float = STEP_S) -> np.ndarray:
    """The planning grid: every ``step`` from 0 to the end, plus the cuts."""
    n = max(1, math.ceil(duration / step - 1e-9))
    grid = np.arange(n + 1) * step
    grid[-1] = min(grid[-1], duration)
    return np.unique(np.concatenate([grid, [c for c in cuts if 0 < c < duration]]))


def free_steps(times: np.ndarray, cuts: Sequence[float]) -> np.ndarray:
    free = np.zeros(len(times), bool)
    for c in cuts:
        k = np.searchsorted(times, c - 1e-9)
        if 0 < k < len(times):
            free[k] = True
    return free


# --- at drawing time --------------------------------------------------------------------


def _push_out(b: np.ndarray, r: np.ndarray, safe: Rect, gap: float) -> np.ndarray:
    """``b`` moved the least distance that clears ``r`` (grown by ``gap``),
    preferring moves that stay in the safe area."""
    r = _grow(r, gap)
    if rect_overlap_area(b, r) <= 0:
        return b
    moves = [np.array([r[2] - b[0], 0.0]), np.array([r[0] - b[2], 0.0]),
             np.array([0.0, r[3] - b[1]]), np.array([0.0, r[1] - b[3]])]  # fmt: skip
    best = None
    for m in moves:
        nb = b + np.concatenate([m, m])
        key = (outside(nb, safe) > 0.5, float(np.abs(m).sum()))
        if best is None or key < best[0]:
            best = (key, nb)
    return best[1]


def _inside(b: np.ndarray, safe: Rect) -> np.ndarray:
    x0, y0, x1, y1 = safe
    dx = max(x0 - b[0], 0.0) - max(b[2] - x1, 0.0) if b[2] - b[0] <= x1 - x0 else x0 - b[0]
    dy = max(y0 - b[1], 0.0) - max(b[3] - y1, 0.0) if b[3] - b[1] <= y1 - y0 else y0 - b[1]
    return b + np.array([dx, dy, dx, dy])


def _off_segment(b: np.ndarray, seg, safe: Rect, gap: float = 1.0) -> np.ndarray:
    """``b`` moved square to segment ``seg`` the least distance that clears it."""
    p0, p1 = np.asarray(seg[0], float), np.asarray(seg[1], float)
    if segment_in_boxes(p0, p1, b) <= 0:
        return b
    d = p1 - p0
    n = float(np.linalg.norm(d))
    if n <= 0:
        return b
    normal = np.array([-d[1], d[0]]) / n
    corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]])
    side = (corners - p0) @ normal
    best = None
    for shift in (-side.min() + gap, -side.max() - gap):  # all corners to one side
        nb = b + np.concatenate([normal * shift, normal * shift])
        key = (outside(nb, safe) > 0.5, abs(shift))
        if best is None or key < best[0]:
            best = (key, nb)
    return best[1]


def settle(
    boxes: dict, safe: Rect, keepouts: Sequence[Rect] = (), gap: float = SETTLE_GAP,
    rounds: int = 24, squares: Sequence[Rect] = (), aircraft: Sequence[np.ndarray] = (),
    line: tuple[np.ndarray, np.ndarray] | None = None, off_line: Sequence = (),
) -> dict:  # fmt: skip
    """Boxes (key -> (4,)) moved the least distance that puts each inside the
    safe area, off the title and clock (``keepouts``), ``gap`` clear of each
    other, and off designator ``squares``, the ``aircraft`` (silhouette
    points (N, 2) each) and, for the boxes named in ``off_line`` (labels at
    rest), the ``line`` of sight, as far as the first ones allow. Usually nothing
    moves: the plan keeps them clear; this settles what falls between the
    plan's steps or has no place at all."""
    out = {k: np.asarray(b, float).copy() for k, b in boxes.items()}
    keys = sorted(out, key=str)

    def fixed(b: np.ndarray) -> np.ndarray:
        b = _inside(b, safe)
        for r in keepouts:
            b = _push_out(b, np.asarray(r, float), safe, 0.0)
        return b

    for _ in range(rounds):
        moved = False
        for k in keys:
            b = fixed(out[k])
            for sq in squares:
                b = _push_out(b, np.asarray(sq, float), safe, 1.0)
            for pts in aircraft:
                pts = np.asarray(pts, float)
                inside = pts[(pts[:, 0] > b[0]) & (pts[:, 0] < b[2]) & (pts[:, 1] > b[1])
                             & (pts[:, 1] < b[3])]  # fmt: skip
                if len(inside):
                    covered = np.concatenate([inside.min(axis=0), inside.max(axis=0)])
                    b = _push_out(b, covered, safe, 1.0)
            if line is not None and k in off_line:
                b = _off_segment(b, line, safe)
            if np.abs(b - out[k]).max() > 1e-9:
                moved = True
            out[k] = b
        if _apart(out, keys, gap, safe):
            moved = True
        if not moved:
            break
    for _ in range(rounds):  # then each other, the safe area and the title and clock
        apart = _apart(out, keys, gap, safe)
        for k in keys:
            out[k] = _inside(fixed(out[k]), safe)
        if not apart:
            break
    return out


def _apart(out: dict, keys: list, gap: float, safe: Rect) -> bool:
    """Push every two overlapping boxes apart the shorter way, half each (all
    of it on one when the other would leave the safe area); whether any moved."""
    moved = False
    for n, k in enumerate(keys):
        for k2 in keys[n + 1 :]:
            a, b = out[k], out[k2]
            if rect_overlap_area(a, b, pad=gap - 1e-6) <= 0:
                continue
            options = [(b[2] + gap - a[0], np.array([1.0, 0.0])),
                       (a[2] + gap - b[0], np.array([-1.0, 0.0])),
                       (b[3] + gap - a[1], np.array([0.0, 1.0])),
                       (a[3] + gap - b[1], np.array([0.0, -1.0]))]  # fmt: skip
            d, v = min(options, key=lambda o: o[0])
            whole = np.concatenate([v, v]) * (d + 1e-6)
            share = 0.5
            if outside(a + whole * 0.5, safe) > outside(a, safe) + 1e-9:
                share = 0.0  # a stays, b moves the whole way
            elif outside(b - whole * 0.5, safe) > outside(b, safe) + 1e-9:
                share = 1.0
            out[k] = a + whole * share
            out[k2] = b - whole * (1 - share)
            moved = True
    return moved


# --- the drawn path -----------------------------------------------------------------------

GLIDE_DEVIATE = 1.0  # cost per ref px a block is from its planned place, per step
GLIDE_MOVE = 3.0  # cost per ref px a block moves
GLIDE_JUMP = 4000.0  # cost of not holding a block's screen position at a cut (cut = "hold")
GLIDE_AIRCRAFT = 3.0  # covering an aircraft is this many times worse than another fault
GLIDE_OUT = 60.0  # cost per ref px an offset would take a block out of the safe area
GLIDE_LINE_STEP = 6.0  # ref px between the points that stand for the line of sight
GLIDE_PAD = 8.0
# ref px more kept round other boxes, squares, the title and the line of sight: room
# for the smoothing of the way found and for the grid's cells
GLIDE_SLACK = 6.0  # ref px kept between a block and an aircraft's outline or another box
GLIDE_MARGIN = 240.0  # ref px the search reaches beyond the places the plan uses
GLIDE_SMOOTH = 3.0  # steps: the sigma of the Gaussian that smooths the path found
# the nine ways a block may go from one step to the next: stay, or one cell either way
GLIDE_WAYS = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])


@dataclass(frozen=True)
class OffsetGrid:
    """Offsets of a box's top-left corner from where it hangs (ref px), on
    a grid of ``cell``: x0 + i * cell, y0 + j * cell."""

    x0: float
    y0: float
    cell: float
    nx: int
    ny: int

    @classmethod
    def around(cls, offsets: np.ndarray, cell: float, margin: float = GLIDE_MARGIN):
        """A grid holding ``offsets`` (M, 2; NaN ignored) and ``margin`` round them."""
        ok = np.isfinite(offsets).all(axis=1)
        lo = offsets[ok].min(axis=0) - margin
        hi = offsets[ok].max(axis=0) + margin
        n = np.ceil((hi - lo) / cell).astype(int) + 1
        return cls(float(lo[0]), float(lo[1]), float(cell), int(n[0]), int(n[1]))

    def xy(self, ij: np.ndarray) -> np.ndarray:
        """Offsets (M, 2) of cells (M, 2) given as (row j, column i)."""
        ij = np.asarray(ij, float)
        return np.stack([self.x0 + ij[:, 1] * self.cell, self.y0 + ij[:, 0] * self.cell], -1)

    def cell_of(self, offset) -> np.ndarray:
        """The (row, column) nearest to an offset (2,)."""
        return np.array([round((offset[1] - self.y0) / self.cell),
                         round((offset[0] - self.x0) / self.cell)])  # fmt: skip


def glide_costs(
    grid: OffsetGrid, ref: np.ndarray, size: np.ndarray, target: np.ndarray, points: Sequence,
    rects: Sequence, safe: Rect, line: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """(ny, nx): what it costs to draw a box of ``size`` (w, h) hanging from
    ``ref`` at each offset of ``grid``: ``GLIDE_DEVIATE`` per px from the
    ``target`` offset, ``GLIDE_OUT`` per px an offset would take it out of
    the ``safe`` area, and a fault (``HARD``, more the more is covered) for
    covering, where the box is drawn (pushed inside the safe area), an
    aircraft's outline (``points``, (N, 2) each, padded by ``GLIDE_PAD``;
    ``GLIDE_AIRCRAFT`` times worse), one of ``rects`` (other boxes, the title
    and clock, designator squares) or the ``line`` of sight (points along
    it, (M, 2)), these padded by ``GLIDE_SLACK``."""
    xs = grid.x0 + grid.cell * np.arange(grid.nx)
    ys = grid.y0 + grid.cell * np.arange(grid.ny)
    w, h = float(size[0]), float(size[1])
    cost = GLIDE_DEVIATE * np.hypot(ys[:, None] - target[1], xs[None, :] - target[0])
    # an offset that would take the box out of the safe area costs by how far;
    # the box is drawn pushed inside (as Overlay.placed draws it), and what it
    # covers is reckoned there
    bx = ref[0] + xs
    by = ref[1] + ys
    out_x = np.clip(safe[0] - bx, 0.0, None) + np.clip(bx + w - safe[2], 0.0, None)
    out_y = np.clip(safe[1] - by, 0.0, None) + np.clip(by + h - safe[3], 0.0, None)
    cost += GLIDE_OUT * (out_y[:, None] + out_x[None, :])
    bx = np.clip(bx, safe[0], max(safe[0], safe[2] - w))
    by = np.clip(by, safe[1], max(safe[1], safe[3] - h))
    for r in rects:
        r = (r[0] - GLIDE_SLACK, r[1] - GLIDE_SLACK, r[2] + GLIDE_SLACK, r[3] + GLIDE_SLACK)
        wx = np.clip(np.minimum(bx + w, r[2]) - np.maximum(bx, r[0]), 0.0, None)
        wy = np.clip(np.minimum(by + h, r[3]) - np.maximum(by, r[1]), 0.0, None)
        area = wy[:, None] * wx[None, :]
        cost += np.where(area > 0, HARD, 0.0) + 0.6 * area
    sets = [(p, GLIDE_AIRCRAFT * HARD, COVER_COST, GLIDE_PAD) for p in points]
    if line is not None:
        sets.append((line, HARD, 0.0, GLIDE_SLACK))
    for pts, fault, each, pad in sets:
        q = np.asarray(pts, float)
        if not len(q):
            continue
        # a box at cell (j, i) covers q when bx[i] - pad < qx < bx[i] + w + pad (and so in y);
        # bx and by never decrease, so the cells covering q are a block of rows and columns
        ilo = np.searchsorted(bx, q[:, 0] - w - pad, side="right")
        ihi = np.searchsorted(bx, q[:, 0] + pad, side="left")
        jlo = np.searchsorted(by, q[:, 1] - h - pad, side="right")
        jhi = np.searchsorted(by, q[:, 1] + pad, side="left")
        ok = (ilo < ihi) & (jlo < jhi)
        if not ok.any():
            continue
        diff = np.zeros((grid.ny + 1, grid.nx + 1))
        ilo, ihi, jlo, jhi = ilo[ok], ihi[ok], jlo[ok], jhi[ok]
        np.add.at(diff, (jlo, ilo), 1.0)
        np.add.at(diff, (jlo, ihi), -1.0)
        np.add.at(diff, (jhi, ilo), -1.0)
        np.add.at(diff, (jhi, ihi), 1.0)
        count = diff.cumsum(axis=0).cumsum(axis=1)[: grid.ny, : grid.nx]
        cost += np.where(count > 0.5, fault, 0.0) + each * count
    return cost


def glide(
    grid: OffsetGrid, costs: Callable[[int], np.ndarray | None], n: int, start: np.ndarray,
    hold: Sequence,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The cheapest way for a block through ``n`` steps on ``grid``: at each
    step it stays or moves one cell (straight or diagonal), paying
    ``costs(k)`` (None: not drawn at step k) and ``GLIDE_MOVE`` per px moved,
    so it goes round what it must not cover, sets off early enough to be
    clear in time, and moves no faster than a cell's diagonal per step.

    ``start[k]``: a cut, where it may begin anywhere at no cost, except
    where ``hold[k]`` gives the cell shift (rows, columns) that keeps its
    screen position across the cut: it then stays there (shifted) unless
    beginning elsewhere saves ``GLIDE_JUMP``.

    Returns the offsets (n, 2) (NaN where not drawn) and, per step, whether
    it began afresh there (a cut it did not hold across, or appearing)."""
    ny, nx = grid.ny, grid.nx
    move = GLIDE_MOVE * grid.cell * np.hypot(*GLIDE_WAYS.T)
    back: list = [None] * n
    best = np.full(n, -1, np.int64)  # the cheapest cell at each step, so far
    value = None
    for k in range(n):
        c = costs(k)
        if c is None:
            value = None
            continue
        if value is None:
            back[k] = ("new",)
            value = c.copy()
        elif start[k]:
            first = int(np.argmin(value))
            fresh = value.flat[first] + (GLIDE_JUMP if hold[k] is not None else 0.0)
            if hold[k] is None:
                back[k] = ("jump", first, None)
                value = c + fresh
            else:
                dy, dx = hold[k]
                kept = np.full((ny, nx), np.inf)
                dy, dx = int(np.clip(dy, -ny, ny)), int(np.clip(dx, -nx, nx))  # off the grid: none
                src_y = slice(max(0, -dy), min(ny, ny - dy))
                dst_y = slice(max(0, dy), min(ny, ny + dy))
                src_x = slice(max(0, -dx), min(nx, nx - dx))
                dst_x = slice(max(0, dx), min(nx, nx + dx))
                kept[dst_y, dst_x] = value[src_y, src_x]
                held = kept <= fresh
                back[k] = ("jump", first, (held, dy, dx))
                value = np.where(held, kept, fresh) + c
        else:
            padded = np.pad(value, 1, constant_values=np.inf)
            options = np.stack([padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx] + m
                                for (dy, dx), m in zip(GLIDE_WAYS, move, strict=True)])  # fmt: skip
            way = np.argmin(options, axis=0)
            back[k] = way.astype(np.uint8)
            value = np.take_along_axis(options, way[None], 0)[0] + c
        value = value - value.min()
        best[k] = int(np.argmin(value))
    out = np.full((n, 2), np.nan)
    fresh_at = np.zeros(n, bool)
    k = n - 1
    while k >= 0:
        if back[k] is None:
            k -= 1
            continue
        j, i = divmod(int(best[k]), nx)  # the end of a run: its cheapest cell
        while True:
            out[k] = grid.xy(np.array([[j, i]]))[0]
            b = back[k]
            if isinstance(b, np.ndarray):
                dy, dx = GLIDE_WAYS[b[j, i]]
                j, i = j + dy, i + dx
            elif b[0] == "jump":
                kept = b[2]
                if kept is not None and kept[0][j, i]:
                    j, i = j - kept[1], i - kept[2]
                else:
                    j, i = divmod(b[1], nx)
                    fresh_at[k] = True
            else:  # "new": the run begins here
                fresh_at[k] = True
                k -= 1
                break
            k -= 1
    return out, fresh_at


def _fall(n: int, steps: float) -> np.ndarray:
    """(n,): 1 falling smoothly (smootherstep) to 0 over ``steps`` steps."""
    x = np.clip(1.0 - np.arange(n) / max(steps, 1e-9), 0.0, 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)


def smooth_runs(path: np.ndarray, fresh: np.ndarray, sigma: float = GLIDE_SMOOTH) -> np.ndarray:
    """``path`` (n, 2; NaN where not drawn) smoothed in time with a Gaussian
    of ``sigma`` steps within each run (between a fresh beginning, a gap, and
    the next), so a block's way from cell to cell eases and the steps of the
    grid do not show. Each run keeps its first and last offsets."""
    out = path.copy()
    n = len(path)
    radius = math.ceil(3 * sigma)
    if sigma <= 0 or radius == 0:
        return out
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    ok = np.isfinite(path).all(axis=1)
    k = 0
    while k < n:
        if not ok[k]:
            k += 1
            continue
        e = k + 1
        while e < n and ok[e] and not fresh[e]:
            e += 1
        run = path[k:e]
        # beyond its ends the run goes on as it went (mirrored through its end), so a
        # block gliding at an end is not slowed there
        m = len(run) - 1
        head = 2 * run[0] - run[np.minimum(np.arange(radius, 0, -1), m)]
        tail = 2 * run[-1] - run[np.maximum(m - np.arange(1, radius + 1), 0)]
        padded = np.concatenate([head, run, tail])
        smooth = np.stack([np.convolve(padded[:, d], kernel, mode="valid") for d in (0, 1)], -1)
        # the run's ends stay where they were found (a block held across a cut stays
        # put): what smoothing moved them by dies away over twice ``radius`` steps
        fall = _fall(e - k, 2 * radius)[:, None]
        smooth += (run[0] - smooth[0]) * fall + (run[-1] - smooth[-1]) * fall[::-1]
        out[k:e] = smooth
        k = e
    return out


@dataclass
class Drawn:
    """Where each block (label key, or "readout") is drawn, worked out over the
    whole file on a fine grid of pace (``Overlay.drawn``): the offset of its
    box's top-left corner from where it hangs (a label's leader anchor, the
    middle of the readout's line), and the cuts at which it fades."""

    times: np.ndarray  # (K,) pace
    after_cut: np.ndarray  # (K,) bool: the first step of a shot after a cut
    offsets: dict  # key -> (K, 2), NaN where it is not drawn
    fades: dict  # key -> list of cut paces at which the block fades out and in
    fade: float  # pace seconds of fading out, and again in

    def offset(self, key, p: float) -> np.ndarray | None:
        """The offset at pace ``p``, linear between the grid's steps (never
        across a cut); None where the grid has none."""
        off = self.offsets.get(key)
        if off is None:
            return None
        n = len(self.times)
        k = int(np.clip(np.searchsorted(self.times, p + 1e-9, side="right") - 1, 0, n - 1))
        a = off[k]
        if k + 1 < n and not self.after_cut[k + 1]:
            b = off[k + 1]
            if np.isfinite(a).all() and np.isfinite(b).all():
                w = min(max((p - self.times[k]) / (self.times[k + 1] - self.times[k]), 0.0), 1.0)
                return a + (b - a) * w
            if not np.isfinite(a).all() and np.isfinite(b).all():
                return b.copy()
        return a.copy() if np.isfinite(a).all() else None

    def alpha(self, key, p: float) -> float:
        """Opacity of the block at pace ``p``: 1 but around the cuts it fades at."""
        out = 1.0
        for c in self.fades.get(key, ()):
            if c - self.fade < p + 1e-9 < c + self.fade:
                s = (c - p) / self.fade if p + 1e-9 < c else (p - c) / self.fade
                out *= smootherstep(s)
        return out

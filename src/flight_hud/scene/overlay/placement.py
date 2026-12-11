"""Where labels and the line-of-sight readout go, planned over the whole flight.

Placement follows the ATC data-block conventions: a label sits at one of a
few rest positions around its aircraft (``ANGLES`` x leader lengths), its
leader attached to the middle of its near side; the readout sits on the line
of sight or beside it. Each position has a cost (``label_costs``,
``readout_costs``): overlapping any aircraft's exclusion circle or drawn
shape, the other label, a leader, the line of sight, the title or clock, or
leaving the safe area costs a lot; long leaders, labels ahead of their
aircraft's motion or towards the other aircraft cost a little.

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
ones are), then the readout, then the labels once more, knowing it all.
Everything depends on the time only, so a single frame equals the clip's.
Coordinates here are reference pixels (a frame 1080 high).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from flight_hud.scene.screen import OnScreen

ANGLES = (0.0, 30.0, 60.0, 120.0, 150.0, 180.0, 210.0, 240.0, 300.0, 330.0)  # deg, y up
STEP_S = 0.1
SWITCH_COST = 150.0
TURN_COST = 450.0  # more per 180 degrees a label turns round its aircraft
TURN_EASE_DEG = 30.0  # a label turning further than this eases for longer
READOUT_EASE_ALONG = 0.12  # a readout moving further along the line eases longer
SIDE_EASE = 4.0  # a box changing sides fully eases this many times longer
READOUT_ALONG = (0.0, -0.18, 0.18)  # share of the line's length from its middle
READOUT_EXTRA = 60.0  # second step off the line, ref px

Rect = tuple[float, float, float, float]


def unit_vector(angle_deg) -> np.ndarray:
    """Screen direction (x right, y down) of an angle counted anticlockwise from +x."""
    a = np.radians(angle_deg)
    return np.stack([np.cos(a), -np.sin(a)], axis=-1)


def smootherstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (s * 6 - 15) + 10)


@dataclass(frozen=True)
class LabelSpec:
    """A label's box: size and where on its near side the leader meets it
    (``anchor_y`` from the top), reference px."""

    width: float
    height: float
    anchor_y: float


def box_side(angle: float) -> float:
    """0: the box hangs right of the leader's end; 1: left of it."""
    return min(max((0.6 - math.cos(math.radians(angle))) / 1.2, 0.0), 1.0)


def label_box(
    xy: np.ndarray, reach: float, angle: float, length: float, spec: LabelSpec, gap: float
) -> tuple[Rect, np.ndarray, np.ndarray]:
    """Box, leader start and leader end of a label at ``angle`` and ``length``.

    The leader starts ``gap`` beyond ``reach`` (how far the drawn aircraft
    extends that way). The box hangs to the right of the leader's end when
    the leader points right and to the left when it points left, sliding
    smoothly between the two over a wide band of angles round the vertical,
    so an eased move never jumps.
    """
    u = unit_vector(angle)
    start = xy + u * (reach + gap)
    end = xy + u * (reach + gap + length)
    side = box_side(angle)
    x0 = end[0] - side * spec.width
    y0 = end[1] - spec.anchor_y
    return (x0, y0, x0 + spec.width, y0 + spec.height), start, end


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


READOUT_LEVELS = (0.0, 1.0, -1.0, 2.0, -2.0)


def readout_box(
    a: np.ndarray, b: np.ndarray, along: float, level: float, size: tuple[float, float]
) -> Rect:
    """The readout's box, centred ``along`` the line (share of its length from
    its middle) and ``level`` steps beside it: 0 on the line, 1 just clear of
    it, 2 a further step out; negative to the other side (seen from a to b,
    positive is to the left). Steps in between are in proportion, so an
    eased move is smooth."""
    d = b - a
    n = float(np.linalg.norm(d))
    u = d / n if n > 0 else np.array([1.0, 0.0])
    normal = np.array([u[1], -u[0]])
    clear = 0.5 * (abs(normal[0]) * size[0] + abs(normal[1]) * size[1]) + 16
    mag = abs(level)
    off = mag * clear if mag <= 1 else clear + (mag - 1) * READOUT_EXTRA
    c = (a + b) / 2 + u * along * n + normal * math.copysign(off, level)
    w, h = size
    return (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)


READOUT_PARAMS = np.array([(al, lv) for al in READOUT_ALONG for lv in READOUT_LEVELS])


# --- geometry, vectorised over candidates --------------------------------------


def _grow(r, pad):
    r = np.asarray(r, dtype=np.float64)
    return np.concatenate([r[..., :2] - pad, r[..., 2:] + pad], axis=-1)


def rect_overlap_area(a: np.ndarray, b: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """Overlap area of boxes a (..., 4) and b (..., 4), b grown by ``pad``."""
    b = _grow(b, pad)
    w = np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])
    h = np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])
    return np.maximum(w, 0) * np.maximum(h, 0)


def circle_depth(c: np.ndarray, r: float, boxes: np.ndarray) -> np.ndarray:
    """How far a circle reaches into each box (K, 4), px (0 = clear)."""
    nx = np.clip(c[0], boxes[:, 0], boxes[:, 2])
    ny = np.clip(c[1], boxes[:, 1], boxes[:, 3])
    d = np.hypot(nx - c[0], ny - c[1])
    inside = (
        (boxes[:, 0] <= c[0])
        & (c[0] <= boxes[:, 2])
        & (boxes[:, 1] <= c[1])
        & (c[1] <= boxes[:, 3])
    )
    return np.where(inside, r + d, np.maximum(r - d, 0.0))


def points_in(points: np.ndarray, boxes: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """How many of ``points`` (N, 2) lie in each box (K, 4)."""
    if not len(points):
        return np.zeros(len(boxes))
    b = _grow(boxes, pad)
    x, y = points[:, 0][None], points[:, 1][None]
    inside = (x > b[:, 0:1]) & (x < b[:, 2:3]) & (y > b[:, 1:2]) & (y < b[:, 3:4])
    return inside.sum(axis=1).astype(np.float64)


def segment_in_boxes(p0: np.ndarray, p1: np.ndarray, boxes: np.ndarray, pad: float = 0.0):
    """Length of segments p0-p1 ((K, 2) or (2,)) inside boxes (K, 4) or (4,)."""
    n = 24
    s = np.linspace(0.0, 1.0, n)[:, None, None]
    p0 = np.atleast_2d(p0)
    p1 = np.atleast_2d(p1)
    pts = p0[None] + (p1 - p0)[None] * s  # (n, K, 2)
    b = _grow(np.atleast_2d(boxes), pad)
    inside = (
        (pts[..., 0] > b[:, 0]) & (pts[..., 0] < b[:, 2]) & (pts[..., 1] > b[:, 1])
        & (pts[..., 1] < b[:, 3])
    )  # fmt: skip
    return inside.mean(axis=0) * np.linalg.norm(p1 - p0, axis=-1)


def segments_cross(a0, a1, b0, b1) -> np.ndarray:
    """Whether segments a (K, 2) cross segment b (2,)."""

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    a0, a1 = np.atleast_2d(a0), np.atleast_2d(a1)
    b0, b1 = np.broadcast_to(b0, a0.shape), np.broadcast_to(b1, a0.shape)
    d1, d2 = orient(b0, b1, a0), orient(b0, b1, a1)
    d3, d4 = orient(a0, a1, b0), orient(a0, a1, b1)
    return (d1 * d2 < 0) & (d3 * d4 < 0)


def outside(boxes: np.ndarray, safe: Rect) -> np.ndarray:
    x0, y0, x1, y1 = safe
    return (
        np.maximum(0, x0 - boxes[:, 0]) + np.maximum(0, boxes[:, 2] - x1)
        + np.maximum(0, y0 - boxes[:, 1]) + np.maximum(0, boxes[:, 3] - y1)
    )  # fmt: skip


def exclusion_radius(a: OnScreen) -> float:
    """Around each aircraft no label may come: its drawn size plus a margin,
    at least 60 px."""
    return max(60.0, 0.5 * a.size + 18.0)


# --- one moment ----------------------------------------------------------------


@dataclass
class Moment:
    """Everything placement looks at, at one time (reference px)."""

    t: float
    aircraft: list[OnScreen]
    velocity: list[np.ndarray]  # screen motion of each aircraft, px/s
    specs: dict[int, LabelSpec]  # labels to place, by aircraft index
    los: tuple[np.ndarray, np.ndarray] | None  # trimmed line of sight
    pair: tuple[int, int] | None
    readout: tuple[float, float] | None  # readout size, or None for no readout
    keepouts: list[Rect]
    safe: Rect
    avoid: np.ndarray  # trail points to keep labels off (N, 2)
    lengths: Sequence[float] = (70.0, 110.0, 150.0)
    gap: float = 8.0


@dataclass
class Candidates:
    params: np.ndarray  # (K, 2): angle, length
    boxes: np.ndarray  # (K, 4)
    starts: np.ndarray  # (K, 2)
    ends: np.ndarray  # (K, 2)


def label_candidates(m: Moment, i: int, angles: Sequence[float] = ANGLES) -> Candidates:
    a = m.aircraft[i]
    spec = m.specs[i]
    params = np.array([(ang, ln) for ang in angles for ln in m.lengths], dtype=np.float64)
    reach = a.support_many(unit_vector(params[:, 0]))
    boxes, starts, ends = [], [], []
    for (ang, ln), r in zip(params, reach, strict=True):
        box, s, e = label_box(a.xy, r, ang, ln, spec, m.gap)
        boxes.append(box)
        starts.append(s)
        ends.append(e)
    return Candidates(params, np.array(boxes), np.array(starts), np.array(ends))


def label_costs(
    m: Moment,
    i: int,
    c: Candidates,
    others: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = (),
    readout: np.ndarray | None = None,
) -> np.ndarray:
    """Cost of each candidate place of label ``i``. ``others`` are the other
    labels' (box, leader start, leader end) as placed; ``readout`` its box."""
    return label_clash(m, i, c, others, readout) + _label_taste(m, i, c)


def label_clash(
    m: Moment,
    i: int,
    c: Candidates,
    others: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = (),
    readout: np.ndarray | None = None,
) -> np.ndarray:
    """The part of the cost that marks a place as covering something: an
    aircraft, the line of sight, another label or the readout, the safe area's
    edge. Also checked along the way when a label moves (``SWEEP_STEP``)."""
    boxes = c.boxes
    cost = np.zeros(len(boxes))
    for j, other in enumerate(m.aircraft):
        if not other.visible:
            continue
        cost += 40 * circle_depth(other.xy, exclusion_radius(other), boxes)
        cost += 20 * points_in(other.points, boxes, pad=10)
        if j != i:
            x0, y0, x1, y1 = other.bbox
            cost += 6 * segment_in_boxes(c.starts, c.ends, np.array([x0, y0, x1, y1]), pad=12)
    if m.los is not None:
        cost += 30 * segment_in_boxes(m.los[0], m.los[1], boxes, pad=14)
    cost += 200 * outside(boxes, m.safe)
    for box, s, e in others:
        cost += 0.6 * rect_overlap_area(boxes, box, pad=24)
        cost += 500 * segments_cross(c.starts, c.ends, s, e)
        cost += 30 * segment_in_boxes(c.starts, c.ends, box, pad=8)
        cost += 30 * segment_in_boxes(s, e, boxes, pad=8)
    if readout is not None:
        cost += 0.6 * rect_overlap_area(boxes, readout, pad=24)
        cost += 30 * segment_in_boxes(c.starts, c.ends, readout, pad=8)
    return cost


def _label_taste(m: Moment, i: int, c: Candidates) -> np.ndarray:
    """Preferences: off the title and clock, off the recent trail, short
    leaders, behind the motion, away from (and square to) the opponent."""
    a = m.aircraft[i]
    boxes = c.boxes
    cost = np.zeros(len(boxes))
    for r in m.keepouts:
        cost += 0.05 * rect_overlap_area(boxes, np.array(r), pad=24)
    cost += 2 * points_in(m.avoid, boxes)
    cost += 0.8 * c.params[:, 1]
    u = unit_vector(c.params[:, 0])
    v = m.velocity[i]
    speed = float(np.linalg.norm(v))
    if speed > 1e-6:
        cost += 60 * (u @ (v / speed))  # trail behind the motion
    if m.pair is not None and i in m.pair:
        o = m.aircraft[m.pair[1] if m.pair[0] == i else m.pair[0]]
        d = o.xy - a.xy
        n = float(np.linalg.norm(d))
        if o.visible and n > 0:
            cost += 50 * (u @ (d / n))  # away from the other aircraft
            if n < 150 + 0.5 * (a.size + o.size):
                perp = np.array([-d[1], d[0]]) / n
                cost += 120 * (1 - np.abs(u @ perp))  # square to the line between them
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


def sweep_costs(m: Moment, i: int, others=(), readout=None) -> np.ndarray:
    """(K, K): the worst clash a label meets moving from one candidate place
    to another at this moment, turning the short way round its aircraft at
    the longer of the two leader lengths."""
    lengths = list(m.lengths)
    fine = label_candidates(m, i, SWEEP_ANGLES)
    clash = label_clash(m, i, fine, others, readout).reshape(len(SWEEP_ANGLES), len(lengths))
    # worst over each arc, per length: (A, A, L)
    worst = np.where(ARCS[..., None], clash[None, None], -np.inf).max(axis=2)
    k = len(ANGLES) * len(lengths)
    ang = np.repeat(np.arange(len(ANGLES)), len(lengths))
    ln = np.tile(np.arange(len(lengths)), len(ANGLES))
    longer = np.maximum(ln[:, None], ln[None, :])
    out = worst[ang[:, None], ang[None, :], longer]
    out[np.arange(k), np.arange(k)] = 0.0
    return out


def readout_candidates(m: Moment) -> tuple[np.ndarray, np.ndarray]:
    """(K, 2) (along, off) and (K, 4) boxes; the line runs between the aircraft centres."""
    a, b = m.aircraft[m.pair[0]].xy, m.aircraft[m.pair[1]].xy
    params = READOUT_PARAMS
    boxes = np.array([readout_box(a, b, al, lv, m.readout) for al, lv in params])
    return params, boxes


def readout_costs(
    m: Moment, params: np.ndarray, boxes: np.ndarray, labels: Sequence = ()
) -> np.ndarray:
    a, b = m.aircraft[m.pair[0]].xy, m.aircraft[m.pair[1]].xy
    centre = (a + b) / 2
    shift = np.hypot((boxes[:, 0] + boxes[:, 2]) / 2 - centre[0], (boxes[:, 1] + boxes[:, 3]) / 2
                     - centre[1])  # fmt: skip
    cost = 0.6 * shift
    for other in m.aircraft:
        if other.visible:
            cost += 20 * points_in(other.points, boxes, pad=12)
            cost += 40 * circle_depth(other.xy, 0.5 * other.size + 10, boxes)
    for r in m.keepouts:
        cost += 0.05 * rect_overlap_area(boxes, np.array(r), pad=24)
    cost += 200 * outside(boxes, m.safe)
    for box, s, e in labels:
        cost += 0.6 * rect_overlap_area(boxes, box, pad=40)
        cost += 30 * segment_in_boxes(s, e, boxes, pad=8)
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
    for t in range(1, t_n):
        free_step = np.zeros((k, k))  # a cut: any state may follow any other at no cost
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
    move: Callable[[int, int], float] | None = None,
) -> np.ndarray:  # fmt: skip
    """Give every stay shorter than ``dwell`` (not at the ends of the flight
    and not ended by a cut) to the cheaper of its neighbours. With ``move``
    (the easing time from one state to another), a stay must also leave
    room for the move out of it: ``dwell`` + move."""
    path = path.copy()
    for _ in range(len(path)):
        runs = _runs(path)
        changed = False
        for n, (s, e) in enumerate(runs):
            if n == 0 or n == len(runs) - 1:
                continue
            if free[s] or (e < len(path) and free[e]):
                continue
            need = dwell + (move(int(path[s]), int(path[e])) if move is not None else 0.0)
            if times[e] - times[s] >= need - 1e-9:
                continue
            before, after = path[s - 1], path[e]
            c_before = costs[s:e, before].sum()
            c_after = costs[s:e, after].sum()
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

    def duration(self, here: np.ndarray, there: np.ndarray) -> float:
        """How long a move eases: ``ease``, longer for a label turning far
        round its aircraft or changing sides (it would sweep fast otherwise).
        A move never starts before the previous one has ended, so a short
        stay shortens it again."""
        if not self.angular:  # readout: along the line of sight, level off it
            along, level = abs(there[0] - here[0]), abs(there[1] - here[1])
            return self.ease * max(1.0, along / READOUT_EASE_ALONG, level)
        turn = abs((there[0] - here[0] + 180.0) % 360.0 - 180.0)
        side = abs(box_side(there[0]) - box_side(here[0]))
        return self.ease * max(1.0, turn / TURN_EASE_DEG, SIDE_EASE * side)

    def at(self, t: float) -> np.ndarray:
        """Parameters at time ``t``, eased into the next place before it is due."""
        k = int(np.clip(np.searchsorted(self.times, t + 1e-9, side="right") - 1, 0,
                        len(self.times) - 1))  # fmt: skip
        here = self.params[self.states[k]]
        nxt = k + 1
        while nxt < len(self.states) and self.states[nxt] == self.states[k]:
            nxt += 1
        if nxt >= len(self.states) or self.free[nxt] or self.ease <= 0:
            return here.copy()
        due = self.times[nxt]
        there = self.params[self.states[nxt]]
        begin = due - self.duration(here, there)
        last_cut = max((c for c in self.cuts if c <= t + 1e-9), default=-math.inf)
        first = k
        while first > 0 and self.states[first - 1] == self.states[k]:
            first -= 1
        arrived = self.times[first] if first > 0 else -math.inf  # the last move ended here
        begin = max(begin, last_cut, arrived)
        if t < begin or due <= begin:
            return here.copy()
        s = smootherstep((t - begin) / (due - begin))
        out = here + (there - here) * s
        if self.angular:
            turn = (there[0] - here[0] + 180.0) % 360.0 - 180.0
            out[0] = here[0] + turn * s
        return out


@dataclass
class Plan:
    labels: dict[int, Track]
    readout: Track | None


def plan(
    moments: Sequence[Moment],
    dwell: float = 0.5,
    ease: float = 0.3,
    cuts: Sequence[float] = (),
    rounds: int = 2,
) -> Plan:
    """Plan every label and the readout over ``moments`` (in time order)."""
    times = np.array([m.t for m in moments])
    free = np.zeros(len(times), bool)
    for c in cuts:
        k = np.searchsorted(times, c - 1e-9)
        if 0 < k < len(times):
            free[k] = True
    keys = sorted({i for m in moments for i in m.specs})
    cands = [{i: label_candidates(m, i) for i in m.specs} for m in moments]
    has_readout = any(m.readout is not None and m.pair is not None for m in moments)
    rcands = [readout_candidates(m) if m.readout is not None and m.pair is not None else None
              for m in moments]  # fmt: skip
    k_labels = len(ANGLES) * len(moments[0].lengths) if moments else 0
    label_paths: dict[int, np.ndarray] = {}
    readout_path: np.ndarray | None = None
    k_readout = len(READOUT_PARAMS)
    lengths = moments[0].lengths if moments else ()
    label_params = np.array([(a, ln) for a in ANGLES for ln in lengths])
    if len(label_params):
        a = label_params[:, 0]
        turn = np.abs((a[None, :] - a[:, None] + 180.0) % 360.0 - 180.0)
        turns = TURN_COST * turn / 180.0
    else:
        turns = None
    shape = Track(np.zeros(1), np.zeros(1, int), label_params, np.zeros(1, bool), ease, True)

    def label_move(a: int, b: int) -> float:
        return shape.duration(label_params[a], label_params[b]) - ease

    rshape = Track(np.zeros(1), np.zeros(1, int), READOUT_PARAMS, np.zeros(1, bool), ease, False)

    def readout_move(a: int, b: int) -> float:
        return rshape.duration(READOUT_PARAMS[a], READOUT_PARAMS[b]) - ease

    # Where each planned label and the readout really are at each step: on
    # their way (eased) between places, as drawn, not only at the places.
    eased: dict[int, dict[int, tuple]] = {}
    eased_readout: dict[int, np.ndarray] = {}

    def ease_labels(i: int, path: np.ndarray) -> None:
        track = Track(times, path, label_params, free, ease, True, list(cuts))
        eased[i] = {}
        for n, m in enumerate(moments):
            if i in m.specs and m.aircraft[i].visible:
                angle, length = track.at(float(times[n]))
                reach = m.aircraft[i].support(unit_vector(angle))
                box, s0, e0 = label_box(m.aircraft[i].xy, reach, angle, length, m.specs[i], m.gap)
                eased[i][n] = (np.array(box), s0, e0)

    def ease_readout(path: np.ndarray) -> None:
        track = Track(times, path, READOUT_PARAMS, free, ease, False, list(cuts))
        eased_readout.clear()
        for n, m in enumerate(moments):
            if rcands[n] is not None:
                along, level = track.at(float(times[n]))
                a, b = m.aircraft[m.pair[0]].xy, m.aircraft[m.pair[1]].xy
                eased_readout[n] = np.array(readout_box(a, b, along, level, m.readout))

    def placed(n: int, skip: int | None) -> list:
        return [e[n] for j, e in eased.items() if j != skip and n in e]

    for _ in range(rounds):
        for i in keys:
            costs = np.zeros((len(moments), k_labels))
            sweep = np.zeros((len(moments), k_labels, k_labels))
            for n, m in enumerate(moments):
                if i not in m.specs or not m.aircraft[i].visible:
                    continue
                rbox = eased_readout.get(n)
                costs[n] = label_costs(m, i, cands[n][i], placed(n, i), rbox)
                sweep[n] = sweep_costs(m, i, placed(n, i), rbox)
            path = viterbi(costs, SWITCH_COST, free, turns, sweep)
            label_paths[i] = enforce_dwell(path, costs, times, dwell, free, label_move)
            ease_labels(i, label_paths[i])
        if has_readout:
            costs = np.zeros((len(moments), k_readout))
            for n, m in enumerate(moments):
                if rcands[n] is not None:
                    costs[n] = readout_costs(m, *rcands[n], placed(n, None))
            path = viterbi(costs, SWITCH_COST, free)
            readout_path = enforce_dwell(path, costs, times, dwell, free, readout_move)
            ease_readout(readout_path)
    labels = {
        i: Track(times, p, label_params, free, ease, True, list(cuts))
        for i, p in label_paths.items()
    }
    readout = None
    if readout_path is not None:
        readout = Track(times, readout_path, READOUT_PARAMS, free, ease, False, list(cuts))
    return Plan(labels, readout)


def plan_times(duration: float, cuts: Sequence[float] = (), step: float = STEP_S) -> np.ndarray:
    """The planning grid: every ``step`` from 0 to the end, plus the cuts."""
    n = max(1, math.ceil(duration / step - 1e-9))
    grid = np.arange(n + 1) * step
    grid[-1] = min(grid[-1], duration)
    return np.unique(np.concatenate([grid, [c for c in cuts if 0 < c < duration]]))


MomentFactory = Callable[[float], Moment]

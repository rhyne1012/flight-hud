"""The scene's 2D overlay: measurement, held digits, states, placement, drawing.

Everything here is synthetic. Measurement is checked against hand-computed
values on straight and circling tracks. Placement and drawing use two
aircraft on crossing circles seen by a fit camera; they need no GPU (the
projection and the plan are plain numpy, drawing is skia), except the
reference images and the frame-equals-clip check on rendered frames, which
take the ``gpu`` fixture.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from flight_replay.scene.overlay.config import OverlayConfig
from flight_replay.scene.overlay.hold import Held, counter, hold
from flight_replay.scene.overlay.measure import KT_MS, Craft, Measures, load_factor
from flight_replay.scene.overlay.state import (
    AMBER,
    GREEN,
    MINUS,
    bar_colors,
    craft_state,
    signed,
    units,
)
from flight_replay.scene.scoring import ScoringRule, in_zone, nose_axis, off_angle

G = 9.80665
BLUE = (0, 114, 178, 255)


# --- the scoring rule --------------------------------------------------------------


def test_nose_axis_and_off_angle():
    assert np.allclose(nose_axis(np.array(0.0), np.array(0.0)), [1, 0, 0])
    assert np.allclose(nose_axis(np.array(0.0), np.radians(90.0)), [0, 1, 0], atol=1e-12)
    assert np.allclose(nose_axis(np.radians(30.0), np.array(0.0)), [math.cos(math.pi / 6), 0,
                       -0.5])  # fmt: skip
    nose = np.array([1.0, 0.0, 0.0])
    assert off_angle(nose, np.array([10.0, 0.0, 0.0])) == pytest.approx(0.0)
    assert off_angle(nose, np.array([10.0, 10.0, 0.0])) == pytest.approx(45.0)
    assert off_angle(nose, np.array([-3.0, 0.0, 0.0])) == pytest.approx(180.0)
    assert off_angle(nose, np.array([0.0, 0.0, -5.0])) == pytest.approx(90.0)
    assert np.isnan(off_angle(nose, np.zeros(3)))


def test_zone_boundaries():
    """Strictly inside the half angle; range inclusive at both ends."""
    rule = ScoringRule()
    off = np.array([9.99, 10.0, 5.0, 5.0, 5.0, 5.0, np.nan])
    d = np.array([30.0, 30.0, 20.0, 40.0, 19.99, 40.01, 30.0])
    assert in_zone(off, d, rule).tolist() == [True, False, True, True, False, False, False]


# --- measurement --------------------------------------------------------------------


class FakeFlight:
    """Just enough of FlightData for ``Measures``: named channels on one time base."""

    def __init__(self, t: np.ndarray, channels: dict[str, np.ndarray]) -> None:
        self.t = t
        self.channels = channels

    def has(self, name: str) -> bool:
        return name in self.channels

    def sample_many(self, times, names):
        return {n: np.interp(times, self.t, self.channels[n]) for n in names}

    def __getitem__(self, name):
        class _S:
            t = self.t

        return _S()


def straight(t, north0, speed, alt):
    """Level flight due north: NED positions and level attitudes."""
    ned = np.stack([north0 + speed * t, np.zeros_like(t), np.full_like(t, -alt)], axis=-1)
    rot = np.repeat(np.eye(3)[None], len(t), axis=0)
    return ned, rot


def chase_measures(source="auto", file_channels=None) -> Measures:
    """A (20 m/s, 100 m up) behind B (15 m/s, 100 m up), 30 m apart at t = 0."""
    t = np.arange(0, 4.001, 0.1)
    crafts = []
    for key, north0, speed in (("A", 0.0, 20.0), ("B", 30.0, 15.0)):
        ch = {"lat": t}
        if file_channels:
            ch.update(file_channels[key])
        crafts.append(
            Craft(key, FakeFlight(t, ch), lambda ts, n=north0, s=speed: straight(ts, n, s, 100.0))
        )
    return Measures(crafts, 4.0, pair=(0, 1), source=source)


def test_measures_by_hand():
    m = chase_measures()
    i = m.index(1.0)
    assert m.speed[0, i] == pytest.approx(20.0)
    assert m.speed[1, i] == pytest.approx(15.0)
    assert m.height[0, i] == pytest.approx(100.0)
    assert m.range[i] == pytest.approx(25.0)  # 30 - (20 - 15) * 1
    assert m.closure[i] == pytest.approx(5.0)  # the range shrinks at 5 m/s
    assert m.off[0, i] == pytest.approx(0.0)  # B dead ahead of A
    assert m.off[1, i] == pytest.approx(180.0)  # A dead astern of B
    assert m.g[0, m.index(2.0)] == pytest.approx(1.0)  # level flight
    assert np.isnan(m.g[0, 0])  # not measurable at the start of the data
    # The range is 20..30 m from 0 to 2 s: A scores, B never does.
    assert m.score_source == "computed"
    assert m.scoring[0, m.index(1.0)] and not m.scoring[0, m.index(2.5)]
    assert not m.scoring[1].any()
    assert m.at(m.score[0], 3.0) == pytest.approx(2.05, abs=0.051)
    assert m.won(0, 1.1) and not m.won(0, 0.9) and not m.won(1, 3.0)


def test_scoring_from_the_file_and_its_errors():
    t = np.arange(0, 4.001, 0.1)
    file = {
        "A": {"user.Scoring": (t < 0.5).astype(float), "user.ScoreTime": np.minimum(t, 0.5)},
        "B": {"user.Scoring": np.zeros_like(t), "user.ScoreTime": np.zeros_like(t)},
    }
    m = chase_measures("auto", file)
    assert m.score_source == "file"
    assert m.at(m.score[0], 3.0) == pytest.approx(0.5)
    assert chase_measures("computed", file).score_source == "computed"
    with pytest.raises(ValueError, match=r"user\.Scoring"):
        chase_measures("file")


def test_load_factor_in_a_steady_turn():
    """A level turn at 20 m/s on a 40 m radius: a = 10 m/s^2, bank atan(a / g),
    load factor sqrt(1 + (a / g)^2)."""
    v, r = 20.0, 40.0
    a = v * v / r
    bank = math.atan(a / G)
    t = np.arange(0, 6.001, 0.1)
    psi = v / r * t
    ned = np.stack([r * np.sin(psi), r * (1 - np.cos(psi)), np.full_like(t, -50.0)], axis=-1)
    rot = []
    for p in psi:
        cz, sz = math.cos(p), math.sin(p)
        cx, sx = math.cos(bank), math.sin(bank)
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        rot.append(rz @ rx)
    n = load_factor(t, ned, np.array(rot))
    inside = np.isfinite(n)
    assert inside.sum() == len(t) - 8  # 0.4 s at each end cannot be measured
    assert np.allclose(n[inside], math.sqrt(1 + (a / G) ** 2), atol=0.01)


def test_load_factor_not_across_a_gap():
    t = np.concatenate([np.arange(0, 2.0, 0.1), np.arange(3.0, 5.0, 0.1)])
    ned, rot = straight(t, 0.0, 20.0, 100.0)
    n = load_factor(t, ned, rot)
    assert np.isnan(n[(t > 1.65) & (t < 3.25)]).all()
    assert np.allclose(n[(t > 0.4) & (t < 1.55)], 1.0)


# --- held digits ------------------------------------------------------------------------


def test_hold_keeps_the_last_digit_still():
    """A value wandering by less than the band keeps its digits."""
    v = 120.0 + 0.45 * np.sin(np.arange(40))
    assert set(hold(v, 1.0).tolist()) == {120.0}
    assert hold(np.array([10.0, 10.55, 10.65, 10.0]), 1.0, fast=None).tolist() == [10, 10, 11, 10]


def test_hold_coarser_while_moving_fast():
    v = np.arange(0, 40, 2.6)  # 2.6 steps a tick = 10.4 a second
    shown = hold(v, 1.0, rate=4.0)
    assert (np.asarray(shown[4:]) % 2 == 0).all()


def test_held_changes_at_most_four_times_a_second():
    h = Held(lambda ts: 100 * ts, 5.0, 1.0)
    ts = np.arange(0, 5, 1 / 60)
    shown = np.array([h.at(t) for t in ts])
    changes = ts[1:][np.diff(shown) != 0]
    assert len(changes) <= 4 * 5 + 1
    assert np.all(np.diff(changes) >= 0.25 - 1e-9)
    # look-ahead half a tick: at 1.0 s the shown value is the one at 1.125 s
    assert h.at(1.0) == pytest.approx(112, abs=2)


def test_counter_floors_to_tenths():
    assert counter(0.29999) == pytest.approx(0.2)
    assert counter(0.3) == pytest.approx(0.3)
    assert counter(0.99) == pytest.approx(0.9)


def test_signed_and_units():
    assert signed(3.0) == "+3"
    assert signed(-3.0) == MINUS + "3"
    assert signed(0.0) == "0"
    assert signed(math.nan) == "--"
    u = units("aviation", "m")
    assert u.speed == (KT_MS, "KT")
    assert units("metric", "m").speed[1] == "KM/H"


# --- scoring states ---------------------------------------------------------------------


def test_states_and_bar_colours():
    # scoring: green; being scored on: amber; both: split, green on top
    s = craft_state(True, False, False, False, 0.4, 0.0)
    assert bar_colors(s, BLUE) == [GREEN]
    victim = craft_state(False, False, True, False, 0.0, 0.4)
    assert victim.hit and bar_colors(victim, BLUE) == [AMBER]
    both = craft_state(True, False, True, False, 0.4, 0.2)
    assert bar_colors(both, BLUE) == [GREEN, AMBER]
    idle = craft_state(False, False, False, False, 0.3, 0.2)
    assert bar_colors(idle, BLUE) == [BLUE]
    assert bar_colors(None, BLUE) == [BLUE]
    # after a win the colours stop, the designator (on_target) stays while the zone holds
    won = craft_state(True, True, False, False, 1.0, 0.2)
    assert won.won and not won.scoring and won.on_target
    assert bar_colors(won, BLUE) == [BLUE]
    loser = craft_state(False, False, True, True, 0.2, 1.0)
    assert not loser.hit and bar_colors(loser, BLUE) == [BLUE]


def test_hit_row_follows_the_opponent_scoring():
    """Time against an aircraft is the opponent's time on target: shown while
    above zero, amber (state.hit) only while it grows."""
    from flight_replay.scene.overlay.state import Readouts

    m = chase_measures()
    r = Readouts(m, units("aviation", "m"))
    s = r.state(1, 0.5)  # A scores on B
    assert s.hit and s.against == pytest.approx(0.5) and s.aim == 0.0
    later = r.state(1, 3.0)  # A has won: B's HIT stays, no longer amber
    assert not later.hit and later.against >= 1.0
    assert r.state(0, 3.0).won


# --- the synthetic duel for placement and drawing ----------------------------------------


def duel_scene(config: OverlayConfig | None = None, size=(960, 540), seconds=10.0, shots=None):
    """Two aircraft on crossing circles under a fit camera (or ``shots``:
    ``Shot``s; a shot without blend is a cut), and their overlay (no
    renderer: the projector works from the tracks alone)."""
    pytest.importorskip("trimesh")
    from flight_replay.scene.camera import Director, Fit, Tracks
    from flight_replay.scene.model import placeholder_model
    from flight_replay.scene.overlay import Member, Overlay
    from flight_replay.scene.renderer import Aircraft
    from flight_replay.scene.screen import Projector
    from tests.test_scene_reference import circling_flight

    model = placeholder_model(2.0)
    flights = [
        circling_flight(radius=60.0, climb=0.0, alt=100.0, duration=seconds + 1),
        circling_flight(radius=60.0, climb=0.0, alt=104.0, heading0=180.0, turn=-1,
                        centre_ne=(0.0, 70.0), duration=seconds + 1),
    ]  # fmt: skip
    aircraft = [
        Aircraft(f, model, name=n, key=k, color=c, scale=4.0, trail_s=4.0)
        for f, n, k, c in zip(flights, "AB", ("101", "102"), ("#0072B2", "#D55E00"), strict=True)
    ]
    origin = (0.0, 0.0, 0.0)
    tracks = Tracks([ac.subject(origin, str(i)) for i, ac in enumerate(aircraft)],
                    size[0] / size[1])  # fmt: skip
    if shots is None:
        director = Director.single(Fit(bearing=200.0, elevation=60.0, margin=0.45))
    else:
        director = Director(shots)
    cuts = [s.start for s in director.shots[1:] if s.blend <= 0]
    projector = Projector(aircraft, origin, size, lambda t: director.view(t, tracks), tracks.keys)
    members = [Member(a.key, a.name, f"pilot {a.name}", a.color, a.trail_s) for a in aircraft]
    config = config or OverlayConfig.model_validate(
        {"title": {"text": "Synthetic duel", "subtitle": "two circles"}}
    )
    return aircraft, Overlay(config, members, projector, flights, seconds, cuts)


def directed_shots():
    """Cuts and blends between camera modes over the synthetic duel: a side
    view, a cut to a chase of A (B leaves and re-enters the frame), a blend
    to a top view through the merge, a cut to a chase of B, a blend back to
    a side view."""
    from flight_replay.scene.camera import Chase, Fit, Shot, Top

    return [
        Shot(0.0, Fit(bearing=200.0, elevation=25.0, margin=0.25)),
        Shot(2.0, Chase(target="101", range=22.0, elevation=15.0, bearing=-40.0, fov=55.0)),
        Shot(4.0, Top(margin=0.3), blend=1.5),
        Shot(6.3, Chase(target="102", range=25.0, elevation=12.0, fov=50.0)),
        Shot(8.0, Fit(bearing=100.0, elevation=20.0, margin=0.3), blend=1.5),
    ]


def placement_faults(ov, times) -> list[tuple[float, object, str]]:
    """Every fault of the overlay's placement at ``times``, as drawn: a label
    or the readout outside the safe area, over the title or clock, over
    another label or the readout, over an aircraft or a designator square;
    a label at rest over the line of sight (moving, it may cross it)."""
    from flight_replay.scene.overlay.placement import (
        los_segment,
        outside,
        points_in,
        rect_overlap_area,
        segment_in_boxes,
    )

    plan = ov.plan()
    out = []
    for t in times:
        t = float(t)
        on, labels, rbox = _boxes_at(ov, t)
        boxes = {i: np.array(b[0]) for i, b in labels.items()}
        if rbox is not None:
            boxes["readout"] = np.array(rbox)
        squares = [np.array(q) for q in ov.squares(t, on)]
        seg = los_segment(on[0], on[1], ov.config.label.gap)
        for k, box in boxes.items():
            if outside(box, ov.safe) > 1e-6:
                out.append((t, k, "outside the safe area"))
            if any(rect_overlap_area(box, np.array(r)) > 0 for r in ov.keepouts):
                out.append((t, k, "over the title or clock"))
            for k2, other in boxes.items():
                if k2 != k and rect_overlap_area(box, other) > 0:
                    out.append((t, k, f"over {k2}"))
            for a in on:
                if a.visible and points_in(a.points, box[None])[0] > 0:
                    out.append((t, k, f"over aircraft {a.key}"))
            if any(rect_overlap_area(box, q) > 0 for q in squares):
                out.append((t, k, "over a designator square"))
            at_rest = k != "readout" and not _moving(plan.labels[k], t)
            if seg is not None and at_rest and segment_in_boxes(seg[0], seg[1], box) > 0:
                out.append((t, k, "on the line of sight at rest"))
    return out


@pytest.fixture(scope="module")
def duel():
    return duel_scene()


def _boxes_at(ov, t):
    from flight_replay.scene.overlay.layer import scaled

    on = [scaled(o, 1 / ov.u) for o in ov.projector.at(t)]
    labels, rbox = ov.placed(t, on)
    return on, labels, rbox


def _moving(track, t: float) -> bool:
    """Whether a planned element is on its way between two places at ``t``."""
    return bool(track.evaluate([t])[1][0])


def test_placement_keeps_clear(duel):
    """At every 1/30 s and every 1/120 s: no label or readout over an
    aircraft, a designator square, another label or the readout, the title
    or clock, or outside the safe area; no label at rest over the line of
    sight. A label on its way round its aircraft may pass over the line of
    sight: it must cross it to get from one side of it to the other."""
    _, ov = duel
    assert placement_faults(ov, np.arange(0.0, 10.0, 1 / 30)) == []
    assert placement_faults(ov, np.arange(0.0, 10.0, 1 / 120)) == []


SCORING_ZONE = {"max_range": 150.0, "half_angle": 12.0}  # A scores on B from about 6.4 s


@pytest.mark.parametrize("offscreen", ["edge", "hide"])
def test_placement_keeps_clear_through_cuts_and_blends(offscreen):
    """The same at every frame (and every 1/120 s) of a clip with cuts and
    blends between camera modes, an aircraft leaving the frame and the
    designator square, including the first frame after each cut and every
    frame of every move."""
    config = OverlayConfig.model_validate(
        {"title": {"text": "Synthetic duel", "subtitle": "cuts and blends"},
         "scoring": SCORING_ZONE, "label": {"offscreen": offscreen}}
    )  # fmt: skip
    _, ov = duel_scene(config, shots=directed_shots())
    plan = ov.plan()
    assert sum(np.count_nonzero(np.diff(t.states)) for t in plan.labels.values()) > 0
    times = np.unique(np.concatenate([np.arange(0.0, 10.0, 1 / 120), ov.cuts]))
    assert placement_faults(ov, times) == []


def leader_faults(ov, times) -> list[tuple[float, object, str]]:
    """Every fault of the leaders as drawn at ``times``: a leader that does
    not end on its own block's border, runs through its own block (its
    plate or text) or through another block or the readout, starts inside
    a designator square or passes through one."""
    from flight_replay.scene.overlay.placement import clip_line

    def through(p, q, rect, inset: float) -> bool:
        r = (rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset)
        part = clip_line(p, q, r)
        return part is not None and float(np.linalg.norm(part[1] - part[0])) > 1e-6

    out = []
    for t in times:
        t = float(t)
        on, labels, rbox = _boxes_at(ov, t)
        squares = ov.squares(t, on)
        for i, (box, start, end, _) in labels.items():
            start, end = np.asarray(start), np.asarray(end)
            near = np.clip(end, box[:2], box[2:])
            if np.hypot(*(end - near)) > 1e-6 or (
                min(end[0] - box[0], box[2] - end[0], end[1] - box[1], box[3] - end[1]) > 1e-6
            ):
                out.append((t, i, "leader does not end on its block's border"))
            if through(start, end, box, 1e-3):
                out.append((t, i, "leader through its own block"))
            others = [b for k, (b, *_) in labels.items() if k != i]
            if rbox is not None:
                others.append(rbox)
            if any(through(start, end, b, 0.0) for b in others):
                out.append((t, i, "leader through another block"))
            for q in squares:
                inner = (q[0] + 0.5, q[1] + 0.5, q[2] - 0.5, q[3] - 0.5)
                if np.all(start > inner[:2]) and np.all(start < inner[2:]):
                    out.append((t, i, "leader starts inside a designator square"))
                elif through(start, end, q, 0.5):
                    out.append((t, i, "leader through a designator square"))
    return out


@pytest.mark.parametrize(
    "style,offscreen",
    [("block", "edge"), ("block", "hide"), ("outline", "edge"), ("chip", "edge")],
)
def test_leaders_keep_off_the_blocks_through_cuts_and_blends(style, offscreen):
    """At every frame (30 fps, and the first frame after each cut) of a clip
    with cuts and blends, an aircraft leaving the frame (its label pinned to
    the frame's edge) and designator squares: each leader ends on its own
    block's border and runs through no block, its own included, and stops
    at the border of a designator square round its aircraft."""
    config = OverlayConfig.model_validate(
        {"title": {"text": "Synthetic duel", "subtitle": "cuts and blends"},
         "scoring": SCORING_ZONE, "label": {"style": style, "offscreen": offscreen}}
    )  # fmt: skip
    _, ov = duel_scene(config, shots=directed_shots())
    times = np.unique(np.concatenate([np.arange(0.0, 10.0, 1 / 30), ov.cuts]))
    assert leader_faults(ov, times) == []


def test_leader_attaches_at_the_nearest_point_of_its_block():
    """The leader runs along the line from the aircraft (or, off screen,
    the frame's edge) to the nearest point of the block, from just outside
    the drawn aircraft, or from the border of a square round it."""
    from flight_replay.scene.overlay.placement import leader

    pts = np.array([[-10.0, -5.0], [10.0, 5.0], [0.0, 8.0]])
    xy = np.zeros(2)
    box = np.array([40.0, 30.0, 140.0, 90.0])  # below right: the top-left corner is nearest
    start, end = leader(xy, pts, box, gap=8.0)
    assert np.allclose(end, [40.0, 30.0])
    d = end / np.linalg.norm(end)
    assert np.allclose(start, d * (max(pts @ d) + 8.0))
    box = np.array([40.0, -20.0, 140.0, 40.0])  # level with it: the near side
    assert np.allclose(leader(xy, pts, box, 8.0)[1], [40.0, 0.0])
    square = np.array([-25.0, -25.0, 25.0, 25.0])  # a designator square round the aircraft
    start, end = leader(xy, pts, box, 8.0, square)
    assert np.allclose(start, [25.0, 0.0]) and np.allclose(end, [40.0, 0.0])
    start, end = leader(xy, pts, np.array([5.0, -20.0, 140.0, 40.0]), 8.0)  # no room
    assert np.allclose(start, end)


def test_offscreen_label_at_the_frame_edge():
    """In a chase of A, B leaves the frame: with ``offscreen = "edge"`` its
    label stays inside the safe area with its leader pointing to where B
    is; with "hide" it has none."""
    from flight_replay.scene.camera import Chase, Shot

    shots = [Shot(0.0, Chase(target="101", range=22.0, elevation=15.0, fov=40.0))]
    seen = {}
    for mode in ("edge", "hide"):
        config = OverlayConfig.model_validate({"label": {"offscreen": mode}})
        _, ov = duel_scene(config, shots=shots)
        w, h = ov.frame[2], ov.frame[3]
        for t in np.arange(0.0, 10.0, 0.1):
            on, labels, _ = _boxes_at(ov, float(t))
            b = on[1]
            if not b.visible or (0 <= b.xy[0] <= w and 0 <= b.xy[1] <= h):
                continue
            seen[mode] = seen.get(mode, 0) + 1
            if mode == "hide":
                assert 1 not in labels
                continue
            box, start, end, _ = labels[1]
            x0, y0, x1, y1 = ov.safe
            assert x0 - 1e-6 <= box[0] and box[2] <= x1 + 1e-6, t
            assert y0 - 1e-6 <= box[1] and box[3] <= y1 + 1e-6, t
            leader = np.asarray(start) - np.asarray(end)  # from the box towards the aircraft
            towards = b.xy - np.asarray(end)
            assert leader @ towards > 0, t
    assert seen.get("edge", 0) > 3 and seen.get("hide", 0) > 3


def test_placement_never_jumps(duel):
    """Between frames 1/240 s apart, a label moves (relative to its aircraft)
    by at most a few reference pixels; over the clip it moves only a few times."""
    _, ov = duel
    prev = None
    worst = 0.0
    for t in np.arange(0.0, 10.0, 1 / 240):
        on, labels, rbox = _boxes_at(ov, t)
        cur = {i: np.array(b[0])[:2] - on[i].xy for i, b in labels.items()}
        if rbox is not None:
            cur["r"] = np.array(rbox)[:2] - (on[0].xy + on[1].xy) / 2
        if prev is not None:
            for k in cur.keys() & prev.keys():
                worst = max(worst, float(np.abs(cur[k] - prev[k]).max()))
        prev = cur
    assert worst < 12.0
    for track in ov.plan().labels.values():
        assert np.count_nonzero(np.diff(track.states)) <= 8


def test_frame_depends_on_its_time_alone():
    """The overlay over a frame at time T is the same whether it is the only
    frame drawn or one of a clip's frames drawn in order (no state)."""
    _, ov_clip = duel_scene()
    _, ov_one = duel_scene()
    from flight_replay.scene.clip import frame_times

    times = frame_times(0.0, 6.0, 10, 1.0)
    blank = np.zeros((540, 960, 4), np.uint8)
    blank[..., 3] = 255
    clip = [ov_clip.draw(blank.copy(), float(t)) for t in times]
    for k in (53, 21, 0):
        assert np.array_equal(ov_one.draw(blank.copy(), float(times[k])), clip[k])


def test_overlay_options_switch_elements_off():
    config = OverlayConfig.model_validate(
        {
            "title": {"show": False},
            "clock": {"show": False},
            "label": {"show": False},
            "line_of_sight": {"show": False},
            "designator": {"show": False},
            "trail": {"style": "none"},
        }
    )
    _, ov = duel_scene(config)
    blank = np.zeros((540, 960, 4), np.uint8)
    blank[..., 3] = 255
    assert np.array_equal(ov.draw(blank.copy(), 3.0), blank)


def test_label_rows_and_hit_option():
    """The state row (AIM, HIT) adds height only while there is something to show,
    and ``hit = false`` drops HIT."""
    from flight_replay.scene.overlay.elements import Content

    _, ov = duel_scene()
    lab = ov.label
    plain = Content("A", "", BLUE, {}, craft_state(False, False, False, False, 0.0, 0.0))
    victim = Content("A", "", BLUE, {}, craft_state(False, False, True, False, 0.0, 0.3))
    assert lab.spec(victim).height > lab.spec(plain).height
    assert lab.spec(victim).anchor_y == lab.spec(plain).anchor_y  # it grows downwards
    cfg = OverlayConfig.model_validate({"label": {"hit": False}})
    _, ov2 = duel_scene(cfg)
    assert ov2.label.spec(victim).height == ov2.label.spec(plain).height


def test_label_role_and_leader_options_do_what_they_say():
    from dataclasses import replace

    from pydantic import ValidationError

    _, ov = duel_scene(OverlayConfig.model_validate({"label": {"role": "name"}}))
    ov.members = [replace(m, name="Glider") for m in ov.members]
    assert ov.content(0, 1.0).role == "Glider"  # the file's Name, not the callsign again
    _, ov = duel_scene(OverlayConfig.model_validate({"label": {"role": "pilot"}}))
    assert ov.content(0, 1.0).role == "pilot A"
    chip = duel_scene(OverlayConfig.model_validate({"label": {"style": "chip"}}))[1]
    assert chip.lengths == (50.0,)  # the chip's own leader by default
    cfg = {"label": {"style": "chip", "leaders": [90, 30]}}
    assert duel_scene(OverlayConfig.model_validate(cfg))[1].lengths == (30.0, 90.0)
    assert duel_scene()[1].lengths == (70.0, 110.0, 150.0)
    with pytest.raises(ValidationError, match="not built yet"):
        OverlayConfig.model_validate({"strip": {"show": True}})


def test_clock_text():
    from flight_replay.scene.overlay.elements import Clock
    from flight_replay.scene.overlay.look import clock_look

    c = Clock(clock_look("shadow", "BarlowSemiCondensed-Medium.ttf"), 30.0, 1)
    assert c.text(7.56) == "00:07.5"
    assert c.text(75.0) == "01:15.0"
    assert Clock(c.look, 30.0, 0).text(9.99) == "00:09"


def test_config_errors_name_the_key():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="max_range"):
        OverlayConfig.model_validate({"scoring": {"min_range": 50, "max_range": 40}})
    with pytest.raises(ValidationError, match="pair"):
        OverlayConfig.model_validate({"pair": ["101", "101"]})
    with pytest.raises(ValidationError, match="style"):
        OverlayConfig.model_validate({"label": {"style": "fancy"}})


def test_every_overlay_option_is_listed_with_help():
    from flight_replay.scene.overlay.config import describe_overlay

    items = describe_overlay()
    tables = {i["table"] for i in items}
    assert {"overlay", "overlay.title", "overlay.clock", "overlay.label", "overlay.trail",
            "overlay.scoring", "overlay.placement"} <= tables  # fmt: skip
    for item in items:
        for o in item["options"]:
            assert o["help"], f"{item['table']}.{o['name']} has no help"


def test_cli_lists_overlay_options():
    from typer.testing import CliRunner

    from flight_replay.cli import app

    out = CliRunner().invoke(app, ["scene", "overlay"])
    assert out.exit_code == 0
    assert "[overlay.label]" in out.output and "hit = true" in out.output


def test_chinese_title_draws():
    """A title in Chinese is drawn with the bundled Noto Sans TC subset."""
    from flight_replay.hud.typeset import Face

    face = Face("BarlowSemiCondensed-Medium.ttf", 30.0)
    runs, width = face.runs("空戰 duel 2")
    assert width > 0 and len(runs) >= 2
    assert all(len(r.glyphs) and min(r.glyphs) > 0 for r in runs)  # no missing glyphs


def test_viterbi_moves_freely_at_a_cut():
    """At a cut (a shot change without a blend) any place may follow any
    other at no cost; elsewhere a move costs the switch."""
    from flight_replay.scene.overlay.placement import viterbi

    costs = np.array([[0.0, 5.0, 9.0], [0.0, 5.0, 9.0], [9.0, 9.0, 0.0], [9.0, 9.0, 0.0]])
    stay = viterbi(costs, 100.0, np.zeros(4, bool))
    assert list(stay) == [0, 0, 0, 0]
    free = np.array([False, False, True, False])
    assert list(viterbi(costs, 100.0, free)) == [0, 0, 2, 2]


# --- calm blocks: the drawn path, cuts, the options as in 0.4 ---------------------------


def _grid(n: int = 41, cell: float = 10.0):
    """A square grid of offsets from -cell * (n // 2) to cell * (n // 2)."""
    from flight_replay.scene.overlay.placement import OffsetGrid

    half = cell * (n // 2)
    return OffsetGrid(-half, -half, cell, n, n)


def test_glide_goes_round_an_obstacle_in_time_and_no_faster_than_a_cell():
    """A box held at offset (0, 0) whose place is covered from step 20 to 40
    leaves before it is covered, at most one cell per step (straight or
    diagonal), is never covered, and comes back afterwards."""
    from flight_replay.scene.overlay.placement import glide, glide_costs

    grid = _grid()
    n = 60
    ref = np.array([500.0, 500.0])
    size = np.array([100.0, 40.0])
    safe = (0.0, 0.0, 1920.0, 1080.0)
    block = (480.0, 480.0, 620.0, 560.0)  # over the box at offset (0, 0) and round it

    def costs(k):
        rects = [block] if 20 <= k < 40 else []
        return glide_costs(grid, ref, size, np.zeros(2), [], rects, safe)

    path, fresh = glide(grid, costs, n, np.zeros(n, bool), [None] * n)
    assert fresh[0] and not fresh[1:].any()
    steps = np.abs(np.diff(path, axis=0)).max(axis=1)
    assert steps.max() <= grid.cell + 1e-9
    for k in range(20, 40):
        x, y = ref + path[k]
        assert x + size[0] <= block[0] or x >= block[2] or y + size[1] <= block[1] or y >= block[3]
    assert np.allclose(path[:5], 0.0) and np.allclose(path[-5:], 0.0)
    assert np.abs(path[19]).max() > 0  # on its way before the obstacle comes


def test_glide_keeps_off_aircraft_and_the_line_of_sight():
    """Aircraft outline points and points along the line of sight under the
    planned place push the box off them."""
    from flight_replay.scene.overlay.placement import glide, glide_costs

    grid = _grid()
    n = 30
    ref = np.array([500.0, 500.0])
    size = np.array([100.0, 40.0])
    safe = (0.0, 0.0, 1920.0, 1080.0)
    craft = [np.array([[550.0, 520.0], [560.0, 515.0]])]
    line = np.stack([np.linspace(400, 700, 60), np.full(60, 530.0)], -1)
    for points, ln in ((craft, None), ([], line)):

        def costs(k, p=points, ln=ln):
            return glide_costs(grid, ref, size, np.zeros(2), p, [], safe, ln)

        path, _ = glide(grid, costs, n, np.zeros(n, bool), [None] * n)
        x0, y0 = ref + path[n // 2]
        pts = points[0] if points else ln
        inside = (pts[:, 0] > x0) & (pts[:, 0] < x0 + size[0]) & (pts[:, 1] > y0)
        assert not (inside & (pts[:, 1] < y0 + size[1])).any()


def test_glide_holds_across_a_cut_or_begins_afresh():
    """At a cut, a block whose screen position after the cut (the hold shift)
    is clear keeps it and glides on from there; where it would be covered
    there, it is not drawn there: it begins afresh or, having made room
    before the cut, keeps a screen position that is clear. Without a hold it
    begins afresh at its place."""
    from flight_replay.scene.overlay.placement import glide, glide_costs

    grid = _grid()
    n = 40
    ref = np.array([500.0, 500.0])
    size = np.array([100.0, 40.0])
    safe = (0.0, 0.0, 1920.0, 1080.0)
    start = np.zeros(n, bool)
    start[20] = True
    hold = [None] * n
    hold[20] = (0, 5)  # the block stays on the screen: its offset grows by five cells

    def costs_with(rects_after):
        return lambda k: glide_costs(grid, ref, size, np.zeros(2), [],
                                     rects_after if k >= 20 else [], safe)  # fmt: skip

    held, fresh = glide(grid, costs_with([]), n, start, hold)
    assert np.allclose(held[20], held[19] + [50.0, 0.0]) and not fresh[20]
    assert np.abs(np.diff(held[20:], axis=0)).max() <= grid.cell + 1e-9
    assert np.allclose(held[-1], 0.0)  # back at its place in the end
    covered, fresh = glide(grid, costs_with([(612.0, 480.0, 700.0, 560.0)]), n, start, hold)
    x = ref[0] + covered[20, 0]
    assert x + size[0] <= 612.0  # not where it would have been held
    assert fresh[20] or np.allclose(covered[20], covered[19] + [50.0, 0.0])
    jumped, fresh = glide(grid, costs_with([]), n, start, [None] * n)
    assert fresh[20] and np.allclose(jumped[20], 0.0)


def test_smooth_runs_never_crosses_a_fresh_beginning():
    from flight_replay.scene.overlay.placement import smooth_runs

    path = np.zeros((30, 2))
    path[15:] = 100.0
    path[10] = np.nan
    fresh = np.zeros(30, bool)
    fresh[15] = True
    out = smooth_runs(path, fresh, 2.0)
    assert np.allclose(out[:10], 0.0) and np.isnan(out[10]).all()
    assert np.allclose(out[15:], 100.0)
    step = np.zeros((30, 2))
    step[20:] = 30.0
    smoothed = smooth_runs(step, np.zeros(30, bool), 2.0)
    assert np.abs(np.diff(smoothed, axis=0)).max() < 10.0  # eased, not a step


def test_drawn_offset_and_fade_at_a_cut():
    """The drawn offset is linear between steps but never across a cut; a
    block fading at a cut is clear at the cut and opaque a fade away."""
    from flight_replay.scene.overlay.placement import Drawn

    times = np.array([0.0, 0.1, 0.2, 0.3])
    after = np.array([False, False, True, False])
    off = np.array([[0.0, 0.0], [10.0, 0.0], [50.0, 0.0], [60.0, 0.0]])
    d = Drawn(times, after, {0: off}, {0: [0.2]}, 0.1)
    assert np.allclose(d.offset(0, 0.05), [5.0, 0.0])
    assert np.allclose(d.offset(0, 0.15), [10.0, 0.0])  # held, not drawn towards the next shot
    assert np.allclose(d.offset(0, 0.25), [55.0, 0.0])
    assert d.offset(1, 0.1) is None
    assert d.alpha(0, 0.2) == pytest.approx(0.0)
    assert d.alpha(0, 0.05) == 1.0 and d.alpha(0, 0.35) == 1.0
    assert 0.0 < d.alpha(0, 0.15) < 1.0 and 0.0 < d.alpha(0, 0.25) < 1.0


def _directed(placement: dict | None = None):
    config = OverlayConfig.model_validate(
        {"title": {"text": "Synthetic duel", "subtitle": "cuts and blends"},
         "scoring": SCORING_ZONE, "placement": {"cache": False, **(placement or {})}}
    )  # fmt: skip
    return duel_scene(config, shots=directed_shots())[1]


AS_IN_0_4 = {"correction": "shortest", "cut": "jump", "max_speed": 0, "switch_cost": 150,
             "dwell": 0.2}  # fmt: skip


def test_drawn_path_keeps_to_max_speed_between_cuts():
    """Between steps of the drawn path (1/30 s of video) a block's offset from
    where it hangs changes by about max_speed / 30 at most (the smoothing and
    the exact hold at a cut add a little), but at a cut."""
    ov = _directed()
    d = ov.plan().drawn
    limit = ov.config.placement.max_speed * (d.times[1] - d.times[0]) / ov.tempo.speed
    for off in d.offsets.values():
        step = np.hypot(*np.diff(off, axis=0).T)
        ok = np.isfinite(step) & ~d.after_cut[1:]
        assert step[ok].max() <= 1.1 * limit


def test_cut_options_fade_hold_and_jump():
    """jump: nothing fades; fade: every block drawn on both sides of a cut
    fades there; hold: some block keeps its screen position across a cut,
    and only the blocks that do not hold fade."""
    from flight_replay.scene.overlay.layer import scaled

    def at(ov, t):
        on = [scaled(o, 1 / ov.u) for o in ov.projector.at(t)]
        labels, rbox = ov.placed(t, on)
        out = {i: np.array(b[0]) for i, b in labels.items()}
        if rbox is not None:
            out["readout"] = np.array(rbox)
        return out

    jump, fade, hold = (_directed({"cut": c}) for c in ("jump", "fade", "hold"))
    assert all(not f for f in jump.plan().drawn.fades.values())
    cut = 6.3
    both = at(fade, cut - 1e-3).keys() & at(fade, cut).keys()
    assert both and all(cut in fade.plan().drawn.fades[k] for k in both)
    before, after = at(hold, cut - 1e-3), at(hold, cut)
    kept = [k for k in before.keys() & after.keys()
            if np.abs(before[k] - after[k]).max() < 8.0]  # fmt: skip
    assert kept
    assert all(cut not in hold.plan().drawn.fades[k] for k in kept)
    assert hold.alphas(cut, kept) == {}


def test_options_as_in_0_4_plan_as_0_4_did():
    """With the options of 0.4 the plan is the one plan's own defaults give
    and nothing is worked out ahead for drawing (each frame is settled on
    its own)."""
    from flight_replay.scene.overlay.placement import plan

    ov = _directed(AS_IN_0_4)
    g = ov.geometry()
    dwell, ease = ov._plan_times()
    old = plan(g, dwell, ease, ov.cuts)
    new = ov.plan()
    assert new.drawn is None
    for i, track in old.labels.items():
        assert np.array_equal(track.states, new.labels[i].states)
        assert new.labels[i].move_s is None or not np.isfinite(new.labels[i].move_s).any()


def test_placement_option_pairs_are_checked():
    with pytest.raises(ValueError, match="needs cut"):
        OverlayConfig.model_validate({"placement": {"correction": "shortest", "cut": "hold"}})
    with pytest.raises(ValueError, match="max_speed"):
        OverlayConfig.model_validate({"placement": {"max_speed": 0}})
    OverlayConfig.model_validate({"placement": AS_IN_0_4})


def test_a_fading_block_is_drawn_as_one_translucent_group():
    """Pen.opacity lays what is flushed inside over the canvas at that
    opacity, outline and colour together."""
    import skia

    from flight_replay.hud.draw import Pen
    from flight_replay.hud.style import Style, StyleConfig

    def drawn(alpha):
        frame = np.zeros((20, 20, 4), np.uint8)
        surface = skia.Surface(frame)
        pen = Pen(surface.getCanvas(), Style.resolve(StyleConfig(), 360))
        with pen.opacity(alpha):
            pen.fill_rect((4, 4, 16, 16), (255, 255, 255, 255))
            pen.flush()
        return frame

    full, half, none = drawn(1.0), drawn(0.5), drawn(0.0)
    assert full[10, 10, 3] == 255 and abs(int(half[10, 10, 3]) - 128) <= 1
    assert not none.any()

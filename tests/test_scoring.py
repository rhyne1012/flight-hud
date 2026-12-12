"""The duel's scoring: one rule and one timeline per scene, read alike by the
overlay, the cones and `scene events` (synthetic tracks only)."""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.scene.config import SceneError, parse_scene
from flight_replay.scene.events import _duel
from flight_replay.scene.overlay.measure import Craft, Measures
from flight_replay.scene.scoring import (
    ScoringRule,
    ScoringTimeline,
    grid,
    in_zone,
    resolve_pair,
)
from tests.test_overlay import FakeFlight, straight


def _crafts(duration, file=None, layout=(("A", 0.0), ("B", 30.0))):
    """Aircraft flying north at 10 m/s, 100 m up, at the given norths at t = 0:
    B stays 30 m ahead of A, in A's zone, the whole time."""
    t = np.arange(0, duration + 1e-9, 0.01)
    out = []
    for key, north0 in layout:
        ch = {"lat": t}
        if file and key in file:
            ch.update(file[key])
        out.append(Craft(key, FakeFlight(t, ch),
                         lambda ts, n=north0: straight(ts, n, 10.0, 100.0)))  # fmt: skip
    return out


def _timeline(crafts, duration, pair=(0, 1), rule=None, source="auto"):
    return ScoringTimeline([c.key for c in crafts], [c.flight for c in crafts],
                           [c.poses for c in crafts], duration, pair, rule, source)  # fmt: skip


# --- the rule -------------------------------------------------------------------------


def test_flat_caps_limit_the_distance_along_the_nose():
    """The cone's flat caps and the overlay's zone are one test: 20.1 m at
    9.5 deg is inside the near sphere but short of the flat near disc."""
    sphere, flat = ScoringRule(), ScoringRule(caps="flat")
    off, d = np.array([9.5, 9.5, 0.0]), np.array([20.1, 40.2, 30.0])
    assert in_zone(off, d, sphere).tolist() == [True, False, True]
    assert in_zone(off, d, flat).tolist() == [False, True, True]


def test_pair_resolution():
    assert resolve_pair(["1", "2", "3"], None) == (0, 1)
    assert resolve_pair(["1", "2", "3"], ["3", "1"]) == (2, 0)
    assert resolve_pair(["1"], None) is None
    with pytest.raises(ValueError, match="no aircraft 9"):
        resolve_pair(["1", "2"], ["1", "9"])
    with pytest.raises(ValueError, match="two different"):
        resolve_pair(["1", "2"], ["1", "1"])
    with pytest.raises(ValueError, match="two different"):
        resolve_pair(["1", "2"], ["1"])


# --- the end of the recording ---------------------------------------------------------


def test_grid_ends_at_the_recording_end():
    assert grid(0.98)[-1] == 0.98
    assert grid(0.98)[-2] == pytest.approx(0.95)
    assert grid(1.0)[-1] == 1.0 and grid(1.0)[-2] == pytest.approx(0.95)
    assert np.all(np.diff(grid(7.3)) > 0)


@pytest.mark.parametrize(("duration", "win"), [(0.95, None), (0.98, None), (1.0, 1.0),
                                               (1.05, 1.0)])  # fmt: skip
def test_no_win_after_the_recording_ends(duration, win):
    """In the zone from start to end: the time on target is the recording's
    length, never more, and the win is at 1 s only if the recording gets
    there."""
    crafts = _crafts(duration)
    s = _timeline(crafts, duration)
    assert s.source == "computed"
    assert s.score[0][-1] == pytest.approx(duration, abs=1e-9)
    w = s.win_time(0)
    assert (w is None) if win is None else w == pytest.approx(win, abs=2e-3)
    d = _duel(Measures(crafts, duration, scoring=s), ["A", "B"])
    assert d["time_on_target_s"]["A"] == pytest.approx(duration, abs=0.006)
    assert (d["winner"] is None) if win is None else d["winner"]["t"] == pytest.approx(win)


def test_win_inside_a_grid_step():
    """A win between two grid samples is found where the summed time
    reaches it, not at the next sample."""
    rule = ScoringRule(win_s=0.42)
    s = _timeline(_crafts(2.0), 2.0, rule=rule)
    assert s.win_time(0) == pytest.approx(0.42, abs=2e-3)
    assert not s.won(0, 0.41) and s.won(0, 0.43)


# --- one timeline for overlay, cone and events ----------------------------------------


def test_overlay_and_cone_agree_without_scoring_channels():
    """Without user.Scoring and user.ScoreTime both read the computed
    timeline: scoring from the start, won at 1 s."""
    from flight_replay.scene.cone import scoring_level

    crafts = _crafts(2.0)
    s = _timeline(crafts, 2.0)
    m = Measures(crafts, 2.0, scoring=s)
    assert m.won(0, 1.5) and s.won(0, 1.5)
    assert scoring_level(s, 0, 1.5) == 1.0
    assert not m.won(0, 0.9) and not s.won(0, 0.9)


def test_one_winning_tolerance():
    """A file ScoreTime of 0.96 s is short of a 1 s win for every reader."""
    t = np.arange(0, 2.001, 0.01)
    zero = np.zeros_like(t)
    file = {"A": {"user.Scoring": np.ones_like(t), "user.ScoreTime": np.minimum(t, 0.96)},
            "B": {"user.Scoring": zero, "user.ScoreTime": zero}}  # fmt: skip
    crafts = _crafts(2.0, file)
    s = _timeline(crafts, 2.0)
    assert s.source == "file"
    assert not s.won(0, 1.5) and not Measures(crafts, 2.0, scoring=s).won(0, 1.5)
    assert s.win_time(0) is None


class _FakeAircraft:
    def __init__(self, craft: Craft) -> None:
        self.flight = craft.flight
        self.key = craft.key
        self.color = "#ffffff"
        self._poses = craft.poses

    def poses(self, times, origin):
        return self._poses(np.asarray(times, float))


class _FakeRenderer:
    """What ``attach_cones`` uses of a renderer, without a GPU."""

    def __init__(self, crafts) -> None:
        import types

        self.aircraft = [_FakeAircraft(c) for c in crafts]
        self.origin = (0.0, 0.0, 0.0)
        self.scene = types.SimpleNamespace(add=lambda obj: None)
        self.camera = types.SimpleNamespace(
            local=types.SimpleNamespace(position=(0.0, -200.0, 0.0))
        )
        self.updaters = []


def test_cone_target_is_the_chosen_opponent():
    """Three aircraft, the pair is A and C: A's cone follows C (60 m ahead),
    not the closer B (25 m), and B's cone stays idle."""
    pytest.importorskip("pygfx")
    from flight_replay.scene.cone import attach_cones

    crafts = _crafts(3.0, layout=(("A", 0.0), ("B", 25.0), ("C", 60.0)))
    s = _timeline(crafts, 3.0, pair=(0, 2), rule=ScoringRule(max_range_m=70.0))
    r = _FakeRenderer(crafts)
    cones = attach_cones(r, "rim", state="lock", scoring=s)
    r.updaters[0](2.0)
    assert cones[0]._target_range == pytest.approx(60.0)
    assert cones[0]._level == 1.0 and cones[0]._won
    assert cones[1]._target_range is None and cones[1]._level == 0.0
    assert cones[2]._target_range == pytest.approx(60.0) and cones[2]._level == 0.0


def test_cones_alone_compute_scoring_without_channels():
    """A renderer's cones without a scene timeline still score by the rule
    when the file has no scoring channels."""
    pytest.importorskip("pygfx")
    from flight_replay.scene.cone import attach_cones

    crafts = _crafts(3.0)
    for c in crafts:
        c.flight.duration = 3.0
    r = _FakeRenderer(crafts)
    cones = attach_cones(r, "rim")
    r.updaters[0](1.5)
    assert cones[0]._level == 1.0 and cones[0]._won


# --- one place in the scene file ------------------------------------------------------


def test_scoring_table_and_its_aliases():
    """[scoring] is the one setting; [cone] and [overlay.scoring] keys still
    work (deprecated) and an [overlay] table with only presentation in it
    changes nothing."""
    cone = {"max_range": 60.0, "win_time": 1.5}
    for extra in ({}, {"overlay": {"title": {"text": "x"}}}):
        rule = parse_scene({"cone": cone, **extra}).scoring.rule()
        assert (rule.max_range_m, rule.win_s) == (60.0, 1.5)
    rule = parse_scene({"scoring": {"max_range": 50.0, "caps": "flat"}}).scoring.rule()
    assert (rule.max_range_m, rule.caps, rule.min_range_m) == (50.0, "flat", 20.0)
    both = parse_scene({"scoring": {"max_range": 60.0}, "cone": {"max_range": 60.0},
                        "overlay": {"scoring": {"max_range": 60.0}}})  # fmt: skip
    assert both.scoring.max_range == 60.0
    c = parse_scene({"overlay": {"pair": ["102", "101"], "scoring": {"source": "computed"}}})
    assert c.scoring.pair == ["102", "101"] and c.scoring.source == "computed"


def test_aliases_that_disagree_are_an_error():
    with pytest.raises(SceneError, match=r"cone\.max_range = 60, overlay\.scoring\.max_range = 40"):
        parse_scene({"cone": {"max_range": 60.0}, "overlay": {"scoring": {"max_range": 40.0}}})
    with pytest.raises(SceneError, match=r"scoring\.win_time = 2, cone\.win_time = 1\.5"):
        parse_scene({"scoring": {"win_time": 2.0}, "cone": {"win_time": 1.5}})
    with pytest.raises(SceneError, match=r"max_range .* must be larger than min_range"):
        parse_scene({"cone": {"min_range": 50.0}, "scoring": {"max_range": 45.0}})
    with pytest.raises(SceneError, match="cones draw a zone up to 60 degrees"):
        parse_scene({"cone": {}, "scoring": {"half_angle": 70.0}})
    # Without cones a wide zone is fine for the overlay.
    assert parse_scene({"scoring": {"half_angle": 70.0}}).scoring.half_angle == 70.0


def test_no_overlay_keeps_the_rule():
    from flight_replay.scene.config import Overrides, apply_overrides

    data = {"overlay": {"scoring": {"max_range": 60.0}}}
    config = parse_scene(apply_overrides(data, Overrides(no_overlay=True)))
    assert config.scoring.max_range == 60.0
    assert config.overlay is not None and not config.overlay.show


# --- an aircraft removed during the recording ------------------------------------------


def _removal_acmi(path, removed_at: float, score_at_removal: float | None = None):
    """Two still aircraft 30 m apart, 101 behind 102 and pointing at it (so
    101 scores from the start), 101 removed at ``removed_at``; the recording
    goes on to 2 s. With ``score_at_removal``, 101 and 102 carry the file's
    scoring channels: 101 scores throughout, its ScoreTime the time since 0
    (written last as ``score_at_removal`` at the removal)."""
    import math

    from flight_replay.scene.frames import EARTH_RADIUS_M

    lat0, lon0 = 10.0, 20.0
    lines = ["FileType=text/acmi/tacview", "FileVersion=2.2",
             "0,ReferenceTime=2026-01-01T00:00:00Z",
             f"0,ReferenceLongitude={lon0}", f"0,ReferenceLatitude={lat0}"]  # fmt: skip
    times = sorted({*np.round(np.arange(0, 2.0001, 0.01), 6).tolist(), removed_at})
    for t in times:
        lines.append(f"#{t:.4f}")
        for key, north in (("101", 0.0), ("102", 30.0)):
            if key == "101" and t > removed_at:
                continue
            lat = math.degrees(north / EARTH_RADIUS_M)
            extra = f",Name={key}" if t == 0 else ""
            if score_at_removal is not None:
                s = score_at_removal if (key == "101" and t == removed_at) else t
                scoring = 1 if key == "101" else 0
                extra += f",Scoring={scoring},ScoreTime={s if key == '101' else 0.0:.4f}"
            lines.append(f"{key},T={lon0 * 0:.9f}|{lat:.9f}|100|0|0|0{extra}")
        if t == removed_at:
            lines.append("-101")
    path.write_text("\n".join(lines) + "\n")
    return path


def _removal_timeline(tmp_path, removed_at, source, score_at_removal=None):
    from flight_replay.scene.config import load_scene

    _removal_acmi(tmp_path / "removed.acmi", removed_at, score_at_removal)
    (tmp_path / "s.toml").write_text(f'input = "removed.acmi"\n[scoring]\nsource = "{source}"\n')
    return load_scene(tmp_path / "s.toml").scoring()


@pytest.mark.parametrize("removed_at", [0.973, 0.95])  # between grid samples, on one
@pytest.mark.parametrize("source", ["computed", "file"])
def test_no_score_after_an_aircraft_is_removed(tmp_path, removed_at, source):
    """101 is in the zone from 0 until its removal: its summed time is the
    time it existed, it stops scoring at the removal, and it does not win
    (1 s) after it is gone."""
    sc = _removal_timeline(tmp_path, removed_at, source,
                           removed_at if source == "file" else None)  # fmt: skip
    assert sc.source == source
    a = sc.keys.index("101")
    assert sc.score[a, -1] == pytest.approx(removed_at, abs=1e-6)
    assert sc.score_at(a, 1.5) == pytest.approx(removed_at, abs=1e-6)
    assert sc.scoring_at(a, removed_at - 0.005)
    assert not sc.scoring_at(a, removed_at + 0.0005)
    assert not sc.scoring_at(a, 1.5)
    assert sc.winner() is None


def test_a_score_written_at_the_removal_counts(tmp_path):
    """The file's last total for 101, written at its removal between grid
    samples, is its final score; here it reaches the winning time."""
    sc = _removal_timeline(tmp_path, 0.9995, "file", 0.9995)
    a = sc.keys.index("101")
    assert sc.score[a, -1] == pytest.approx(0.9995)
    who, when = sc.winner()
    assert who == a and 0.95 < when <= 0.9995  # within its last step, before the removal

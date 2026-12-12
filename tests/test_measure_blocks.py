"""scripts/measure_blocks.py on synthetic frames and the synthetic duel."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "measure_blocks.py"


def _module():
    spec = importlib.util.spec_from_file_location("measure_blocks", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["measure_blocks"] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def _frames(mb, offsets: np.ndarray, cut=(), anchor=None, fps: float = 30.0):
    """Frames of one block of 100 x 40 whose top-left corner is ``offsets``
    (F, 2) from a fixed anchor (or ``anchor`` (F, 2))."""
    n = len(offsets)
    video = np.arange(n) / fps
    cuts = np.zeros(n, bool)
    cuts[list(cut)] = True
    fr = mb.Frames(video, video.copy(), cuts)
    a = np.zeros((n, 2)) if anchor is None else anchor
    fr.anchors[0] = a
    fr.boxes[0] = np.concatenate([a + offsets, a + offsets + [100.0, 40.0]], axis=1)
    fr.faults[0] = {"aircraft": np.zeros(n, bool)}
    return fr


def test_report_steps_moves_dwell_and_flips():
    mb = _module()
    n = 300  # 10 s at 30 fps
    off = np.zeros((n, 2))
    off[:, 0] = 100.0
    # an eased move of 200 px over 1 s from 2 s, another 3 s later
    s = np.clip((np.arange(n) / 30.0 - 2.0) / 1.0, 0, 1)
    off[:, 0] += 200 * s * s * (3 - 2 * s)
    s = np.clip((np.arange(n) / 30.0 - 6.0) / 1.0, 0, 1)
    off[:, 1] += 150 * s * s * (3 - 2 * s)
    # a block thrown 300 px to one side for two frames and back
    off[250:252, 0] -= 300.0
    rep = mb.report(_frames(mb, off), 30.0)[0]
    assert rep["max_offset_step"] == pytest.approx(300.0)
    assert rep["max_offset_step_at"] == pytest.approx(250 / 30)
    assert rep["moves"] == 3
    assert rep["moves_per_minute"] == pytest.approx(3 / (10 / 60))
    assert rep["shortest_dwell"] == pytest.approx(250 / 30 - 7.0, abs=0.05)  # before the throw
    assert rep["flips"] == [pytest.approx(250 / 30, abs=1e-3)]


def test_report_keeps_cuts_apart_and_follows_the_anchor():
    mb = _module()
    n = 90
    off = np.tile([50.0, -20.0], (n, 1))
    off[45:] = [-250.0, 80.0]  # a new place at the cut
    anchor = np.stack([np.linspace(0, 600, n), np.full(n, 300.0)], axis=1)  # aircraft moving
    rep = mb.report(_frames(mb, off, cut=[45], anchor=anchor), 30.0)[0]
    assert rep["max_offset_step"] == pytest.approx(0.0)  # follows its aircraft rigidly
    assert rep["max_position_step"] == pytest.approx(600 / 89)
    assert rep["max_offset_step_at_cut"] == pytest.approx(np.hypot(300, 100))
    assert rep["moves"] == 0 and rep["flips"] == []


def test_collect_on_the_synthetic_duel():
    """The script places the synthetic duel's blocks as the overlay draws
    them: every frame has both blocks, the cuts are found, and the report
    has every number."""
    pytest.importorskip("trimesh")
    from tests.test_overlay import directed_shots, duel_scene

    mb = _module()
    _, ov = duel_scene(shots=directed_shots())
    from flight_replay.scene.clip import frame_times

    paces = frame_times(0.0, 10.0, 30.0, 1.0)
    fr = mb.collect(ov, paces)
    assert set(fr.boxes) == {0, 1}
    assert np.count_nonzero(fr.cut) == 2  # the two cuts of directed_shots
    rep = mb.report(fr, 30.0)
    for r in rep.values():
        assert r["frames"] > 200
        assert set(r["overlap"]) == {"aircraft", "other block", "readout", "title or clock",
                                     "safe area"}  # fmt: skip
        assert r["max_offset_step"] >= 0 and r["moves_per_minute"] >= 0
    assert "block A" in mb.text(rep, ["A", "B"])


def test_defaults_calm_the_synthetic_duel():
    """On the synthetic duel with cuts, the default placement throws no block
    from side to side and keeps every block's offset steady between frames;
    the options of 0.4 did throw them."""
    from flight_replay.scene.overlay.config import OverlayConfig
    from tests.test_overlay import SCORING_ZONE, directed_shots, duel_scene

    mb = _module()

    def report(placement):
        config = OverlayConfig.model_validate(
            {"scoring": SCORING_ZONE, "placement": {"cache": False, **placement}}
        )
        _, ov = duel_scene(config, shots=directed_shots())
        return mb.report(mb.collect(ov, np.arange(0.0, 10.0, 1 / 30)), 30.0)

    calm = report({})
    assert all(not r["flips"] for r in calm.values())
    old = report({"correction": "shortest", "cut": "jump", "max_speed": 0, "switch_cost": 150,
                  "dwell": 0.2})  # fmt: skip
    assert any(r["flips"] for r in old.values())

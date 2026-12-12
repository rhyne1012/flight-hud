"""`flight-replay scene preview` (contact sheet) and the shot warnings of
`flight-replay scene check`. Layout and captions without a GPU where possible;
rendering with the ``gpu`` fixture at small sizes."""

from __future__ import annotations

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.scene.camera import Chase, Director, Fit, Shot, Top
from flight_replay.scene.sheet import (
    GAP,
    PanelInfo,
    compose,
    panel_infos,
    sheet_times,
    shot_color,
    strip_times,
)
from tests.test_scene_config import write_acmi

runner = CliRunner()

SCENE = """
input = "duel.acmi"

[output]
size = "320x180"

[aircraft_defaults]
trail = 2.0

[[shot]]
camera = "fit"
aircraft = ["101", "102"]

[[shot]]
from = 3.0
camera = "chase"
target = "101"
range = 60

[[shot]]
from = 6.0
camera = "top"
aircraft = ["101", "102"]
blend = 2.0
"""


def test_sheet_and_strip_times():
    assert sheet_times(0.0, 11.0) == pytest.approx(list(np.arange(12.0)))
    assert sheet_times(2.0, 4.0, count=3) == pytest.approx([2.0, 3.0, 4.0])
    assert sheet_times(0.0, 1.0, every=0.3) == pytest.approx([0.0, 0.3, 0.6, 0.9])
    assert strip_times(5.0, 0.1, 5, 0.0, 10.0) == pytest.approx([4.8, 4.9, 5.0, 5.1, 5.2])
    assert strip_times(0.05, 0.1, 4, 0.0, 10.0) == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert strip_times(9.95, 0.1, 4, 0.0, 10.0) == pytest.approx([9.7, 9.8, 9.9, 10.0])
    with pytest.raises(ValueError):
        sheet_times(3.0, 2.0)


def test_panel_marks_cuts_and_blends():
    d = Director([Shot(0.0, Fit()), Shot(3.0, Chase()), Shot(6.0, Top(), 2.0)])
    infos = panel_infos(d, [1.0, 2.0, 4.0, 7.0, 9.0])
    assert [(p.shot, p.mark) for p in infos] == [(0, ""), (0, ""), (1, "CUT"), (2, "NEW"), (2, "")]
    assert infos[3].blend == pytest.approx(0.5) and infos[4].blend is None
    # two shot changes between panels, one a cut: CUT
    assert panel_infos(d, [1.0, 7.0])[1].mark == "CUT"


def _rgb(img, x, y):
    return tuple(int(v) for v in img[int(y), int(x), :3])


def _hex(i):
    h = shot_color(i).lstrip("#")
    return tuple(int(h[k : k + 2], 16) for k in (0, 2, 4))


def test_compose_layout_and_caption_colours():
    pw, ph = 160, 90
    frames = [np.full((ph, pw, 4), 255, np.uint8) for _ in range(5)]
    infos = [
        PanelInfo(0.0, 0, None, ""), PanelInfo(1.0, 0, None, ""), PanelInfo(4.0, 1, None, "CUT"),
        PanelInfo(7.0, 2, 0.5, "NEW"), PanelInfo(9.0, 2, None, ""),
    ]  # fmt: skip
    shots = [(0.0, 0.0, 3.0, "fit"), (3.0, 0.0, 6.0, "chase"), (6.0, 2.0, 10.0, "top")]
    img = compose(frames, infos, shots, (0.0, 10.0), columns=2, title="test")
    cap = max(16, round(pw / 22))
    head = cap * 3 + GAP * 2
    rows, cols = 3, 2
    assert img.shape[1] == cols * pw + (cols + 1) * GAP
    assert img.shape[0] == head + rows * (ph + cap) + (rows + 1) * GAP

    def caption(k):  # top-left of panel k's caption bar
        r, c = divmod(k, cols)
        return GAP + c * (pw + GAP), head + GAP + r * (ph + cap + GAP)

    x, y = caption(1)
    assert _rgb(img, x + pw - 2, y + 1) == _hex(0)
    x, y = caption(2)  # CUT badge is white, then the shot's colour
    assert _rgb(img, x + 1, y + 1) == (255, 255, 255)
    assert _rgb(img, x + pw - 2, y + 1) == _hex(1)
    x, y = caption(3)  # half way through the blend: new colour left, old right
    assert _rgb(img, x + pw * 0.75, y + 1) == _hex(1)
    assert _rgb(img, x + pw - 2, y + 1) == _hex(1)
    assert _rgb(img, x + pw * 0.45, y + 1) == _hex(2)
    x, y = caption(4)
    assert _rgb(img, x + pw / 2, y + cap + ph / 2) == (255, 255, 255)  # the frame itself


def test_render_sheet(gpu, tmp_path):
    from flight_replay.scene.config import load_scene
    from flight_replay.scene.sheet import render_sheet

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(SCENE)
    s = load_scene(tmp_path / "s.toml")
    times = sheet_times(0.0, 10.0, count=6)
    img, took = render_sheet(s, times, panel_width=160, columns=3, overlay=False, title="t")
    assert s.size == (160, 90)
    cap = max(16, round(160 / 22))
    assert img.shape[:2] == (cap * 3 + GAP * 2 + 2 * (90 + cap) + 3 * GAP, 3 * 160 + 4 * GAP)
    assert took.panels == 6 and took.plan_s == 0.0
    panel = img[cap * 3 + GAP * 3 + cap :, GAP : GAP + 160]
    assert panel[:90].std() > 5  # a picture, not a blank


def test_cli_scene_preview(gpu, tmp_path):
    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(SCENE)
    out = tmp_path / "sheet.png"
    args = ["scene", "preview", "--scene", str(tmp_path / "s.toml"), "-o", str(out)]
    r = runner.invoke(app, [*args, "--count", "4", "--panel-width", "128", "--no-overlay"])
    assert r.exit_code == 0, r.output
    assert "4 panels" in r.output and out.stat().st_size > 1000
    r = runner.invoke(app, [*args, "--strip", "6.5", "--every", "0.25", "--count", "3",
                            "--panel-width", "128", "--columns", "3"])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "3 panels" in r.output
    r = runner.invoke(app, [*args, "--at", "6.5,1", "--panel-width", "128", "--no-events"])
    assert r.exit_code == 0, r.output
    assert "2 panels" in r.output
    r = runner.invoke(app, [*args, "--at", "99"])
    assert r.exit_code == 2 and "--at needs times" in r.output
    r = runner.invoke(app, [*args, "--from", "8", "--to", "2"])
    assert r.exit_code == 2 and "--from and --to" in r.output


def test_cli_scene_check_warns_about_shots(tmp_path):
    pytest.importorskip("trimesh")
    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(
        SCENE.replace("blend = 2.0", "blend = 0.5\nblend_keep = false")
        + '\n[[shot]]\nfrom = 9.0\ncamera = "fit"\naircraft = ["101", "102"]\nmax_range = 10\n'
    )
    r = runner.invoke(app, ["scene", "check", str(tmp_path / "s.toml")])
    assert r.exit_code == 0, r.output
    assert "blend into shot 3 (top), 6.00-6.50 s (0.5 s): eye up to" in r.output
    assert "a blend of about" in r.output
    assert "warning   shot 4 (fit): 101 (A) out of frame 9.00-10.00 s" in r.output
    assert "(blend_keep off)" in r.output
    r = runner.invoke(
        app, ["scene", "check", str(tmp_path / "s.toml"), "--max-turn-rate", "1000",
              "--max-eye-rate", "1000"]
    )  # fmt: skip
    assert "a blend of about" not in r.output


def test_event_marks_lane():
    from flight_replay.scene.sheet import Mark, event_marks, header_height

    ev = {
        "aircraft": [{"key": "101", "name": "A"}, {"key": "102", "name": "B"}],
        "duel": {
            "scoring": [{"aircraft": "101", "start": 2.0, "end": 3.0}],
            "merges": [{"t": 5.0}],
            "winner": {"aircraft": "101", "t": 9.5},
        },
    }
    marks = event_marks(ev, {"101": "#0072B2"})
    assert marks == [
        Mark(2.0, 3.0, "#0072B2"), Mark(5.0, 5.0, "#ffffff", "merge"),
        Mark(9.5, 9.5, "#0072B2", "A wins"),
    ]  # fmt: skip
    assert event_marks({"aircraft": [], "duel": None}, {}) == []
    frames = [np.zeros((90, 160, 4), np.uint8)]
    infos = [PanelInfo(1.0, 0, None, "")]
    img = compose(frames, infos, [(0.0, 0.0, 10.0, "fit")], (0.0, 10.0), 1, "t", marks)
    cap = max(16, round(160 / 22))
    assert header_height(cap, True) == header_height(cap, False) + cap
    assert img.shape[0] == header_height(cap, True) + 90 + cap + 2 * GAP
    lane = GAP + cap + cap * 0.8 + cap * 1.3
    x = GAP + 2.5 / 10 * (160 - 2 * GAP + 2 * GAP)  # inside the scoring bar
    assert _rgb(img, x, lane + cap * 0.25) == _hex(0)  # "#0072B2" is the first shot colour


def test_changes_in_scoring_are_warned():
    from flight_replay.scene.shotcheck import changes_in_scoring

    ev = {
        "aircraft": [{"key": "101", "name": "A"}],
        "duel": {"scoring": [{"aircraft": "101", "start": 2.0, "end": 3.0}],
                 "winner": {"aircraft": "101", "t": 8.0}},
    }  # fmt: skip
    d = Director([Shot(0.0, Fit()), Shot(2.5, Chase()), Shot(4.0, Top(), 1.0), Shot(7.8, Fit())])
    assert changes_in_scoring(d, ev) == [
        "shot 2 (chase): cut at 2.50 s during the scoring of 101 (A), 2.00-3.00 s",
        "shot 4 (fit): cut at 7.80 s at the win of 101 (A), 8.00 s",
    ]
    d = Director([Shot(0.0, Fit()), Shot(1.5, Chase(), 1.0)])
    assert changes_in_scoring(d, ev) == [
        "shot 2 (chase): blend 1.50-2.50 s during the scoring of 101 (A), 2.00-3.00 s"
    ]


def test_frame_pool_gives_the_frames_of_one_process(gpu, tmp_path):
    """``scene clip --jobs N``: frames made by worker processes (each with its
    own renderer and overlay, the plan made once) equal those made in order
    by one process, through the cuts and the blend."""
    from flight_replay.scene.clip import frame_times, render_frame
    from flight_replay.scene.config import load_scene
    from flight_replay.scene.pool import FramePool

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(
        SCENE + '\n[overlay]\ntitle = { text = "pool" }\n[overlay.placement]\ncache = false\n'
    )
    s = load_scene(tmp_path / "s.toml")
    times = frame_times(2.5, 7.5, 2, 1.0)
    renderer = s.renderer()
    overlay = s.overlay(renderer)
    alone = [render_frame(renderer, float(t), overlay).copy() for t in times]
    with FramePool(s, 2) as pool:
        made = [f.copy() for f in pool.frames(times)]
    assert len(made) == len(alone)
    for a, b in zip(alone, made, strict=True):
        assert np.array_equal(a, b)

"""A blend counted in video seconds (``blend_clock``) against the length of
its shot and in ``scene check``'s warnings: measured in its own clock,
with the slow motion and holds between. Synthetic data only."""

from __future__ import annotations

import pytest

from flight_replay.scene.camera import Director, Orbit, Shot
from flight_replay.scene.tempo import Tempo, TimeMap


def test_a_video_blend_longer_than_its_shot_is_refused(tmp_path):
    from flight_replay.scene.config import SceneError, load_scene
    from tests.test_scene_config import write_acmi

    write_acmi(tmp_path / "duel.acmi")
    shots = """
[[shot]]
camera = "orbit"
bearing = 0
[[shot]]
from = 1
camera = "orbit"
bearing = 120
blend = {blend}
blend_clock = "video"
[[shot]]
from = 2
camera = "orbit"
bearing = 130
blend = 1
"""
    head = 'input = "duel.acmi"\n[output]\nsize = "320x180"\n'
    (tmp_path / "s.toml").write_text(head + shots.format(blend=2))
    with pytest.raises(SceneError, match=r"shot\[1\]\.blend.*of video is longer than the shot"):
        load_scene(tmp_path / "s.toml")
    # at a quarter speed the shot is four seconds of video: two fit
    slow = "[[tempo]]\nfrom = 0.5\nto = 2.5\nrate = 0.25\nease = 0\n"
    (tmp_path / "s.toml").write_text(head + shots.format(blend=2) + slow)
    s = load_scene(tmp_path / "s.toml")
    d = s.director()
    assert d.blend_end(1) == pytest.approx(1.5)
    assert d.blend_end(1) <= d.shots[2].start


def test_the_fast_blend_warning_speaks_the_blend_s_clock():
    from flight_replay.scene.shotcheck import BlendRate, describe

    tm = TimeMap([Tempo(0.0, 10.0, 0.25, 0.0)])
    d = Director(
        [Shot(0.0, Orbit()), Shot(2.0, Orbit(bearing=90.0), blend=1.0, clock="video"),
         Shot(4.0, Orbit())],
        tm,
    )  # fmt: skip
    rate = BlendRate(1, 2.0, 1.0, 5.0, 50.0, 2.1, 400.0, 2.1, 3.0)
    (line,) = describe(d, [rate], [], shot_end=lambda i: d.shots[i + 1].start)
    assert "2.00-2.25 s (1 s of video)" in line and "about 3.0 s of video" in line
    assert "longer than the shot" not in line  # 4 s of video between 2 and 4 s at 1/4
    rate = BlendRate(1, 2.0, 1.0, 5.0, 50.0, 2.1, 400.0, 2.1, 9.0)
    (line,) = describe(d, [rate], [], shot_end=lambda i: d.shots[i + 1].start)
    assert "longer than the shot (8.00 s of video)" in line

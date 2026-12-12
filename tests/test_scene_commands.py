"""Every `scene` subcommand through the command line, on a synthetic duel scene
and on a synthetic fleet scene: a feature must not silently skip one kind of
scene. Small sizes, so the software adapter is enough."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from tests.test_fleet import tiny_fleet
from tests.test_scene_config import write_acmi

runner = CliRunner()

DUEL = """
input = "duel.acmi"
[output]
size = "160x90"
fps = 5
to = 3.0
[[shot]]
camera = "fit"
aircraft = ["101", "102"]
"""

FLEET = """
[tracks]
file = "f.npz"
[output]
size = "160x90"
fps = 5
"""


@pytest.fixture(params=["duel", "fleet"])
def scene(request, tmp_path) -> Path:
    if request.param == "duel":
        write_acmi(tmp_path / "duel.acmi")
        (tmp_path / "s.toml").write_text(DUEL)
    else:
        tiny_fleet(tmp_path / "f.npz")
        (tmp_path / "s.toml").write_text(FLEET)
    return tmp_path / "s.toml"


def _ok(args: list[str], out: Path | None = None) -> str:
    r = runner.invoke(app, args)
    assert r.exit_code == 0, f"{args}: {r.output}"
    if out is not None:
        assert out.is_file() and out.stat().st_size > 0, args
    return r.output


def test_every_scene_subcommand_takes_both_kinds(gpu, scene):
    d = scene.parent
    s = ["--scene", str(scene)]
    _ok(["scene", "frame", *s, "--at", "1", "-o", str(d / "a.png")], d / "a.png")
    _ok(["scene", "frame", *s, "--video", "0.5", "-o", str(d / "b.png")], d / "b.png")
    small = ["--panel-width", "80", "--columns", "2"]
    _ok(["scene", "preview", *s, "--count", "2", *small, "-o", str(d / "c.png")], d / "c.png")
    _ok(["scene", "preview", *s, "--at", "0.5,1.5", *small, "-o", str(d / "d.png")], d / "d.png")
    _ok(["scene", "preview", *s, "--strip", "1", "--count", "2", *small, "-o", str(d / "e.png")],
        d / "e.png")  # fmt: skip
    _ok(["scene", "preview", *s, "--strip", "1", "--video", "--count", "2", *small, "-o",
         str(d / "f.png")], d / "f.png")  # fmt: skip
    _ok(["scene", "clip", *s, "--to", "1", "--encoder", "x264", "--jobs", "1", "-o",
         str(d / "g.mp4")], d / "g.mp4")  # fmt: skip
    assert "ok" in _ok(["scene", "check", str(scene)])
    for listing in ("cameras", "overlay", "fleet"):
        assert _ok(["scene", listing])


def test_events_reads_a_duel_and_says_plainly_it_is_not_for_a_fleet(scene):
    r = runner.invoke(app, ["scene", "events", str(scene)])
    if "tracks" in scene.read_text():
        assert r.exit_code == 2
        assert "fleet scene" in r.output and "does not apply" in r.output
        assert "Traceback" not in r.output and r.output.count("\n") == 1
    else:
        assert r.exit_code == 0, r.output
        assert "pair" in r.output


def test_fleet_scene_refuses_tempo_and_holds_plainly(tmp_path):
    tiny_fleet(tmp_path / "f.npz")
    (tmp_path / "s.toml").write_text(FLEET + "[[tempo]]\nfrom = 0.5\nto = 1.0\nrate = 0.5\n")
    r = runner.invoke(app, ["scene", "check", str(tmp_path / "s.toml")])
    assert r.exit_code == 2
    assert "[[tempo]]: slow motion and holds are for duel scenes" in r.output

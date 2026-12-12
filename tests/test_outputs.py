"""The output guard (``outputs.py``): no command writes over a file it reads or
under a name that does not fit what it writes. Synthetic data only."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.outputs import check_output
from flight_replay.video.encode import ffmpeg_failure
from tests.test_fleet import tiny_fleet
from tests.test_scene_config import write_acmi

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = ROOT / "tests" / "anchors" / "stab-30s" / "flight.ulg"
runner = CliRunner()


def test_same_file_through_links_and_relative_paths(tmp_path, monkeypatch):
    log = tmp_path / "f.ulg"
    log.write_bytes(b"log")
    (tmp_path / "sub").mkdir()
    os.symlink(log, tmp_path / "link.png")
    monkeypatch.chdir(tmp_path / "sub")
    for out in (log, Path("../f.ulg"), tmp_path / "sub" / ".." / "f.ulg", tmp_path / "link.png"):
        with pytest.raises(ValueError, match=r"is the flight log .*f\.ulg.*which this command"):
            check_output(out, "picture", [("the flight log", log)])
    assert check_output(tmp_path / "f.png", "picture", [("the flight log", log)])


def test_extension_must_fit_what_is_written(tmp_path):
    with pytest.raises(ValueError, match=r"x\.ulg: this command writes a picture.*\.png"):
        check_output(tmp_path / "x.ulg", "picture")
    with pytest.raises(ValueError, match=r"writes a video.*\.mp4"):
        check_output(tmp_path / "x.png", "video")
    with pytest.raises(ValueError, match=r"writes a CSV table.*\.csv"):
        check_output(tmp_path / "x.txt", "csv")
    for name, kind in (("a.PNG", "picture"), ("a.jpg", "picture"), ("a.mp4", "video")):
        check_output(tmp_path / name, kind)


def test_ffmpeg_failure_is_a_sentence_then_the_last_lines():
    err = ffmpeg_failure("could not encode the video x.mp4", "\n".join(f"l{i}" for i in range(20)))
    text = str(err)
    assert text.startswith("could not encode the video x.mp4. ffmpeg's last lines:")
    assert "l19" in text and "l13" not in text
    assert "no message" in str(ffmpeg_failure("could not decode a.mp4", ""))


def test_pictures_are_png_or_jpeg_and_leave_no_partial_file(tmp_path):
    from flight_replay.preview import save_png

    rgba = np.zeros((8, 10, 4), np.uint8)
    save_png(rgba, tmp_path / "a.png")
    save_png(rgba, tmp_path / "b.jpg")
    assert (tmp_path / "a.png").read_bytes()[:4] == b"\x89PNG"
    assert (tmp_path / "b.jpg").read_bytes()[:2] == b"\xff\xd8"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "b.jpg"]


def _unchanged(path: Path, before: bytes, result) -> None:
    assert result.exit_code == 2, result.output
    assert "which this command reads" in result.output
    assert "Traceback" not in result.output
    assert path.read_bytes() == before


def test_hud_commands_refuse_to_write_over_the_log(tmp_path):
    log = tmp_path / "f.ulg"
    shutil.copy(ANCHOR, log)
    before = log.read_bytes()
    for args in (
        ["hud", "frame", str(log), "--at", "3", "-o", str(log)],
        ["hud", "sheet", str(log), "--times", "3", "-o", str(log)],
        ["hud", "clip", str(log), "--from", "1", "--to", "2", "-o", str(log)],
        ["export", str(log), "-o", str(log)],
    ):
        _unchanged(log, before, runner.invoke(app, args))
    r = runner.invoke(app, ["hud", "clip", str(log), "--from", "1", "--to", "2", "-o",
                            str(tmp_path / "c.ulg")])  # fmt: skip
    assert r.exit_code == 2 and "must end in .mp4" in r.output


def test_scene_commands_refuse_to_write_over_their_inputs(tmp_path):
    pytest.importorskip("pygfx")
    write_acmi(tmp_path / "duel.acmi")
    scene = tmp_path / "duel.toml"
    scene.write_text('input = "duel.acmi"\n[output]\nsize = "320x180"\n')
    tiny_fleet(tmp_path / "f.npz")
    fleet = tmp_path / "fleet.toml"
    fleet.write_text('[tracks]\nfile = "f.npz"\n[output]\nsize = "320x180"\n')
    cases = [
        (scene, ["scene", "preview", "--scene", str(scene), "-o", str(scene)]),
        (tmp_path / "duel.acmi", ["scene", "frame", "--scene", str(scene), "--at", "1", "-o",
                                  str(tmp_path / "duel.acmi")]),
        (tmp_path / "duel.acmi", ["scene", "clip", str(tmp_path / "duel.acmi"), "-o",
                                  str(tmp_path / "duel.acmi")]),
        (fleet, ["scene", "frame", "--scene", str(fleet), "--at", "1", "-o", str(fleet)]),
        (tmp_path / "f.npz", ["scene", "clip", "--scene", str(fleet), "-o",
                              str(tmp_path / "f.npz")]),
    ]  # fmt: skip
    for path, args in cases:
        _unchanged(path, path.read_bytes(), runner.invoke(app, args))


def test_model_convert_refuses_to_write_over_its_source(tmp_path):
    step = tmp_path / "a.step"
    step.write_text("ISO-10303-21;\n")
    _unchanged(step, step.read_bytes(), runner.invoke(app, ["model", "convert", str(step), "-o",
                                                           str(step)]))  # fmt: skip

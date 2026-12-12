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


# --- files an input names: masks, extensions, model resources -------------------------


def _camera_with_mask(folder: Path) -> tuple[Path, Path]:
    from flight_replay.preview import save_png

    folder.mkdir(parents=True, exist_ok=True)
    mask = save_png(np.full((8, 8, 4), 255, np.uint8), folder / "camera.mask.png")
    camera = folder / "camera.toml"
    camera.write_text('lens = "fisheye"\nhfov = 120\nmask = "camera.mask.png"\n')
    return camera, mask


def test_hud_commands_refuse_to_write_over_a_camera_mask(tmp_path, monkeypatch):
    """The mask a camera file names is read with it: `hud check -o` that mask
    (by its own name, relative, or through a linked folder) is refused."""
    camera, mask = _camera_with_mask(tmp_path / "cal")
    os.symlink(tmp_path / "cal", tmp_path / "alias")
    log, video = tmp_path / "f.ulg", tmp_path / "a.mp4"
    log.write_bytes(b"log")
    video.write_bytes(b"video")
    before = mask.read_bytes()
    monkeypatch.chdir(tmp_path)
    for target in (mask, Path("cal/camera.mask.png"), tmp_path / "alias" / "camera.mask.png"):
        r = runner.invoke(app, ["hud", "check", str(log), str(video), "-c", str(camera),
                                "--offset", "0", "-o", str(target)])  # fmt: skip
        _unchanged(mask, before, r)
        assert "mask" in r.output


def test_calibrate_refuses_two_outputs_that_are_one_file(tmp_path):
    """--out and --sync as two names of one file (a hard link) are refused
    before any work, as two equal names are."""
    log, video = tmp_path / "f.ulg", tmp_path / "a.mp4"
    log.write_bytes(b"log")
    video.write_bytes(b"video")
    out = tmp_path / "camera.toml"
    out.write_text("# an earlier camera\n")
    os.link(out, tmp_path / "sync.toml")
    r = runner.invoke(app, ["hud", "calibrate", str(log), str(video), "-o", str(out),
                            "--sync", str(tmp_path / "sync.toml")])  # fmt: skip
    assert r.exit_code == 2 and "different files" in r.output, r.output


def test_layout_extensions_are_inputs(tmp_path):
    from flight_replay.hud.layout import layout_files

    ext = tmp_path / "ext" / "mine.py"
    ext.parent.mkdir()
    ext.write_text("")
    layout = tmp_path / "l.toml"
    layout.write_text('extensions = ["ext/mine.py"]\n')
    assert [p.resolve() for p in layout_files(layout)] == [layout.resolve(), ext.resolve()]
    assert layout_files(Path("default")) == []  # a built-in layout: no file of the user's


def _gltf_with_texture(folder: Path) -> tuple[Path, Path]:
    import json

    import trimesh

    from flight_replay.preview import save_png

    folder.mkdir(parents=True, exist_ok=True)
    files = trimesh.creation.box().export(file_type="gltf")
    doc = json.loads(files.pop("model.gltf"))
    for name, data in files.items():
        (folder / name).write_bytes(data)
    doc["images"] = [{"uri": "skin%20a.png"}]
    (folder / "plane.gltf").write_text(json.dumps(doc))
    skin = save_png(np.full((4, 4, 4), 200, np.uint8), folder / "skin a.png")
    return folder / "plane.gltf", skin


def test_scene_commands_refuse_to_write_over_a_model_texture(tmp_path):
    pytest.importorskip("pygfx")
    _, skin = _gltf_with_texture(tmp_path / "models")
    write_acmi(tmp_path / "duel.acmi")
    scene = tmp_path / "duel.toml"
    scene.write_text('input = "duel.acmi"\n[output]\nsize = "320x180"\n'
                     '[models.jet]\nfile = "models/plane.gltf"\n'
                     '[aircraft_defaults]\nmodel = "jet"\n')  # fmt: skip
    r = runner.invoke(app, ["scene", "frame", "--scene", str(scene), "--at", "1", "-o", str(skin)])
    _unchanged(skin, skin.read_bytes(), r)


def test_model_files_name_what_a_mesh_file_reads(tmp_path):
    from flight_replay.scene.model import model_files

    model, _ = _gltf_with_texture(tmp_path / "g")
    got = {p.name for p in model_files(model)}
    assert {"plane.gltf", "skin a.png"} <= got and any(n.endswith(".bin") for n in got)
    obj = tmp_path / "o" / "plane.obj"
    obj.parent.mkdir()
    obj.write_text("mtllib plane.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (obj.parent / "plane.mtl").write_text("newmtl a\nmap_Kd -s 1 1 1 tex/skin.png\n")
    assert {p.relative_to(obj.parent).as_posix() for p in model_files(obj)} == {
        "plane.obj",
        "plane.mtl",
        "tex/skin.png",
    }

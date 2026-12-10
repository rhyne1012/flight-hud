import json
import shutil
import subprocess

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_hud.cli import app
from flight_hud.video.encode import Encoder

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
runner = CliRunner()


def probe(path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,codec_name",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return json.loads(out)["streams"][0]


def test_encoder_writes_h264(tmp_path):
    path = tmp_path / "x.mp4"
    with Encoder(path, 64, 48, 25) as enc:
        for i in range(10):
            enc.write(np.full((48, 64, 3), i * 20, np.uint8))
    info = probe(path)
    assert info["codec_name"] == "h264" and int(info["nb_read_frames"]) == 10
    assert info["r_frame_rate"] == "25/1"


def test_encoder_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError, match="even frame size"):
        Encoder(tmp_path / "x.mp4", 63, 48, 25)
    with pytest.raises(ValueError, match="frame must be"):  # noqa: SIM117
        with Encoder(tmp_path / "y.mp4", 64, 48, 25) as enc:
            enc.write(np.zeros((48, 64, 4), np.uint8))
    assert not (tmp_path / "y.mp4").exists()  # a failed clip leaves no file


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_clip_command(flight_log, tmp_path, jobs):
    out = tmp_path / f"clip{jobs}.mp4"
    result = runner.invoke(
        app,
        ["clip", flight_log, "--from", "11", "--to", "11.5", "--fps", "10",
         "--size", "160x90", "--jobs", jobs, "-o", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    info = probe(out)
    assert (info["width"], info["height"], int(info["nb_read_frames"])) == (160, 90, 5)


def test_clip_range_is_checked(flight_log, tmp_path):
    result = runner.invoke(
        app, ["clip", flight_log, "--from", "5", "--to", "99", "-o", str(tmp_path / "c.mp4")]
    )
    assert result.exit_code == 2 and "log length" in result.output


def test_clip_without_background_is_composited_over_black(flight_log):
    from flight_hud.hud.layout import load_layout
    from flight_hud.hud.renderer import Hud
    from flight_hud.timeline import load_flight
    from flight_hud.video.render import SyntheticSource

    flight, hud = load_flight(flight_log), Hud(load_layout(), 320, 180)
    source = SyntheticSource(10.0, 10.0, None)
    for t, frame in source.frames(9, 11, (320, 180)):  # the buffer is cleared each frame
        assert (frame[..., :3] == 0).all() and (frame[..., 3] == 255).all()
        hud.render_into(frame, flight.sample(t), source.background, flight)
        rgb = frame[..., :3]
        assert rgb.max() == 255  # the white symbology is there
        assert (rgb == 0).all(axis=2).mean() > 0.5  # most of the frame is black

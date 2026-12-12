import json
import shutil
import subprocess

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.video.encode import (
    Encoder,
    FfmpegError,
    check_nvenc,
    choose_encoder,
    codec_args,
)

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


def test_encoder_options_for_x264_and_nvenc():
    assert codec_args() == ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
    assert codec_args("x264", "veryfast", 22, None, 2)[-4:] == ["-crf", "22", "-threads", "2"]
    nv = codec_args("nvenc", crf=18)
    assert nv[:2] == ["-c:v", "h264_nvenc"] and "-threads" not in nv
    assert nv[nv.index("-cq") + 1] == "23" and nv[nv.index("-b:v") + 1] == "0"
    for enc in ("x264", "nvenc"):  # a file size: the same bitrate rule for both
        args = codec_args(enc, bitrate=6_000_000)
        rate = [args[args.index(k) + 1] for k in ("-b:v", "-maxrate", "-bufsize")]
        assert rate == ["6000000", "9000000", "12000000"]
        assert "-crf" not in args and "-cq" not in args
    with pytest.raises(ValueError, match="x264 speed"):
        codec_args("nvenc", "veryfast")
    with pytest.raises(ValueError, match="nvenc"):
        codec_args("qsv")
    with pytest.raises(ValueError, match="veryfast"):
        codec_args("x264", "quick")


@pytest.mark.parametrize(
    ("said", "hint"),
    [("Cannot load libcuda.so.1", None),
     ("OpenEncodeSessionEx failed: incompatible client key (21)", "lower --jobs")],
)  # fmt: skip
def test_nvenc_that_cannot_work_says_what_to_do(monkeypatch, said, hint):
    def failing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", f"[h264_nvenc @ 0x5] {said}\n")

    monkeypatch.setattr(subprocess, "run", failing)
    with pytest.raises(FfmpegError) as e:
        check_nvenc()
    msg = str(e.value)
    assert "--encoder x264" in msg and said in msg
    assert (hint in msg) if hint else "--jobs" not in msg


def _fake_nvenc_probe(monkeypatch, works: bool) -> list:
    """Replace the one-frame NVENC test encode; returns the probes made."""
    calls, real = [], subprocess.run

    def run(cmd, **kwargs):
        if "h264_nvenc" not in cmd:  # every other ffmpeg call runs for real
            return real(cmd, **kwargs)
        calls.append(cmd)
        err = "" if works else "[h264_nvenc @ 0x5] Cannot load libcuda.so.1\n"
        return subprocess.CompletedProcess(cmd, 0 if works else 1, "", err)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.parametrize("works", [True, False])
def test_auto_encoder_takes_nvenc_where_it_works_else_x264(monkeypatch, works):
    calls = _fake_nvenc_probe(monkeypatch, works)
    encoder, note = choose_encoder("auto")
    assert len(calls) == 1
    assert encoder == ("nvenc" if works else "x264") and note.startswith(f"encoder: {encoder}")
    if not works:
        assert "Cannot load libcuda.so.1" in note
    assert choose_encoder("auto", preset="veryfast")[0] == "x264"  # a preset means x264
    assert choose_encoder("x264") == ("x264", "encoder: x264") and len(calls) == 1
    if not works:
        with pytest.raises(FfmpegError, match="--encoder x264"):
            choose_encoder("nvenc")
    with pytest.raises(ValueError, match="auto, x264, nvenc"):
        choose_encoder("h265")


def test_clip_command_falls_back_to_x264_without_nvenc(flight_log, tmp_path, monkeypatch):
    calls = _fake_nvenc_probe(monkeypatch, works=False)
    out = tmp_path / "clip.mp4"
    result = runner.invoke(
        app,
        ["hud", "clip", flight_log, "--from", "11", "--to", "11.5", "--fps", "10",
         "--size", "160x90", "--jobs", "1", "-o", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert "encoder: x264 (auto; NVENC is not available here" in result.stderr
    assert probe(out)["codec_name"] == "h264"


def _nvenc_or_skip():
    try:
        check_nvenc()
    except FfmpegError as e:
        pytest.skip(f"no NVENC here: {e}")


def test_nvenc_gives_the_colours_x264_gives(tmp_path):
    _nvenc_or_skip()
    colours = [(255, 255, 255), (0, 0, 0), (230, 40, 30), (40, 200, 60), (30, 60, 220),
               (120, 170, 230), (140, 110, 70), (128, 128, 128)]  # fmt: skip
    frame = np.zeros((144, 256, 4), np.uint8)
    for i, c in enumerate(colours):  # stripes 32 pixels wide
        frame[:, 32 * i : 32 * (i + 1), :3] = c
    decoded = {}
    for enc in ("x264", "nvenc"):
        path = tmp_path / f"{enc}.mp4"
        with Encoder(path, 256, 144, 25, rgba=True, encoder=enc) as e:
            for _ in range(10):
                e.write(frame)
        info = probe(path)
        assert info["codec_name"] == "h264" and int(info["nb_read_frames"]) == 10
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True,
        ).stdout  # fmt: skip
        pixels = np.frombuffer(raw, np.uint8).reshape(10, 144, 256, 3).astype(float)
        # middle of each stripe, away from the edges that chroma subsampling blurs
        decoded[enc] = np.array([pixels[:, :, 32 * i + 8 : 32 * i + 24].mean((0, 1, 2))
                                 for i in range(len(colours))])  # fmt: skip
    assert np.abs(decoded["nvenc"] - decoded["x264"]).max() < 2  # levels of 255


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_clip_command(flight_log, tmp_path, jobs):
    out = tmp_path / f"clip{jobs}.mp4"
    result = runner.invoke(
        app,
        ["hud", "clip", flight_log, "--from", "11", "--to", "11.5", "--fps", "10",
         "--size", "160x90", "--jobs", jobs, "-o", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    info = probe(out)
    assert (info["width"], info["height"], int(info["nb_read_frames"])) == (160, 90, 5)


def test_clip_with_nvenc(flight_log, tmp_path):
    _nvenc_or_skip()
    out = tmp_path / "clip.mp4"
    result = runner.invoke(
        app,
        ["hud", "clip", flight_log, "--from", "11", "--to", "11.5", "--fps", "10",
         "--size", "256x144", "--jobs", "2", "--encoder", "nvenc", "-o", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    info = probe(out)
    assert (info["codec_name"], info["width"], int(info["nb_read_frames"])) == ("h264", 256, 5)


def test_clip_range_is_checked(flight_log, tmp_path):
    result = runner.invoke(
        app, ["hud", "clip", flight_log, "--from", "5", "--to", "99", "-o", str(tmp_path / "c.mp4")]
    )
    assert result.exit_code == 2 and "log length" in result.output


def test_clip_without_background_is_composited_over_black(flight_log):
    from flight_replay.hud.layout import load_layout
    from flight_replay.hud.renderer import Hud
    from flight_replay.timeline import load_flight
    from flight_replay.video.render import SyntheticSource

    flight, hud = load_flight(flight_log), Hud(load_layout(), 320, 180)
    source = SyntheticSource(10.0, 10.0, None)
    for t, frame in source.frames(9, 11, (320, 180)):  # the buffer is cleared each frame
        assert (frame[..., :3] == 0).all() and (frame[..., 3] == 255).all()
        hud.render_into(frame, flight.sample(t), source.background, flight)
        rgb = frame[..., :3]
        assert rgb.max() == 255  # the white symbology is there
        assert (rgb == 0).all(axis=2).mean() > 0.5  # most of the frame is black

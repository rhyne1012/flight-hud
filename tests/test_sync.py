"""Time alignment, calibration, check frames and rendering on synthetic footage.

The footage is the simulated flight seen through a known fisheye with a fake
wing in view (tests/fake_footage.py), so the offset and camera are known.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.hud.projection import Camera, View, earth_direction
from flight_replay.timeline import load_flight
from flight_replay.video.calibrate import CameraFile, calibrate, load_camera, save_camera
from flight_replay.video.probe import Footage, probe
from flight_replay.video.render import plan_output
from flight_replay.video.sync import (
    MARGIN,
    Expected,
    Sync,
    Track,
    _ncc_all_offsets,
    align,
    load_sync,
    save_sync,
)
from tests import fake_footage as ff
from tests.demo_flight import simulate
from tests.ulogwriter import write_ulog

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
FRAME = 1 / ff.FPS
runner = CliRunner()


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("footage")
    mp = pytest.MonkeyPatch()
    mp.setenv("FLIGHT_REPLAY_DATA", str(d / "data"))
    log = ff.write_log(d / "manoeuvre.ulg")
    flight = load_flight(log)
    video = ff.write_footage(d / "onboard.mp4", flight)
    yield d, log, flight, video
    mp.undo()


@pytest.fixture(scope="module")
def calibration(setup):
    _, _, flight, video = setup
    return calibrate(Footage([video]), flight, fit_frames=60, fit_pixels=(1500, 5000))


def test_calibration_finds_the_offset(calibration):
    assert abs(calibration.sync.offset - ff.OFFSET) < FRAME
    assert calibration.sync.correlation > 0.95
    assert calibration.median_deg < 1.0


def _curve(view: View, el_deg: float, w: int, h: int) -> np.ndarray:
    az = np.radians(np.linspace(-180, 180, 721))
    p, ok = view.project_earth(earth_direction(az, np.radians(el_deg)))
    ok &= (p[:, 0] > 0) & (p[:, 0] < w) & (p[:, 1] > 0) & (p[:, 1] < h)
    return p[ok]


def test_calibrated_camera_places_the_ladder(setup, calibration):
    """The horizon fixes where its curve lies in the picture, not the scale
    along it, and some lens parameters trade against each other: what must be
    right is where the horizon and the pitch lines land."""
    _, _, flight, _ = setup
    w, h = 960, 540
    true_cam = ff.CAMERA.camera(w, h)
    fit_cam = calibration.camera.camera.camera(w, h)
    errors = []
    for t in np.linspace(ff.OFFSET + 1, ff.OFFSET + ff.DURATION - 1, 20):
        q = flight.sample(t)["attitude.q"]
        for el in (-10.0, 0.0, 10.0):
            a = _curve(View(true_cam, q), el, w, h)
            b = _curve(View(fit_cam, q), el, w, h)
            if len(a) > 10 and len(b) > 10:
                d = np.linalg.norm(b[:, None, :] - a[None, :, :], axis=-1).min(axis=1)
                errors.append(d)
    err = np.concatenate(errors)
    # 960 px across 200 degrees: about 4.8 px a degree.
    assert np.median(err) < 5 and np.percentile(err, 90) < 10, np.percentile(err, [50, 90])
    assert abs(calibration.camera.camera.mount_roll - ff.CAMERA.mount_roll) < 1.0


def test_mask_leaves_out_the_aircraft(calibration):
    mask = calibration.camera.mask
    wing, body = ff.airframe(*ff.SIZE)
    assert mask.shape == (ff.SIZE[1], ff.SIZE[0])
    assert (~mask[wing | body]).mean() > 0.8
    h, w = mask.shape
    sky = np.zeros_like(mask)
    sky[int(0.1 * h) : int(0.3 * h), int(0.3 * w) : int(0.7 * w)] = True
    assert mask[sky].mean() > 0.9


def test_camera_and_sync_files(tmp_path, calibration):
    path = tmp_path / "cam.toml"
    save_camera(path, calibration.camera, note="test")
    back = load_camera(path)
    assert back.camera == calibration.camera.camera  # reads back exactly what was used
    assert np.array_equal(back.mask, calibration.camera.mask)
    assert back.valid_at(96, 54).shape == (54, 96)
    s = tmp_path / "sync.toml"
    save_sync(Sync(1.25, 30.0, 0.9, 0.2, 1.1, 99, [(0.0, 60.0, 1.24)], ["a.mp4"]), s, "x.ulg")
    got = load_sync(s)
    assert (got.offset, got.drift_ppm, got.files, got.manual) == (1.25, 30.0, ["a.mp4"], False)
    s.write_text(s.read_text() + "manual_offset = 2.5\n".replace("\n", "", 0))
    text = s.read_text().replace("[fit]", "manual_offset = 2.5\n\n[fit]")
    s.write_text(text)
    got = load_sync(s)
    assert got.offset == 2.5 and got.manual
    assert got.log_time(10.0) == pytest.approx(2.5 + 10 * (1 + 30e-6))


def test_sync_command(setup):
    d, log, _, video = setup
    out = d / "sync.toml"
    r = runner.invoke(app, ["hud", "sync", str(log), str(video), "-o", str(out), "--jobs", "1"])
    assert r.exit_code == 0, r.output
    assert abs(load_sync(out).offset - ff.OFFSET) < FRAME
    assert "correlation" in r.output


def _files(setup, calibration):
    d, log, _, video = setup
    cam, sync = d / "cam.toml", d / "cal.sync.toml"
    save_camera(cam, calibration.camera)
    save_sync(calibration.sync, sync)
    return d, log, video, cam, sync


def test_sync_with_the_camera_file_reuses_the_calibration_scan(setup, calibration):
    d, log, video, cam, _ = _files(setup, calibration)
    scans = d / "data" / "cache" / "horizon"
    before = sorted(scans.iterdir())
    r = runner.invoke(
        app, ["hud", "sync", str(log), str(video), "-c", str(cam), "-o", str(d / "s.toml")]
    )
    assert r.exit_code == 0, r.output
    assert sorted(scans.iterdir()) == before  # no new scan
    assert load_sync(d / "s.toml").offset == pytest.approx(calibration.sync.offset, abs=1e-4)


def test_check_command(setup, calibration):
    d, log, video, cam, sync = _files(setup, calibration)
    for extra, name in (([], "check.png"), (["--offsets"], "offsets.png")):
        out = d / name
        r = runner.invoke(
            app,
            ["hud", "check", str(log), str(video), "--camera", str(cam), "--sync", str(sync),
             "-o", str(out), "--cell-width", "320", *extra],
        )  # fmt: skip
        assert r.exit_code == 0, r.output
        assert out.stat().st_size > 10_000


def test_render_command(setup, calibration):
    d, log, video, cam, sync = _files(setup, calibration)
    out = d / "hud.mp4"
    t0 = ff.OFFSET + 2.0
    r = runner.invoke(
        app,
        ["hud", "render", str(log), str(video), "--camera", str(cam), "--sync", str(sync),
         "--from", str(t0), "--to", str(t0 + 2.0), "-o", str(out), "--jobs", "2",
         "--preset", "veryfast"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    info = probe(out)
    assert (info.width, info.height, info.fps) == (*ff.SIZE, ff.FPS)
    assert info.frames == round(2.0 * ff.FPS) and not info.audio
    # The wrong files for this sync file are refused.
    other = d / "other.mp4"
    shutil.copy(video, other)
    r = runner.invoke(
        app, ["hud", "render", str(log), str(other), "--sync", str(sync), "-o", str(out)]
    )
    assert r.exit_code == 2 and "was made for" in r.output


def test_render_keeps_the_sound(tmp_path, setup):
    _, log, _, _ = setup
    clip = tmp_path / "with_sound.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=20",
         "-f", "lavfi", "-i", "sine=frequency=440", "-t", "3", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)],
        check=True,
    )  # fmt: skip
    out = tmp_path / "out.mp4"
    r = runner.invoke(
        app,
        ["hud", "render", str(log), str(clip), "--offset", "10", "--from", "10.5", "--to", "12",
         "-o", str(out), "--jobs", "1", "--size-mb", "0.5"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    info = probe(out)
    assert info.audio and info.frames == 30
    assert out.stat().st_size < 0.5e6 * 1.3


def test_unknown_preset_is_refused(setup, calibration):
    d, log, video, cam, sync = _files(setup, calibration)
    r = runner.invoke(
        app,
        ["hud", "render", str(log), str(video), "--camera", str(cam), "--sync", str(sync),
         "-o", str(d / "x.mp4"), "--preset", "quick"],
    )  # fmt: skip
    assert r.exit_code != 0 and "veryfast" in r.output


def test_preset_is_refused_with_nvenc(setup, calibration):
    d, log, video, cam, sync = _files(setup, calibration)
    r = runner.invoke(
        app,
        ["hud", "render", str(log), str(video), "--camera", str(cam), "--sync", str(sync),
         "-o", str(d / "x.mp4"), "--encoder", "nvenc", "--preset", "veryfast"],
    )  # fmt: skip
    assert r.exit_code == 2 and "x264 speed" in r.output
    assert not (d / "x.mp4").exists()


def test_output_plans():
    p = plan_output((2560, 1440), 50, 30)
    assert (p.width, p.height, p.crf, p.bitrate) == (2560, 1440, 18, None)
    p = plan_output((2560, 1440), 50, 30, width=1280, quality="small")
    assert (p.width, p.height, p.crf) == (1280, 720, 26)
    p = plan_output((2560, 1440), 50, 30, size_mb=200)  # plenty: full size
    assert p.width == 2560 and p.bitrate == pytest.approx(200e6 * 8 * 0.97 / 30 - 128_000, rel=1e-3)
    p = plan_output((2560, 1440), 50, 30, size_mb=20)  # too little for 1440p: shrink
    assert p.width < 2560 and p.bitrate / (p.width * p.height * 50) >= 0.049
    with pytest.raises(ValueError, match="too small"):
        plan_output((2560, 1440), 50, 600, size_mb=1)
    with pytest.raises(ValueError, match="quality"):
        plan_output((2560, 1440), 50, 30, quality="best")


def test_camera_file_needs_its_mask(tmp_path):
    path = tmp_path / "cam.toml"
    save_camera(path, CameraFile(ff.CAMERA, np.ones((9, 16), bool)))
    path.with_suffix(".mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="mask"):
        load_camera(path)


def test_footage_running_past_the_log_is_left_out_of_the_fit(setup):
    """The camera often records on after the log stops; those frames must not
    count as agreeing, and the offset must not move."""
    flight = setup[2]
    cam = Camera(640, 360)
    expected = Expected(flight, cam)
    t = np.arange(0.0, expected.t1 - ff.OFFSET + 10.0, 0.1)  # 10 s past the log's end
    up = expected.at(ff.OFFSET + t)
    past = ~np.isfinite(up).all(1)
    up[past] = cam.body_to_optical(np.array([0.0, 0.0, -1.0]))  # a level horizon
    sync = align(Track(t, up, np.ones(len(t))), flight)
    assert abs(sync.offset - ff.OFFSET) < 1e-3 and abs(sync.drift_ppm) < 50
    assert sync.samples == (ff.OFFSET + t < expected.t1 - MARGIN).sum()
    assert sync.rms_deg < 0.1


def test_correlation_at_every_shift_matches_a_direct_sum():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(80, 2)), rng.normal(size=(120, 2))
    b[30:110] = a + 0.3 * rng.normal(size=(80, 2))  # the footage is at log index + 30
    wa, wb = (rng.random(80) > 0.2).astype(float), np.ones(120)
    wb[5:15] = 0  # a gap in the log
    shifts, corr = _ncc_all_offsets(a, wa, b, wb, 40)
    for s in shifts[::7]:
        i = np.arange(max(0, -s), min(80, 120 - s))
        w = wa[i] * wb[i + s]
        if w.sum() < 40:
            assert np.isnan(corr[shifts == s][0])
            continue
        x, y = a[i], b[i + s]
        dx = x - (w[:, None] * x).sum(0) / w.sum()
        dy = y - (w[:, None] * y).sum(0) / w.sum()
        want = (w[:, None] * dx * dy).sum() / np.sqrt(
            (w[:, None] * dx * dx).sum() * (w[:, None] * dy * dy).sum()
        )
        assert corr[shifts == s][0] == pytest.approx(want, abs=1e-12)
    assert shifts[np.nanargmax(corr)] == 30


def test_a_gap_in_the_attitude_is_a_gap_for_the_sync_too(tmp_path):
    spec = simulate()
    for topic in spec.topics:
        if topic.name == "vehicle_attitude":
            t = (topic.fields["timestamp"] - topic.fields["timestamp"][0]) / 1e6
            keep = ~((t > 20.0) & (t < 21.0))
            topic.fields = {k: v[keep] for k, v in topic.fields.items()}
    flight = load_flight(write_ulog(tmp_path / "gap.ulg", spec))
    up = Expected(flight, Camera(640, 360)).at(np.array([10.0, 20.5]))
    assert np.isfinite(up[0]).all() and np.isnan(up[1]).all()
    assert "attitude.q" not in flight.sample(20.5)  # the HUD sees the same gap

"""Every file the package writes is written beside its place and moved there
when complete, and an error or an interruption at the last step (the move,
the encoder's end) leaves the earlier file as it was and nothing else
behind. Synthetic data only."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = ROOT / "tests" / "anchors" / "stab-30s" / "flight.ulg"
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class Interrupted(KeyboardInterrupt):
    """The interruption the tests inject (Ctrl-C at the worst moment)."""


def _files(folder: Path) -> set[str]:
    return {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def no_moves(monkeypatch):
    """Every move into place (``os.replace``, which ``Path.replace`` uses too)
    is interrupted."""

    def replace(*a, **k):
        raise Interrupted

    monkeypatch.setattr(os, "replace", replace)


# --- outputs ---------------------------------------------------------------------------


@needs_ffmpeg
def test_encoder_interrupted_while_finishing_cleans_up(tmp_path, monkeypatch):
    """An interruption in the encoder's final wait: ffmpeg is stopped and
    reaped, its partial file removed, the earlier file kept."""
    from flight_replay.video.encode import Encoder

    out = tmp_path / "x.mp4"
    out.write_bytes(b"old")
    enc = Encoder(out, 64, 48, 25)
    enc.write(np.zeros((48, 64, 3), np.uint8))
    real_wait = enc._proc.wait
    calls = []

    def wait(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise Interrupted
        return real_wait(*a, **k)

    monkeypatch.setattr(enc._proc, "wait", wait)
    with pytest.raises(Interrupted), enc:
        pass
    assert enc._proc.returncode is not None  # reaped
    assert out.read_bytes() == b"old"
    assert _files(tmp_path) == {"x.mp4"}


@needs_ffmpeg
def test_encoder_whose_move_fails_cleans_up(tmp_path, no_moves):
    from flight_replay.video.encode import Encoder

    out = tmp_path / "x.mp4"
    out.write_bytes(b"old")
    with pytest.raises(Interrupted), Encoder(out, 64, 48, 25) as enc:
        enc.write(np.zeros((48, 64, 3), np.uint8))
    assert out.read_bytes() == b"old"
    assert _files(tmp_path) == {"x.mp4"}


def test_csv_export_whose_move_fails_leaves_nothing(tmp_path, no_moves):
    from flight_replay.cli import app

    log = tmp_path / "f.ulg"
    shutil.copy(ANCHOR, log)
    out = tmp_path / "t.csv"
    out.write_text("old\n")
    CliRunner().invoke(app, ["export", str(log), "--channels", "airspeed.ias", "-o", str(out)])
    assert out.read_text() == "old\n"
    assert _files(tmp_path) == {"f.ulg", "t.csv"}


def test_picture_whose_move_fails_leaves_nothing(tmp_path, no_moves):
    from flight_replay.preview import save_png

    out = tmp_path / "p.png"
    out.write_bytes(b"old")
    with pytest.raises(Interrupted):
        save_png(np.zeros((4, 4, 4), np.uint8), out)
    assert out.read_bytes() == b"old" and _files(tmp_path) == {"p.png"}


def test_camera_and_sync_files_keep_the_earlier_ones_when_interrupted(tmp_path, no_moves):
    from flight_replay.video.calibrate import CameraConfig, CameraFile, save_camera
    from flight_replay.video.sync import Sync, save_sync

    cam, mask, sync = tmp_path / "c.toml", tmp_path / "c.mask.png", tmp_path / "s.toml"
    for p in (cam, mask, sync):
        p.write_bytes(b"old")
    with pytest.raises(Interrupted):
        save_camera(cam, CameraFile(CameraConfig(), np.ones((4, 4), bool)))
    with pytest.raises(Interrupted):
        save_sync(Sync(offset=1.0), sync)
    assert all(p.read_bytes() == b"old" for p in (cam, mask, sync))
    assert _files(tmp_path) == {"c.toml", "c.mask.png", "s.toml"}


def test_converted_model_whose_move_fails_leaves_nothing(tmp_path, no_moves):
    from flight_replay.scene.convert import _write_atomic

    out = tmp_path / "m.glb"
    out.write_bytes(b"old")
    with pytest.raises(Interrupted):
        _write_atomic(out, b"new")
    assert out.read_bytes() == b"old" and _files(tmp_path) == {"m.glb"}


# --- caches ----------------------------------------------------------------------------


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("FLIGHT_REPLAY_DATA", str(tmp_path))
    monkeypatch.delenv("FLIGHT_HUD_DATA", raising=False)
    return tmp_path / "cache"


def test_placement_cache_interrupted_leaves_nothing(cache, no_moves):
    from tests.test_overlay import duel_scene

    _, ov = duel_scene()
    ov.config.placement.cache = True
    with pytest.raises(Interrupted):
        ov.plan()
    assert _files(cache) == set()


def test_texture_cache_interrupted_leaves_nothing(cache, no_moves):
    from flight_replay.hud.background import PALETTES
    from flight_replay.scene.environment import cached_texture

    cached_texture.cache_clear()  # made by an earlier test: only in memory, not written here
    with pytest.raises(Interrupted):
        cached_texture("sky", PALETTES[next(iter(PALETTES))])
    assert _files(cache) == set()


def test_tile_download_interrupted_leaves_nothing(cache, no_moves, monkeypatch):
    import io

    import skia

    from flight_replay.map import tiles
    from flight_replay.preview import to_image

    png = bytes(to_image(np.zeros((4, 4, 4), np.uint8)).encodeToData(skia.kPNG, 100))
    monkeypatch.setattr(tiles.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(png))
    src = next(iter(tiles.PRESETS.values()))
    with pytest.raises(Interrupted):
        tiles.download(src, 3, [(1, 1)], delay=0)
    assert _files(cache) == set()


def test_analysis_copy_interrupted_leaves_nothing(cache, tmp_path, monkeypatch):
    """ffmpeg interrupted while it makes the analysis copy: its part file goes."""
    from flight_replay.video import proxy
    from flight_replay.video.probe import VideoInfo

    video = tmp_path / "a.mp4"
    video.write_bytes(b"video")

    def run(cmd, *a, **k):
        Path(cmd[-1]).write_bytes(b"half a copy")
        raise Interrupted

    monkeypatch.setattr(proxy.subprocess, "run", run)
    monkeypatch.setattr(proxy, "output_size", lambda info, width: (64, 48))
    info = VideoInfo.__new__(VideoInfo)
    object.__setattr__(info, "path", video)
    with pytest.raises(Interrupted):
        proxy.make_proxy(info)
    assert _files(cache) == set()

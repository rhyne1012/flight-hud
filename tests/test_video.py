"""Video probing and frame reading, on small synthetic videos.

Frame ``i`` of a test video is a flat grey of ``_level(i)``, so a decoded
frame tells which frame it is, and its reported time can be checked.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from flight_hud.video.decode import footage_frames, read_frames
from flight_hud.video.encode import Encoder
from flight_hud.video.probe import Footage, probe

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
FPS = 10.0


def _level(i: int) -> int:
    return 20 + (i % 20) * 10


def _video(path, frames, first=0, size=(64, 48), fps=FPS):
    with Encoder(path, *size, fps) as enc:
        for i in range(first, first + frames):
            enc.write(np.full((size[1], size[0], 3), _level(i), np.uint8))
    return path


def _index(frame) -> int:
    """Which frame (mod 20) a decoded grey frame is."""
    return round((float(frame.mean()) - 20) / 10) % 20


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    d = tmp_path_factory.mktemp("video")
    return [_video(d / "a.mp4", 25), _video(d / "b.mp4", 15, first=25)]


def test_probe(parts):
    info = probe(parts[0])
    assert (info.width, info.height, info.fps, info.codec) == (64, 48, 10.0, "h264")
    assert info.duration == pytest.approx(2.5, abs=0.01) and info.frames == 25
    with pytest.raises(FileNotFoundError):
        probe(parts[0].with_name("missing.mp4"))


def test_frames_have_exact_times(parts):
    info = probe(parts[0])
    got = list(read_frames(info, start=0.75))  # the first frame at or after 0.75 s
    assert [round(t * FPS) for t, _ in got] == list(range(8, 25))
    assert all(_index(f) == round(t * FPS) % 20 for t, f in got)
    got = list(read_frames(info, start=0.3, end=1.6, step=3, width=32))
    assert [round(t * FPS) for t, _ in got] == [3, 6, 9, 12, 15]
    assert all(_index(f) == round(t * FPS) % 20 for t, f in got)
    assert got[0][1].shape == (24, 32, 3)


def test_footage_joins_parts(parts):
    footage = Footage(parts)
    assert footage.duration == pytest.approx(4.0, abs=0.02)
    assert footage.locate(3.1) == (1, pytest.approx(0.6, abs=0.02))
    got = list(footage_frames(footage, start=2.0, end=3.0))
    assert [round(t * FPS) for t, _ in got] == list(range(20, 30))
    assert all(_index(f) == round(t * FPS) % 20 for t, f in got)  # no jump at the join
    with pytest.raises(ValueError, match="outside"):
        footage.locate(5.0)


def test_parts_must_match(parts, tmp_path):
    other = _video(tmp_path / "c.mp4", 5, size=(32, 24))
    with pytest.raises(ValueError, match="parts of one recording"):
        Footage([parts[0], other])

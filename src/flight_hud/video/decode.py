"""Read frames from video files through ffmpeg, as RGB arrays with their times.

Frame ``i`` of a file is at ``i / fps`` seconds (the cameras this tool is for
record at a constant frame rate). Reads can start anywhere: ffmpeg seeks to
the nearest key frame and decodes forward to the exact frame.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterator

import numpy as np

from flight_hud.video.encode import FfmpegError, ffmpeg_path
from flight_hud.video.probe import Footage, VideoInfo


def output_size(info: VideoInfo, width: int | None) -> tuple[int, int]:
    """Frame size after scaling to ``width`` (even numbers, aspect kept)."""
    w0, h0 = info.size
    if width is None or width >= w0:
        return w0, h0
    w = width - width % 2
    h = round(h0 * w / w0 / 2) * 2
    return w, h


def read_frames(
    info: VideoInfo,
    start: float = 0.0,
    end: float | None = None,
    step: int = 1,
    width: int | None = None,
    hwaccel: str | None = None,
    threads: int | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Every ``step``-th frame of one file from ``start`` to ``end`` (file time).

    Yields (time in the file, (H, W, 3) uint8 RGB). ``width`` scales down;
    ``hwaccel`` (for example "cuda") lets ffmpeg decode on the GPU.
    """
    end = info.duration if end is None else min(end, info.duration)
    first = max(0, math.ceil(start * info.fps - 1e-6))
    if first / info.fps >= end:
        return
    w, h = output_size(info, width)
    filters = [f"select=not(mod(n\\,{step}))"] if step > 1 else []
    if (w, h) != info.size:
        filters.append(f"scale={w}:{h}:flags=area")
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if threads:
        cmd += ["-threads", str(threads)]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    if first:
        cmd += ["-ss", f"{first / info.fps:.6f}"]
    cmd += ["-i", str(info.path), "-t", f"{end - first / info.fps:.6f}", "-an"]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = w * h * 3
    k = 0
    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            t = (first + k * step) / info.fps
            if t >= end - 1e-9:
                break
            yield t, np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            k += 1
    finally:
        proc.kill()
        proc.wait()
        err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
    if proc.returncode not in (0, -9) and k == 0:
        raise FfmpegError(f"ffmpeg could not decode {info.path}: {err or 'no message'}")


def footage_frames(
    footage: Footage,
    start: float = 0.0,
    end: float | None = None,
    step: int = 1,
    width: int | None = None,
    hwaccel: str | None = None,
    threads: int | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Like ``read_frames`` across the files of a footage; times are footage times."""
    end = footage.duration if end is None else min(end, footage.duration)
    for info, t0 in zip(footage.parts, footage.starts, strict=True):
        if t0 + info.duration <= start or t0 >= end:
            continue
        local = max(0.0, start - t0)
        for t, frame in read_frames(info, local, end - t0, step, width, hwaccel, threads):
            yield t0 + t, frame

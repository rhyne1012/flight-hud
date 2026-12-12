"""Read frames from video files through ffmpeg, as RGB arrays with their times.

Frame ``i`` of a file is at ``i / rate`` seconds (only constant frame rates
are accepted, see ``Footage``). Reads go by frame number and can start
anywhere: ffmpeg seeks to the nearest key frame and decodes forward to the
exact frame.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterator

import numpy as np

from flight_replay.video.encode import FfmpegError, ffmpeg_path
from flight_replay.video.probe import Footage, VideoInfo


def output_size(info: VideoInfo, width: int | None) -> tuple[int, int]:
    """Frame size after scaling to ``width`` (even numbers, aspect kept)."""
    w0, h0 = info.size
    if width is None or width >= w0:
        return w0, h0
    w = width - width % 2
    h = round(h0 * w / w0 / 2) * 2
    return w, h


def _fill(stream, frame: np.ndarray) -> bool:
    """Read one frame's bytes from ``stream`` into ``frame``; False at the end."""
    view = memoryview(frame).cast("B")
    got = 0
    while got < len(view):
        n = stream.readinto(view[got:])
        if not n:
            return False
        got += n
    return True


def _read(
    info: VideoInfo,
    first: int,
    stop: int,
    step: int = 1,
    width: int | None = None,
    hwaccel: str | None = None,
    threads: int | None = None,
    rgba: bool = False,
    reuse: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """Frames ``first``, ``first + step``, ... below ``stop`` of one file, by number.

    ``rgba`` gives (H, W, 4) frames with an opaque alpha channel; ``reuse``
    reads every frame into the same array, which the caller must be done
    with before asking for the next one.
    """
    count = -(-(stop - first) // step)
    if count <= 0:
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
    if first:  # half a frame early, so rounding of the time cannot skip the frame
        cmd += ["-ss", f"{float((first - 0.5) / info.rate):.6f}"]
    cmd += ["-i", str(info.path), "-an"]
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += ["-frames:v", str(count), "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "rgba" if rgba else "rgb24", "-"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    shape = (h, w, 4 if rgba else 3)
    frame = np.empty(shape, np.uint8)
    k = 0
    try:
        assert proc.stdout is not None
        while k < count:
            if not reuse and k:
                frame = np.empty(shape, np.uint8)
            if not _fill(proc.stdout, frame):
                break
            yield first + k * step, frame
            k += 1
    finally:
        proc.kill()
        proc.wait()
        err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
    if proc.returncode not in (0, -9) and k == 0:
        raise FfmpegError(f"ffmpeg could not decode {info.path}: {err or 'no message'}")


def _frame_at(t: float, rate) -> int:
    """The first frame at or after time ``t``."""
    return max(0, math.ceil(t * rate - 1e-6))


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
    stop = info.frames if end is None else min(info.frames, _frame_at(end, info.fps))
    for k, frame in _read(info, _frame_at(start, info.fps), stop, step, width, hwaccel, threads):
        yield k / info.fps, frame


def frames_between(
    footage: Footage,
    first: int,
    stop: int,
    step: int = 1,
    width: int | None = None,
    hwaccel: str | None = None,
    threads: int | None = None,
    rgba: bool = False,
    reuse: bool = False,
) -> Iterator[tuple[int, np.ndarray]]:
    """Footage frames ``first``, ``first + step``, ... below ``stop``, across the
    files (``rgba`` and ``reuse`` as for one file)."""
    stop = min(stop, footage.frames)
    for info, o in zip(footage.parts, footage.first_frames, strict=True):
        a, b = max(first, o), min(stop, o + info.frames)
        a += -(a - first) % step  # keep the step across the join
        if a >= b:
            continue
        for k, frame in _read(info, a - o, b - o, step, width, hwaccel, threads, rgba, reuse):
            yield o + k, frame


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
    fps = footage.fps
    stop = footage.frames if end is None else _frame_at(end, fps)
    first = _frame_at(start, fps)
    for k, frame in frames_between(footage, first, stop, step, width, hwaccel, threads):
        yield k / fps, frame

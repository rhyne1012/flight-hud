"""The HUD drawn over real footage, written as an MP4.

The time range is cut into chunks; each worker process decodes its own
chunk, draws the HUD on every frame at the log time the sync gives, and
encodes its own piece. The pieces are joined without re-encoding and the
footage's sound is added. ``render_frames`` does this for any frame source:
clips over the synthetic background use it too.

Output size (DESIGN.md section 7) is chosen one of two ways:

- resolution first: a width (default: the footage's) and a quality level;
  the file size follows.
- file size first: a target size in MB; the bitrate follows, and the
  resolution is lowered when that bitrate would be too low for it.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np

from flight_replay.hud.layout import Layout
from flight_replay.video.decode import frames_between
from flight_replay.video.encode import (
    NVENC_CQ_OFFSET,
    NVENC_SESSIONS,
    Encoder,
    FfmpegError,
    check_nvenc,
    codec_args,
    ffmpeg_failure,
    ffmpeg_path,
)
from flight_replay.video.probe import Footage
from flight_replay.video.sync import Sync, single_threaded

QUALITY = {"high": 18, "good": 22, "small": 26}  # x264 constant quality (CRF); NVENC: CRF + 5
MIN_BITS_PER_PIXEL = 0.05  # per frame; below this H.264 looks poor, so shrink the picture
MIN_WIDTH = 320
AUDIO_BITRATE = 128_000
WORKER_THREADS = 2  # decoder and encoder threads per worker


@dataclass(frozen=True)
class OutputPlan:
    width: int
    height: int
    crf: int | None  # constant quality, or
    bitrate: int | None  # bits/s for the video, aiming at a file size

    def describe(self, encoder: str = "x264") -> str:
        if self.crf is None:
            how = f"{self.bitrate / 1e6:.1f} Mb/s"
        elif encoder == "nvenc":
            how = f"quality CQ {self.crf + NVENC_CQ_OFFSET}"
        else:
            how = f"quality CRF {self.crf}"
        return f"{self.width}x{self.height}, {how}, {encoder}"


def _even(x: float) -> int:
    return max(2, round(x / 2) * 2)


def plan_output(
    source: tuple[int, int],
    fps: float,
    duration: float,
    width: int | None = None,
    quality: str = "high",
    size_mb: float | None = None,
    audio: bool = True,
) -> OutputPlan:
    sw, sh = source
    w = min(width or sw, sw)
    h = _even(sh * w / sw)
    w = _even(w)
    if size_mb is None:
        if quality not in QUALITY:
            raise ValueError(f"quality must be one of {', '.join(QUALITY)}")
        return OutputPlan(w, h, QUALITY[quality], None)
    total = size_mb * 8e6 / duration * 0.97  # keep 3 % for the container
    bitrate = int(total - (AUDIO_BITRATE if audio else 0))
    if bitrate <= 0:
        raise ValueError(f"{size_mb} MB is too small for {duration:.1f} s of video")
    bpp = bitrate / (w * h * fps)
    if bpp < MIN_BITS_PER_PIXEL:
        k = math.sqrt(bpp / MIN_BITS_PER_PIXEL)
        w2 = _even(w * k)
        if w2 < MIN_WIDTH:
            raise ValueError(
                f"{size_mb} MB for {duration:.1f} s would need a picture under {MIN_WIDTH} "
                "pixels wide; give a larger size or a shorter range"
            )
        w, h = w2, _even(sh * w2 / sw)
    return OutputPlan(w, h, None, bitrate)


# --- frame sources ---------------------------------------------------------------
#
# A source gives the frames to draw on, each with the log time it shows. The
# frames come from the footage (the picture is the background) or are made
# here (painted with a synthetic background, or black). Sources are pickled to
# the worker processes, so they hold only names and numbers.


class FootageSource:
    """Frames of the footage; the log time of each comes from the sync."""

    background: str | None = None  # the frame's own picture is the background

    def __init__(self, footage: Footage, sync: Sync) -> None:
        self.paths = [str(p.path) for p in footage.parts]
        self.sync = asdict(sync)
        self.rate = footage.rate
        self._opened: tuple[Footage, Sync] | None = None  # in the worker, once

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_opened": None}

    def frames(self, k0: int, k1: int, size: tuple[int, int]) -> Iterator[tuple[float, np.ndarray]]:
        if self._opened is None:
            self._opened = Footage(self.paths), Sync(**self.sync)
        footage, sync = self._opened
        w, h = size
        fps = footage.fps
        for k, frame in frames_between(
            footage, k0, k1, width=w, threads=WORKER_THREADS, rgba=True, reuse=True
        ):
            if frame.shape[:2] != (h, w):
                raise FfmpegError(f"decoded {frame.shape[1]}x{frame.shape[0]}, expected {w}x{h}")
            yield float(sync.log_time(k / fps)), frame


class SyntheticSource:
    """Frames at log times t0 + k / fps over a synthetic background, or black."""

    def __init__(self, t0: float, fps: float, background: str | None) -> None:
        self.t0, self.fps, self.background = t0, fps, background
        self.rate = Fraction(fps).limit_denominator(100_000)

    def frames(self, k0: int, k1: int, size: tuple[int, int]) -> Iterator[tuple[float, np.ndarray]]:
        w, h = size
        frame = np.zeros((h, w, 4), np.uint8)
        for k in range(k0, k1):
            if self.background is None:  # black, opaque
                frame[...] = 0
                frame[..., 3] = 255
            yield self.t0 + k / self.fps, frame


# --- workers ---------------------------------------------------------------------

_worker: dict = {}


def _init_worker(log, profiles, layout, size, source) -> None:
    from flight_replay.hud.renderer import Hud
    from flight_replay.timeline import load_flight

    _worker["flight"] = load_flight(log, profiles)
    _worker["hud"] = Hud(layout, *size)
    _worker["source"] = source
    _worker["size"] = size


def _render_chunk(args) -> int:
    k0, k1, path, crf, bitrate, preset, encoder = args
    flight, hud, source = _worker["flight"], _worker["hud"], _worker["source"]
    w, h = _worker["size"]
    n = 0
    with Encoder(
        path, w, h, source.rate, crf, preset, bitrate, WORKER_THREADS, rgba=True, encoder=encoder
    ) as enc:
        # Each frame is one reused RGBA array: the HUD is drawn into it and the
        # same array goes to the encoder, with no copies.
        for t, frame in source.frames(k0, k1, (w, h)):
            hud.render_into(frame, flight.sample(t), source.background, flight)
            enc.write(frame)
            n += 1
    return n


def render_frames(
    log: str | Path,
    profiles: Sequence[str | Path],
    layout: Layout,
    source: FootageSource | SyntheticSource,
    k0: int,
    k1: int,
    out: str | Path,
    size: tuple[int, int],
    crf: int | None = 18,
    bitrate: int | None = None,
    preset: str | None = None,
    jobs: int = 1,
    progress: Callable[[int, int], None] | None = None,
    sound: Callable[[Path], Path | None] | None = None,
    encoder: str = "x264",
) -> int:
    """Frames k0..k1 of ``source`` with the HUD, as an MP4. Returns frames written.

    The frames are cut into chunks; each worker process draws its chunk and
    encodes its own piece, and the pieces are joined without re-encoding.
    ``sound(tmp_dir)`` may return a sound file to add. ``encoder`` and
    ``preset`` are as for ``Encoder``; with NVENC, at most ``NVENC_SESSIONS``
    workers run, after one frame has shown that NVENC works here.
    """
    codec_args(encoder, preset, crf, bitrate)  # an unknown encoder or preset, before any work
    if encoder == "nvenc":
        check_nvenc(crf, bitrate)
        jobs = min(jobs, NVENC_SESSIONS)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = k1 - k0
    n_chunks = max(1, min(jobs * 2, n // 25 or 1))
    edges = np.linspace(k0, k1, n_chunks + 1).round().astype(int)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".flight-replay-") as tmp:
        tmpd = Path(tmp)
        work = [
            (int(a), int(b), str(tmpd / f"part{i:04d}.mp4"), crf, bitrate, preset, encoder)
            for i, (a, b) in enumerate(pairwise(edges))
            if b > a
        ]
        args = (str(log), [str(p) for p in profiles], layout, size, source)
        done = 0
        if jobs <= 1:
            _init_worker(*args)
            results = map(_render_chunk, work)
        else:
            with single_threaded():  # numpy in each worker on one thread
                pool = mp.get_context("spawn").Pool(jobs, _init_worker, args)
            results = pool.imap(_render_chunk, work)
        try:
            for frames in results:
                done += frames
                if progress:
                    progress(done, n)
        finally:
            if jobs > 1:
                pool.terminate()
                pool.join()
        if done != n:
            raise FfmpegError(f"wrote {done} frames, expected {n}")
        listing = tmpd / "parts.txt"
        listing.write_text("".join(f"file '{w[2]}'\n" for w in work))
        audio = sound(tmpd) if sound else None
        cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "concat", "-safe", "0", "-i", str(listing)]  # fmt: skip
        if audio is not None:
            cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-shortest"]
        joined = tmpd / f"joined{out.suffix}"  # moved over ``out`` once complete
        cmd += ["-c", "copy", "-movflags", "+faststart", str(joined)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise ffmpeg_failure(f"could not join the pieces of the video {out}", r.stderr)
        os.replace(joined, out)
    return n


def frame_range(footage: Footage, sync: Sync, t0: float, t1: float) -> tuple[int, int]:
    """Footage frames [k0, k1) whose log times fall in [t0, t1)."""
    a = float(sync.footage_time(t0))
    b = float(sync.footage_time(t1))
    a, b = max(a, 0.0), min(b, footage.duration)
    k0, k1 = math.ceil(a * footage.fps - 1e-6), math.ceil(b * footage.fps - 1e-6)
    k1 = min(k1, footage.frames)
    if k1 <= k0:
        raise ValueError(f"no footage between log times {t0:.2f} and {t1:.2f} s")
    return k0, k1


def _audio(footage: Footage, a: float, b: float, out: Path) -> Path | None:
    """The footage's sound from footage time a to b as AAC, or None without sound."""
    parts = []
    for info, s in zip(footage.parts, footage.starts, strict=True):
        lo, hi = max(a, s), min(b, s + info.duration)
        if hi > lo:
            if not info.audio:
                return None
            parts.append((info.path, lo - s, hi - lo))
    if not parts:
        return None
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for path, ss, dur in parts:
        cmd += ["-ss", f"{ss:.6f}", "-t", f"{dur:.6f}", "-i", str(path)]
    joined = "".join(f"[{i}:a:0]" for i in range(len(parts)))
    cmd += ["-filter_complex", f"{joined}concat=n={len(parts)}:v=0:a=1[a]", "-map", "[a]",
            "-c:a", "aac", "-b:a", str(AUDIO_BITRATE), str(out)]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ffmpeg_failure("could not extract the sound of the footage", r.stderr)
    return out


def render_video(
    footage: Footage,
    log: str | Path,
    profiles: Sequence[str | Path],
    layout: Layout,
    sync: Sync,
    t0: float,
    t1: float,
    out: str | Path,
    plan: OutputPlan,
    audio: bool = True,
    jobs: int = 1,
    progress: Callable[[int, int], None] | None = None,
    preset: str | None = None,
    encoder: str = "x264",
) -> int:
    """Render log times t0..t1 of the footage with the HUD. Returns frames written.

    ``encoder`` is x264 or nvenc; ``preset`` is the x264 speed (``encode.PRESETS``)."""
    k0, k1 = frame_range(footage, sync, t0, t1)
    fps = footage.fps

    def sound(tmp: Path) -> Path | None:
        return _audio(footage, k0 / fps, k1 / fps, tmp / "sound.m4a") if audio else None

    return render_frames(
        log, profiles, layout, FootageSource(footage, sync), k0, k1, out,
        (plan.width, plan.height), plan.crf, plan.bitrate, preset, jobs, progress, sound,
        encoder,
    )  # fmt: skip

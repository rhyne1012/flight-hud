"""Write frames to a video file by piping raw pixels into ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


class FfmpegError(RuntimeError):
    """ffmpeg is missing or failed; the message says what to do."""


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise FfmpegError(
            "ffmpeg not found on PATH; install it (for example `sudo apt install ffmpeg`)"
        )
    return path


# x264 presets, fastest first: faster ones encode sooner, but at the same
# quality setting the file is a little larger or looks a little worse.
PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast",
           "medium", "slow", "slower", "veryslow")  # fmt: skip


class Encoder:
    """H.264 MP4 writer. Use as a context manager; frames are (H, W, 3) uint8
    RGB, or (H, W, 4) RGBA with ``rgba`` (the alpha channel is ignored)."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float | Fraction,
        crf: int | None = 18,
        preset: str = "medium",
        bitrate: int | None = None,
        threads: int | None = None,
        rgba: bool = False,
    ) -> None:
        """``crf`` sets constant quality; ``bitrate`` (bits/s) instead aims at a
        file size. ``threads`` limits the encoder's threads. ``fps`` may be exact
        (``Fraction(30000, 1001)``)."""
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
        if width % 2 or height % 2:
            raise ValueError(f"H.264 needs an even frame size, got {width}x{height}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.shape = (height, width, 4 if rgba else 3)
        self.frames = 0
        cmd = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba" if rgba else "rgb24", "-s", f"{width}x{height}",
            "-r", str(Fraction(fps).limit_denominator(100_000)), "-i", "-",
            "-c:v", "libx264", "-preset", preset,
        ]  # fmt: skip
        if bitrate is not None:
            cmd += ["-b:v", str(bitrate), "-maxrate", str(int(bitrate * 1.5)),
                    "-bufsize", str(int(bitrate * 2))]  # fmt: skip
        else:
            cmd += ["-crf", str(18 if crf is None else crf)]
        if threads:
            cmd += ["-threads", str(threads)]
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"frame must be uint8 {self.shape}, got {frame.dtype} {frame.shape}")
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            self._fail()
        self.frames += 1

    def close(self) -> None:
        assert self._proc.stdin is not None
        if not self._proc.stdin.closed:
            self._proc.stdin.close()
        if self._proc.wait() != 0:
            self._fail()

    def _fail(self) -> None:
        self._proc.wait()
        err = self._proc.stderr.read().decode(errors="replace").strip() if self._proc.stderr else ""
        raise FfmpegError(f"ffmpeg failed writing {self.path}: {err or 'no message'}")

    def abort(self) -> None:
        self._proc.kill()
        self._proc.wait()
        self.path.unlink(missing_ok=True)

    def __enter__(self) -> Encoder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

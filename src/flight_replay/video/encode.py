"""Write frames to a video file by piping raw pixels into ffmpeg."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import uuid
from fractions import Fraction
from pathlib import Path

import numpy as np


class FfmpegError(RuntimeError):
    """ffmpeg is missing or failed; the message says what to do."""


def ffmpeg_failure(sentence: str, stderr: str | bytes | None, lines: int = 6) -> FfmpegError:
    """An FfmpegError saying in plain words what failed, then ffmpeg's last lines."""
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    tail = [x.rstrip() for x in (stderr or "").splitlines() if x.strip()][-lines:]
    if not tail:
        return FfmpegError(f"{sentence} (ffmpeg gave no message)")
    return FfmpegError(f"{sentence}. ffmpeg's last lines:\n  " + "\n  ".join(tail))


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

# Video encoders: x264 on the CPU, or NVENC on an NVIDIA GPU (H.264 too).
ENCODERS = ("x264", "nvenc")
# NVENC's constant quality (CQ) is x264's CRF plus this: CRF 18 and CQ 23 gave
# about the same SSIM on the development footage, NVENC's file a quarter larger.
NVENC_CQ_OFFSET = 5
# NVENC encoders open at once, at most: a GeForce card refuses more than a few
# (12 on the development machine), and past 8 the CPU, not the GPU, is the limit.
NVENC_SESSIONS = 8


def codec_args(
    encoder: str = "x264",
    preset: str | None = None,
    crf: int | None = 18,
    bitrate: int | None = None,
    threads: int | None = None,
) -> list[str]:
    """ffmpeg's options for the video encoder: codec, speed, quality or bitrate.

    ``preset`` is the x264 speed (default medium); NVENC has fixed settings.
    ``crf`` is x264's constant quality (NVENC uses CRF + ``NVENC_CQ_OFFSET``);
    ``bitrate`` (bits/s) aims at a file size instead. ``threads`` limits x264.
    """
    q = 18 if crf is None else crf
    rate = [] if bitrate is None else ["-b:v", str(bitrate), "-maxrate", str(int(bitrate * 1.5)),
                                       "-bufsize", str(int(bitrate * 2))]  # fmt: skip
    if encoder == "x264":
        preset = preset or "medium"
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
        args = ["-c:v", "libx264", "-preset", preset, *(rate or ["-crf", str(q)])]
        return args + (["-threads", str(threads)] if threads else [])
    if encoder == "nvenc":
        if preset is not None:
            raise ValueError("--preset is the x264 speed; NVENC has fixed settings, leave it out")
        quality = ["-cq", str(q + NVENC_CQ_OFFSET), "-b:v", "0"]
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-profile:v", "high",
                "-rc", "vbr", *(rate or quality)]  # fmt: skip
    raise ValueError(f"unknown encoder {encoder!r}; choose from {', '.join(ENCODERS)}")


def _nvenc_hint(err: str) -> str:
    if "OpenEncodeSessionEx" in err:
        return (" The GPU may be running too many NVENC encoders at once: close other "
                "encoders (screen recorders, other renders) or lower --jobs.")  # fmt: skip
    return ""


def check_nvenc(crf: int | None = 18, bitrate: int | None = None) -> None:
    """Encode one black frame with NVENC's settings; FfmpegError if NVENC cannot.

    ffmpeg lists h264_nvenc even where there is no NVIDIA GPU, so only a real
    encode tells. It takes well under a second.
    """
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin",
           "-f", "lavfi", "-i", "color=black:size=256x144:rate=25", "-frames:v", "1",
           *codec_args("nvenc", None, crf, bitrate),
           "-pix_fmt", "yuv420p", "-f", "null", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ffmpeg_failure(
            "NVENC is not available here (it needs an NVIDIA GPU and an ffmpeg built with "
            f"h264_nvenc); use --encoder x264.{_nvenc_hint(r.stderr)}",
            r.stderr,
        )


# What the clip commands take: an encoder, or auto (NVENC where it works, else x264).
ENCODER_CHOICES = ("auto", *ENCODERS)


def choose_encoder(
    encoder: str, preset: str | None = None, crf: int | None = 18
) -> tuple[str, str]:
    """Resolve the clip commands' ``--encoder``: returns the encoder and one line
    saying which one is used and why.

    ``auto`` takes NVENC when one test frame encodes with it here (``check_nvenc``),
    else x264; with an x264 ``preset`` it takes x264. ``nvenc`` is checked the same
    way and fails before any work if it cannot run. ``x264`` is taken as it is."""
    if encoder not in ENCODER_CHOICES:
        raise ValueError(f"unknown encoder {encoder!r}; choose from {', '.join(ENCODER_CHOICES)}")
    if encoder == "x264":
        return "x264", "encoder: x264"
    if encoder == "nvenc":
        check_nvenc(crf)
        return "nvenc", "encoder: nvenc"
    if preset is not None:
        return "x264", "encoder: x264 (auto; --preset is an x264 option)"
    try:
        check_nvenc(crf)
    except FfmpegError as e:
        # ffmpeg's first word from the encoder itself (CUDA_ERROR_NO_DEVICE, no libcuda,
        # an unknown encoder), without its "[h264_nvenc @ 0x...]" prefix
        lines = [x.strip() for x in str(e).splitlines()[1:]] or [str(e)]
        said = [x for x in lines if "nvenc @" in x] or lines
        reason = said[0].split("] ", 1)[-1]
        return "x264", f"encoder: x264 (auto; NVENC is not available here: {reason})"
    return "nvenc", "encoder: nvenc (auto; NVENC works here, --encoder x264 for the CPU)"


class Encoder:
    """H.264 MP4 writer. Use as a context manager; frames are (H, W, 3) uint8
    RGB, or (H, W, 4) RGBA with ``rgba`` (the alpha channel is ignored).

    ffmpeg writes a hidden file beside ``path``, which replaces ``path`` only
    when the video is complete: a failed or aborted encode leaves an earlier
    file of that name as it was."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float | Fraction,
        crf: int | None = 18,
        preset: str | None = None,
        bitrate: int | None = None,
        threads: int | None = None,
        rgba: bool = False,
        encoder: str = "x264",
    ) -> None:
        """``crf`` sets constant quality; ``bitrate`` (bits/s) instead aims at a
        file size. ``threads`` limits x264's threads. ``fps`` may be exact
        (``Fraction(30000, 1001)``). ``encoder`` is x264 or nvenc (see
        ``codec_args``); either way ffmpeg turns the frames into YUV on the CPU,
        so the colours are the same."""
        codec = codec_args(encoder, preset, crf, bitrate, threads)
        if width % 2 or height % 2:
            raise ValueError(f"H.264 needs an even frame size, got {width}x{height}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_name(
            f".{self.path.stem}.{os.getpid()}-{uuid.uuid4().hex[:8]}.partial{self.path.suffix}"
        )
        self.shape = (height, width, 4 if rgba else 3)
        self.frames = 0
        cmd = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba" if rgba else "rgb24", "-s", f"{width}x{height}",
            "-r", str(Fraction(fps).limit_denominator(100_000)), "-i", "-", *codec,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.partial),
        ]  # fmt: skip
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
        """Finish the video and move it over ``path``. Whatever stops this
        (ffmpeg failing, the move failing, an interruption) stops and reaps
        ffmpeg and removes its partial file: ``path`` is then as it was."""
        assert self._proc.stdin is not None
        try:
            with contextlib.suppress(BrokenPipeError):  # ffmpeg has gone: its exit code says why
                if not self._proc.stdin.closed:
                    self._proc.stdin.close()
            if self._proc.wait() != 0:
                self._fail()
            os.replace(self.partial, self.path)
        finally:
            self._cleanup()

    def _fail(self) -> None:
        self._proc.wait()
        err = self._proc.stderr.read().decode(errors="replace").strip() if self._proc.stderr else ""
        raise ffmpeg_failure(f"could not encode the video {self.path}.{_nvenc_hint(err)}", err)

    def abort(self) -> None:
        """Stop ffmpeg and remove what it wrote (``path`` itself is untouched)."""
        self._cleanup()

    def _cleanup(self) -> None:
        """Kill ffmpeg if it still runs, reap it (an interruption while
        waiting does not leave it running) and remove the partial file
        (gone already after a move into place)."""
        try:
            if self._proc.poll() is None:
                self._proc.kill()
            while True:
                try:
                    self._proc.wait()
                    break
                except KeyboardInterrupt:
                    continue  # it was killed: the wait is short; reap it first
        finally:
            for f in (self._proc.stdin, self._proc.stderr):
                if f is not None and not f.closed:
                    with contextlib.suppress(OSError):
                        f.close()
            self.partial.unlink(missing_ok=True)

    def __enter__(self) -> Encoder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

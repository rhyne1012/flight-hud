"""Small copies of the footage for analysis.

Finding the horizon needs only a few hundred pixels across, but decoding
full-size footage is slow. Each source file is converted once into a small
H.264 copy with every frame kept (so frame times are unchanged), cached under
``cache/proxy``, and every later analysis reads the copy.
"""

from __future__ import annotations

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flight_replay.cache import cache_root
from flight_replay.outputs import partial_path
from flight_replay.video.decode import output_size
from flight_replay.video.encode import FfmpegError, ffmpeg_failure, ffmpeg_path
from flight_replay.video.horizon import ANALYSIS_WIDTH
from flight_replay.video.probe import Footage, VideoInfo

PROXY_VERSION = 1  # bump when the way proxies are made changes


def proxy_path(info: VideoInfo, width: int = ANALYSIS_WIDTH) -> Path:
    st = info.path.stat()
    key = f"{info.path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{width}|{PROXY_VERSION}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return cache_root() / "proxy" / f"{info.path.stem}-{width}-{digest}.mp4"


def make_proxy(info: VideoInfo, width: int = ANALYSIS_WIDTH, hwaccel: str | None = None) -> Path:
    out = proxy_path(info, width)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = output_size(info, width)
    tmp = partial_path(out)  # moved over ``out`` once complete
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    cmd += [
        "-i", str(info.path), "-an", "-vf", f"scale={w}:{h}:flags=area",
        "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "12", "-pix_fmt", "yuv420p", str(tmp),
    ]  # fmt: skip
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise ffmpeg_failure(f"could not make an analysis copy of {info.path}", result.stderr)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def proxy_footage(
    footage: Footage, width: int = ANALYSIS_WIDTH, hwaccel: str | None = None
) -> Footage:
    """The footage as small copies (made on first use, in parallel).

    ``hwaccel`` (for example "cuda") lets ffmpeg decode on the GPU; at this
    size the frames are the same as decoded on the CPU.
    """
    with ThreadPoolExecutor(max_workers=min(4, len(footage.parts))) as pool:
        paths = list(pool.map(lambda p: make_proxy(p, width, hwaccel), footage.parts))
    small = Footage(paths)
    for big, little in zip(footage.parts, small.parts, strict=True):
        if (little.frames, little.rate) != (big.frames, big.rate):
            raise FfmpegError(
                f"the analysis copy of {big.path.name} has {little.frames} frames at "
                f"{little.fps:g} fps, the file {big.frames} at {big.fps:g} fps; "
                f"delete {proxy_path(big, width)} and retry"
            )
    return small

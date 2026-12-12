"""What a video file contains, and footage split over several files.

Cameras split long recordings into files of a few minutes; ``Footage`` joins
an ordered list of them into one timeline that starts at 0 s. Frames are the
clock: frame ``k`` of the footage is at ``k / rate`` seconds, and each part
starts at the frame after the last one of the part before. Only footage with
a constant frame rate is accepted.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from flight_replay.video.encode import FfmpegError, ffmpeg_failure


def ffprobe_path() -> str:
    path = shutil.which("ffprobe")
    if path is None:
        raise FfmpegError("ffprobe not found on PATH; it comes with ffmpeg")
    return path


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    rate: Fraction  # frames per second, exact (for example 30000/1001)
    duration: float  # seconds, as the container says
    frames: int  # from the container, or duration x rate when it does not say
    codec: str
    rotation: int  # degrees the picture is meant to be turned when shown
    bit_rate: int | None
    audio: bool = False  # the file has a sound track
    variable: bool = False  # the frame rate varies (average differs from nominal)

    @property
    def fps(self) -> float:
        return float(self.rate)

    @property
    def size(self) -> tuple[int, int]:
        """Width and height as shown (after the rotation)."""
        if self.rotation % 180:
            return self.height, self.width
        return self.width, self.height


def _rate(text: str | None) -> Fraction:
    try:
        return Fraction(text or "0/1")
    except (ValueError, ZeroDivisionError):  # "0/0" when unknown
        return Fraction(0)


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    cmd = [
        ffprobe_path(), "-v", "error",
        "-show_streams", "-show_format", "-of", "json", str(path),
    ]  # fmt: skip
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ffmpeg_failure(f"ffprobe could not read {path}", result.stderr)
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = [x for x in streams if x.get("codec_type") == "video"]
    if not video:
        raise FfmpegError(f"{path} has no video stream")
    s, fmt = video[0], data.get("format", {})
    average, nominal = _rate(s.get("avg_frame_rate")), _rate(s.get("r_frame_rate"))
    variable = bool(average and nominal and abs(average / nominal - 1) > 0.002)
    rate = nominal if nominal and not variable else average or nominal
    if not rate:
        raise FfmpegError(f"ffprobe gives no frame rate for {path}")
    duration = float(s.get("duration") or fmt.get("duration") or 0.0)
    rotation = 0
    for side in s.get("side_data_list", []):
        if "rotation" in side:
            rotation = int(side["rotation"]) % 360
    nb = s.get("nb_frames")
    br = s.get("bit_rate") or fmt.get("bit_rate")
    return VideoInfo(
        path=path,
        width=int(s["width"]),
        height=int(s["height"]),
        rate=rate,
        duration=duration,
        frames=int(nb) if nb else round(duration * rate),
        codec=s.get("codec_name", "?"),
        rotation=rotation,
        bit_rate=int(br) if br else None,
        audio=any(x.get("codec_type") == "audio" for x in streams),
        variable=variable,
    )


class Footage:
    """One recording, possibly split over several files, played back to back."""

    def __init__(self, paths: list[str | Path]) -> None:
        if not paths:
            raise ValueError("give at least one video file")
        self.parts = [probe(p) for p in paths]
        first = self.parts[0]
        for p in self.parts:
            if p.variable:
                raise ValueError(
                    f"{p.path.name} has a variable frame rate (about {p.fps:.2f} fps on "
                    "average); flight-replay needs a constant one. Convert it first, for example "
                    f"`ffmpeg -i {p.path.name} -fps_mode cfr -r {round(p.fps)} -c:a copy "
                    f"{p.path.stem}-cfr.mp4`"
                )
        for p in self.parts[1:]:
            if (p.size, p.rate) != (first.size, first.rate):
                raise ValueError(
                    f"{p.path.name} is {p.size[0]}x{p.size[1]} at {p.fps:g} fps, but "
                    f"{first.path.name} is {first.size[0]}x{first.size[1]} at {first.fps:g} fps; "
                    "the files must be parts of one recording"
                )
        self.rate = first.rate
        self.first_frames = []  # footage frame number of each part's first frame
        k = 0
        for p in self.parts:
            self.first_frames.append(k)
            k += p.frames
        self.frames = k
        self.starts = [float(k / self.rate) for k in self.first_frames]
        self.duration = float(self.frames / self.rate)

    @property
    def fps(self) -> float:
        return float(self.rate)

    @property
    def size(self) -> tuple[int, int]:
        return self.parts[0].size

    def locate(self, t: float) -> tuple[int, float]:
        """Which file and the time in it for footage time ``t``."""
        if not 0.0 <= t <= self.duration:
            raise ValueError(f"time {t:.3f} s is outside the footage (0 to {self.duration:.3f} s)")
        for i in range(len(self.parts) - 1, -1, -1):
            if t >= self.starts[i]:
                return i, min(t - self.starts[i], float(self.parts[i].frames / self.rate))
        return 0, t  # pragma: no cover - t >= 0 always matches part 0

"""Previews over a synthetic background: one frame, a contact sheet, or a short clip."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import skia

from flight_replay.hud.layout import Layout
from flight_replay.hud.renderer import Hud
from flight_replay.hud.style import load_typeface
from flight_replay.timeline import FlightData


def to_image(rgba: np.ndarray) -> skia.Image:
    return skia.Image.fromarray(np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType)


def save_png(rgba: np.ndarray, path: str | Path) -> Path:
    """Write a picture: JPEG when the name ends in .jpg or .jpeg, else PNG. It is
    written beside ``path`` first and moved into place when complete."""
    from flight_replay.outputs import write_atomic

    path = Path(path)
    jpeg = path.suffix.lower() in (".jpg", ".jpeg")
    image = to_image(rgba)
    if jpeg:  # JPEG has no alpha: put the picture on black
        image = to_image(np.dstack([rgba[..., :3], np.full(rgba.shape[:2], 255, np.uint8)]))
    data = image.encodeToData(skia.kJPEG if jpeg else skia.kPNG, 92 if jpeg else 100)
    if data is None:
        raise OSError(f"could not encode the picture for {path}")
    return write_atomic(path, bytes(data))


def render_frame(
    flight: FlightData,
    layout: Layout,
    t: float,
    size: tuple[int, int] = (1920, 1080),
    background: str | None = "clear",
) -> np.ndarray:
    if not 0.0 <= t <= flight.duration:
        raise ValueError(f"time {t} s is outside the log (0 to {flight.duration:.1f} s)")
    hud = Hud(layout, *size)
    return hud.render(flight.sample(t), background, flight=flight)


def contact_sheet(
    flight: FlightData,
    layout: Layout,
    times: Sequence[float],
    backgrounds: Sequence[str | None],
    size: tuple[int, int] = (1920, 1080),
    cell_width: int = 960,
    columns: int | None = None,
) -> np.ndarray:
    """One captioned cell per (time, background), times first, filled row by row.

    By default there is one row per time and one column per background.
    """
    hud = Hud(layout, *size)
    cell_h = round(cell_width * size[1] / size[0])
    caption = max(22, cell_width // 30)
    gap = 6
    cells = [(t, bg) for t in times for bg in backgrounds]
    cols = columns or len(backgrounds)
    rows = -(-len(cells) // cols)
    width = cols * cell_width + (cols + 1) * gap
    height = rows * (cell_h + caption) + (rows + 1) * gap
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(24, 24, 24))
    font = skia.Font(load_typeface("B612-Bold.ttf"), caption * 0.7)
    text_paint = skia.Paint(Color=skia.ColorSetRGB(230, 230, 230), AntiAlias=True)
    sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    states = {t: flight.sample(t) for t in times}
    for i, (t, bg) in enumerate(cells):
        r, c = divmod(i, cols)
        x = gap + c * (cell_width + gap)
        y = gap + r * (cell_h + caption + gap)
        img = to_image(hud.render(states[t], bg, flight=flight))
        canvas.drawImageRect(img, skia.Rect.MakeXYWH(x, y + caption, cell_width, cell_h), sampling)
        label = f"t = {t:.1f} s   {bg or 'no background'}"
        canvas.drawString(label, x + 4, y + caption * 0.75, font, text_paint)
    return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)


# --- clips -----------------------------------------------------------------


def default_jobs() -> int:
    """Worker processes for clips: about three quarters of the usable CPUs."""
    from flight_replay.machine import usable_cpus

    return max(1, usable_cpus() * 3 // 4 - 1)


def render_clip(
    log: str | Path,
    profiles: Sequence[str | Path],
    layout: Layout,
    t0: float,
    t1: float,
    out: str | Path,
    size: tuple[int, int] = (1920, 1080),
    background: str | None = "clear",
    fps: float = 50.0,
    jobs: int | None = None,
    progress=None,
    preset: str | None = None,
    encoder: str = "x264",
) -> int:
    """Render log time t0..t1 as an MP4 over a synthetic background (or black,
    with ``background`` None). Returns frames.

    ``encoder`` is x264 or nvenc; ``preset`` is the x264 speed (``encode.PRESETS``)."""
    from flight_replay.video.render import SyntheticSource, render_frames

    n = round((t1 - t0) * fps)
    if n < 1:
        raise ValueError("the clip must be at least one frame long")
    source = SyntheticSource(t0, fps, background)
    return render_frames(
        log, profiles, layout, source, 0, n, out, size, preset=preset,
        jobs=jobs or default_jobs(), progress=progress, encoder=encoder,
    )  # fmt: skip

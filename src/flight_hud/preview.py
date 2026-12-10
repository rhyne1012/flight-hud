"""Previews over a synthetic background: one frame, a contact sheet, or a short clip."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import skia

from flight_hud.hud.layout import Layout
from flight_hud.hud.renderer import Hud
from flight_hud.hud.style import load_typeface
from flight_hud.timeline import FlightData


def to_image(rgba: np.ndarray) -> skia.Image:
    return skia.Image.fromarray(np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType)


def save_png(rgba: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_image(rgba).save(str(path), skia.kPNG)
    if not path.is_file():
        raise OSError(f"could not write {path}")
    return path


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

_worker: dict = {}


def _init_worker(log, profiles, layout, size, background) -> None:
    from flight_hud.timeline import load_flight

    _worker["flight"] = load_flight(log, profiles)
    _worker["hud"] = Hud(layout, *size)
    _worker["background"] = background


def _render_rgb(t: float) -> bytes:
    flight, hud = _worker["flight"], _worker["hud"]
    rgba = hud.render(flight.sample(t), _worker["background"], flight=flight)
    if _worker["background"] is None:  # no background: composite the HUD over black
        rgb = rgba[..., :3].astype(np.uint16) * rgba[..., 3:4] // 255
        return rgb.astype(np.uint8).tobytes()
    return np.ascontiguousarray(rgba[..., :3]).tobytes()


def default_jobs() -> int:
    """Worker processes for clips: about three quarters of the CPUs."""
    import os

    return max(1, (os.cpu_count() or 2) * 3 // 4 - 1)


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
    preset: str = "medium",
) -> int:
    """Render log time t0..t1 as an MP4 over a synthetic background. Returns frames.

    ``preset`` is the x264 speed (``encode.PRESETS``)."""
    import multiprocessing as mp

    from flight_hud.video.encode import Encoder

    n = round((t1 - t0) * fps)
    if n < 1:
        raise ValueError("the clip must be at least one frame long")
    times = [t0 + i / fps for i in range(n)]
    args = (str(log), [str(p) for p in profiles], layout, size, background)
    jobs = jobs or default_jobs()
    w, h = size
    with Encoder(out, w, h, fps, preset=preset) as enc:
        if jobs == 1:
            _init_worker(*args)
            frames = map(_render_rgb, times)
            _emit(frames, enc, n, h, w, progress)
        else:
            with mp.get_context("spawn").Pool(jobs, _init_worker, args) as pool:
                frames = pool.imap(_render_rgb, times, chunksize=2)
                _emit(frames, enc, n, h, w, progress)
    return n


def _emit(frames, enc, n, h, w, progress) -> None:
    for i, raw in enumerate(frames, 1):
        enc.write(np.frombuffer(raw, np.uint8).reshape(h, w, 3))
        if progress and (i % 50 == 0 or i == n):
            progress(i, n)

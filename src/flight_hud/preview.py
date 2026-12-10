"""Still previews: one frame, or a contact sheet across times and backgrounds."""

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
    font = skia.Font(load_typeface("DejaVu Sans Condensed", 700), caption * 0.7)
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

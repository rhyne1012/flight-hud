"""Check frames: the HUD over real frames, for a person or an agent to look at.

- ``check_sheet``: a few frames, by default at the steepest bank in each
  part of the flight, where a wrong lens or offset shows most.
- ``offset_sheet``: one frame at the fastest roll, drawn with the log
  shifted by a few frames each way. The horizon line should sit on the real
  horizon in the middle tile (the offset found) and drift off in the others.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import skia

from flight_replay.hud.layout import Layout
from flight_replay.hud.renderer import Hud
from flight_replay.hud.style import load_typeface
from flight_replay.preview import to_image
from flight_replay.timeline import FlightData
from flight_replay.video.decode import footage_frames
from flight_replay.video.probe import Footage
from flight_replay.video.sync import Sync


def overlap(footage: Footage, flight: FlightData, sync: Sync) -> tuple[float, float]:
    """Log times covered by both the footage and the log."""
    a = max(0.0, float(sync.log_time(0.0)))
    b = min(flight.duration, float(sync.log_time(footage.duration)))
    if b <= a:
        raise ValueError("the footage and the log do not overlap with this sync")
    return a, b


def check_times(footage: Footage, flight: FlightData, sync: Sync, n: int = 6) -> list[float]:
    """The steepest bank in each of ``n`` equal parts of the overlap."""
    a, b = overlap(footage, flight, sync)
    out = []
    for lo, hi in zip(np.linspace(a, b, n + 1)[:-1], np.linspace(a, b, n + 1)[1:], strict=True):
        t = np.arange(lo, hi, 0.1)
        roll = flight.sample_many(t, ["roll"])["roll"]
        k = int(np.nanargmax(np.abs(roll))) if np.isfinite(roll).any() else len(t) // 2
        out.append(float(t[k]))
    return out


def fastest_roll(footage: Footage, flight: FlightData, sync: Sync) -> float:
    """Log time of the fastest change of bank in the overlap."""
    a, b = overlap(footage, flight, sync)
    t = np.arange(a + 1.0, b - 1.0, 0.02)
    roll = np.unwrap(flight.sample_many(t, ["roll"])["roll"])
    rate = np.abs(np.gradient(roll, t))
    return float(t[int(np.nanargmax(rate))])


def _frame(footage: Footage, sync: Sync, log_t: float, width: int) -> tuple[float, np.ndarray]:
    ft = float(sync.footage_time(log_t))
    k = round(ft * footage.fps)
    ft = min(max(k, 0), footage.frames - 1) / footage.fps
    return next(footage_frames(footage, ft, ft + 0.5 / footage.fps, width=width))


def _sheet(cells: list[tuple[np.ndarray, str]], columns: int) -> np.ndarray:
    h, w = cells[0][0].shape[:2]
    caption, gap = max(22, w // 30), 6
    rows = -(-len(cells) // columns)
    surface = skia.Surface(
        columns * w + (columns + 1) * gap, rows * (h + caption) + (rows + 1) * gap
    )
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(24, 24, 24))
    font = skia.Font(load_typeface("B612-Bold.ttf"), caption * 0.7)
    paint = skia.Paint(Color=skia.ColorSetRGB(230, 230, 230), AntiAlias=True)
    for i, (img, label) in enumerate(cells):
        r, c = divmod(i, columns)
        x, y = gap + c * (w + gap), gap + r * (h + caption + gap)
        canvas.drawImage(to_image(img), x, y + caption)
        canvas.drawString(label, x + 4, y + caption * 0.75, font, paint)
    return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)


def _where(footage: Footage, ft: float) -> str:
    for info, s in zip(reversed(footage.parts), reversed(footage.starts), strict=True):
        if ft >= s:
            return f"{info.path.name} {ft - s:.2f} s"
    return ""


def check_sheet(
    footage: Footage,
    flight: FlightData,
    layout: Layout,
    sync: Sync,
    times: Sequence[float],
    cell_width: int = 960,
    columns: int = 2,
) -> np.ndarray:
    cells = []
    hud = None
    for t in times:
        ft, frame = _frame(footage, sync, t, cell_width)
        if hud is None:
            hud = Hud(layout, frame.shape[1], frame.shape[0])
        lt = float(sync.log_time(ft))
        img = hud.render(flight.sample(lt), frame, flight=flight)
        cells.append((img, f"log {lt:.2f} s   {_where(footage, ft)}"))
    return _sheet(cells, min(columns, len(cells)))


def offset_sheet(
    footage: Footage,
    flight: FlightData,
    layout: Layout,
    sync: Sync,
    at: float | None = None,
    shifts: Sequence[int] = (-2, -1, 0, 1, 2),
    cell_width: int = 960,
    columns: int = 2,
) -> np.ndarray:
    """The same frame with the log shifted by whole frames, the offset found
    first. Whole frames: a fisheye shows the horizon clear of the aircraft
    towards the sides."""
    at = fastest_roll(footage, flight, sync) if at is None else at
    ft, frame = _frame(footage, sync, at, cell_width)
    hud = Hud(layout, frame.shape[1], frame.shape[0])
    cells = []
    for s in sorted(shifts, key=lambda k: (k != 0, abs(k), k)):
        lt = float(sync.log_time(ft)) + s / footage.fps
        img = hud.render(flight.sample(lt), frame, flight=flight)
        label = (
            f"log shifted {s:+d} frames ({s / footage.fps * 1000:+.0f} ms)"
            if s
            else f"offset found, log {lt:.2f} s"
        )
        cells.append((img, label))
    return _sheet(cells, min(columns, len(cells)))

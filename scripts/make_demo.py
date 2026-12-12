"""Render the README demo images from a synthetic flight.

The flight is simulated (tests/demo_flight.py), written as a ULog and read
back through the normal path, so the images contain no real flight data. Run
from the repository root:

    uv run python scripts/make_demo.py [--log-dir DIR]
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import skia

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flight_replay.cache import data_dir  # noqa: E402
from flight_replay.hud.layout import ElementConfig, Layout, load_layout  # noqa: E402
from flight_replay.hud.projection import earth_direction  # noqa: E402
from flight_replay.hud.renderer import Hud  # noqa: E402
from flight_replay.hud.style import load_typeface  # noqa: E402
from flight_replay.preview import contact_sheet, to_image  # noqa: E402
from flight_replay.timeline import load_flight  # noqa: E402
from tests.demo_flight import simulate  # noqa: E402
from tests.ulogwriter import write_ulog  # noqa: E402

OUT = ROOT / "docs" / "images"


def save_jpeg(rgba: np.ndarray, path: Path, width: int, quality: int = 88) -> None:
    image = to_image(rgba)
    height = round(image.height() * width / image.width())
    surface = skia.Surface(width, height)
    surface.getCanvas().drawImageRect(
        image,
        skia.Rect.MakeWH(width, height),
        skia.SamplingOptions(skia.CubicResampler.Mitchell()),
    )
    surface.makeImageSnapshot().save(str(path), skia.kJPEG, quality)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KiB)")


# --- labelled image ----------------------------------------------------------

# Label text: (title, subtitle). Subtitles may be empty. Images are in English
# only; README.zh-TW.md uses the same images.
LABELS = {
    "en": {
        "legend": ("White: measured", "Cyan: commanded"),
        "mode": ("Flight mode", "and armed state"),
        "speed_cmd": ("Commanded speed", ""),
        "speed": ("Airspeed", "knots; km/h below"),
        "trend": ("Speed trend", "speed in 10 s"),
        "fd": ("Flight director", "nose and wings as commanded"),
        "ladder": ("Pitch ladder", "degrees nose up / down"),
        "nose": ("Aircraft nose", ""),
        "gs": ("Ground speed", ""),
        "g": ("Load factor (G)", ""),
        "thr": ("Throttle", ""),
        "heading": ("Heading", "compass degrees"),
        "bank": ("Bank angle", ""),
        "alt_cmd": ("Commanded altitude", ""),
        "horizon": ("Horizon", ""),
        "fpm": ("Flight path", "where it is going"),
        "alt": ("Altitude", "feet; metres below"),
        "vs": ("Vertical speed", "feet per minute"),
        "bat": ("Battery voltage", ""),
        "wind": ("Wind", "from; speed"),
    },
}


def _anchors(hud: Hud, state, w: int, h: int) -> dict[str, tuple[str, float, float]]:
    """Where each label points, in HUD pixels, and on which side it sits."""
    view = hud.view(state)
    az = view.boresight_azimuth()

    def sky(daz: float, el: float) -> tuple[float, float]:
        p, _ = view.project_earth(earth_direction(az + math.radians(daz), math.radians(el)))
        return float(p[0]), float(p[1])

    v = np.array([state["vel.n"], state["vel.e"], state["vel.d"]])
    fpm, _ = view.project_earth(v / np.linalg.norm(v))
    px = h / 1080  # reference pixel
    r = 330 * px  # roll scale radius
    bank = math.radians(35)
    # Right end of the flight director's V-bar (as drawn by the element).
    a = 26 * px
    limit = 120 * px  # the element's default limit
    dy = min(max(view.camera.focal * math.tan(state["pitch"] - state["cmd.pitch"]), -limit), limit)
    droll = state["cmd.roll"] - state["roll"]
    fx, fy = 2.4 * a, 0.85 * a
    fd = (
        w / 2 + fx * math.cos(droll) - fy * math.sin(droll),
        h / 2 + dy + fx * math.sin(droll) + fy * math.cos(droll),
    )
    return {
        "mode": ("L", 0.017 * w, 0.055 * h),
        "speed_cmd": ("L", 0.09 * w, 0.235 * h),
        "speed": ("L", 0.085 * w, 0.50 * h),
        "trend": ("L", 0.15 * w + 17 * px, 0.50 * h + 34 * px),  # arrow pointing down
        "fd": ("R", *fd),
        "ladder": ("L", *sky(2.0, 10.0)),  # on the +10 rung
        "nose": ("L", w / 2 - 0.03 * w, h / 2),
        "gs": ("L", 0.064 * w, 0.77 * h),
        "g": ("L", 0.022 * w, 0.82 * h),
        "thr": ("L", 0.022 * w, 0.87 * h),
        "heading": ("R", 0.64 * w, 0.075 * h),
        "bank": ("R", w / 2 + r * math.sin(bank), h / 2 - r * math.cos(bank)),
        "alt_cmd": ("R", 0.935 * w, 0.235 * h),
        "horizon": ("R", *sky(34.0, 0.0)),
        "fpm": ("R", float(fpm[0]) + 0.012 * w, float(fpm[1])),
        "alt": ("R", 0.915 * w, 0.50 * h),
        "vs": ("R", 0.958 * w, 0.40 * h),
        "bat": ("R", 0.976 * w, 0.82 * h),
        "wind": ("R", 0.976 * w, 0.87 * h),
    }


def _spread(items: list[tuple[str, float, float, float]], top: float, bottom: float):
    """Label y positions near their anchors without overlapping, inside the range.

    Items are (key, anchor x, anchor y, height of the label below its title line).
    """
    items = sorted(items, key=lambda it: it[2])
    ys: list[float] = []
    for i, (_, _, y, _) in enumerate(items):
        ys.append(max(y, top) if not ys else max(y, ys[-1] + items[i - 1][3]))
    overflow = ys[-1] - bottom if ys else 0
    if overflow > 0:  # push back up from the bottom
        ys[-1] -= overflow
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - items[i][3])
    return [(key, y) for (key, _, _, _), y in zip(items, ys, strict=True)]


def anatomy(flight, t: float) -> np.ndarray:
    """The default HUD with every element labelled in the margins."""
    labels = LABELS["en"]
    w, h = 1440, 810
    margin, top, bottom = 500, 120, 30
    width, height = w + 2 * margin, h + top + bottom
    hud = Hud(load_layout(), w, h)
    state = flight.sample(t)
    hud_img = to_image(hud.render(state, "clear", flight=flight))

    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(24, 24, 24))
    canvas.drawImage(hud_img, margin, top)

    face = load_typeface("B612-Bold.ttf")
    title, sub = skia.Font(face, 38), skia.Font(face, 28)
    white, grey = skia.ColorSetRGB(240, 240, 240), skia.ColorSetRGB(170, 170, 170)
    cyan = skia.ColorSetRGB(40, 215, 255)

    def paint(color, width=0.0, stroke=False):
        return skia.Paint(
            Color=color,
            AntiAlias=True,
            StrokeWidth=width,
            Style=skia.Paint.kStroke_Style if stroke else skia.Paint.kFill_Style,
            StrokeCap=skia.Paint.kRound_Cap,
        )

    # Legend across the top.
    a, b = labels["legend"]
    wa, wb = title.measureText(a), title.measureText(b)
    x = (width - wa - wb - 80) / 2
    canvas.drawString(a, x, 72, title, paint(white))
    canvas.drawString(b, x + wa + 80, 72, title, paint(cyan))

    anchors = _anchors(hud, state, w, h)
    for side in ("L", "R"):
        items = [
            (k, ax, ay + top, 96 if labels[k][1] else 62)
            for k, (sd, ax, ay) in anchors.items()
            if sd == side
        ]
        for key, ly in _spread(items, top + 30, height - bottom - 30):
            _, ax, ay = anchors[key]
            ax, ay = ax + margin, ay + top
            text, subtext = labels[key]
            color = cyan if key.endswith("_cmd") or key == "fd" else white
            if side == "L":
                tx = margin - 28
                canvas.drawString(text, tx - title.measureText(text), ly + 13, title, paint(color))
                if subtext:
                    canvas.drawString(
                        subtext, tx - sub.measureText(subtext), ly + 47, sub, paint(grey)
                    )
                start = (margin - 18, ly)
            else:
                tx = margin + w + 28
                canvas.drawString(text, tx, ly + 13, title, paint(color))
                if subtext:
                    canvas.drawString(subtext, tx, ly + 47, sub, paint(grey))
                start = (margin + w + 18, ly)
            line_color = skia.ColorSetARGB(230, *([40, 215, 255] if color == cyan else [235] * 3))
            for c, wd in ((skia.ColorSetARGB(200, 0, 0, 0), 5.0), (line_color, 2.2)):
                canvas.drawLine(*start, ax, ay, paint(c, wd, stroke=True))
            canvas.drawCircle(ax, ay, 6.5, paint(skia.ColorSetARGB(220, 0, 0, 0)))
            canvas.drawCircle(ax, ay, 4.5, paint(line_color))
    return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)


# --- layouts side by side ----------------------------------------------------


def minimal_layout() -> Layout:
    keep = {
        "pitch_ladder",
        "aircraft_reference",
        "flight_path_marker",
        "speed_tape",
        "altitude_tape",
    }
    layout = load_layout()
    return layout.model_copy(update={"element": [e for e in layout.element if e.type in keep]})


def layout_sheet(flight, t: float) -> np.ndarray:
    """The same moment in four layouts, captioned, two by two."""
    metric_first = load_layout().model_copy(update={"units": ["metric", "aviation"]})
    cells = [
        ("minimal (elements left out)", minimal_layout()),
        ("default", load_layout()),
        ("command-chart", load_layout("command-chart")),
        ('units = ["metric", "aviation"]', metric_first),
    ]
    cell_w, cell_h, caption, gap = 960, 540, 34, 6
    width = 2 * cell_w + 3 * gap
    height = 2 * (cell_h + caption) + 3 * gap
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(24, 24, 24))
    font = skia.Font(load_typeface("B612-Bold.ttf"), 24)
    text = skia.Paint(Color=skia.ColorSetRGB(230, 230, 230), AntiAlias=True)
    state = flight.sample(t)
    for i, (label, layout) in enumerate(cells):
        r, c = divmod(i, 2)
        x, y = gap + c * (cell_w + gap), gap + r * (cell_h + caption + gap)
        img = to_image(Hud(layout, cell_w, cell_h).render(state, "clear", flight=flight))
        canvas.drawImage(img, x, y + caption)
        canvas.drawString(label, x + 4, y + caption * 0.75, font, text)
    return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)


def map_sheet(flight, t: float) -> np.ndarray:
    """The ``map`` layout, then three map options side by side, captioned.

    Track only, no map tiles: the README never shows a real place.
    """
    variants = [
        ("north up, whole flight (default)", {}),
        ('heading up, range = 600 m, circle', {
            "orientation": "heading_up", "range": 600.0, "shape": "circle"}),
        ("track up, range = 400 m, ahead = true", {
            "orientation": "track_up", "range": 400.0, "ahead": True}),
    ]  # fmt: skip
    full_w, full_h, cell, caption, gap = 1920, 1080, 630, 40, 5
    width = full_w
    height = full_h + gap + caption + cell
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(24, 24, 24))
    font = skia.Font(load_typeface("B612-Bold.ttf"), 26)
    text = skia.Paint(Color=skia.ColorSetRGB(230, 230, 230), AntiAlias=True)
    state = flight.sample(t)
    frame = Hud(load_layout("map"), full_w, full_h).render(state, "clear", flight=flight)
    canvas.drawImage(to_image(frame), 0, 0)
    # Each panel is drawn as part of a big frame in which the map has its size
    # in the `map` layout (17 % of the height), so lines and text keep the
    # proportions they have on a real frame; then the map is cut out.
    base = load_layout()
    side = cell - 40
    big = round(side / 0.17)
    frac = side / big
    for i, (label, options) in enumerate(variants):
        element = ElementConfig.model_validate(
            {"type": "map", "box": [0.0, 0.0, frac, frac], **options}
        )
        layout = base.model_copy(update={"element": [element]})
        img = Hud(layout, big, big).render(state, None, flight=flight)[: side + 4, : side + 4]
        x = i * (cell + gap)
        y = full_h + gap
        canvas.drawImage(to_image(np.ascontiguousarray(img)), x + 18, y + caption + 18)
        canvas.drawString(label, x + 8, y + caption * 0.75, font, text)
    return surface.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", type=Path, default=data_dir())
    args = parser.parse_args()
    log_dir = args.log_dir or Path(tempfile.mkdtemp())
    log = write_ulog(Path(log_dir) / "synthetic-demo.ulg", simulate())
    flight = load_flight(log)
    OUT.mkdir(parents=True, exist_ok=True)

    hud = Hud(load_layout("command-chart"), 1920, 1080)
    hero = hud.render(flight.sample(13.0), "clear", flight=flight)
    save_jpeg(hero, OUT / "demo.jpg", 1600)

    sheet = contact_sheet(
        flight,
        load_layout(),
        [16.0],
        ["clear", "bright", "overcast", "dusk"],
        cell_width=960,
        columns=2,
    )
    save_jpeg(sheet, OUT / "backgrounds.jpg", 1600)

    save_jpeg(anatomy(flight, 16.1), OUT / "anatomy.jpg", 1800)
    save_jpeg(layout_sheet(flight, 15.0), OUT / "layouts.jpg", 1600)
    save_jpeg(map_sheet(flight, 40.0), OUT / "map.jpg", 1600)


if __name__ == "__main__":
    main()

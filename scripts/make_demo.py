"""Render the README demo images from a synthetic flight.

The flight is simulated (tests/demo_flight.py), written as a ULog and read
back through the normal path, so the images contain no real flight data. Run
from the repository root:

    uv run python scripts/make_demo.py [--log-dir DIR]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import skia

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flight_hud.hud.layout import load_layout  # noqa: E402
from flight_hud.hud.renderer import Hud  # noqa: E402
from flight_hud.preview import contact_sheet, to_image  # noqa: E402
from flight_hud.timeline import load_flight  # noqa: E402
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", type=Path, default=os.environ.get("FLIGHT_HUD_DATA"))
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


if __name__ == "__main__":
    main()

"""Reference images: whole HUD frames compared with committed renders.

Each scene renders the simulated flight (tests/demo_flight.py) over a plain
background and compares it with tests/reference/<scene>.png, allowing a small
tolerance for anti-aliasing. A failing scene writes expected | actual | diff
to build/reference-diff/.

After a deliberate change to the look, regenerate and look at the result:

    FLIGHT_HUD_UPDATE_REFERENCE=1 uv run pytest tests/test_reference.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import skia

from flight_hud.hud.layout import load_layout
from flight_hud.hud.renderer import Hud
from flight_hud.preview import save_png
from flight_hud.timeline import load_flight
from tests.demo_flight import simulate
from tests.ulogwriter import write_ulog

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "reference"
DIFF_DIR = ROOT / "build" / "reference-diff"
UPDATE = os.environ.get("FLIGHT_HUD_UPDATE_REFERENCE") == "1"

SIZE = (960, 540)
BACKGROUND = (58, 74, 92)  # plain blue-grey, so the image is about the HUD
DIFF_LEVEL = 40  # a channel differing by more than this counts as changed
ALLOWED = 0.0001  # fraction of changed pixels tolerated (anti-aliasing); ~50 px here

# name: (layout, unit sets or None for the layout's own, log time)
SCENES = {
    "level": ("default", None, 4.0),
    "turn": ("default", None, 16.0),
    "command-chart": ("command-chart", None, 13.0),
    "metric-first": ("default", ["metric", "aviation"], 50.0),
}


@pytest.fixture(scope="module")
def demo_flight(tmp_path_factory):
    return load_flight(write_ulog(tmp_path_factory.mktemp("demo") / "demo.ulg", simulate()))


def render(flight, scene: str) -> np.ndarray:
    layout_name, units, t = SCENES[scene]
    layout = load_layout(layout_name)
    if units is not None:
        layout = layout.model_copy(update={"units": units})
    background = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    background[:] = BACKGROUND
    return Hud(layout, *SIZE).render(flight.sample(t), background, flight=flight)


def read_png(path: Path) -> np.ndarray:
    return skia.Image.open(str(path)).toarray(colorType=skia.kRGBA_8888_ColorType)


def write_diff(name: str, expected: np.ndarray, actual: np.ndarray, changed: np.ndarray) -> Path:
    marked = (actual.astype(np.float32) * 0.3).astype(np.uint8)
    marked[..., 3] = 255
    marked[changed] = (255, 40, 40, 255)
    gap = np.zeros((expected.shape[0], 8, 4), np.uint8)
    gap[..., 3] = 255
    return save_png(np.hstack([expected, gap, actual, gap, marked]), DIFF_DIR / f"{name}.png")


@pytest.mark.parametrize("scene", list(SCENES))
def test_reference_image(demo_flight, scene):
    actual = render(demo_flight, scene)
    path = REFERENCE / f"{scene}.png"
    if UPDATE:
        save_png(actual, path)
        return
    if not path.is_file():
        pytest.fail(f"no reference image {path}; create it with FLIGHT_HUD_UPDATE_REFERENCE=1")
    expected = read_png(path)
    assert expected.shape == actual.shape, f"{scene}: size {expected.shape} != {actual.shape}"
    diff = np.abs(expected[..., :3].astype(np.int16) - actual[..., :3].astype(np.int16))
    changed = diff.max(axis=2) > DIFF_LEVEL
    if changed.mean() > ALLOWED:
        out = write_diff(scene, expected, actual, changed)
        pytest.fail(
            f"{scene}: {changed.sum()} pixels changed ({changed.mean():.2%}); see {out}. "
            "If the change is intended, regenerate with FLIGHT_HUD_UPDATE_REFERENCE=1."
        )

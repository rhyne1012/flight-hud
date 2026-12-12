"""Reference images: whole HUD frames compared with committed renders.

Each scene renders the simulated flight (tests/demo_flight.py) over a plain
background and compares it with tests/reference/<scene>.png, allowing a small
tolerance for anti-aliasing. A failing scene writes expected | actual | diff
to build/reference-diff/.

After a deliberate change to the look, regenerate and look at the result:

    FLIGHT_REPLAY_UPDATE_REFERENCE=1 uv run pytest tests/test_reference.py
"""

from __future__ import annotations

import numpy as np
import pytest

from flight_replay.hud.layout import load_layout
from flight_replay.hud.renderer import Hud
from flight_replay.timeline import load_flight
from tests.demo_flight import simulate
from tests.reference_images import REFERENCE, reference_or_update, write_diff
from tests.ulogwriter import write_ulog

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


@pytest.mark.parametrize("scene", list(SCENES))
def test_reference_image(demo_flight, scene):
    actual = render(demo_flight, scene)
    expected = reference_or_update(scene, REFERENCE / f"{scene}.png", actual)
    if expected is None:
        return
    diff = np.abs(expected[..., :3].astype(np.int16) - actual[..., :3].astype(np.int16))
    changed = diff.max(axis=2) > DIFF_LEVEL
    if changed.mean() > ALLOWED:
        out = write_diff(scene, expected, actual, changed)
        pytest.fail(
            f"{scene}: {changed.sum()} pixels changed ({changed.mean():.2%}); see {out}. "
            "If the change is intended, regenerate with FLIGHT_REPLAY_UPDATE_REFERENCE=1."
        )

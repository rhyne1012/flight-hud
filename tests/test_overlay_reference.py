"""Reference images of the overlay over the 3D scene, and frame = clip frame.

The synthetic duel of tests/test_overlay.py rendered on the GPU with its
overlay. The overlay itself is drawn on the CPU (skia) and is the same on
every adapter; the 3D frame under it differs a little between GPUs, so the
comparison is the scene references' (``compare``: colours averaged over
squares). References are made on an NVIDIA GPU and must pass on llvmpipe:

    FLIGHT_REPLAY_UPDATE_REFERENCE=1 WGPUPY_WGPU_ADAPTER_NAME=NVIDIA \\
        uv run pytest tests/test_overlay_reference.py
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pygfx")
pytest.importorskip("trimesh")

from flight_replay.scene.overlay.config import OverlayConfig
from tests.reference_images import REFERENCE, reference_or_update, write_diff
from tests.test_overlay import duel_scene
from tests.test_scene_reference import compare

OVERLAY_REFERENCE = REFERENCE / "overlay"
SIZE = (640, 360)
# A zone long enough for the synthetic duel to score: A scores on B from about 6.4 s.
SCORING = {"max_range": 150.0, "half_angle": 12.0}
TITLE = {"text": "Synthetic duel 合成", "subtitle": "two circles · seed 0"}

SHOTS = {
    # The chosen look: data blocks, plate readout, history dots, shadow title and clock.
    "block-scoring": (7.2, {"title": TITLE, "scoring": SCORING}),
    "block-apart": (3.0, {"title": TITLE, "scoring": SCORING}),
    # The variants kept: outlined labels and readout, plate title and clock, outlined line trail.
    "outline-variants": (
        7.2,
        {
            "title": {**TITLE, "style": "plate"},
            "clock": {"style": "plate"},
            "label": {"style": "outline"},
            "line_of_sight": {"style": "outline"},
            "trail": {"style": "line"},
            "scoring": SCORING,
        },
    ),
    "chip-ribbon": (
        7.2,
        {
            "title": {**TITLE, "style": "outline"},
            "clock": {"style": "outline"},
            "label": {"style": "chip"},
            "trail": {"style": "ribbon"},
            "scoring": SCORING,
        },
    ),
}


def scene(options: dict):
    from flight_replay.scene.camera import Director, Fit
    from flight_replay.scene.overlay import Overlay
    from flight_replay.scene.renderer import SceneRenderer

    config = OverlayConfig.model_validate(options)
    aircraft, ov = duel_scene(config, SIZE)
    if config.trail.style != "3d":
        for ac in aircraft:
            ac.trail_s = 0.0
    director = Director.single(Fit(bearing=200.0, elevation=60.0, margin=0.45))
    renderer = SceneRenderer(aircraft, (0.0, 0.0, 0.0), SIZE, "clear", director)
    flights = [ac.flight for ac in aircraft]
    overlay = Overlay(config, ov.members, renderer.projector, flights, ov.duration)
    return renderer, overlay


@pytest.mark.parametrize("name", list(SHOTS))
def test_overlay_reference_image(gpu, name):
    from flight_replay.scene.clip import render_frame

    t, options = SHOTS[name]
    renderer, overlay = scene(options)
    actual = render_frame(renderer, t, overlay).copy()
    expected = reference_or_update(name, OVERLAY_REFERENCE / f"{name}.png", actual)
    if expected is None:
        return
    c = compare(expected, actual)
    if not c.ok:
        out = write_diff(f"overlay-{name}", expected, actual, c.changed_pixels(actual.shape))
        pytest.fail(
            f"{name} on {gpu}: {c.describe()}; see {out}. "
            "If the change is intended, regenerate with FLIGHT_REPLAY_UPDATE_REFERENCE=1."
        )


def test_frame_equals_the_clip_frame(gpu):
    """``scene frame --at T`` draws what the clip draws at T: the same
    function on a fresh renderer and overlay gives the same pixels as the
    clip's frame made after all those before it."""
    from flight_replay.scene.clip import frame_times, render_frame

    options = {"title": TITLE, "scoring": SCORING}
    renderer, overlay = scene(options)
    times = frame_times(6.0, 7.5, 10, 1.0)
    clip = [render_frame(renderer, float(t), overlay).copy() for t in times]
    for k in (11, 3):
        renderer2, overlay2 = scene(options)
        single = render_frame(renderer2, float(times[k]), overlay2)
        assert np.array_equal(single, clip[k])


def test_no_costly_objects_made_per_frame(gpu, monkeypatch):
    """A clip's frames reuse what is costly to make: the trail layer (a
    frame's worth of pixels), the coverage pass, the readback buffers. Only
    the first frame makes them."""
    from flight_replay.hud import draw
    from flight_replay.scene import readback, screen
    from flight_replay.scene.clip import frame_times, render_frame_into

    made = {"layer": 0, "coverage": 0, "target": 0}

    def counting(cls, key):
        init = cls.__init__

        def counted(self, *a, **k):
            made[key] += 1
            init(self, *a, **k)

        monkeypatch.setattr(cls, "__init__", counted)

    counting(draw.Layer, "layer")
    counting(screen.CoveragePass, "coverage")
    counting(readback.Target, "target")
    renderer, overlay = scene({"title": TITLE, "scoring": SCORING})
    out = np.zeros((*renderer.size[::-1], 4), np.uint8)
    times = frame_times(6.0, 7.5, 10, 1.0)
    render_frame_into(renderer, float(times[0]), overlay, out)
    first = dict(made)
    assert first["layer"] == 1 and first["coverage"] == 1
    buffers = renderer._target._buffer
    for t in times[1:]:
        render_frame_into(renderer, float(t), overlay, out)
    assert made == first
    assert renderer._target._buffer is buffers

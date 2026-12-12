"""Lens models: pinhole and fisheye projection, rays, principal point, nose."""

from __future__ import annotations

import math

import numpy as np
import pytest

from flight_replay.hud.layout import CameraConfig
from flight_replay.hud.projection import Camera

W, H = 1280, 720


def _round_trip(cam: Camera, max_deg: float) -> float:
    rng = np.random.default_rng(1)
    th = np.radians(rng.uniform(0, max_deg, 500))
    ph = rng.uniform(-np.pi, np.pi, 500)
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    px, ok = cam._lens(v)
    assert ok.all()
    back = cam.rays_optical(px[:, 0], px[:, 1])
    back /= np.linalg.norm(back, axis=-1, keepdims=True)
    err = np.arctan2(np.linalg.norm(np.cross(back, v), axis=-1), (back * v).sum(-1))
    return float(np.degrees(err).max())


@pytest.mark.parametrize(
    "cam, max_deg",
    [
        (Camera(W, H, 90), 60),
        (Camera(W, H, 190, lens="fisheye"), 120),
        (Camera(W, H, 160, lens="fisheye", k1=-0.05, k2=0.004, center_x=0.01), 100),
    ],
)
def test_project_and_back(cam, max_deg):
    assert _round_trip(cam, max_deg) < 1e-6


def test_equidistant_fisheye():
    cam = Camera(W, H, 180, lens="fisheye")
    assert cam.focal == pytest.approx((W / 2) / (np.pi / 2))
    # 90 degrees right of the axis lands on the right edge; 45 degrees halfway.
    for deg, x in ((90, W), (45, W * 3 / 4)):
        a = math.radians(deg)
        px, ok = cam._lens(np.array([math.sin(a), 0.0, math.cos(a)]))
        assert ok and px[0] == pytest.approx(x) and px[1] == pytest.approx(H / 2)
    # A fisheye sees behind the image plane; a pinhole does not.
    behind = np.array([1.0, 0.0, -0.1])
    assert cam._lens(behind)[1] and not Camera(W, H, 90)._lens(behind)[1]


def test_principal_point_and_nose():
    cam = Camera(W, H, 180, lens="fisheye", center_x=0.01, center_y=-0.02)
    assert cam.center == pytest.approx((W / 2 + 12.8, H / 2 - 25.6))
    assert cam.nose() == pytest.approx(cam.center)
    # Camera tilted 10 degrees down: the nose is 10 degrees above the axis.
    tilted = Camera(W, H, 180, mount_pitch_deg=-10, lens="fisheye")
    x, y = tilted.nose()
    assert x == pytest.approx(W / 2) and H / 2 - y == pytest.approx(tilted.focal * math.radians(10))


def test_config_checks():
    assert CameraConfig(lens="fisheye", hfov=200).camera(W, H).lens == "fisheye"
    with pytest.raises(ValueError, match="fisheye"):
        CameraConfig(hfov=175)  # a pinhole cannot see that wide
    with pytest.raises(ValueError, match="does not reach"):
        CameraConfig(lens="fisheye", hfov=300, k1=-0.2)
    with pytest.raises(ValueError, match="unknown lens"):
        Camera(W, H, 90, lens="orthographic")


def test_fisheye_horizon_spans_the_image():
    """Level flight: the horizon crosses the whole 190-degree image."""
    from flight_replay.hud.layout import Layout
    from flight_replay.hud.renderer import Hud
    from flight_replay.timeline import FlightState

    layout = Layout.model_validate(
        {
            "camera": {"lens": "fisheye", "hfov": 190},
            "element": [{"type": "pitch_ladder", "box": [0, 0, 1, 1]}],
        }
    )
    hud = Hud(layout, 640, 360)
    img = hud.render(FlightState(0.0, {"attitude.q": np.array([1.0, 0, 0, 0])}, {}))
    cols = np.flatnonzero(img[178:183, :, 3].max(axis=0) > 0)
    assert cols.min() < 5 and cols.max() > 634

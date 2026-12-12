"""Synthetic onboard footage with a known camera and offset.

The log is the demo flight with its attitude replaced by continuous rolling
and pitching, so that both the time offset and the lens are well determined.
The footage is that attitude ray-traced through a known fisheye: a sky that
lightens toward the horizon, ground in alternating fields, a fixed white wing
and fuselage, and a black border outside the image circle. Nothing in it
comes from a real flight.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from flight_replay.hud.layout import CameraConfig
from flight_replay.hud.projection import View
from flight_replay.timeline import FlightData
from flight_replay.video.encode import Encoder
from tests.demo_flight import _quat, simulate
from tests.ulogwriter import Topic, write_ulog

CAMERA = CameraConfig(
    lens="fisheye", hfov=200.0, k1=-0.015, center_x=0.01, center_y=-0.005,
    mount_pitch=-4.0, mount_roll=1.5, mount_yaw=0.0,
)  # fmt: skip
OFFSET = 12.34  # log time at the first frame
SIZE = (192, 108)
FPS = 20.0
DURATION = 24.0


def attitude(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll, pitch and yaw (radians): rolling up to about 50 degrees, pitching about 15."""
    tau = 2 * math.pi
    roll = np.radians(40 * np.sin(tau * t / 9.0) + 12 * np.sin(tau * t / 2.9 + 1.0))
    pitch = np.radians(3 + 10 * np.sin(tau * t / 6.1) + 4 * np.sin(tau * t / 1.7))
    yaw = np.cumsum(9.80665 * np.tan(roll) / 20.0) * np.gradient(t)
    return roll, pitch, yaw


def write_log(path: Path) -> Path:
    spec = simulate()
    for topic in spec.topics:
        if topic.name == "vehicle_attitude":
            stamp = topic.fields["timestamp"]
            t = (stamp.astype(np.float64) - 1e5) * 1e-6
            q = _quat(*attitude(t)).astype(np.float32)
            spec.topics[spec.topics.index(topic)] = Topic(topic.name, {"timestamp": stamp, "q": q})
            break
    return write_ulog(path, spec)


def airframe(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Masks (H, W) of the fake wing and fuselage."""
    y, x = np.mgrid[0:h, 0:w]
    wing = (y >= 0.40 * h) & (y < 0.45 * h) & (x >= 0.12 * w) & (x < 0.88 * w)
    body = (y >= 0.45 * h) & (np.abs(x - w / 2) < 0.04 * w + 0.12 * (y - 0.45 * h))
    return wing, body


def scene(view: View, w: int, h: int) -> np.ndarray:
    """Sky and ground seen through ``view``, as an (H, W, 3) uint8 image."""
    v, u = np.mgrid[0:h, 0:w] + 0.5
    rays = view.earth_rays(u.ravel(), v.ravel())
    el = np.arcsin(np.clip(-rays[:, 2], -1, 1))
    az = np.arctan2(rays[:, 1], rays[:, 0])
    out = np.empty((len(el), 3), np.float32)
    sky = el >= 0
    glow = np.exp(-el[sky] / 0.35)[:, None]
    out[sky] = np.array([70, 125, 205]) * (1 - glow) + np.array([175, 200, 230]) * glow
    ground = ~sky
    dist = np.log(1 / np.tan(np.clip(-el[ground], 1e-3, None)))
    field = (np.floor(az[ground] * 8 / math.pi) + np.floor(dist * 3)) % 2
    out[ground] = np.where(field[:, None] > 0, [75, 100, 45], [105, 110, 60])
    return np.nan_to_num(out).clip(0, 255).astype(np.uint8).reshape(h, w, 3)


def write_footage(path: Path, flight: FlightData) -> Path:
    w, h = SIZE
    cam = CAMERA.camera(2 * w, 2 * h)  # rendered at twice the size, then averaged
    wing, body = airframe(w, h)
    y, x = np.mgrid[0:h, 0:w]
    outside = np.hypot(x + 0.5 - w / 2, y + 0.5 - h / 2) > 0.56 * w
    with Encoder(path, w, h, FPS) as enc:
        for i in range(round(DURATION * FPS)):
            q = flight.sample(OFFSET + i / FPS)["attitude.q"]
            big = scene(View(cam, q), 2 * w, 2 * h).astype(np.uint16)
            img = (big[0::2, 0::2] + big[1::2, 0::2] + big[0::2, 1::2] + big[1::2, 1::2]) // 4
            img = img.astype(np.uint8)
            img[wing] = (235, 235, 235)
            img[body] = (200, 200, 205)
            img[outside] = (8, 8, 8)
            enc.write(img)
    return path

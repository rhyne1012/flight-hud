"""Synthetic sky and ground behind the HUD, for previews without video.

The image is ray-traced through the same camera and attitude as the HUD, so
the true horizon of the background is where the HUD's horizon line must be.
The ground is a patchwork of fields seen in perspective from the current
height, fading into haze with distance; the sky has a gradient and clouds.
Palettes cover the cases that are hard for a HUD: bright haze, overcast
sky, and dark ground.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from flight_replay.hud.projection import Camera, View

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Palette:
    zenith: RGB
    horizon: RGB
    clouds: RGB
    cloud_cover: float
    haze: RGB
    haze_distance: float
    fields: tuple[RGB, ...]


PALETTES: dict[str, Palette] = {
    "clear": Palette(
        zenith=(52, 112, 196),
        horizon=(178, 205, 232),
        clouds=(245, 246, 248),
        cloud_cover=0.35,
        haze=(186, 202, 218),
        haze_distance=2500.0,
        fields=(
            (74, 110, 52),
            (98, 128, 62),
            (126, 112, 78),
            (150, 140, 104),
            (62, 92, 46),
            (110, 96, 70),
        ),
    ),
    "bright": Palette(
        zenith=(160, 190, 225),
        horizon=(236, 240, 246),
        clouds=(255, 255, 255),
        cloud_cover=0.55,
        haze=(232, 234, 238),
        haze_distance=1500.0,
        fields=(
            (176, 170, 136),
            (196, 186, 154),
            (156, 166, 116),
            (210, 204, 184),
            (186, 178, 150),
        ),
    ),
    "overcast": Palette(
        zenith=(140, 146, 156),
        horizon=(198, 201, 207),
        clouds=(214, 216, 220),
        cloud_cover=0.8,
        haze=(186, 189, 194),
        haze_distance=1800.0,
        fields=((88, 98, 78), (108, 108, 90), (78, 88, 68), (120, 116, 100)),
    ),
    "dusk": Palette(
        zenith=(36, 46, 82),
        horizon=(214, 146, 96),
        clouds=(120, 90, 100),
        cloud_cover=0.3,
        haze=(96, 84, 86),
        haze_distance=2000.0,
        fields=((30, 36, 30), (44, 44, 34), (26, 30, 26), (52, 46, 38)),
    ),
}


def _value_noise(x: np.ndarray, y: np.ndarray, seed: int, wrap_x: int | None = None) -> np.ndarray:
    """Smooth value noise in [0, 1] on a unit grid; optional wrap along x."""
    rng = np.random.default_rng(seed)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    table = rng.random(4096)

    def h(ix, iy):
        if wrap_x is not None:
            ix = ix % wrap_x
        return table[((ix * 73856093) ^ (iy * 19349663)) % 4096]

    a, b = h(x0, y0), h(x0 + 1, y0)
    c, d = h(x0, y0 + 1), h(x0 + 1, y0 + 1)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


@lru_cache(maxsize=4)
def _body_rays(camera: Camera, scale: int) -> np.ndarray:
    """Unit body-frame directions through the traced pixels; fixed for a camera."""
    w, h = -(-camera.width // scale), -(-camera.height // scale)
    u = (np.arange(w, dtype=np.float32) + 0.5) * scale
    v = (np.arange(h, dtype=np.float32) + 0.5) * scale
    uu, vv = np.meshgrid(u, v)
    body = camera.optical_to_body(camera.rays_optical(uu, vv)).reshape(-1, 3)
    return body / np.linalg.norm(body, axis=-1, keepdims=True)


def trace_background(
    view: View, palette: str | Palette = "clear", height_m: float = 100.0, scale: int = 2
) -> np.ndarray:
    """RGB image (H/scale, W/scale, 3) uint8: rays traced at reduced resolution.

    The caller scales it up to the frame (the renderer does this with smooth
    filtering, which is cheaper and looks better than repeating pixels).
    """
    pal = PALETTES[palette] if isinstance(palette, str) else palette
    cam = view.camera
    w, h = -(-cam.width // scale), -(-cam.height // scale)
    rays = _body_rays(cam, scale) @ view.r_body_earth.T  # turning keeps them unit
    el = np.arcsin(np.clip(-rays[:, 2], -1, 1))
    sky = el > 0
    out = np.empty((h * w, 3), dtype=np.float32)
    out[sky] = _sky(pal, rays[sky], el[sky])
    out[~sky] = _ground(pal, rays[~sky], el[~sky], height_m)
    return np.clip(out, 0, 255).astype(np.uint8).reshape(h, w, 3)


def render_background(
    view: View, palette: str | Palette = "clear", height_m: float = 100.0, scale: int = 2
) -> np.ndarray:
    """RGB image (H, W, 3) uint8 at the full frame size (nearest-pixel upscale)."""
    cam = view.camera
    img = trace_background(view, palette, height_m, scale)
    if scale > 1:
        img = img.repeat(scale, axis=0).repeat(scale, axis=1)
    return np.ascontiguousarray(img[: cam.height, : cam.width])


def _sky(pal: Palette, rays: np.ndarray, el: np.ndarray) -> np.ndarray:
    """Gradient from horizon to zenith, then clouds."""
    az = np.arctan2(rays[:, 1], rays[:, 0])
    t = np.clip(el / (np.pi / 2), 0, 1) ** 0.45
    zen, hor = np.array(pal.zenith, np.float32), np.array(pal.horizon, np.float32)
    col = hor + (zen - hor) * t[:, None]
    cx = (az / (2 * np.pi) + 0.5) * 24
    cy = el * 18
    n = 0.6 * _value_noise(cx, cy, 1, wrap_x=24) + 0.4 * _value_noise(cx * 2.3, cy * 2.3, 2)
    cloud = np.clip((n - (1 - pal.cloud_cover)) / 0.25, 0, 1) * (1 - t * 0.6)
    return col + (np.array(pal.clouds, np.float32) - col) * cloud[:, None]


def _ground(pal: Palette, rays: np.ndarray, el: np.ndarray, height_m: float) -> np.ndarray:
    """Intersect each downward ray with the ground plane: fields fading into haze."""
    dist = height_m / np.sin(np.clip(-el, 1e-4, None))  # slant range to the ground
    gn = rays[:, 0] * dist  # north and east of the aircraft
    ge = rays[:, 1] * dist
    ang = np.radians(17.0)
    fu = (gn * np.cos(ang) + ge * np.sin(ang)) / 90.0
    fv = (-gn * np.sin(ang) + ge * np.cos(ang)) / 55.0
    cell = (np.floor(fu).astype(np.int64) * 7919 + np.floor(fv).astype(np.int64) * 104729) % 9973
    fields = np.array(pal.fields, np.float32)
    col = fields[cell % len(fields)]
    texture = _value_noise(gn / 9.0, ge / 9.0, 3)
    col = col * (0.88 + 0.24 * texture[:, None])
    border = np.minimum(fu - np.floor(fu), fv - np.floor(fv)) < 0.03
    col[border] *= 0.75
    haze = 1 - np.exp(-dist / pal.haze_distance)
    return col + (np.array(pal.haze, np.float32) - col) * haze[:, None]

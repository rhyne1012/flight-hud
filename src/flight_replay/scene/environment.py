"""Sky, ground and haze of the scene, in the palettes of the HUD background.

Three objects, drawn in this order before anything else and without depth
testing (the camera is always above the ground and everything else is in
front of them):

- a sky dome centred on the camera: gradient to the zenith, clouds;
- a ground plane with a repeating texture of fields;
- a haze disc under the camera whose opacity grows with the slant range to
  the ground, so the fields fade into the horizon.

The ground shadows of the aircraft (``shadow.py``) are drawn between the
ground and the haze, so they fade with the fields.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from flight_replay.cache import cache_root
from flight_replay.hud.background import PALETTES, Palette
from flight_replay.outputs import write_atomic
from flight_replay.scene.frames import srgb_to_linear

SKY_RADIUS_M = 40_000.0
GROUND_HALF_M = 60_000.0
FIELD_U_M, FIELD_V_M = 90.0, 55.0  # size of one field
FIELD_ANGLE = np.radians(17.0)  # field rows, clockwise from north
CELLS_U, CELLS_V = 24, 40  # fields in one texture tile
TEXTURE_PX = 4096
SKY_MIN_EL = np.radians(-6.0)
# Render queues: the order in which the background is drawn, before the aircraft.
SKY_QUEUE, GROUND_QUEUE, SHADOW_QUEUE, HAZE_QUEUE = 1000, 1001, 1002, 1003


def _periodic_noise(x: np.ndarray, y: np.ndarray, period: int, seed: int) -> np.ndarray:
    """Smooth value noise in [0, 1] that repeats every ``period`` in x and y."""
    table = np.random.default_rng(seed).random((period, period)).astype(np.float32)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    x0, y0, x1, y1 = x0 % period, y0 % period, (x0 + 1) % period, (y0 + 1) % period
    a, b, c, d = table[y0, x0], table[y0, x1], table[y1, x0], table[y1, x1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def ground_texture(pal: Palette, px: int = TEXTURE_PX) -> np.ndarray:
    """One tile of fields, (px, px, 4) uint8, that repeats without a seam."""
    u = (np.arange(px, dtype=np.float32) + 0.5) / px * CELLS_U
    v = (np.arange(px, dtype=np.float32) + 0.5) / px * CELLS_V
    uu, vv = np.meshgrid(u, v)
    iu, iv = np.floor(uu).astype(np.int64), np.floor(vv).astype(np.int64)
    rng = np.random.default_rng(11)
    fields = np.array(pal.fields, np.float32)
    col = fields[rng.integers(0, len(fields), (CELLS_V, CELLS_U))[iv, iu]]
    shade = rng.uniform(0.92, 1.06, (CELLS_V, CELLS_U)).astype(np.float32)[iv, iu]
    texture = 0.6 * _periodic_noise(uu * 8, vv * 5, 64, 3) + 0.4 * _periodic_noise(
        uu * 31, vv * 19, 128, 4
    )
    col = col * (shade * (0.88 + 0.24 * texture))[..., None]
    border = np.minimum(
        np.minimum(uu - iu, 1 - (uu - iu)) * FIELD_U_M,
        np.minimum(vv - iv, 1 - (vv - iv)) * FIELD_V_M,
    )
    col *= (0.75 + 0.25 * np.clip(border / 1.5, 0, 1))[..., None]
    rgba = np.empty((px, px, 4), np.uint8)
    rgba[..., :3] = np.clip(col, 0, 255)
    rgba[..., 3] = 255
    return rgba


def ground_uv(north: np.ndarray, east: np.ndarray) -> np.ndarray:
    """Texture coordinates of ground points (metres north and east of the origin)."""
    c, s = np.cos(FIELD_ANGLE), np.sin(FIELD_ANGLE)
    fu = (north * c + east * s) / (FIELD_U_M * CELLS_U)
    fv = (-north * s + east * c) / (FIELD_V_M * CELLS_V)
    return np.stack([fu, fv], axis=-1).astype(np.float32)


def sky_texture(pal: Palette, width: int = 4096, height: int = 1024) -> np.ndarray:
    """Sky by azimuth (x, once round) and elevation (y, top row = zenith), RGBA uint8.

    The lowest part, down to ``SKY_MIN_EL``, runs into the haze colour so the
    sky meets the hazy ground without a line.
    """
    az = (np.arange(width, dtype=np.float32) + 0.5) / width
    el = np.pi / 2 - (np.arange(height, dtype=np.float32) + 0.5) / height * (np.pi / 2 - SKY_MIN_EL)
    aa, ee = np.meshgrid(az, el)
    t = np.clip(ee / (np.pi / 2), 0, 1) ** 0.45
    zen, hor = np.array(pal.zenith, np.float32), np.array(pal.horizon, np.float32)
    haze = np.array(pal.haze, np.float32)
    col = hor + (zen - hor) * t[..., None]
    n = 0.6 * _periodic_noise(aa * 24, ee * 18 + 64, 24, 1) + 0.4 * _periodic_noise(
        aa * 72, ee * 41 + 64, 72, 2
    )
    cloud = np.clip((n - (1 - pal.cloud_cover)) / 0.25, 0, 1) * (1 - t * 0.6)
    col = col + (np.array(pal.clouds, np.float32) - col) * cloud[..., None]
    low = np.clip(1 - ee / np.radians(4.0), 0, 1) ** 2
    col = col + (haze - col) * low[..., None]
    rgba = np.empty((height, width, 4), np.uint8)
    rgba[..., :3] = np.clip(col, 0, 255)
    rgba[..., 3] = 255
    return rgba


def _sky_dome(rings: int = 32, sectors: int = 96):
    """Vertices, texture coordinates and triangles of the dome (unit radius)."""
    el = np.linspace(np.pi / 2, SKY_MIN_EL, rings + 1)
    az = np.linspace(0, 2 * np.pi, sectors + 1)
    aa, ee = np.meshgrid(az, el)
    # World axes: x east, y up, z south; azimuth from north, clockwise.
    pos = np.stack([np.cos(ee) * np.sin(aa), np.sin(ee), -np.cos(ee) * np.cos(aa)], -1)
    uv = np.stack([aa / (2 * np.pi), (np.pi / 2 - ee) / (np.pi / 2 - SKY_MIN_EL)], -1)
    return pos.reshape(-1, 3), uv.reshape(-1, 2), _grid_triangles(rings + 1, sectors + 1)


def _grid_triangles(rows: int, cols: int) -> np.ndarray:
    i = np.arange((rows - 1) * cols).reshape(rows - 1, cols)[:, :-1].ravel()
    return np.concatenate(
        [np.stack([i, i + cols, i + 1], -1), np.stack([i + 1, i + cols, i + cols + 1], -1)]
    ).astype(np.uint32)


@dataclass(frozen=True)
class Grid:
    """A plain ground with a metric grid: minor lines every ``minor`` metres,
    major lines every ``major`` metres (a whole multiple), widths in metres,
    colours ``#rrggbb``. Lines run north-south and east-west through the
    scene's origin."""

    minor: float = 10.0
    major: float = 50.0
    color: str = "#3c4148"
    minor_color: str = "#596069"
    major_color: str = "#7b8590"
    minor_width: float = 0.15
    major_width: float = 0.4


GRID_TEXTURE_PX = 2048  # one tile of the grid: `major` metres square


def _rgb(code: str) -> np.ndarray:
    h = code.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[k : k + 2], 16) for k in (0, 2, 4)], np.float32)


def grid_texture(grid: Grid, px: int = GRID_TEXTURE_PX) -> np.ndarray:
    """One tile of the grid, (px, px, 4) uint8, ``grid.major`` metres square,
    repeating without a seam. Lines are anti-aliased by their coverage of
    each texel; the mipmaps then fade them evenly with distance."""
    m_per_px = grid.major / px
    x = (np.arange(px, dtype=np.float64) + 0.5) * m_per_px

    def coverage(spacing: float, width: float) -> np.ndarray:
        d = np.abs((x + spacing / 2) % spacing - spacing / 2)  # metres to the nearest line
        return np.clip((width / 2 - d) / m_per_px + 0.5, 0.0, 1.0)

    minor = coverage(grid.minor, grid.minor_width)
    major = coverage(grid.major, grid.major_width)
    a_minor = np.maximum(minor[:, None], minor[None, :])
    a_major = np.maximum(major[:, None], major[None, :])
    col = np.broadcast_to(_rgb(grid.color), (px, px, 3)).astype(np.float32)
    col = col + (_rgb(grid.minor_color) - col) * a_minor[..., None]
    col = col + (_rgb(grid.major_color) - col) * a_major[..., None]
    rgba = np.empty((px, px, 4), np.uint8)
    rgba[..., :3] = np.clip(np.round(col), 0, 255)
    rgba[..., 3] = 255
    return rgba


def grid_uv(north: np.ndarray, east: np.ndarray, grid: Grid) -> np.ndarray:
    """Texture coordinates of ground points for the grid (u east, v south)."""
    return np.stack([east / grid.major, -north / grid.major], axis=-1).astype(np.float32)


TEXTURE_VERSION = 1  # raise when a texture function changes its picture


@lru_cache(maxsize=8)
def cached_texture(kind: str, pal: Palette, grid: Grid | None = None) -> np.ndarray:
    """The ground, grid or sky texture of a palette, kept in the cache folder:
    making one takes seconds, reading it back does not."""
    make = {
        "ground": ground_texture,
        "sky": sky_texture,
        "grid": lambda _pal: grid_texture(grid),
    }[kind]
    what = grid if kind == "grid" else pal
    key = hashlib.sha1(f"{TEXTURE_VERSION}|{kind}|{what!r}".encode()).hexdigest()[:16]
    path = cache_root() / "scene" / f"{kind}-{key}.npy"
    if path.exists():
        try:
            return np.load(path)
        except (OSError, ValueError):
            pass  # unreadable: make it again
    tex = make(pal)
    buf = io.BytesIO()
    np.save(buf, tex)
    # whole or not at all (frame workers make the same texture at once); a
    # cache that cannot be written only costs time
    with contextlib.suppress(OSError):
        write_atomic(path, buf.getvalue())
    return tex


GROUNDS = ("fields", "grid")


class Environment:
    """Builds the three objects and keeps them placed around the camera.

    ``ground`` is the ground's look: ``fields`` (the HUD background's
    fields) or ``grid`` (a plain surface with a metric grid, ``grid``'s
    spacing and colours); sky and haze are the palette's either way.
    """

    def __init__(
        self, palette: str | Palette = "clear", ground: str = "fields", grid: Grid | None = None
    ) -> None:
        import pygfx as gfx

        self.palette = PALETTES[palette] if isinstance(palette, str) else palette
        pal = self.palette
        back = {"depth_test": False, "depth_write": False}

        pos, uv, tri = _sky_dome()
        tex = gfx.Texture(cached_texture("sky", pal), dim=2, generate_mipmaps=True)
        self.sky = gfx.Mesh(
            gfx.Geometry(
                positions=(pos * SKY_RADIUS_M).astype(np.float32),
                texcoords=uv.astype(np.float32),
                indices=tri,
            ),
            gfx.MeshBasicMaterial(
                map=gfx.TextureMap(tex, wrap_s="repeat", wrap_t="clamp"),
                side="both", render_queue=SKY_QUEUE, **back,
            ),
        )  # fmt: skip

        g = GROUND_HALF_M
        n, e = np.array([g, g, -g, -g]), np.array([-g, g, g, -g])
        gpos = np.stack([e, np.zeros(4), -n], -1).astype(np.float32)
        if ground not in GROUNDS:
            raise ValueError(f"unknown ground {ground!r}; choose from {', '.join(GROUNDS)}")
        if ground == "grid":
            grid = grid or Grid()
            gtex = gfx.Texture(cached_texture("grid", pal, grid), dim=2, generate_mipmaps=True)
            uv = grid_uv(n, e, grid)
        else:
            gtex = gfx.Texture(cached_texture("ground", pal), dim=2, generate_mipmaps=True)
            uv = ground_uv(n, e)
        self.ground = gfx.Mesh(
            gfx.Geometry(
                positions=gpos,
                texcoords=uv,
                indices=np.array([[0, 1, 2], [0, 2, 3]], np.uint32),
            ),
            gfx.MeshBasicMaterial(
                map=gfx.TextureMap(gtex, wrap="repeat", filter="linear", mipmap_filter="linear"),
                side="both", render_queue=GROUND_QUEUE, **back,
            ),
        )  # fmt: skip

        # Haze: rings at growing radius under the camera.
        self._radius = np.concatenate([[0.0], np.geomspace(4.0, 1.6 * GROUND_HALF_M, 72)])
        az = np.linspace(0, 2 * np.pi, 65)
        rr, aa = np.meshgrid(self._radius, az, indexing="ij")
        hpos = np.stack([rr * np.sin(aa), np.zeros_like(rr), -rr * np.cos(aa)], -1)
        self._haze_shape = rr.shape
        colors = np.empty((*rr.shape, 4), np.float32)
        colors[..., :3] = srgb_to_linear(np.array(pal.haze) / 255.0)
        colors[..., 3] = 0.0
        self.haze = gfx.Mesh(
            gfx.Geometry(
                positions=hpos.reshape(-1, 3).astype(np.float32),
                colors=colors.reshape(-1, 4),
                indices=_grid_triangles(*rr.shape),
            ),
            gfx.MeshBasicMaterial(
                color_mode="vertex", side="both", alpha_mode="blend", render_queue=HAZE_QUEUE,
                **back,
            ),
        )  # fmt: skip
        self.objects = [self.sky, self.ground, self.haze]

    def place(self, camera_world: np.ndarray) -> None:
        """Centre the sky and the haze on the camera (world position, y = height)."""
        x, y, z = (float(c) for c in camera_world)
        self.sky.local.position = (x, y, z)
        self.haze.local.position = (x, 0.0, z)
        slant = np.hypot(self._radius, max(y, 0.1))
        alpha = 1.0 - np.exp(-slant / self.palette.haze_distance)
        colors = self.haze.geometry.colors
        colors.data[:, 3] = np.repeat(alpha.astype(np.float32), self._haze_shape[1])
        colors.update_full()

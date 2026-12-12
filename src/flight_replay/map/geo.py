"""Web Mercator (the tile grid used by OpenStreetMap and most tile services).

Positions are kept as global pixel coordinates at a zoom level: x grows east,
y grows south, and one tile is ``TILE`` pixels wide. Over the few kilometres
of a flight the projection is conformal, so distances scale by
``metres_per_pixel`` at the flight's latitude.
"""

from __future__ import annotations

import math

import numpy as np

TILE = 256
EARTH_RADIUS = 6378137.0  # WGS 84 semi-major axis, the sphere of Web Mercator
MAX_LAT = 85.05112878  # latitude where the square tile grid ends


def to_pixels(lat, lon, zoom: int) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude in degrees to global pixel coordinates."""
    n = TILE * 2.0**zoom
    lat = np.radians(np.clip(np.asarray(lat, float), -MAX_LAT, MAX_LAT))
    x = (np.asarray(lon, float) + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(lat)) / math.pi) / 2.0 * n
    return x, y


def metres_per_pixel(lat: float, zoom: int) -> float:
    """Ground distance of one pixel at ``zoom`` and latitude ``lat`` (degrees)."""
    return math.cos(math.radians(lat)) * 2.0 * math.pi * EARTH_RADIUS / (TILE * 2.0**zoom)


def tile_range(region: tuple[float, float, float, float], zoom: int) -> tuple[int, int, int, int]:
    """Tiles (x0, y0, x1, y1), inclusive, covering a pixel region (x0, y0, x1, y1)."""
    last = 2**zoom - 1
    x0, y0, x1, y1 = (math.floor(v / TILE) for v in region)
    return max(x0, 0), max(y0, 0), min(x1, last), min(y1, last)


def tiles_in(rng: tuple[int, int, int, int]) -> list[tuple[int, int]]:
    x0, y0, x1, y1 = rng
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

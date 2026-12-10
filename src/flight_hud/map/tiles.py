"""Tile sources, the on-disk tile cache and downloading.

Rendering never touches the network: it reads tiles from the cache only.
``flight-hud tiles`` downloads the tiles a layout needs for one flight,
once, before rendering. Tiles are never part of the repository.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import skia
from pydantic import BaseModel, ConfigDict, Field

from flight_hud import __version__
from flight_hud.map.geo import TILE

USER_AGENT = f"flight-hud/{__version__}"


class TileSource(BaseModel):
    """A slippy-map tile service: ``url`` contains ``{z}``, ``{x}`` and ``{y}``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")  # also the cache folder
    url: str
    attribution: str = Field(min_length=1)  # drawn on the map, required by the source
    max_zoom: int = Field(ge=0, le=24)
    min_zoom: int = Field(0, ge=0, le=24)
    tile_size: int = 256  # pixels; 512-pixel tiles are scaled to the 256 grid
    licence: str = ""
    terms: str = ""  # page with the source's terms of use


_NLSC = "https://wmts.nlsc.gov.tw/wmts/{layer}/default/GoogleMapsCompatible/{{z}}/{{y}}/{{x}}"
_NLSC_CREDIT = (
    "Taiwan e-Map, National Land Surveying and Mapping Center, MOI; "
    "Open Government Data License v1.0, data.gov.tw/license"
)

# Built-in presets: only sources whose terms allow downloading a flight's
# area once, rendering offline and publishing the video, as read on
# 2026-12-10 (docs/MAP_SOURCES.md). Anything else can be given as a source
# table, at the user's own responsibility.
PRESETS: dict[str, TileSource] = {
    s.name: s
    for s in (
        TileSource(
            name="eox-s2-2016",
            url="https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/"
            "GoogleMapsCompatible/{z}/{y}/{x}.jpg",
            attribution="EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH "
            "(Contains modified Copernicus Sentinel data 2016 & 2017)",
            max_zoom=15,  # 10 m imagery; closer zooms are only enlarged
            licence="CC BY 4.0 (the 2016 mosaic only; later years are non-commercial)",
            terms="https://cloudless.eox.at/documentation/license",
        ),
        TileSource(
            name="nlsc-emap",
            url=_NLSC.format(layer="EMAP6_OPENDATA"),
            attribution=_NLSC_CREDIT,
            max_zoom=15,
            licence="Open Government Data License, version 1.0 (Taiwan only)",
            terms="https://data.gov.tw/license",
        ),
        TileSource(
            name="nlsc-emap-contours",
            url=_NLSC.format(layer="EMAP5_OPENDATA"),
            attribution=_NLSC_CREDIT,
            max_zoom=15,
            licence="Open Government Data License, version 1.0 (Taiwan only)",
            terms="https://data.gov.tw/license",
        ),
    )
}


def resolve_source(value: str | TileSource) -> TileSource | None:
    """A layout's ``background``: "none", a preset name, or a source table."""
    if isinstance(value, TileSource):
        return value
    if value == "none":
        return None
    try:
        return PRESETS[value]
    except KeyError:
        known = ", ".join(["none", *PRESETS])
        raise ValueError(f"unknown map background {value!r}; known: {known}") from None


def decode(data: bytes) -> skia.Image | None:
    """Decode an image file's bytes now, into pixels skia owns; None if not an image.

    ``skia.Image.MakeFromEncoded`` keeps a pointer to the Python buffer and
    decodes later, after the buffer may be freed, which gives random pixels.
    """
    image = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(data))
    return None if image is None else image.makeRasterImage()


def cache_dir() -> Path:
    """Tile cache: ``$FLIGHT_HUD_DATA/cache/tiles``, else the user's cache folder."""
    data = os.environ.get("FLIGHT_HUD_DATA")
    if data:
        return Path(data) / "cache" / "tiles"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "flight-hud" / "tiles"


def tile_path(source: TileSource, z: int, x: int, y: int, root: Path | None = None) -> Path:
    return (root or cache_dir()) / source.name / str(z) / str(x) / f"{y}.tile"


@dataclass
class DownloadResult:
    fetched: int = 0
    cached: int = 0
    failed: list[tuple[int, int, int, str]] | None = None

    def __post_init__(self) -> None:
        self.failed = self.failed or []


def download(
    source: TileSource,
    zoom: int,
    tiles: Iterable[tuple[int, int]],
    *,
    user_agent: str = USER_AGENT,
    delay: float = 0.2,
    root: Path | None = None,
    progress: Callable[[int], None] | None = None,
) -> DownloadResult:
    """Fetch the tiles not yet cached, one request at a time."""
    result = DownloadResult()
    for i, (x, y) in enumerate(tiles):
        path = tile_path(source, zoom, x, y, root)
        if path.exists():
            result.cached += 1
        else:
            url = source.url.format(z=zoom, x=x, y=y)
            request = urllib.request.Request(url, headers={"User-Agent": user_agent})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = response.read()
                if decode(data) is None:
                    raise ValueError("not an image")
            except (urllib.error.URLError, OSError, ValueError) as exc:
                result.failed.append((zoom, x, y, str(exc)))
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(path)
                result.fetched += 1
                if delay:
                    time.sleep(delay)
        if progress:
            progress(i + 1)
    return result


@dataclass
class Mosaic:
    """Cached tiles of one region joined into one image."""

    image: skia.Image
    origin: tuple[float, float]  # global pixel coordinates of the image's top-left corner
    missing: list[tuple[int, int]]


def mosaic(
    source: TileSource, zoom: int, rng: tuple[int, int, int, int], root: Path | None = None
) -> Mosaic:
    """Join the cached tiles x0..x1, y0..y1 (inclusive); missing ones stay transparent."""
    x0, y0, x1, y1 = rng
    surface = skia.Surface(int((x1 - x0 + 1) * TILE), int((y1 - y0 + 1) * TILE))
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorTRANSPARENT)
    sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone)
    missing = []
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            path = tile_path(source, zoom, x, y, root)
            image = decode(path.read_bytes()) if path.exists() else None
            if image is None:
                missing.append((x, y))
                continue
            dst = skia.Rect.MakeXYWH((x - x0) * TILE, (y - y0) * TILE, TILE, TILE)
            canvas.drawImageRect(image, dst, sampling)
    return Mosaic(surface.makeImageSnapshot(), (x0 * TILE, y0 * TILE), missing)

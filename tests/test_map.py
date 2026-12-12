"""Corner map: geometry, the element, the tile cache and the tiles command.

Tiles come from a local HTTP server started by the tests; nothing here uses
the internet, and rendering is checked with network connections refused.
"""

from __future__ import annotations

import math
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import numpy as np
import pytest
import skia
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.hud.elements.moving_map import MapError, MovingMap, _nice, _runs
from flight_replay.hud.layout import LayoutError, load_layout
from flight_replay.hud.renderer import Hud
from flight_replay.map import geo
from flight_replay.map.tiles import PRESETS, TileSource, decode, download, tile_path
from flight_replay.timeline import load_flight
from tests.demo_flight import simulate
from tests.ulogwriter import write_ulog

W, H = 640, 360
TILE_RGB = (230, 120, 40)  # orange, easy to find in a frame
runner = CliRunner()


# --- fixtures ----------------------------------------------------------------


class _Tiles(BaseHTTPRequestHandler):
    requests: ClassVar[list[str]] = []

    def do_GET(self):
        type(self).requests.append(self.path)
        _, x, y = (int(v) for v in self.path.removesuffix(".png").strip("/").split("/"))
        if (x + y) % 7 == 3 and self.server.holes:
            self.send_error(404)
            return
        surface = skia.Surface(256, 256)
        surface.getCanvas().clear(skia.Color(*TILE_RGB))
        data = bytes(surface.makeImageSnapshot().encodeToData())
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Tiles)
    srv.holes = False
    _Tiles.requests = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FLIGHT_REPLAY_DATA", str(tmp_path / "data"))
    return tmp_path / "data" / "cache" / "tiles"


@pytest.fixture(scope="module")
def flight(flight_log):
    return load_flight(flight_log)


@pytest.fixture(scope="module")
def demo_log(tmp_path_factory):
    return write_ulog(tmp_path_factory.mktemp("demo") / "demo.ulg", simulate())


@pytest.fixture(scope="module")
def demo(demo_log):
    return load_flight(demo_log)


def _source(srv) -> dict:
    return {
        "name": "test",
        "url": f"http://127.0.0.1:{srv.server_port}/{{z}}/{{x}}/{{y}}.png",
        "attribution": "Test tiles",
        "max_zoom": 19,
    }


def _layout_file(tmp_path, **options):
    def value(v):
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + "}"
        if isinstance(v, str):
            return f'"{v}"'
        return str(v).lower() if isinstance(v, bool) else str(v)

    lines = ["[[element]]", 'type = "map"', "box = [0.55, 0.05, 0.95, 0.65]"]
    lines += [f"{k} = {value(v)}" for k, v in options.items()]
    path = tmp_path / "map.toml"
    path.write_text("\n".join(lines) + "\n")
    return path


def _render(layout, flight, t=40.0, size=(W, H)):
    return Hud(layout, *size).render(flight.sample(t), None, flight=flight)


def _map_element(layout, size=(W, H)) -> MovingMap:
    return next(e for e in layout.build(*size) if isinstance(e, MovingMap))


# --- geometry ----------------------------------------------------------------


def test_web_mercator():
    x, y = geo.to_pixels(0.0, 0.0, 0)
    assert (float(x), float(y)) == pytest.approx((128.0, 128.0))
    x, y = geo.to_pixels(geo.MAX_LAT, -180.0, 3)
    assert (float(x), float(y)) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert geo.metres_per_pixel(0.0, 0) == pytest.approx(156543.03, rel=1e-6)
    assert geo.metres_per_pixel(60.0, 1) == pytest.approx(156543.03 / 4, rel=1e-6)
    assert geo.tile_range((300.0, 10.0, 700.0, 255.0), 2) == (1, 0, 2, 0)
    assert geo.tile_range((-5.0, -5.0, 5000.0, 5000.0), 2) == (0, 0, 3, 3)


def test_nice_lengths():
    assert [_nice(v) for v in (7.0, 180.0, 260.0, 999.0)] == [5.0, 100.0, 200.0, 500.0]


# --- the element -------------------------------------------------------------


def test_track_goes_where_the_aircraft_flew(flight):
    # The synthetic log moves north-west: x (east) falls, y (south) falls.
    layout = load_layout("map")
    p = _map_element(layout).plan(flight, H)
    assert p.xy[-1, 0] < p.xy[0, 0] and p.xy[-1, 1] < p.xy[0, 1]
    img = _render(layout, flight, 5.0)
    bare = load_layout("default")
    assert (img != _render(bare, flight, 5.0)).any()


def test_track_up_puts_the_track_behind_below(demo, tmp_path):
    layout = load_layout(_layout_file(tmp_path, orientation="track_up", range=400.0))
    size = (1280, 720)  # lines thinner than a pixel at 640x360 never read as white
    img = _render(layout, demo, size=size)
    x0, y0, x1, y1 = (round(v) for v in _map_element(layout, size).box)
    m = 30  # inside the border and the scale bar
    rgb = img[y0 + m : y1 - m, x0 + m : x1 - m, :3].astype(int)
    white = (rgb.min(axis=2) > 150) & (rgb.max(axis=2) - rgb.min(axis=2) < 30)
    ys, xs = np.nonzero(white)
    cy, cx = (y1 - y0) / 2 - m, (x1 - x0) / 2 - m
    below = ys > cy + 10
    assert below.sum() > 3 * (ys < cy - 10).sum()
    assert abs(np.median(xs[below]) - cx) < 6  # straight down from the aircraft


def test_every_option_combination_draws(demo, tmp_path):
    for opts in (
        {"orientation": "heading_up"},
        {"shape": "circle", "range": 600.0, "ahead": True, "orientation": "heading_up"},
        {"trail": 10.0, "scale_bar": False},
    ):
        layout = load_layout(_layout_file(tmp_path, **opts))
        assert _render(layout, demo)[..., 3].max() > 0


def test_a_gap_in_the_position_breaks_only_the_track(demo, tmp_path):
    spec = simulate()
    for topic in spec.topics:
        if topic.name == "vehicle_global_position":
            t = (topic.fields["timestamp"] - topic.fields["timestamp"][0]) / 1e6
            keep = ~((t > 30.0) & (t < 33.0))
            topic.fields = {k: v[keep] for k, v in topic.fields.items()}
    gap = load_flight(write_ulog(tmp_path / "gap.ulg", spec))
    for opts in ({}, {"orientation": "track_up"}, {"range": 400.0, "ahead": True}):
        layout = load_layout(_layout_file(tmp_path, **opts))
        p, q = _map_element(layout).plan(gap, H), _map_element(layout).plan(demo, H)
        assert p.scale == pytest.approx(q.scale)  # the whole flight still fits
        assert len(_runs(p.xy)) == 2  # the track breaks at the gap
        for t in (20.0, 31.5, 40.0):  # before, inside (map not drawn), after
            _render(layout, gap, t)
    assert [
        len(r) for r in _runs(np.array([[np.nan, 0], [1, 1], [2, 2], [np.nan, 0], [3, 3]]))
    ] == [2, 1]
    assert _runs(np.full((3, 2), np.nan)) == []


@pytest.mark.parametrize("name", list(PRESETS))
def test_room_left_for_the_credit_is_enough(name, tmp_path):
    # The room is reserved from a character count, before any text is drawn;
    # it must never be less than the wrapped text needs.
    from flight_replay.hud.draw import Pen
    from flight_replay.hud.elements.moving_map import CREDIT_SIZE, _wrap_text
    from flight_replay.hud.style import Style

    for height in (360, 720, 1080, 2160):
        for x1 in (0.3, 0.42, 0.6, 0.95):
            path = _layout_file(tmp_path, background=name)
            path.write_text(path.read_text().replace("0.55, 0.05, 0.95", f"0.2, 0.05, {x1}"))
            layout = load_layout(path)
            e = _map_element(layout, (height * 16 // 9, height))
            s = Style.resolve(layout.style, height)
            pen = Pen(skia.Surface(8, 8).getCanvas(), s)
            width = e.box[2] - e.box[0] - s.px(12)
            real = _wrap_text(pen, PRESETS[name].attribution, s.px(CREDIT_SIZE), width)
            assert e.credit_lines(height) >= len(real)


def test_unknown_background_is_a_layout_error(tmp_path):
    with pytest.raises(LayoutError, match="unknown map background"):
        load_layout(_layout_file(tmp_path, background="nowhere"))


# --- tiles -------------------------------------------------------------------


def test_missing_tiles_stop_with_a_hint(demo, tmp_path, cache, server):
    layout = load_layout(_layout_file(tmp_path, background=_source(server), range=400.0))
    with pytest.raises(MapError, match="flight-replay hud tiles"):
        _render(layout, demo)


def test_download_then_render_offline(demo, tmp_path, cache, server, monkeypatch):
    layout = load_layout(_layout_file(tmp_path, background=_source(server), range=400.0))
    src, zoom, tiles = _map_element(layout).tiles_needed(demo, H)
    assert zoom == 18 and 4 <= len(tiles) <= 200  # about a tile pixel per 1080p pixel
    result = download(src, zoom, tiles, delay=0)
    assert (result.fetched, result.cached, result.failed) == (len(tiles), 0, [])
    assert tile_path(src, zoom, *tiles[0]).is_file()
    assert download(src, zoom, tiles, delay=0).cached == len(tiles)
    assert len(_Tiles.requests) == len(tiles)  # cached tiles are not fetched again

    def refuse(*args, **kwargs):
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    img = _render(layout, demo)
    x0, y0, x1, y1 = (round(v) for v in _map_element(layout).box)
    region = img[y0:y1, x0:x1, :3].astype(int)
    orange = (abs(region - TILE_RGB) < 45).all(axis=2)  # tiles at 85 % over the backing
    assert orange.mean() > 0.6


def test_failed_tiles_are_reported(demo, tmp_path, cache, server):
    server.holes = True
    layout = load_layout(_layout_file(tmp_path, background=_source(server), range=400.0))
    src, zoom, tiles = _map_element(layout).tiles_needed(demo, H)
    result = download(src, zoom, tiles, delay=0)
    assert result.failed and result.fetched == len(tiles) - len(result.failed)
    assert all("404" in why for *_, why in result.failed)


def test_tiles_command(demo_log, tmp_path, cache, server):
    path = _layout_file(tmp_path, background=_source(server), range=400.0)
    args = ["hud", "tiles", str(demo_log), "-l", str(path), "--size", f"{W}x{H}"]
    result = runner.invoke(app, [*args, "--dry-run"])
    assert result.exit_code == 0, result.output
    n = int(result.output.split(": ")[1].split()[0])
    assert f"{n} not cached" in result.output and not _Tiles.requests
    assert runner.invoke(app, [*args, "--max-tiles", "2"]).exit_code == 2
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert f"downloaded {n}" in result.output
    assert "0 not cached" in runner.invoke(app, args).output
    # The same layout now renders through the CLI too.
    out = tmp_path / "f.png"
    result = runner.invoke(
        app,
        [
            "hud",
            "frame",
            str(demo_log),
            "-l",
            str(path),
            "--at",
            "40",
            "--size",
            f"{W}x{H}",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output


def test_tiles_command_needs_a_tile_background(demo_log):
    result = runner.invoke(app, ["hud", "tiles", str(demo_log), "-l", "map"])
    assert result.exit_code == 2 and "no map with a tile background" in result.output


def test_decoded_tiles_do_not_depend_on_freed_bytes():
    # Regression: tiles were decoded lazily from a Python buffer that was
    # already freed, and came out in random colours.
    surface = skia.Surface(64, 64)
    surface.getCanvas().clear(skia.Color(*TILE_RGB))
    image = decode(bytes(surface.makeImageSnapshot().encodeToData()))
    junk = [bytes([i % 256]) * 5000 for i in range(2000)]  # reuse freed memory
    pixels = image.toarray(colorType=skia.kRGBA_8888_ColorType)
    assert (pixels[..., :3] == TILE_RGB).all() and junk
    assert decode(b"not an image") is None


def test_source_names_are_safe_folder_names():
    with pytest.raises(ValueError):
        TileSource(name="../x", url="u", attribution="a", max_zoom=1)
    assert math.isfinite(geo.metres_per_pixel(89.0, 20))

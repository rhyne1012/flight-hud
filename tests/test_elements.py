"""Element catalogue, extensions, the flight director and the speed trend."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.hud.catalogue import catalogue
from flight_replay.hud.elements.base import REGISTRY, load_extension
from flight_replay.hud.elements.tapes import _rate
from flight_replay.hud.layout import ElementConfig, LayoutError, load_layout
from flight_replay.hud.renderer import Hud
from flight_replay.timeline import FlightState, load_flight
from tests.demo_flight import simulate
from tests.ulogwriter import write_ulog

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "layouts" / "throttle-bar.toml"
W, H = 640, 360
runner = CliRunner()


@pytest.fixture(scope="module")
def flight(flight_log):
    return load_flight(flight_log)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return load_flight(write_ulog(tmp_path_factory.mktemp("demo") / "demo.ulg", simulate()))


def _with(layout, **element):
    return layout.model_copy(
        update={"element": [*layout.element, ElementConfig.model_validate(element)]}
    )


def _cyan(img):
    r, g, b, a = (img[..., i].astype(int) for i in range(4))
    return (r < 120) & (g > 160) & (b > 200) & (a > 200)


# --- catalogue ---------------------------------------------------------------


def test_every_element_and_option_is_described():
    # The list is how a person or an AI chooses elements: nothing may be blank.
    items = catalogue()
    assert {"flight_director", "speed_tape", "strip_chart"} <= {i["type"] for i in items}
    for item in items:
        assert item["summary"], f"{item['type']}: no docstring"
        for o in item["options"]:
            assert o["help"], f"{item['type']}.{o['name']}: no comment after the option"


def test_elements_command_text_and_json():
    result = runner.invoke(app, ["hud", "elements"])
    assert result.exit_code == 0, result.output
    assert "flight_director" in result.output and 'style = "vbar"' in result.output
    result = runner.invoke(app, ["hud", "elements", "--json"])
    items = json.loads(result.output)
    fd = next(i for i in items if i["type"] == "flight_director")
    assert fd["needs"] == ["roll", "pitch", "cmd.roll", "cmd.pitch"]


# --- extensions --------------------------------------------------------------


def test_example_extension_loads_and_draws(flight):
    layout = load_layout(EXAMPLE)
    assert "throttle_bar" in REGISTRY
    assert Path(layout.extensions[0]).is_absolute()
    state = flight.sample(12.0)
    assert "throttle" not in state  # the synthetic log has none: the bar is left out
    with_throttle = FlightState(state.t, {**state._values, "throttle": 0.6}, {})
    hud = Hud(layout, W, H)
    diff = hud.render(with_throttle).astype(int) - hud.render(state).astype(int)
    assert (np.abs(diff).max(axis=2) > 100).sum() > 100


def test_elements_command_lists_extensions():
    result = runner.invoke(app, ["hud", "elements", "--layout", str(EXAMPLE)])
    assert result.exit_code == 0, result.output
    assert "throttle_bar  (extension)" in result.output


def test_extension_errors(tmp_path):
    layout = tmp_path / "l.toml"
    layout.write_text('extensions = ["missing.py"]\n')
    with pytest.raises(LayoutError, match="extension"):
        load_layout(layout)
    clash = tmp_path / "clash.py"
    clash.write_text(
        "from flight_replay.hud.elements.base import Element, register\n"
        "@register\nclass Mine(Element):\n    name = 'speed_tape'\n"
    )
    with pytest.raises(ValueError, match="already used"):
        load_extension(clash)
    assert REGISTRY["speed_tape"].__module__ == "flight_replay.hud.elements.tapes"


def test_clip_workers_load_the_extension(tmp_path):
    # Worker processes start empty; the layout carries the extension's path.
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    log = tmp_path / "demo.ulg"
    write_ulog(log, simulate())
    out = tmp_path / "c.mp4"
    args = ["hud", "clip", str(log), "-l", str(EXAMPLE), "--from", "15", "--to", "15.4"]
    result = runner.invoke(
        app, [*args, "--fps", "5", "--size", "160x90", "--jobs", "2", "-o", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert out.stat().st_size > 0


# --- flight director ---------------------------------------------------------


@pytest.mark.parametrize("style", ["vbar", "crossbars", "aircraft"])
def test_flight_director_styles_draw_in_cyan(flight, style):
    layout = _with(load_layout("default"), type="flight_director", box=[0, 0, 1, 1], style=style)
    img = Hud(layout, W, H).render(flight.sample(0.5), None, flight=flight)
    assert _cyan(img).sum() > 30


def test_flight_director_moves_with_the_pitch_error(flight):
    # At 0.5 s the pitch is 0.099 rad against a command of 0.05: nose down wanted.
    st = flight.sample(0.5)
    assert st["cmd.pitch"] < st["pitch"]
    bare = load_layout().model_copy(update={"element": []})
    layout = _with(bare, type="flight_director", box=[0, 0, 1, 1])
    img = Hud(layout, W, H).render(st, None)
    ys, _ = np.nonzero(_cyan(img))
    focal = Hud(layout, W, H).camera.focal
    expected = focal * math.tan(st["pitch"] - st["cmd.pitch"])
    assert ys.mean() > H / 2 + 0.5 * expected  # below the symbol, by about that much


# --- speed trend -------------------------------------------------------------


def test_rate_fits_the_slope(flight):
    # The synthetic log climbs at 1 m/s.
    assert _rate(flight, "alt.rel", 10.0, 1.5) == pytest.approx(1.0, abs=0.05)
    assert math.isnan(_rate(flight, "alt.rel", 0.1, 1.5))  # not enough history yet


def test_speed_trend_arrow_drawn_when_speed_changes(demo):
    st = demo.sample(16.1)  # speed falling after the pitch-up
    layout = load_layout().model_copy(
        update={"element": [e for e in load_layout().element if e.type == "speed_tape"]}
    )
    off = layout.model_copy(
        update={
            "element": [
                ElementConfig.model_validate({**layout.element[0].model_dump(), "trend": 0})
            ]
        }
    )
    with_trend = Hud(layout, W, H).render(st, None, flight=demo)
    without = Hud(off, W, H).render(st, None, flight=demo)
    assert (np.abs(with_trend.astype(int) - without.astype(int)).max(axis=2) > 100).sum() > 40

import math

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.hud.elements.base import UNIT_SYSTEMS, Frame
from flight_replay.hud.elements.chart import nice_range
from flight_replay.hud.elements.text import _with_units
from flight_replay.hud.layout import Layout, LayoutError, builtin_layouts, load_layout
from flight_replay.hud.renderer import Hud
from flight_replay.timeline import load_flight

runner = CliRunner()
W, H = 640, 360


@pytest.fixture(scope="module")
def flight(flight_log):
    return load_flight(flight_log)


def test_bundled_font():
    from flight_replay.hud.style import StyleConfig, load_typeface

    assert load_typeface(StyleConfig().font).getFamilyName() == "B612"


def test_builtin_layouts_load():
    assert {"default", "command-chart", "aoa-chart"} <= set(builtin_layouts())
    default = load_layout()
    assert default.units == ["aviation", "metric"]
    assert [e.type for e in load_layout("command-chart").element][-1] == "strip_chart"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('[[element]]\ntype = "nope"\nbox = [0, 0, 1, 1]\n', "unknown element type"),
        ('[[element]]\ntype = "readout"\nbox = [0.5, 0, 0.1, 1]\n', "x0 < x1"),
        ('[[element]]\ntype = "readout"\nbox = [0, 0, 1, 1]\nchannel = "nz"\nfoo = 1\n', "foo"),
        ('units = "imperial"\n', "unknown unit set"),
        ('units = ["metric", "metric"]\n', "must differ"),
    ],
)
def test_layout_errors_name_the_problem(tmp_path, text, message):
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(LayoutError, match=message):
        load_layout(path)


def test_missing_layout_lists_builtins(tmp_path):
    with pytest.raises(LayoutError, match="command-chart"):
        load_layout(tmp_path / "absent.toml")


def test_unit_sets():
    first, second = Layout(units=["aviation", "metric"]).unit_sets()
    assert first["speed"] == "kt" and second["altitude"] == "m"
    assert Layout(units="metric").unit_sets() == (UNIT_SYSTEMS["metric"], None)


def test_readout_with_two_units():
    f = Frame(None, None, None, None, W, H, UNIT_SYSTEMS["aviation"], UNIT_SYSTEMS["metric"])
    assert _with_units(10.0, "speed", "{:.0f}", "", f) == "19 kt (36 km/h)"
    f.units2 = None
    assert _with_units(100.0, "altitude", "{:.0f}", "", f) == "328 ft"


def test_nice_range():
    assert nice_range(-3.2, 17.9, 1.0) == (-5.0, 20.0, 5.0)
    lo, hi, step = nice_range(1.0, 1.0, 10.0)
    assert hi - lo >= 10.0 and lo <= 1.0 <= hi and step > 0
    assert nice_range(math.nan, math.nan, 4.0) == (-2.0, 2.0, 1.0)
    assert nice_range(-48.0, 23.0, 10.0) == (-60.0, 40.0, 20.0)  # not 50s: too few labels


def test_commanded_attitude_comes_from_the_quaternion(flight):
    # roll_body is logged as zeros; the command must come from q_d.
    assert flight.resolutions["cmd.roll"].status == "derived"
    assert flight.sample(5.0)["cmd.roll"] == pytest.approx(0.3, abs=1e-4)


def _alpha(img):
    return img[..., 3].astype(int)


@pytest.mark.parametrize("name", ["default", "command-chart", "aoa-chart"])
def test_render_draws_over_transparent_canvas(flight, name):
    hud = Hud(load_layout(name), W, H)
    img = hud.render(flight.sample(12.0), None, flight=flight)
    assert img.shape == (H, W, 4)
    alpha = _alpha(img)
    assert alpha.max() == 255  # something is drawn
    assert (alpha == 0).mean() > 0.5  # most of the frame stays clear for the video


def test_render_with_background_is_opaque(flight):
    img = Hud(load_layout(), W, H).render(flight.sample(12.0), "overcast")
    assert _alpha(img).min() == 255


def test_drawing_into_a_video_frame_matches_render(flight):
    """The fast path for video draws into the decoded frame itself."""
    hud = Hud(load_layout("default"), 640, 360)
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (360, 640, 3), np.uint8)
    state = flight.sample(5.0)
    want = hud.render(state, rgb, flight=flight)[..., :3]
    frame = np.dstack([rgb, np.full((360, 640), 255, np.uint8)])
    hud.render_into(frame, state, flight=flight)
    diff = np.abs(frame[..., :3].astype(int) - want.astype(int))
    assert diff.max() <= 4 and (diff > 0).mean() < 0.1  # blending rounds a little differently
    with pytest.raises(ValueError, match="frame must be"):
        hud.render_into(rgb, state)


def test_layout_scales_with_resolution(flight):
    state = flight.sample(12.0)
    small = _alpha(Hud(load_layout(), W, H).render(state, None)) > 0
    large = _alpha(Hud(load_layout(), 2 * W, 2 * H).render(state, None)) > 0
    # Same coverage within a few percent: sizes scale with the frame.
    assert small.mean() == pytest.approx(large.mean(), rel=0.15)


def test_elements_without_data_are_skipped(flight):
    layout = load_layout()
    hud = Hud(layout, W, H)
    assert "battery.v" not in flight.sample(12.0)
    hud.render(flight.sample(12.0), None)  # battery readout is simply left out


def test_chart_needs_the_log(flight):
    hud = Hud(load_layout("command-chart"), W, H)
    with_log = _alpha(hud.render(flight.sample(12.0), None, flight=flight)) > 0
    without = _alpha(hud.render(flight.sample(12.0), None)) > 0
    assert with_log.sum() > without.sum()


def test_aoa_chart_draws_the_vane_or_says_no_data(flight_log, tmp_path):
    hud = Hud(load_layout("aoa-chart"), W, H)
    plain = load_flight(flight_log)
    assert not plain.has("aoa")
    profile = tmp_path / "vane.toml"
    profile.write_text('name = "vane"\n[channel."aoa"]\nsource = "vehicle_attitude.q[1]"\n')
    vane = load_flight(flight_log, [profile])
    assert vane.has("aoa")
    without = hud.render(plain.sample(12.0), None, flight=plain)
    with_vane = hud.render(vane.sample(12.0), None, flight=vane)
    # The panel's backing covers it either way; the vane line changes many pixels.
    changed = np.abs(with_vane.astype(int) - without.astype(int)).max(axis=2) > 100
    assert changed.sum() > 300

    def amber(img):  # NO DATA is written in the caution colour
        r, g, b, a = (img[..., i].astype(int) for i in range(4))
        return ((r > 200) & (g > 140) & (g < 230) & (b < 80) & (a > 200)).sum()

    assert amber(without) > amber(with_vane)  # alpha has data, sideslip still has none
    assert amber(with_vane) > 0


def test_frame_and_sheet_commands(flight_log, tmp_path):
    out = tmp_path / "f.png"
    result = runner.invoke(
        app, ["hud", "frame", flight_log, "--at", "12", "-o", str(out), "--size", "640x360"]
    )
    assert result.exit_code == 0, result.output
    assert out.stat().st_size > 1000
    sheet = tmp_path / "s.png"
    result = runner.invoke(
        app,
        [
            "hud",
            "sheet",
            flight_log,
            "--times",
            "5,12",
            "--backgrounds",
            "clear,none",
            "--size",
            "640x360",
            "--cell-width",
            "320",
            "--units",
            "metric,aviation",
            "-l",
            "command-chart",
            "-o",
            str(sheet),
        ],
    )
    assert result.exit_code == 0, result.output
    assert sheet.stat().st_size > 1000


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--at", "99"], "outside the log"),
        (["--at", "5", "--units", "imperial"], "unknown unit set"),
        (["--at", "5", "--size", "big"], "size must look like"),
        (["--at", "5", "--background", "night"], "unknown background"),
    ],
)
def test_frame_errors(flight_log, tmp_path, args, message):
    result = runner.invoke(app, ["hud", "frame", flight_log, "-o", str(tmp_path / "x.png"), *args])
    assert result.exit_code == 2
    assert message in result.output


def test_projection_puts_horizon_through_centre_when_level():
    from flight_replay.hud.projection import Camera, View

    cam = Camera(W, H, hfov_deg=90)
    view = View(cam, np.array([1.0, 0.0, 0.0, 0.0]))
    p, ok = view.project_earth(np.array([1.0, 0.0, 0.0]))
    assert ok and p == pytest.approx([W / 2, H / 2])
    # 45 degrees right of the nose lands on the right edge at hfov 90.
    p, ok = view.project_earth(np.array([1.0, 1.0, 0.0]) / math.sqrt(2))
    assert ok and p[0] == pytest.approx(W)

"""The 3D scene: axes, models, environment textures, camera and a rendered frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygfx")
pytest.importorskip("trimesh")

from flight_hud.channels.derive import derive
from flight_hud.channels.registry import CHANNELS
from flight_hud.channels.series import Series
from flight_hud.hud.background import PALETTES
from flight_hud.hud.projection import euler_to_dcm
from flight_hud.scene import environment as env
from flight_hud.scene.camera import Orbit
from flight_hud.scene.frames import (
    EARTH_RADIUS_M,
    geodetic_to_ned,
    model_to_body,
    ned_to_world,
    object_matrix,
    quat_to_dcm_many,
    srgb_to_linear,
)
from flight_hud.scene.model import placeholder_model, vertex_normals
from flight_hud.source.ulog import LogInfo
from flight_hud.timeline import FlightData


@pytest.fixture(scope="module", autouse=True)
def _cache(tmp_path_factory):
    """Textures are cached on disk; keep the tests out of the user's cache."""
    mp = pytest.MonkeyPatch()
    mp.setenv("FLIGHT_HUD_DATA", str(tmp_path_factory.mktemp("data")))
    env.cached_texture.cache_clear()
    yield
    mp.undo()
    env.cached_texture.cache_clear()


def test_cached_texture_round_trip():
    pal = PALETTES["dusk"]
    first = env.cached_texture("sky", pal)
    env.cached_texture.cache_clear()
    again = env.cached_texture("sky", pal)  # read back from the file
    assert np.array_equal(first, again)


def straight_flight(heading_deg=90.0, roll_deg=0.0, speed=20.0, alt=50.0, duration=10.0):
    """A level leg from the origin (lat 0, lon 0) as FlightData."""
    t = np.arange(0.0, duration, 0.02)
    h = np.radians(heading_deg)
    north, east = speed * t * np.cos(h), speed * t * np.sin(h)
    half_y, half_r = h / 2, np.radians(roll_deg) / 2
    q = np.array(
        [
            np.cos(half_r) * np.cos(half_y),
            np.sin(half_r) * np.cos(half_y),
            np.sin(half_r) * np.sin(half_y),
            np.cos(half_r) * np.sin(half_y),
        ]
    )
    values = {
        "lat": np.degrees(north / EARTH_RADIUS_M),
        "lon": np.degrees(east / EARTH_RADIUS_M),
        "alt.amsl": np.full_like(t, alt),
        "attitude.q": np.tile(q, (len(t), 1)),
    }
    series = {n: Series.build(CHANNELS[n], t, v, "synthetic") for n, v in values.items()}
    resolutions = derive(series)
    info = LogInfo(Path("synthetic"), 0, duration, None, None, None, None, 0, 0.0)
    return FlightData(info, series, resolutions, "synthetic")


def test_world_axes():
    assert ned_to_world(np.array([1.0, 0, 0])).tolist() == [0, 0, -1]  # north = -z
    assert ned_to_world(np.array([0, 1.0, 0])).tolist() == [1, 0, 0]  # east = +x
    assert ned_to_world(np.array([0, 0, 1.0])).tolist() == [0, -1, 0]  # down = -y


def test_geodetic_to_ned():
    ned = geodetic_to_ned(
        np.array([10.001]), np.array([20.0]), np.array([130.0]), (10.0, 20.0, 100.0)
    )
    assert ned[0] == pytest.approx([111.19, 0.0, -30.0], abs=0.02)
    east = geodetic_to_ned(np.array([60.0]), np.array([0.001]), np.array([0.0]), (60.0, 0.0, 0.0))
    assert east[0, 1] == pytest.approx(55.6, abs=0.05)


@pytest.mark.parametrize(
    ("nose", "up"), [("+x", "+z"), ("-x", "+z"), ("+y", "+z"), ("-z", "+y"), ("+x", "-z")]
)
def test_model_to_body_is_a_rotation(nose, up):
    m = model_to_body(nose, up)
    assert np.allclose(m @ m.T, np.eye(3))
    assert np.linalg.det(m) == pytest.approx(1.0)


def test_model_to_body_axes():
    m = model_to_body("-x", "+z")  # a CAD frame with the nose to -x
    assert (m @ [-1, 0, 0]).tolist() == [1, 0, 0]  # nose -> forward
    assert (m @ [0, 0, 1]).tolist() == [0, 0, -1]  # top -> up (body -z)
    assert (m @ [0, 1, 0]).tolist() == [0, 1, 0]  # CAD +y is the right wing
    with pytest.raises(ValueError, match="different axes"):
        model_to_body("+x", "-x")
    with pytest.raises(ValueError, match="axis must be"):
        model_to_body("x", "+z")


def test_object_matrix_attitude():
    """Heading east, 30 degrees right bank: nose to +x, right wing tip goes down."""
    r = euler_to_dcm(np.radians(30), 0.0, np.radians(90))
    m = object_matrix(np.array([5.0, 80.0, -3.0]), r, model_to_body("+x", "+z"), 2.0)
    nose = m @ [1, 0, 0, 1]
    assert nose[:3] == pytest.approx([7.0, 80.0, -3.0])
    right_tip = m @ [0, -1, 0, 1]  # model +x nose, +z up: the right wing is model -y
    assert right_tip[1] < 80.0  # lower than the centre
    assert right_tip[1] == pytest.approx(80.0 - 2.0 * np.sin(np.radians(30)))
    assert right_tip[2] > -3.0  # heading east, the right wing points south (+z)


def test_quat_to_dcm_many_matches_euler():
    yaw, pitch, roll = 1.1, -0.3, 0.5
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )
    assert np.allclose(quat_to_dcm_many(q[None])[0], euler_to_dcm(roll, pitch, yaw))


def test_srgb_to_linear():
    assert srgb_to_linear(np.array([0.0, 1.0])).tolist() == [0.0, 1.0]
    assert srgb_to_linear(np.array([0.5]))[0] == pytest.approx(0.2140, abs=1e-4)


def test_placeholder_model():
    m = placeholder_model(2.0)
    assert m.span == pytest.approx(2.0)
    assert m.triangles > 100
    for part in m.parts:
        assert part.positions.dtype == np.float32
        assert part.indices.max() < len(part.positions)
        assert np.allclose(np.linalg.norm(part.normals, axis=1), 1.0, atol=1e-4)


def test_vertex_normals_of_a_flat_square():
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    idx = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
    assert np.allclose(vertex_normals(pos, idx), [0, 0, 1])


def test_ground_texture_repeats_without_a_seam():
    tex = env.ground_texture(PALETTES["clear"], px=512).astype(np.float32)
    assert tex.shape == (512, 512, 4)
    inner = np.abs(np.diff(tex[..., :3], axis=1)).mean()
    wrap = np.abs(tex[:, 0, :3] - tex[:, -1, :3]).mean()
    assert wrap < 12 * inner + 12  # the edge columns differ no more than a field border
    assert tex[..., 3].min() == 255


def test_sky_texture_meets_the_haze():
    pal = PALETTES["clear"]
    sky = env.sky_texture(pal, 256, 128)
    assert np.abs(sky[-1, :, :3].astype(int) - np.array(pal.haze)).max() <= 1
    assert sky[0, :, 2].mean() > sky[0, :, 0].mean()  # blue at the zenith


def test_orbit_camera():
    cam = Orbit(range_m=100.0, bearing=90.0, elevation=30.0)
    eye, target = cam.view(0.0, [np.array([10.0, 20.0, -200.0])])
    assert target.tolist() == [10.0, 20.0, -200.0]
    assert eye == pytest.approx([10.0, 20.0 + 100 * np.cos(np.radians(30)), -250.0])
    low, _ = Orbit(range_m=50.0, elevation=-80.0).view(0.0, [np.array([0.0, 0.0, -10.0])])
    assert low[2] <= -1.0  # never under the ground


@pytest.fixture(scope="module")
def gpu():
    import wgpu

    try:
        wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception as e:  # no Vulkan/Metal/DX12 driver, not even a software one
        pytest.skip(f"no GPU adapter: {e}")


def _red(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels of a red aircraft, lit or in shade."""
    r, g, b = (img[..., k].astype(int) for k in range(3))
    return np.nonzero((r > 50) & (r > 1.8 * g) & (r > 1.8 * b))


def test_render_frame(gpu):
    from flight_hud.scene.renderer import Aircraft, SceneRenderer

    flight = straight_flight(heading_deg=90.0, alt=60.0)
    ac = Aircraft(flight, placeholder_model(2.0), color="#ff2020", scale=4.0, trail_s=0)
    cam = Orbit(range_m=40.0, bearing=180.0, elevation=0.0, fov=40.0)
    r = SceneRenderer([ac], (0.0, 0.0, 0.0), size=(320, 180), camera=cam, supersample=1.0)
    img = r.render(5.0)
    assert img.shape == (180, 320, 4) and img.dtype == np.uint8
    rgb = img[..., :3].astype(int)
    # Level camera: sky in the top half, ground in the bottom half.
    assert rgb[10, :, 2].mean() > rgb[10, :, 0].mean() + 30
    assert rgb[170, :, 2].mean() < rgb[170, :, 1].mean() + 20
    # The red aircraft, seen from its right side: at the centre, nose to the right.
    ys, xs = _red(img)
    assert len(xs) > 30
    assert abs(ys.mean() - 90) < 6
    assert xs.min() < 160 < xs.max()
    assert 160 - xs.min() > xs.max() - 160  # the tail is longer than the nose
    assert np.ptp(xs) > 2 * np.ptp(ys)
    # Another time gives another frame (the ground moves under the camera).
    assert np.abs(r.render(6.0).astype(int) - img).mean() > 0.5


@pytest.mark.parametrize("size", [(320, 180), (180, 320)])
def test_field_of_view_is_vertical(gpu, size):
    """From above, the 8 m span at 40 m is as long as the vertical angle says."""
    from flight_hud.scene.renderer import Aircraft, SceneRenderer

    ac = Aircraft(straight_flight(), placeholder_model(2.0), color="#ff2020", scale=4.0, trail_s=0)
    cam = Orbit(range_m=40.0, bearing=180.0, elevation=89.9, fov=40.0)
    r = SceneRenderer([ac], (0.0, 0.0, 0.0), size=size, camera=cam, supersample=1.0)
    ys, _ = _red(r.render(5.0))  # heading east, north is up: the span runs up the frame
    focal = size[1] / 2 / np.tan(np.radians(20.0))
    assert np.ptp(ys) + 1 == pytest.approx(8.0 / 40.0 * focal, abs=3)


def test_trail_lies_behind(gpu):
    from flight_hud.scene.renderer import Aircraft, SceneRenderer

    ac = Aircraft(straight_flight(), placeholder_model(2.0), color="#ff2020", trail_s=3.0)
    cam = Orbit(range_m=60.0, bearing=180.0, elevation=0.0)
    r = SceneRenderer([ac], (0.0, 0.0, 0.0), size=(320, 180), camera=cam, supersample=1.0)
    _, xs = _red(r.render(5.0))
    assert xs.min() < 100 and xs.max() < 175  # heading east seen from the south: trail to the left


def test_render_clip(gpu, tmp_path):
    from flight_hud.scene.clip import render_clip
    from flight_hud.scene.renderer import Aircraft, SceneRenderer
    from flight_hud.video.encode import ffmpeg_path
    from flight_hud.video.probe import probe

    try:
        ffmpeg_path()
    except Exception as e:
        pytest.skip(str(e))
    ac = Aircraft(straight_flight(), placeholder_model(2.0))
    r = SceneRenderer([ac], (0.0, 0.0, 0.0), size=(320, 180), supersample=1.0)
    out = tmp_path / "clip.mp4"
    stats = render_clip(r, 2.0, 4.0, out, fps=20, speed=2.0, encoder="x264")
    assert stats.frames == 20 and stats.video_s == pytest.approx(1.0)
    info = probe(out)
    assert (info.width, info.height) == (320, 180)


def _acmi(path: Path) -> Path:
    """Two aircraft on straight legs, 10 s at 10 Hz, as ACMI text."""
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        "0,ReferenceLongitude=20.0",
        "0,ReferenceLatitude=10.0",
    ]
    for i in range(101):
        t = i / 10
        lines.append(f"#{t:.1f}")
        static_a = ",Name=A,Color=Blue" if i == 0 else ""
        static_b = ",Name=B,Color=Red" if i == 0 else ""
        lines.append(f"101,T={t * 2e-4:.7f}|0.0000000|80.0|0.0|0.0|90.0{static_a}")
        lines.append(f"102,T={t * 2e-4:.7f}|0.0003000|90.0|20.0|0.0|90.0{static_b}")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_cli_scene_frame_and_clip(gpu, tmp_path):
    from typer.testing import CliRunner

    from flight_hud.cli import app
    from flight_hud.video.probe import probe

    runner = CliRunner()
    acmi = _acmi(tmp_path / "duel.acmi")
    png = tmp_path / "f.png"
    common = ["--size", "320x180", "--range", "60", "--scale", "3"]
    r = runner.invoke(app, ["scene", "frame", str(acmi), "--at", "5", "-o", str(png), *common])
    assert r.exit_code == 0, r.output
    assert png.stat().st_size > 1000
    mp4 = tmp_path / "c.mp4"
    args = ["scene", "clip", str(acmi), "-o", str(mp4), "--from", "2", "--to", "6", "--speed", "2"]
    r = runner.invoke(app, [*args, "--fps", "10", "--encoder", "x264", "--target", "102", *common])
    assert r.exit_code == 0, r.output
    assert "20 frames" in r.output
    assert probe(mp4).frames == 20


def test_cli_scene_errors(tmp_path):
    from typer.testing import CliRunner

    from flight_hud.cli import app

    runner = CliRunner()
    acmi = _acmi(tmp_path / "duel.acmi")
    out = str(tmp_path / "f.png")
    r = runner.invoke(app, ["scene", "frame", str(acmi), "--at", "50", "-o", out])
    assert r.exit_code == 2 and "--at must be within" in r.output
    r = runner.invoke(app, ["scene", "frame", str(acmi), "--at", "5", "-o", out, "--target", "7"])
    assert r.exit_code == 2 and "no object" in r.output
    r = runner.invoke(
        app, ["scene", "frame", str(acmi), "--at", "5", "-o", out, "--background", "x"]
    )
    assert r.exit_code == 2 and "unknown background" in r.output

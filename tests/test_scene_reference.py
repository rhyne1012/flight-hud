"""Reference images of the 3D scene, for moving to a newer graphics library.

Each shot renders synthetic circling flights with the placeholder model and
compares the frame with tests/reference/scene/<shot>.png. The references are
made on an NVIDIA GPU; other GPUs and Mesa's software renderer (llvmpipe)
must pass too, so the comparison looks at colours averaged over squares
rather than single pixels (see ``compare``). A failing shot writes
expected | actual | changed squares to build/reference-diff/scene-<shot>.png.

After a deliberate change to the look, regenerate on the NVIDIA GPU and look
at the result (docs/SCENE.md, "Moving to a newer graphics library"):

    FLIGHT_REPLAY_UPDATE_REFERENCE=1 WGPUPY_WGPU_ADAPTER_NAME=NVIDIA \
        uv run pytest tests/test_scene_reference.py

``WGPUPY_WGPU_ADAPTER_NAME`` (read by wgpu) chooses the adapter by part of its
name, e.g. ``llvmpipe`` or ``NVIDIA``. Without it, no usable adapter means the
tests skip; with it, they fail.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygfx")
pytest.importorskip("trimesh")

from flight_replay.channels.derive import derive
from flight_replay.channels.registry import CHANNELS
from flight_replay.channels.series import Series
from flight_replay.hud.background import PALETTES, Palette
from flight_replay.scene.camera import Orbit
from flight_replay.scene.frames import EARTH_RADIUS_M
from flight_replay.scene.model import placeholder_model
from flight_replay.source.ulog import LogInfo
from flight_replay.timeline import FlightData
from tests.conftest import euler_to_quat
from tests.reference_images import REFERENCE, UPDATE, read_png, reference_or_update, write_diff

SCENE_REFERENCE = REFERENCE / "scene"
SIZE = (480, 270)
PORTRAIT = (270, 480)
G = 9.80665

# Comparison: mean colours over squares of two sizes and over the whole frame,
# each with a tolerance in 8-bit levels per channel. Measured on these shots,
# RTX 3090 against llvmpipe (2026-12, pygfx 0.18, wgpu 0.33, Mesa 25.2): at
# most 3.3 on 8 px squares (the far ground at the horizon), 1.8 on 32 px
# squares and 0.60 on the frame (llvmpipe is about half a level brighter
# everywhere); single pixels differ by up to 28 on the aircraft's outline.
# The tolerances are 2.2 to 2.4 times that. Changes they catch, as measured:
# wrong bank, camera 0.5 deg off, field of view 40 -> 41 deg, haze distance
# +10 %, haze colour +6 levels, trail 1 px wider or narrower, a flipped
# texture. They let pass: a colour 3 levels off, an aircraft colour 8 levels
# off, no supersampling (edge anti-aliasing only).
SMALL, SMALL_LEVEL = 8, 8.0  # px, levels
SMALL_ALLOWED = 0.0025  # fraction of 8 px squares that may exceed; 5 of 2040
LARGE, LARGE_LEVEL = 32, 4.0  # no 32 px square may exceed this
FRAME_LEVEL = 1.5  # shift of the whole frame's mean colour


def circling_flight(
    radius: float = 60.0,
    speed: float = 20.0,
    climb: float = 3.0,
    alt: float = 120.0,
    heading0: float = 0.0,
    turn: int = 1,
    centre_ne: tuple[float, float] = (0.0, 0.0),
    bank_sign: float = 1.0,
    duration: float = 20.0,
) -> FlightData:
    """A steady climbing turn as FlightData: bank for the turn rate, nose up for the climb.

    ``turn`` is +1 right, -1 left; ``bank_sign`` -1 gives the wrong bank (for
    checking that the comparison notices it).
    """
    t = np.arange(0.0, duration, 0.02)
    omega = turn * speed / radius
    psi = np.radians(heading0) + omega * t
    # Start at the point of the circle where the heading is heading0.
    side = np.radians(heading0) + turn * np.pi / 2  # from the aircraft to the centre
    north = centre_ne[0] - radius * np.cos(side) + (np.sin(psi) - np.sin(psi[0])) * speed / omega
    east = centre_ne[1] - radius * np.sin(side) - (np.cos(psi) - np.cos(psi[0])) * speed / omega
    roll = bank_sign * turn * np.arctan(speed**2 / (G * radius))
    pitch = np.arcsin(climb / speed) + np.radians(4.0)  # flight path plus angle of attack
    q = euler_to_quat(np.full_like(t, roll), np.full_like(t, pitch), psi)
    values = {
        "lat": np.degrees(north / EARTH_RADIUS_M),
        "lon": np.degrees(east / EARTH_RADIUS_M),
        "alt.amsl": alt + climb * t,
        "attitude.q": q,
    }
    series = {n: Series.build(CHANNELS[n], t, v, "synthetic") for n, v in values.items()}
    info = LogInfo(Path("synthetic"), 0, duration, None, None, None, None, 0, 0.0)
    return FlightData(info, series, derive(series), "synthetic")


@dataclass(frozen=True)
class Shot:
    """One reference frame. ``bearing`` is relative to the target's heading
    (0 = camera ahead of the nose, 90 = off the right wing), or from north
    with ``north_up``. ``sun`` is (azimuth, elevation) in degrees; None keeps
    the renderer's default sun, as do the shadow's strength and softness."""

    t: float
    bearing: float
    elevation: float
    range_m: float
    palette: str | Palette = "clear"
    flights: str = "circling"  # circling | low | pair
    scale: float = 2.0  # display scale of the 2 m placeholder
    trail_s: float = 0.0
    trail_width: float = 3.0
    size: tuple[int, int] = SIZE
    fov: float = 40.0
    north_up: bool = False
    sun: tuple[float, float] | None = None
    shadow_softness: float | None = None


TINY = 0.02  # an aircraft that is only there to aim the camera
_PAIR = {
    "bearing": 200.0, "elevation": 60.0, "range_m": 220.0, "flights": "pair", "scale": 10.0,
    "trail_s": 8.0,
}  # fmt: skip

SHOTS: dict[str, Shot] = {
    # Attitude: right bank 34 deg, nose up 13 deg; the model fills much of the frame.
    "attitude-ahead-right": Shot(t=5.0, bearing=35.0, elevation=12.0, range_m=6.0),
    "attitude-behind-below": Shot(t=5.0, bearing=200.0, elevation=-15.0, range_m=6.0),
    "attitude-left-above": Shot(t=5.0, bearing=280.0, elevation=40.0, range_m=6.0),
    # Environment: level camera at 135 m, horizon across the middle.
    **{
        f"environment-{name}": Shot(
            t=5.0, bearing=90.0, elevation=0.0, range_m=300.0, palette=name, scale=TINY
        )
        for name in PALETTES
    },
    "environment-high-down": Shot(t=5.0, bearing=0.0, elevation=75.0, range_m=1500.0, scale=TINY),
    "environment-low-along": Shot(
        t=5.0, bearing=90.0, elevation=0.0, range_m=300.0, flights="low", scale=TINY
    ),
    # Two aircraft with trails: early (trail shorter than its 8 s) and later.
    "trail-early": Shot(t=2.5, **_PAIR),
    "trail-late": Shot(t=14.0, **_PAIR),
    # Portrait: the vertical field of view stays 40 deg.
    "portrait": Shot(t=5.0, bearing=35.0, elevation=12.0, range_m=6.0, size=PORTRAIT),
    # Ground shadows (the default sun stands in the south-west, 53 deg up).
    "shadow-low-above": Shot(
        t=5.0, bearing=180.0, elevation=45.0, range_m=60.0, flights="skim", scale=4.0,
        north_up=True,
    ),
    "shadow-low-hard": Shot(
        t=5.0, bearing=180.0, elevation=45.0, range_m=60.0, flights="skim", scale=4.0,
        north_up=True, shadow_softness=0.0,
    ),
    "shadow-high": Shot(
        t=5.0, bearing=180.0, elevation=40.0, range_m=160.0, scale=8.0, north_up=True
    ),
    "shadow-pair": Shot(
        t=8.0, bearing=200.0, elevation=70.0, range_m=320.0, flights="pair", scale=10.0,
        trail_s=8.0, north_up=True,
    ),
    "shadow-low-sun": Shot(
        t=5.0, bearing=160.0, elevation=40.0, range_m=90.0, flights="skim", scale=4.0,
        north_up=True, sun=(270.0, 20.0),
    ),
}  # fmt: skip


def flights(kind: str, bank_sign: float = 1.0) -> list[tuple[FlightData, str]]:
    """(flight, colour) of each aircraft; the first is the camera's target."""
    if kind == "circling":
        return [(circling_flight(bank_sign=bank_sign), "#e0a020")]
    if kind == "low":
        return [(circling_flight(alt=4.0, climb=0.0, bank_sign=bank_sign), "#e0a020")]
    if kind == "skim":
        return [(circling_flight(alt=15.0, climb=0.0, bank_sign=bank_sign), "#e0a020")]
    if kind == "pair":
        return [
            (circling_flight(bank_sign=bank_sign), "#e03030"),
            (
                circling_flight(
                    radius=50.0, climb=1.0, alt=100.0, heading0=180.0, turn=-1,
                    centre_ne=(20.0, 40.0), bank_sign=bank_sign,
                ),
                "#2f7bd6",
            ),
        ]  # fmt: skip
    raise ValueError(kind)


def heading_deg(flight: FlightData, t: float) -> float:
    q = flight.sample_many(np.array([t]), ["attitude.q"])["attitude.q"][0]
    w, x, y, z = q
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def render(
    shot: Shot, bank_sign: float = 1.0, bearing_offset: float = 0.0, **options
) -> np.ndarray:
    """The shot's frame, RGBA uint8. The keyword arguments only exist to check
    that the comparison notices such changes; ``options`` go to the renderer."""
    from flight_replay.scene.renderer import Aircraft, SceneRenderer

    model = placeholder_model(2.0)
    aircraft = [
        Aircraft(
            f, model, color=c, scale=shot.scale, trail_s=shot.trail_s, trail_width=shot.trail_width
        )
        for f, c in flights(shot.flights, bank_sign)
    ]
    bearing = shot.bearing + bearing_offset
    if not shot.north_up:
        bearing += heading_deg(aircraft[0].flight, shot.t)
    cam = Orbit(range_m=shot.range_m, bearing=bearing, elevation=shot.elevation, fov=shot.fov)
    if shot.sun is not None:
        options = {"sun_azimuth": shot.sun[0], "sun_elevation": shot.sun[1], **options}
    if shot.shadow_softness is not None:
        options = {"shadow_softness": shot.shadow_softness, **options}
    r = SceneRenderer(
        aircraft, (0.0, 0.0, 0.0), size=shot.size, palette=shot.palette, camera=cam, **options
    )  # supersample at its default
    return r.render(shot.t).copy()


def block_means(img: np.ndarray, size: int) -> np.ndarray:
    """Mean colour of each size x size square (squares at the right and bottom
    edges are padded by repeating the edge)."""
    h, w = img.shape[:2]
    ph, pw = -h % size, -w % size
    rgb = np.pad(img[..., :3].astype(np.float32), ((0, ph), (0, pw), (0, 0)), mode="edge")
    return rgb.reshape((h + ph) // size, size, (w + pw) // size, size, 3).mean(axis=(1, 3))


@dataclass(frozen=True)
class Comparison:
    small: np.ndarray  # (H/SMALL, W/SMALL): largest channel difference of each square
    large: np.ndarray  # the same for LARGE squares
    frame: float  # largest channel difference of the frame's mean

    @property
    def small_changed(self) -> np.ndarray:
        return self.small > SMALL_LEVEL

    @property
    def ok(self) -> bool:
        return (
            self.small_changed.mean() <= SMALL_ALLOWED
            and self.large.max() <= LARGE_LEVEL
            and self.frame <= FRAME_LEVEL
        )

    def changed_pixels(self, shape: tuple[int, ...]) -> np.ndarray:
        """Pixels of the changed squares, for the picture of the difference."""
        small = self.small_changed.repeat(SMALL, 0).repeat(SMALL, 1)
        large = (self.large > LARGE_LEVEL).repeat(LARGE, 0).repeat(LARGE, 1)
        h, w = shape[:2]
        return small[:h, :w] | large[:h, :w]

    def describe(self) -> str:
        n = self.small_changed
        return (
            f"{n.sum()} of {n.size} {SMALL} px squares differ by more than {SMALL_LEVEL:g} "
            f"(largest {self.small.max():.1f}, {SMALL_ALLOWED * n.size:.0f} allowed); "
            f"largest {LARGE} px square {self.large.max():.1f} (allowed {LARGE_LEVEL:g}); "
            f"frame mean {self.frame:.2f} (allowed {FRAME_LEVEL:g})"
        )


def compare(expected: np.ndarray, actual: np.ndarray) -> Comparison:
    """Differences of mean colours, in 8-bit levels.

    Averaging over squares removes what differs between GPUs: anti-aliasing
    of edges and the mipmap level chosen for the far ground. It keeps what
    matters: a moved or turned aircraft or horizon moves whole squares, and
    another colour, more or less haze or a different texture shifts the mean
    of large squares and of the frame by more than GPUs do.
    """

    def diff(size: int) -> np.ndarray:
        return np.abs(block_means(expected, size) - block_means(actual, size)).max(axis=2)

    frame = np.abs(
        expected[..., :3].astype(np.float64).mean(axis=(0, 1))
        - actual[..., :3].astype(np.float64).mean(axis=(0, 1))
    ).max()
    return Comparison(diff(SMALL), diff(LARGE), float(frame))


@pytest.mark.parametrize("name", list(SHOTS))
def test_scene_reference_image(gpu, name):
    actual = render(SHOTS[name])
    expected = reference_or_update(name, SCENE_REFERENCE / f"{name}.png", actual)
    if expected is None:
        return
    c = compare(expected, actual)
    if not c.ok:
        out = write_diff(f"scene-{name}", expected, actual, c.changed_pixels(actual.shape))
        pytest.fail(
            f"{name} on {gpu}: {c.describe()}; see {out}. "
            "If the change is intended, regenerate with FLIGHT_REPLAY_UPDATE_REFERENCE=1."
        )


@pytest.mark.skipif(UPDATE, reason="writing references")
@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("attitude-ahead-right", {"bank_sign": -1.0}),
        ("attitude-left-above", {"bearing_offset": 1.0}),
        ("trail-late", {"trail_width": 4.0}),
        ("shadow-low-above", {"shadow_strength": 0.0}),
        ("shadow-low-above", {"sun_azimuth": 212.0, "sun_elevation": 53.2}),
    ],
)
def test_scene_reference_notices_a_change(gpu, name, change):
    """The tolerance for other GPUs still catches a wrong bank, a camera one
    degree off, a trail one pixel wider, a missing shadow and a shadow that
    falls with the sun 10 degrees round."""
    shot = SHOTS[name]
    kwargs = dict(change)
    if "trail_width" in kwargs:
        shot = replace(shot, trail_width=kwargs.pop("trail_width"))
    expected = read_png(SCENE_REFERENCE / f"{name}.png")
    assert not compare(expected, render(shot, **kwargs)).ok


def test_comparison_tolerates_noise_but_not_a_change():
    """Pixel noise and a few changed pixels pass; a small move or tint does not."""
    rng = np.random.default_rng(1)
    img = np.full((270, 480, 4), 255, np.uint8)
    img[..., :3] = rng.integers(60, 200, (270, 480, 3))
    img[100:140, 200:300, :3] = 230
    noisy = img.copy()
    noisy[..., :3] = np.clip(img[..., :3] + rng.integers(-2, 3, (270, 480, 3)), 0, 255)
    noisy[120, 200:215, :3] = 0  # a few pixels on an edge
    assert compare(img, noisy).ok
    assert not compare(img, np.roll(img, 3, axis=1)).ok  # 3 px: half a degree
    tinted = img.copy()
    tinted[..., 2] += 2
    assert not compare(img, tinted).ok

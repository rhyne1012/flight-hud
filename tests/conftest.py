"""Synthetic flight logs with known values; no real flight data is used."""

from __future__ import annotations

import numpy as np
import pytest

from tests.ulogwriter import LogSpec, Topic, write_ulog

START_US = 5_000_000
DURATION_S = 20.0
UTC0 = 1_780_000_000.0  # seconds since 1970 at log time 0
RELEASE_1_15_4_DEV = 0x010F0400


def true_roll(t):
    return 0.5 * np.sin(0.5 * t)


def true_pitch(t):
    return 0.1 * np.cos(0.3 * t)


def true_yaw(t):
    """Unwrapped; crosses +pi near t = 0.35 s and 2 pi several times."""
    return 3.0 + 0.4 * t


def euler_to_quat(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.column_stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def _times(rate_hz: float, first: float = 0.1) -> np.ndarray:
    return np.arange(first, DURATION_S, 1.0 / rate_hz)


def _stamp(t: np.ndarray) -> np.ndarray:
    return (START_US + np.round(t * 1e6)).astype(np.uint64)


def flight_spec() -> LogSpec:
    t_att = _times(20)
    q = euler_to_quat(true_roll(t_att), true_pitch(t_att), true_yaw(t_att)).astype(np.float32)

    t_lp = _times(10)
    vx = np.full(len(t_lp), 10.0, np.float32)
    vy = np.full(len(t_lp), -10.0, np.float32)  # track 315 deg
    vz = np.full(len(t_lp), -1.0, np.float32)  # climbing 1 m/s
    z_valid = (t_lp >= 1.0).astype(np.bool_)

    t_gp = _times(5)
    t_tecs = _times(10)
    eas_sp = np.full(len(t_tecs), 15.0, np.float32)
    eas_sp[(t_tecs > 4.0) & (t_tecs < 8.0)] = np.nan

    t_gps = _times(5)
    utc_us = np.round((UTC0 + t_gps) * 1e6).astype(np.uint64)
    utc_us[:2] = 0  # no GPS time yet

    t_sp = _times(20)
    q_d = euler_to_quat(np.full(len(t_sp), 0.3), np.full(len(t_sp), 0.05), true_yaw(t_sp))

    t_st = _times(2, first=0.0)
    nav_state = np.where(t_st < 10.0, 0, 15).astype(np.uint8)

    topics = [
        Topic(
            "vehicle_attitude",
            {
                "timestamp": _stamp(t_att + 0.001),
                "timestamp_sample": _stamp(t_att),
                "q": q,
            },
        ),
        Topic(
            "vehicle_local_position",
            {
                "timestamp": _stamp(t_lp),
                "z": (-(50.0 + t_lp)).astype(np.float32),
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "z_valid": z_valid,
                "v_xy_valid": np.ones(len(t_lp), np.bool_),
                "v_z_valid": np.ones(len(t_lp), np.bool_),
            },
        ),
        Topic(
            "vehicle_global_position",
            {
                "timestamp": _stamp(t_gp),
                "lat": 10.0 + 1e-5 * t_gp,
                "lon": 20.0 - 1e-5 * t_gp,
                "alt": (100.0 + t_gp).astype(np.float32),
            },
        ),
        Topic(
            "airspeed_validated",
            {
                "timestamp": _stamp(t_gp),
                "indicated_airspeed_m_s": np.full(len(t_gp), 14.0, np.float32),
                "true_airspeed_m_s": np.full(len(t_gp), 14.5, np.float32),
            },
        ),
        Topic(
            "vehicle_acceleration",
            {
                "timestamp": _stamp(t_att),
                "xyz": np.tile(np.float32([0.0, 0.0, -9.80665 * 1.2]), (len(t_att), 1)),
            },
        ),
        Topic(
            "vehicle_status",
            {
                "timestamp": _stamp(t_st),
                "nav_state": nav_state,
                "vehicle_type": np.full(len(t_st), 2, np.uint8),
                "is_vtol": np.zeros(len(t_st), np.bool_),
            },
        ),
        Topic(
            # Some firmware builds fill only q_d and log the Euler fields as zeros.
            "vehicle_attitude_setpoint",
            {
                "timestamp": _stamp(t_sp),
                "q_d": q_d.astype(np.float32),
                "roll_body": np.zeros(len(t_sp), np.float32),
            },
        ),
        Topic("tecs_status", {"timestamp": _stamp(t_tecs), "equivalent_airspeed_sp": eas_sp}),
        Topic("vehicle_gps_position", {"timestamp": _stamp(t_gps), "time_utc_usec": utc_us}),
        Topic(
            "my_custom_topic",
            {"timestamp": _stamp(t_gp), "alpha_deg": np.full(len(t_gp), 4.0, np.float32)},
        ),
    ]
    return LogSpec(
        start_us=START_US,
        topics=topics,
        info={
            "sys_name": "PX4",
            "ver_hw": "TEST_BOARD",
            "ver_sw": "0123456789abcdef",
            "ver_sw_release": RELEASE_1_15_4_DEV,
        },
        params={"FW_AIRSPD_TRIM": 15.0, "SYS_AUTOSTART": 2100},
        messages=[(START_US + 500_000, "6", "[commander] Armed by RC")],
    )


@pytest.fixture(scope="session")
def flight_log(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("logs") / "synthetic.ulg"
    write_ulog(path, flight_spec())
    return str(path)


# --- the 3D scene (tests/test_scene.py, tests/test_scene_reference.py) -------


@pytest.fixture(scope="session")
def _scene_data(tmp_path_factory):
    return tmp_path_factory.mktemp("scene-data")


@pytest.fixture
def scene_cache(_scene_data, monkeypatch):
    """The scene's textures are cached on disk. Keep the tests out of the
    user's cache, in one folder for the whole run: making the textures of a
    palette takes seconds."""
    monkeypatch.setenv("FLIGHT_REPLAY_DATA", str(_scene_data))
    return _scene_data


@pytest.fixture
def gpu(scene_cache) -> str:
    """The adapter the scene renders on, or a skip when there is none.

    The device is made here, with the features pygfx asks for, so that an
    adapter without them (an OpenGL one, say) is reported as such and not as
    a failed render. When WGPUPY_WGPU_ADAPTER_NAME names an adapter, as in
    CI, a missing one is a failure, not a skip.
    """
    import os

    pytest.importorskip("pygfx")
    import wgpu

    forced = os.environ.get("WGPUPY_WGPU_ADAPTER_NAME")
    try:
        device = wgpu.utils.get_default_device()
    except Exception as e:  # no Vulkan/Metal/DX12 driver, or not one pygfx can use
        if forced:
            pytest.fail(f"WGPUPY_WGPU_ADAPTER_NAME={forced!r}: {e}")
        pytest.skip(f"no usable GPU adapter: {e}")
    return device.adapter.summary

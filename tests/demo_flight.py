"""A simulated 60 s flight for the README images and the reference-image tests.

A 35 degree turn from 8 to 26 s, roll doublet 40-44 s, pitch doublets 14-18 s
and 48-52 s, with the matching commands, wind from 330 degrees at 5 m/s, in
STAB mode and armed. It is written as a ULog and read back through the normal
path, so nothing in it comes from a real flight.
"""

from __future__ import annotations

import math

import numpy as np

from tests.ulogwriter import LogSpec, Topic

G = 9.80665
DT = 0.01
DURATION = 60.0


def _steps(t: np.ndarray, base: float, steps: list[tuple[float, float, float]]) -> np.ndarray:
    out = np.full_like(t, base)
    for t0, t1, value in steps:
        out[(t >= t0) & (t < t1)] = value
    return out


def _second_order(cmd: np.ndarray, wn: float, zeta: float) -> np.ndarray:
    x, v = cmd[0], 0.0
    out = np.empty_like(cmd)
    for i, c in enumerate(cmd):
        a = wn * wn * (c - x) - 2 * zeta * wn * v
        v += a * DT
        x += v * DT
        out[i] = x
    return out


def _quat(roll, pitch, yaw) -> np.ndarray:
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


def simulate() -> LogSpec:
    t = np.arange(0.0, DURATION, DT)
    d = math.radians
    roll_cmd = _steps(t, 0.0, [(8, 26, d(35)), (40, 42, d(20)), (42, 44, d(-20))])
    trim = d(3)
    pitch_cmd = _steps(
        t, trim, [(14, 16, d(14)), (16, 18, d(-2)), (48, 50, d(14)), (50, 52, d(-2))]
    )
    roll = _second_order(roll_cmd, 5.0, 0.6)
    pitch = _second_order(pitch_cmd, 6.0, 0.55)
    pitch_rate = np.gradient(pitch, DT)

    speed = np.empty_like(t)
    yaw = np.empty_like(t)
    alt = np.empty_like(t)
    speed[0], yaw[0], alt[0] = 20.0, d(280), 120.0
    for i in range(1, len(t)):
        gamma = pitch[i - 1] - trim
        speed[i] = speed[i - 1] + DT * (-0.8 * (speed[i - 1] - 20.0) - 0.6 * G * math.sin(gamma))
        yaw[i] = yaw[i - 1] + DT * G * math.tan(roll[i - 1]) / speed[i - 1]
        alt[i] = alt[i - 1] + DT * speed[i - 1] * math.sin(gamma)
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    gamma = pitch - trim

    wind_from = d(330)
    wind_n, wind_e = 5.0 * math.cos(wind_from + math.pi), 5.0 * math.sin(wind_from + math.pi)
    vn = speed * np.cos(gamma) * np.cos(yaw) + wind_n
    ve = speed * np.cos(gamma) * np.sin(yaw) + wind_e
    vd = -speed * np.sin(gamma)
    north = np.cumsum(vn) * DT
    east = np.cumsum(ve) * DT
    nz = 1.0 / np.cos(roll) + speed * pitch_rate / G

    def every(hz: float) -> np.ndarray:
        return np.arange(0, len(t), round(1 / (hz * DT)))

    def stamp(idx: np.ndarray) -> np.ndarray:
        return np.round(t[idx] * 1e6 + 1e5).astype(np.uint64)

    f32 = np.float32
    a, p, s, st = every(50), every(10), every(5), every(1)
    ones = np.ones(len(p), np.bool_)
    topics = [
        Topic(
            "vehicle_attitude",
            {"timestamp": stamp(a), "q": _quat(roll[a], pitch[a], yaw[a]).astype(f32)},
        ),
        Topic(
            "vehicle_attitude_setpoint",
            {"timestamp": stamp(a), "q_d": _quat(roll_cmd[a], pitch_cmd[a], yaw[a]).astype(f32)},
        ),
        Topic(
            "vehicle_local_position",
            {
                "timestamp": stamp(p),
                "z": f32(-(alt[p] - 20.0)),
                "vx": f32(vn[p]),
                "vy": f32(ve[p]),
                "vz": f32(vd[p]),
                "z_valid": ones,
                "v_xy_valid": ones,
                "v_z_valid": ones,
            },
        ),
        Topic(
            "vehicle_global_position",
            {
                "timestamp": stamp(s),
                "lat": 10.0 + north[s] / 111_320.0,
                "lon": 20.0 + east[s] / (111_320.0 * math.cos(d(10))),
                "alt": f32(alt[s]),
            },
        ),
        Topic(
            "airspeed_validated",
            {
                "timestamp": stamp(p),
                "indicated_airspeed_m_s": f32(speed[p]),
                "true_airspeed_m_s": f32(speed[p] * 1.01),
            },
        ),
        Topic(
            "vehicle_acceleration",
            {
                "timestamp": stamp(a),
                "xyz": np.column_stack([np.zeros(len(a)), np.zeros(len(a)), -G * nz[a]]).astype(
                    f32
                ),
            },
        ),
        Topic(
            "tecs_status",
            {
                "timestamp": stamp(p),
                "equivalent_airspeed_sp": np.full(len(p), 20.0, f32),
                "altitude_sp": np.full(len(p), 120.0, f32),
                "height_rate_setpoint": np.zeros(len(p), f32),
            },
        ),
        Topic(
            "vehicle_thrust_setpoint",
            {
                "timestamp": stamp(p),
                "xyz": np.column_stack(
                    [0.45 + 0.6 * (pitch_cmd[p] - trim), np.zeros(len(p)), np.zeros(len(p))]
                ).astype(f32),
            },
        ),
        Topic(
            "vehicle_status",
            {
                "timestamp": stamp(st),
                "nav_state": np.full(len(st), 15, np.uint8),
                "vehicle_type": np.full(len(st), 2, np.uint8),
                "is_vtol": np.zeros(len(st), np.bool_),
            },
        ),
        Topic("actuator_armed", {"timestamp": stamp(st), "armed": np.ones(len(st), np.bool_)}),
        Topic("battery_status", {"timestamp": stamp(st), "voltage_v": f32(16.4 - 0.005 * t[st])}),
        Topic(
            "wind",
            {
                "timestamp": stamp(st),
                "windspeed_north": np.full(len(st), wind_n, f32),
                "windspeed_east": np.full(len(st), wind_e, f32),
            },
        ),
    ]
    return LogSpec(
        start_us=100_000,
        topics=topics,
        info={"sys_name": "PX4", "ver_hw": "SYNTHETIC", "ver_sw_release": 0x010F04FF},
    )

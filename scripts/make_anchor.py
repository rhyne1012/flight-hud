"""Cut an anchor log from a PX4 ULog: a short window, only what flight-replay reads, no position.

Only the topics and fields listed in KEEP are copied, so nothing else can slip
through: no latitude or longitude (of the global position only the altitude
above sea level is kept), no GPS (nor its clock), no local x/y or local
origin, no home position or mission, no parameters, no logged messages, no
custom topics. The header keeps only the system name, the PX4 release and the
board. Time 0 of the new log is the
start of the window. Run from the repository root:

    uv run python scripts/make_anchor.py LOG --from T0 --to T1 -o OUT.ulg

T0 and T1 are seconds from the start of LOG.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from pyulog import ULog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.ulogwriter import LogSpec, Topic, write_ulog  # noqa: E402

# topic -> fields copied (timestamp always). Instance 0 of each topic only.
KEEP: dict[str, tuple[str, ...]] = {
    "vehicle_attitude": ("q",),
    "vehicle_angular_velocity": ("xyz",),
    "vehicle_acceleration": ("xyz",),
    "vehicle_attitude_setpoint": ("q_d",),
    "vehicle_thrust_setpoint": ("xyz",),
    "vehicle_local_position": ("z", "vx", "vy", "vz", "z_valid", "v_xy_valid", "v_z_valid"),
    "vehicle_global_position": ("alt",),  # altitude above sea level only: no lat, lon
    "airspeed_validated": ("indicated_airspeed_m_s", "true_airspeed_m_s"),
    "fixed_wing_longitudinal_setpoint": ("equivalent_airspeed", "altitude", "height_rate"),
    "tecs_status": ("equivalent_airspeed_sp", "altitude_sp", "height_rate_setpoint"),
    "vehicle_status": ("nav_state", "vehicle_type", "is_vtol"),
    "actuator_armed": ("armed",),
    "vehicle_control_mode": ("flag_armed",),
    "vtol_vehicle_status": ("vehicle_vtol_state",),
    "vehicle_land_detected": ("landed",),
    "battery_status": ("voltage_v", "current_a", "remaining"),
    "wind": ("windspeed_north", "windspeed_east"),
    "estimator_wind": ("windspeed_north", "windspeed_east"),
}
INFO = ("sys_name", "ver_sw_release", "ver_hw")


def _fields(data, types: dict[str, str], wanted: tuple[str, ...]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in wanted:
        cols = sorted(
            (int(m.group(1)), k) for k in data if (m := re.fullmatch(rf"{name}\[(\d+)\]", k))
        )
        if cols:
            arr = np.column_stack([data[k] for _, k in cols])
            kind = types[cols[0][1]]
        elif name in data:
            arr, kind = data[name], types[name]
        else:
            continue
        out[name] = arr.astype(np.bool_) if kind == "bool" else arr
    return out


def cut(log: Path, t0: float, t1: float) -> LogSpec:
    ulog = ULog(str(log), list(KEEP))
    start = ulog.start_timestamp + round(t0 * 1e6)
    end = ulog.start_timestamp + round(t1 * 1e6)
    topics = []
    for d in ulog.data_list:
        if d.multi_id != 0:
            continue
        stamp = d.data["timestamp"]
        rows = (stamp >= start) & (stamp <= end)
        if not rows.any():
            continue
        types = {f.field_name: f.type_str for f in d.field_data}
        fields = _fields({k: v[rows] for k, v in d.data.items()}, types, KEEP[d.name])
        if fields:
            topics.append(Topic(d.name, {"timestamp": stamp[rows], **fields}))
    info = {k: v for k, v in ulog.msg_info_dict.items() if k in INFO}
    return LogSpec(start_us=start, topics=topics, info=info)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("--from", dest="t0", type=float, required=True)
    ap.add_argument("--to", dest="t1", type=float, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args()
    spec = cut(a.log, a.t0, a.t1)
    write_ulog(a.out, spec)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")
    for t in spec.topics:
        print(f"  {t.name}: {', '.join(k for k in t.fields if k != 'timestamp')}")
    print(f"  info: {', '.join(spec.info)}")


if __name__ == "__main__":
    main()

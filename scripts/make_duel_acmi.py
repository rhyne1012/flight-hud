"""Write a synthetic duel as an ACMI file: the worked example of docs/DIRECTING.md.

Two aircraft start 240 m apart nose to nose and pass each other; B then
turns left while A turns hard after it and chases it with pure pursuit,
turning tighter and matching its speed to stay about 32 m behind, until it
holds B in its zone long enough to win. Simple kinematics (level turns, the
bank a level turn needs), so the file contains nothing but made-up numbers.
Run from the repository root:

    uv run python scripts/make_duel_acmi.py OUT.acmi
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

EARTH_RADIUS_M = 6_371_008.8  # the scene's sphere (scene/frames.py)
LAT0, LON0 = 24.0, 121.0  # a made-up reference point over the sea
G = 9.80665
RATE_HZ = 20
SECONDS = 20.0


def simulate() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Times and, per aircraft, rows of north, east, height, roll, pitch, heading."""
    dt = 1.0 / RATE_HZ
    t = np.arange(round(SECONDS * RATE_HZ) + 1) * dt
    a = {"n": -120.0, "e": 0.0, "h": 150.0, "psi": 0.0, "v": 24.0}
    b = {"n": 120.0, "e": 10.0, "h": 160.0, "psi": math.pi, "v": 22.0}
    rows = {"101": [], "102": []}
    passed = False
    for tk in t:
        # B: straight until 5.5 s, then a steady left turn, easing off later.
        rate_b = 0.0 if tk < 5.5 else (-math.radians(24) if tk < 13.0 else -math.radians(12))
        # A: straight until the pass, then pure pursuit with a turn-rate limit.
        dn, de = b["n"] - a["n"], b["e"] - a["e"]
        if not passed and dn * math.cos(a["psi"]) + de * math.sin(a["psi"]) < 0:
            passed = True
        if passed:
            want = math.atan2(de, dn)
            err = (want - a["psi"] + math.pi) % (2 * math.pi) - math.pi
            rate_a = float(np.clip(2.0 * err, -math.radians(40), math.radians(40)))
            gap = math.hypot(dn, de) - 32.0  # hold about 32 m behind
            a["v"] = float(np.clip(a["v"] + np.clip(0.3 * gap, -2.0, 1.0) * dt, 18.0, 28.0))
        else:
            rate_a = 0.0
        for key, s, rate, climb in (("101", a, rate_a, 0.0), ("102", b, rate_b, -0.8)):
            roll = math.degrees(math.atan(s["v"] * rate / G))
            rows[key].append((s["n"], s["e"], s["h"], roll, 0.0, math.degrees(s["psi"]) % 360))
            s["psi"] += rate * dt
            s["n"] += s["v"] * math.cos(s["psi"]) * dt
            s["e"] += s["v"] * math.sin(s["psi"]) * dt
            s["h"] += climb * dt
    return t, {k: np.array(v) for k, v in rows.items()}


def write(path: Path) -> Path:
    t, rows = simulate()
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        f"0,ReferenceLongitude={LON0}",
        f"0,ReferenceLatitude={LAT0}",
        "0,Title=Synthetic duel (flight-replay example)",
    ]
    static = {"101": ",Name=Glider,CallSign=A,Color=Blue,Pilot=Pursuit",
              "102": ",Name=Glider,CallSign=B,Color=Red,Pilot=Evader"}  # fmt: skip
    for k, tk in enumerate(t):
        lines.append(f"#{tk:.2f}")
        for key, r in rows.items():
            n, e, h, roll, pitch, hdg = r[k]
            lat = math.degrees(n / EARTH_RADIUS_M)
            lon = math.degrees(e / (EARTH_RADIUS_M * math.cos(math.radians(LAT0))))
            extra = static[key] if k == 0 else ""
            lines.append(
                f"{key},T={lon:.9f}|{lat:.9f}|{h:.2f}|{roll:.2f}|{pitch:.2f}|{hdg:.2f}{extra}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="ACMI file to write")
    args = parser.parse_args()
    print(f"wrote {write(args.out)}")


if __name__ == "__main__":
    main()

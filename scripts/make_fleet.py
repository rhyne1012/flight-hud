"""Write a synthetic fleet: many runs of one unstable aircraft, as a track file.

All flights are released from the same point flying north at 60 m with a
small random upset. The aircraft is statically unstable in pitch (a
divergence of 2 rad/s without control); two controllers fly it, each with a
spread of gains: controller A with less damping, controller B with more.
Below a critical gain a run diverges, pitches past 60 degrees, is lost and
falls ballistically to the ground, where its data ends; above it the run
recovers and flies on near trim. Made-up kinematics, nothing measured, for
the fleet scene's tests and demos (docs/TRACKS.md). Run from the repository
root:

    uv run python scripts/make_fleet.py OUT.npz [--n 60] [--seed 0]
    uv run python scripts/make_fleet.py OUT.csv          # the same as one CSV table

Channels: ``score`` (deviation from trim: 1 = 5 deg of pitch error or
5 deg/s of pitch rate, the larger; 9 once lost), ``lost`` (0 or 1),
``pitch_error`` (deg). Metadata: ``group`` (A or B), ``gain``, ``label``,
``outcome`` (recovered or lost), ``speed`` (trim airspeed, m/s).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

G = 9.80665
RATE_HZ = 50
SECONDS = 10.0
HEIGHT_M = 60.0
DIVERGENCE = 2.0  # rad/s, pitch instability without control
OMEGA = 3.0  # rad/s, the controller's design frequency
CONTROLLERS = {"A": 0.25, "B": 0.6}  # damping ratio of each controller
LOST_DEG = 60.0

WRITTEN = """\
what the file holds, per flight and sample (50 Hz, 10 s):
  north, east, up      position, m, from the release point
  roll, pitch, yaw     attitude, rad
  score                deviation from trim, lower is better: 0 is trim, 1 is 5 deg of
                       pitch error or 5 deg/s of pitch rate (the larger), 9 once lost
  lost                 0 flying, 1 lost (falling to the ground)
  pitch_error          deg (NPZ only)
per flight: group (controller A or B), gain, label, outcome (recovered or lost),
speed (trim airspeed, m/s)
"""


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Trailing mean over n samples (fewer at the start)."""
    c = np.cumsum(x)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    return out / np.minimum(np.arange(1, len(x) + 1), n)


def simulate(n: int = 60, seed: int = 0) -> dict[str, np.ndarray]:
    """The fleet as NPZ arrays: t (T,), channels (n, T), metadata (n,)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / RATE_HZ
    t = np.arange(round(SECONDS * RATE_HZ) + 1) * dt
    steps = len(t)
    groups = np.array(["A", "B"] * (n // 2) + ["A"] * (n % 2), dtype=object)
    gain = np.empty(n)
    for g in CONTROLLERS:
        m = groups == g
        gain[m] = np.linspace(0.2, 1.4, int(m.sum()))
    speed = rng.uniform(16.0, 20.0, n)
    out = {
        k: np.full((n, steps), np.nan)
        for k in ("north", "east", "up", "roll", "pitch", "yaw", "score", "lost", "pitch_error")
    }
    outcome = np.empty(n, dtype=object)
    for i in range(n):
        zeta = CONTROLLERS[groups[i]]
        k = gain[i]
        e = math.radians(rng.uniform(-12.0, 12.0))  # pitch error, rad
        q = math.radians(rng.uniform(-15.0, 15.0))
        phi = math.radians(rng.uniform(-8.0, 8.0))
        p = 0.0
        psi = math.radians(rng.uniform(-3.0, 3.0))
        pos = np.array([0.0, 0.0, HEIGHT_M])
        v = speed[i]
        lost = False
        vel = None
        for j in range(steps):
            score = max(abs(math.degrees(e)) / 5.0, abs(math.degrees(q)) / 5.0)
            out["north"][i, j], out["east"][i, j], out["up"][i, j] = pos
            out["roll"][i, j], out["pitch"][i, j], out["yaw"][i, j] = phi, e, psi
            out["score"][i, j] = 9.0 if lost else score
            out["lost"][i, j] = float(lost)
            out["pitch_error"][i, j] = math.degrees(e)
            if not lost:
                acc = (DIVERGENCE**2 - k * OMEGA**2) * e - 2 * zeta * OMEGA * k * q
                q += acc * dt
                e += q * dt
                p += (-4.0 * phi - 2.5 * p) * dt  # roll: lightly damped, stable
                phi += p * dt
                psi += G / v * math.tan(phi) * dt
                gamma = 0.8 * e
                pos = pos + v * dt * np.array(
                    [math.cos(gamma) * math.cos(psi), math.cos(gamma) * math.sin(psi),
                     math.sin(gamma)]
                )  # fmt: skip
                if abs(math.degrees(e)) > LOST_DEG:
                    lost = True
                    vel = v * np.array(
                        [
                            math.cos(gamma) * math.cos(psi),
                            math.cos(gamma) * math.sin(psi),
                            math.sin(gamma),
                        ]
                    )
            else:
                vel = vel - np.array([0.0, 0.0, G * dt])
                pos = pos + vel * dt
                e += q * dt  # tumbling on at the last pitch rate
                phi += p * dt
            if pos[2] < 0.0:
                break
        outcome[i] = "lost" if lost else "recovered"
    for i in range(n):
        ok = np.isfinite(out["score"][i])
        out["score"][i, ok] = np.maximum(_smooth(out["score"][i, ok], 25), out["lost"][i, ok] * 9)
    label = np.array([f"{g} k={k:.2f}" for g, k in zip(groups, gain, strict=True)], dtype=object)
    return {
        "t": t, **out,
        "flight": np.array([f"{g}{i:02d}" for i, g in enumerate(groups)]),
        "group": groups.astype(str), "gain": gain, "label": label.astype(str),
        "outcome": outcome.astype(str), "speed": speed,
    }  # fmt: skip


def write_csv(arrays: dict[str, np.ndarray], path: Path) -> None:
    """One row per sample, metadata repeated on every row of its flight."""
    t = arrays["t"]
    chans = ["north", "east", "up", "roll", "pitch", "yaw", "score", "lost"]
    meta = ["group", "gain", "label", "outcome", "speed"]
    lines = [",".join(["flight", "t", *chans, *meta])]
    for i, fid in enumerate(arrays["flight"]):
        ok = np.isfinite(arrays["north"][i])
        m = [str(arrays[k][i]) if arrays[k].dtype.kind in "OU" else f"{arrays[k][i]:.4f}"
             for k in meta]  # fmt: skip
        for j in np.flatnonzero(ok):
            vals = [f"{arrays[c][i, j]:.4f}" for c in chans]
            lines.append(",".join([str(fid), f"{t[j]:.3f}", *vals, *m]))
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=WRITTEN,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("out", type=Path, help="output .npz or .csv")
    ap.add_argument("--n", type=int, default=60, help="number of flights")
    ap.add_argument("--seed", type=int, default=0, help="random seed of the upsets and speeds")
    a = ap.parse_args()
    arrays = simulate(a.n, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.suffix.lower() == ".csv":
        write_csv(arrays, a.out)
    else:
        np.savez_compressed(a.out, **arrays)
    lost = int((arrays["outcome"] == "lost").sum())
    print(f"wrote {a.out}: {a.n} flights, {lost} lost, {a.n - lost} recovered")


if __name__ == "__main__":
    main()

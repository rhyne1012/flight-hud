"""Measure how fast a fleet scene renders against the number of aircraft.

Synthetic fleets (scripts/make_fleet.py) of 10, 50 and 200 flights placed on
a grid, rendered at 1920x1080 with 2x2 supersampling and the annotations,
with the built-in placeholder (548 triangles) and with a heavy model (the
placeholder subdivided four times: 140 288 triangles), drawn whole and
simplified to the fleet's default budget of 20 000 triangles, each with and
without ground shadows. Prints a table of milliseconds per frame (the mean
over 30 frames after 10 to warm up) and frames per second. Run from the
repository root on the machine to measure:

    uv run python scripts/bench_fleet.py [--counts 10,50,200] [--size 1920x1080]
"""

from __future__ import annotations

import argparse
import runpy
import tempfile
import time
from pathlib import Path

import numpy as np


def heavy_model(path: Path) -> int:
    import trimesh

    from flight_replay.scene.model import merged, placeholder_model

    part = merged(placeholder_model(2.0))
    mesh = trimesh.Trimesh(part.positions, part.indices, process=False)
    for _ in range(4):
        mesh = mesh.subdivide()
    mesh.export(path)
    return len(mesh.faces)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--counts", default="10,50,200")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--frames", type=int, default=30)
    a = ap.parse_args()
    from flight_replay.scene.fleet.config import load_fleet_scene

    make = runpy.run_path(str(Path(__file__).parent / "make_fleet.py"))
    tmp = Path(tempfile.mkdtemp(prefix="bench_fleet_"))
    tris = heavy_model(tmp / "heavy.ply")
    rows = []
    for n in (int(x) for x in a.counts.split(",")):
        np.savez(tmp / f"fleet{n}.npz", **make["simulate"](n, 1))
        for model, budget in (("placeholder", 20000), ("heavy", 200000), ("heavy", 20000)):
            for shadows in (False, True):
                data = {
                    "tracks": {"file": str(tmp / f"fleet{n}.npz"),
                               "layout": {"mode": "grid", "columns": 10}},
                    "output": {"size": a.size},
                    "environment": {"ground_style": "grid"},
                    "models": {"heavy": {"file": str(tmp / "heavy.ply"), "scale": 3.0},
                               "placeholder": {"scale": 3.0}},
                    "fleet": {"model": model, "triangles": budget, "shadows": shadows,
                              "color": {"by": "channel", "channel": "score", "range": [1, 3]},
                              "show": {"lost": "lost"}},
                    "annotations": {"title": {"text": "bench"},
                                    "counter": [{"label": "near trim", "channel": "score",
                                                 "below": 1.0}]},
                    "shot": [{"camera": "follow", "range": 120, "elevation": 25}],
                }  # fmt: skip
                s = load_fleet_scene(tmp / "bench.toml", data)
                r = s.renderer()
                times = np.linspace(1.0, 6.0, 10 + a.frames)
                for t in times[:10]:
                    r.render(float(t))
                t0 = time.perf_counter()
                for t in times[10:]:
                    r.render(float(t))
                ms = (time.perf_counter() - t0) / a.frames * 1000
                drawn = s.load_model().triangles
                rows.append((n, model, drawn, shadows, ms, r.draw_calls))
                print(
                    f"{n:4d} {model:12s} {drawn:7d} tri  shadows {'on ' if shadows else 'off'} "
                    f"{ms:7.1f} ms  {1000 / ms:6.1f} fps  ({r.draw_calls} bins)",
                    flush=True,
                )
    print(f"\nheavy model: {tris} triangles before simplification")


if __name__ == "__main__":
    main()

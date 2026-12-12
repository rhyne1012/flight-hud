"""Measure where the time of a scene clip goes, stage by stage.

By default the scene is the synthetic duel of scripts/make_duel_acmi.py with
a heavy model (the built-in placeholder subdivided to about 140 000
triangles, scaled 4 times), shots like a directed clip (side view, chase,
top view), ground shadows, scoring cones and the 2D overlay with dot
trails, 1920x1080 at 30 frames a second. ``--scene`` measures any scene
file instead.

It prints the start-up of one process (imports, scene, renderer, overlay
plan, first frame with its shader compilation), then the mean time of each
stage of a frame in one process (the frames are piped to the encoder from a
thread, as ``scene clip`` does), and with ``--jobs`` the wall time of whole
clips made by ``scene clip`` with that many processes, with the load
average at the time. Run from the repository root:

    uv run python scripts/bench_scene.py [--scene FILE] [--frames 150] [--jobs 1,2,4]
"""

from __future__ import annotations

import argparse
import os
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

T_START = time.perf_counter()

import numpy as np  # noqa: E402

HERE = Path(__file__).parent

SCENE = """\
input = "{acmi}"

[output]
size = "1920x1080"
fps = 30

[environment]
palette = "clear"

[models.heavy]
file = "{model}"
scale = 4.0

[aircraft_defaults]
model = "heavy"
trail = 6.0

[[aircraft]]
object = "101"
name = "A"
color = "#0072B2"

[[aircraft]]
object = "102"
name = "B"
color = "#D55E00"

[[shot]]
from = 0.0
camera = "fit"
bearing = 200
elevation = 25
margin = 0.25

[[shot]]
from = 4.6
camera = "chase"
target = "101"
range = 22
elevation = 15
bearing = -40
fov = 55

[[shot]]
from = 8.8
camera = "top"
margin = 0.3

[[shot]]
from = 10.3
camera = "chase"
target = "101"
range = 22
elevation = 15
bearing = -40
fov = 55

[overlay]

[overlay.title]
text = "Synthetic duel"
subtitle = "Benchmark scene"

[cone]
look = "rim"
"""


def synthetic_scene(folder: Path) -> Path:
    """The synthetic duel (ACMI, heavy model, scene file) in ``folder``."""
    import trimesh

    from flight_replay.scene.model import merged, placeholder_model

    folder.mkdir(parents=True, exist_ok=True)
    acmi = folder / "duel.acmi"
    if not acmi.exists():
        runpy.run_path(str(HERE / "make_duel_acmi.py"))["write"](acmi)
    model = folder / "heavy.ply"
    if not model.exists():
        part = merged(placeholder_model(2.0))
        mesh = trimesh.Trimesh(part.positions, part.indices, process=False)
        for _ in range(4):
            mesh = mesh.subdivide()
        mesh.export(model)
    scene = folder / "duel.toml"
    scene.write_text(SCENE.format(acmi=acmi.as_posix(), model=model.as_posix()))
    return scene


class Timer:
    """Seconds spent in named stages, summed."""

    def __init__(self) -> None:
        self.total: dict[str, float] = {}

    def wrap(self, obj, name: str, stage: str) -> None:
        """Count the time of ``obj.name(...)`` calls as ``stage``."""
        f = getattr(obj, name)

        def timed(*a, **k):
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                self.total[stage] = self.total.get(stage, 0.0) + time.perf_counter() - t0

        setattr(obj, name, timed)


def stages(scene_path: Path, frames: int) -> None:
    from flight_replay.scene.clip import FrameWriter, frame_times, render_frame_into
    from flight_replay.scene.config import load_scene
    from flight_replay.video.encode import Encoder

    t0 = time.perf_counter()
    scene = load_scene(scene_path)
    t1 = time.perf_counter()
    renderer = scene.renderer()
    t2 = time.perf_counter()
    overlay = scene.overlay(renderer)
    if overlay is not None:
        overlay.plan()
    t3 = time.perf_counter()
    w, h = renderer.size
    out = np.zeros((h, w, 4), np.uint8)
    times = frame_times(scene.start, scene.end, scene.fps, scene.speed)
    times = times[np.linspace(0, len(times) - 1, min(frames, len(times))).round().astype(int)]
    render_frame_into(renderer, float(times[0]), overlay, out)
    t4 = time.perf_counter()
    print(f"start-up (one process), s: imports {t0 - T_START:.2f}, scene {t1 - t0:.2f}, "
          f"renderer {t2 - t1:.2f}, overlay and plan {t3 - t2:.2f}, "
          f"first frame {t4 - t3:.2f}; total {t4 - T_START:.2f}")  # fmt: skip

    timer = Timer()
    timer.wrap(renderer, "_update", "3D: scene update (poses, camera, cones, shadows)")
    for k, update in enumerate(renderer.updaters):
        holder = type("U", (), {"f": staticmethod(update)})
        timer.wrap(holder, "f", "   of which cones")
        renderer.updaters[k] = holder.f
    timer.wrap(renderer._renderer, "render", "3D: draw calls (Python, pygfx)")
    timer.wrap(renderer._target, "read", "3D: wait for the GPU and copy the frame")
    if renderer._coverage is not None:
        timer.wrap(renderer._coverage._gfx, "render", "coverage: draw calls")
        timer.wrap(renderer._coverage._target, "read", "coverage: wait and copy")
    if overlay is not None:
        timer.wrap(overlay, "prepare", "overlay: prepare (placement, values)")
        timer.wrap(overlay, "paint", "overlay: paint")
        timer.wrap(overlay, "_trails", "   of which trails")
    with (
        tempfile.TemporaryDirectory() as tmp,
        Encoder(Path(tmp) / "bench.mp4", w, h, scene.fps, rgba=True, encoder="nvenc") as enc,
    ):
        timer.wrap(enc, "write", "encoder: pipe a frame (own thread)")
        writer = FrameWriter(enc, (h, w, 4))
        t0 = time.perf_counter()
        for t in times:
            writer.put(render_frame_into(renderer, float(t), overlay, writer.buffer()))
        writer.close()
        wall = time.perf_counter() - t0
    n = len(times)
    print(f"\nper frame, one process ({n} frames), ms:")
    for stage, s in timer.total.items():
        print(f"  {stage:52s} {1000 * s / n:6.2f}")
    print(f"  {'frame (wall)':52s} {1000 * wall / n:6.2f}")


def clips(scene_path: Path, jobs: list[int]) -> None:
    print("\nwhole clips with `scene clip` (wall time includes start-up):")
    with tempfile.TemporaryDirectory() as tmp:
        for j in jobs:
            t0 = time.perf_counter()
            subprocess.run(
                [sys.executable, "-m", "flight_replay", "scene", "clip", "--scene", str(scene_path),
                 "-o", str(Path(tmp) / f"clip{j}.mp4"), "--jobs", str(j)],
                check=True, capture_output=True,
            )  # fmt: skip
            wall = time.perf_counter() - t0
            print(f"  --jobs {j}: {wall:6.2f} s   (load average {os.getloadavg()[0]:.1f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", type=Path, help="scene file (default: the synthetic duel)")
    ap.add_argument("--frames", type=int, default=150, help="frames timed in one process")
    ap.add_argument("--jobs", default="", help="also time whole clips, e.g. 1,2,4")
    a = ap.parse_args()
    scene = a.scene or synthetic_scene(Path(tempfile.gettempdir()) / "flight-replay-bench-scene")
    print(f"scene {scene}; load average {os.getloadavg()[0]:.1f}, {os.cpu_count()} CPUs")
    stages(scene, a.frames)
    if a.jobs:
        clips(scene, [int(j) for j in a.jobs.split(",")])


if __name__ == "__main__":
    main()

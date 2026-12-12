"""Measure how the duel overlay's data blocks move, frame by frame.

For a scene file (with an [overlay]) and a frame rate it places the blocks
at every frame of the clip, as ``scene clip`` draws them, and reports per
block, in reference pixels of a frame 1080 lines high:

- the block's offset from its aircraft (the box's top-left corner minus
  the point its leader starts from; a block grows downwards when a row is
  added, so that corner stays put) at every frame (``--csv``);
- the largest change of that offset and of the box's screen position from
  one frame to the next, outside cuts and, separately, at cuts;
- moves per minute of video and the shortest dwell between two moves (a
  move: a stretch of frames in which the offset changes faster than
  ``MOVE_SPEED``, joined across gaps shorter than ``MOVE_JOIN_S``);
- the frames in which the block overlaps an aircraft, the other block, the
  range readout, the title or clock, or leaves the safe area;
- flips: the offset changing by at least ``FLIP_PX`` in one frame and by at
  least as much the opposite way within 3 frames (a block thrown to one side
  and back).

No GPU is needed: the aircraft are projected from their tracks as the
renderer's camera sees them. Run from the repository root:

    uv run python scripts/measure_blocks.py SCENE.toml [--fps 30] [--csv offsets.csv]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MOVE_SPEED = 45.0  # ref px per video second: faster than this, a block is moving
MOVE_JOIN_S = 0.2  # video seconds: two moves closer than this are one
FLIP_PX = 4.0  # ref px per frame at 30 fps (scaled with the frame rate)
FLIP_FRAMES = 3


@dataclass
class Frames:
    """What the overlay drew at each frame (ref px): per block its box and
    leader anchor, NaN where it is not drawn."""

    video: np.ndarray  # (F,) video seconds
    paces: np.ndarray  # (F,)
    cut: np.ndarray  # (F,) bool: a camera cut between this frame and the one before
    boxes: dict = field(default_factory=dict)  # block -> (F, 4)
    anchors: dict = field(default_factory=dict)  # block -> (F, 2)
    faults: dict = field(default_factory=dict)  # block -> {kind: (F,) bool}


def collect(ov, paces: np.ndarray, speed: float = 1.0) -> Frames:
    """Place the blocks of overlay ``ov`` at the frames ``paces``."""
    from flight_replay.scene.overlay.layer import scaled
    from flight_replay.scene.overlay.placement import outside, points_in, rect_overlap_area

    paces = np.asarray(paces, float)
    n = len(paces)
    cuts = np.asarray(ov.cuts, float)
    cut = np.zeros(n, bool)
    for k in range(1, n):
        cut[k] = bool(((cuts > paces[k - 1] + 1e-9) & (cuts <= paces[k] + 1e-9)).any())
    keys = list(range(len(ov.members)))
    fr = Frames((paces - paces[0]) / speed, paces, cut)
    kinds = ("aircraft", "other block", "readout", "title or clock", "safe area")
    for i in keys:
        fr.boxes[i] = np.full((n, 4), np.nan)
        fr.anchors[i] = np.full((n, 2), np.nan)
        fr.faults[i] = {kind: np.zeros(n, bool) for kind in kinds}
    ov.plan()
    for k, p in enumerate(paces):
        t = float(ov.tempo.flight(float(p)))
        view = ov.projector.view(float(p))
        on = [scaled(o, 1.0 / ov.u) for o in ov.projector.at(t, view)]
        labels, rbox = ov.placed(t, on, float(p))
        for i, (box, *_rest) in labels.items():
            b = np.array(box, float)
            fr.boxes[i][k] = b
            fr.anchors[i][k] = ov._anchor(on[i].xy)
            f = fr.faults[i]
            f["aircraft"][k] = any(a.visible and points_in(a.points, b[None])[0] > 0 for a in on)
            f["other block"][k] = any(
                rect_overlap_area(b, np.array(o[0])) > 0 for j, o in labels.items() if j != i
            )
            f["readout"][k] = rbox is not None and rect_overlap_area(b, np.array(rbox)) > 0
            f["title or clock"][k] = any(rect_overlap_area(b, np.array(r)) > 0 for r in ov.keepouts)
            f["safe area"][k] = outside(b, ov.safe) > 1e-6
    return fr


def _moves(speed: np.ndarray, video: np.ndarray, cut: np.ndarray) -> list[tuple[float, float]]:
    """Stretches (start, end video seconds) in which the offset moves faster
    than ``MOVE_SPEED`` (``speed``: per frame, NaN at a cut or with no block)."""
    fast = np.nan_to_num(speed) > MOVE_SPEED
    runs = []
    k = 0
    n = len(fast)
    while k < n:
        if not fast[k]:
            k += 1
            continue
        s = k
        while k < n and fast[k]:
            k += 1
        runs.append([video[s - 1] if s > 0 else video[s], video[k - 1]])
    joined: list[list[float]] = []
    for r in runs:
        if joined and r[0] - joined[-1][1] < MOVE_JOIN_S:
            joined[-1][1] = r[1]
        else:
            joined.append(r)
    return [(a, b) for a, b in joined]


def report(fr: Frames, fps: float) -> dict:
    """The numbers of ``collect``'s frames, per block."""
    out = {}
    minutes = max(fr.video[-1] - fr.video[0] + 1 / fps, 1e-9) / 60.0
    for i, boxes in fr.boxes.items():
        corner = boxes[:, :2]
        offset = corner - fr.anchors[i]
        d_off = np.full(len(offset), np.nan)
        d_pos = np.full(len(offset), np.nan)
        d_off[1:] = np.hypot(*(offset[1:] - offset[:-1]).T)
        d_pos[1:] = np.hypot(*(corner[1:] - corner[:-1]).T)
        steady = ~fr.cut
        cut = fr.cut

        def worst(d, sel):
            v = d[sel]
            v = v[np.isfinite(v)]
            return float(v.max()) if len(v) else 0.0

        def at(d, sel):
            v = np.where(sel & np.isfinite(d), d, -1.0)
            k = int(np.argmax(v))
            return float(fr.video[k]) if v[k] >= 0 else None

        speed = np.where(steady, d_off * fps, np.nan)
        moves = _moves(speed, fr.video, fr.cut)
        dwells = [b[0] - a[1] for a, b in itertools.pairwise(moves)]
        # flips: a large change one way, then as large the other way within 3 frames
        step = np.full((len(offset), 2), np.nan)
        step[1:] = offset[1:] - offset[:-1]
        step[cut] = np.nan
        flip_px = FLIP_PX * 30.0 / fps
        flips = []
        for k in range(1, len(step)):
            a = step[k]
            if not (np.isfinite(a).all() and np.hypot(*a) >= flip_px):
                continue
            for j in range(k + 1, min(k + FLIP_FRAMES + 1, len(step))):
                if cut[j]:
                    break  # the next shot's moves are its own
                b = step[j]
                if np.isfinite(b).all() and np.hypot(*b) >= flip_px and a @ b < 0:
                    flips.append(round(float(fr.video[k]), 3))
                    break
        out[i] = {
            "frames": int(np.isfinite(offset[:, 0]).sum()),
            "max_offset_step": worst(d_off, steady),
            "max_offset_step_at": at(d_off, steady),
            "max_position_step": worst(d_pos, steady),
            "max_offset_step_at_cut": worst(d_off, cut),
            "max_position_step_at_cut": worst(d_pos, cut),
            "moves": len(moves),
            "moves_per_minute": len(moves) / minutes,
            "shortest_dwell": min(dwells) if dwells else None,
            "move_times": [(round(a, 2), round(b, 2)) for a, b in moves],
            "overlap": {k: int(v.sum()) for k, v in fr.faults[i].items()},
            "flips": flips,
        }
    return out


def offsets_csv(fr: Frames, path: Path) -> None:
    rows = ["video_s,pace,cut," + ",".join(f"dx{i},dy{i}" for i in fr.boxes)]
    for k in range(len(fr.video)):
        cells = [f"{fr.video[k]:.4f}", f"{fr.paces[k]:.4f}", str(int(fr.cut[k]))]
        for i, boxes in fr.boxes.items():
            d = boxes[k, :2] - fr.anchors[i][k]
            cells += ["" if not math.isfinite(v) else f"{v:.2f}" for v in d]
        rows.append(",".join(cells))
    path.write_text("\n".join(rows) + "\n")


def text(rep: dict, names: list[str]) -> str:
    lines = []
    for i, r in rep.items():
        ov = ", ".join(f"{k} {v}" for k, v in r["overlap"].items())
        dwell = "-" if r["shortest_dwell"] is None else f"{r['shortest_dwell']:.2f} s"
        lines += [
            f"block {names[i]} ({r['frames']} frames)",
            f"  largest step outside cuts: offset {r['max_offset_step']:.1f} px "
            f"(at {r['max_offset_step_at']} s), position {r['max_position_step']:.1f} px",
            f"  largest step at cuts:      offset {r['max_offset_step_at_cut']:.1f} px, "
            f"position {r['max_position_step_at_cut']:.1f} px",
            f"  moves {r['moves']} ({r['moves_per_minute']:.1f} a minute), shortest dwell {dwell}",
            f"  overlap frames: {ov}",
            f"  flips {len(r['flips'])}: {r['flips']}",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from flight_replay.scene.config import Overrides, load_scene

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scene", type=Path, help="scene file (TOML) with an [overlay]")
    ap.add_argument("--fps", type=float, default=None, help="frame rate (default: the scene's)")
    ap.add_argument("--csv", type=Path, default=None, help="write each block's offset per frame")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    scene = load_scene(args.scene, Overrides(fps=args.fps))
    ov = scene.overlay(None)
    if ov is None:
        ap.error("the scene has no [overlay]")
    fr = collect(ov, scene.frame_times(), scene.speed)
    rep = report(fr, scene.fps)
    if args.csv:
        offsets_csv(fr, args.csv)
    names = [m.callsign for m in ov.members]
    if args.json:
        print(json.dumps({names[i]: r for i, r in rep.items()}, indent=1))
    else:
        cuts = np.nonzero(fr.cut)[0].tolist()
        print(f"{args.scene}: {len(fr.video)} frames at {scene.fps:g} fps, "
              f"{fr.video[-1]:.2f} s of video, cuts at frames {cuts}")  # fmt: skip
        print(text(rep, names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

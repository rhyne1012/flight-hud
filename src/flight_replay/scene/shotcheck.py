"""Warnings about the shots of a scene: what `flight-replay scene check` adds
after the file has been checked. Geometry only, no GPU.

Three kinds, all warnings (the scene still renders):

- **Fast blends.** A blend moves the camera from one shot's view to the
  next one's. How fast it does so is measured with the flight time held
  still (both shots' views at one time, only the blend's share moving), so
  it is the motion the blend adds, not the aircraft's own. Two numbers, per
  second of video: how fast the eye moves, in viewing distances (eye to the
  point looked at) per second, and how fast the view turns, degrees per
  second. Both shrink in proportion to the blend's length, so the length
  that brings them under the limits is the current one times the larger
  ratio.
- **Changes at the decisive moments.** A cut inside a scoring interval, a
  blend that overlaps one, or a change within half a second of the win.
- **Slow motion in a blend.** A blend counted in flight seconds that runs
  through a ``[[tempo]]`` range or a ``[[hold]]`` changes its pace on the
  way (it slows with the flight, stops in a hold).
- **Lost aircraft.** In every shot each aircraft the shot frames (the one
  it looks at, or the group it keeps in frame; during a blend those the
  blend keeps in view) is checked every ``SAMPLE_S`` seconds: its position
  outside the picture, or its drawn size under a few pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from flight_replay.scene.camera import Director, Tracks, View, _orientation

EYE_RATE_LIMIT = 1.0  # viewing distances per second of video
TURN_RATE_LIMIT = 45.0  # degrees per second of video
MIN_SIZE_PX = 4.0  # drawn size (diameter of the model's bounding sphere), pixels
SAMPLE_S = 0.05  # flight seconds between the checks of a shot
BLEND_SAMPLES = 60
DS = 1e-3  # step of the blend's share for its rate


@dataclass(frozen=True)
class BlendRate:
    """The fastest a blend moves the camera, per second of video."""

    shot: int  # index of the shot blended into
    start: float  # flight seconds
    length: float  # seconds of the blend's own clock (flight, or video with blend_clock)
    eye: float  # viewing distances per second
    eye_ms: float  # metres per second, at the same moment
    eye_at: float
    turn: float  # degrees per second
    turn_at: float
    suggest: float  # blend length, in its own clock, that brings both under the limits

    @property
    def fast(self) -> bool:
        return self.suggest > self.length + 1e-9


@dataclass(frozen=True)
class Lost:
    """An aircraft a shot frames, out of the picture or too small."""

    shot: int
    key: str
    kind: str  # "out of frame" or "smaller than N px"
    start: float
    end: float


def _angle(a: View, b: View) -> float:
    """Rotation between two camera orientations, degrees."""
    m = _orientation(a).T @ _orientation(b)
    return math.degrees(math.acos(float(np.clip((np.trace(m) - 1) / 2, -1.0, 1.0))))


def blend_rates(
    director: Director,
    tracks: Tracks,
    speed: float = 1.0,
    eye_limit: float = EYE_RATE_LIMIT,
    turn_limit: float = TURN_RATE_LIMIT,
) -> list[BlendRate]:
    """The peak rates of every blend; ``speed`` is flight seconds per video
    second. With slow motion (``director.tempo``) a blend counted in flight
    seconds moves the camera more slowly where the flight is slowed; one
    counted in video seconds (``blend_clock``) keeps its pace."""
    out = []
    tm = director.tempo
    for i, shot in enumerate(director.shots):
        if i == 0 or shot.blend <= 0:
            continue
        L = shot.blend
        video = shot.clock == "video"
        p0 = tm.pace(shot.start, "left")
        eye, eye_ms, eye_at, turn, turn_at = 0.0, 0.0, shot.start, 0.0, shot.start
        for s in np.linspace(0.0, 1.0 - DS, BLEND_SAMPLES):
            if video:
                p = p0 + s * L * speed
                t = float(tm.flight(p))
                per_s = 1.0 / (DS * L)  # share step -> per video second
            else:
                t = shot.start + s * L
                p = tm.pace(t)
                per_s = speed * tm.base_rate(t) / (DS * L)
            v0 = director.blend_view(i, t, float(s), tracks, p)
            v1 = director.blend_view(i, t, float(s) + DS, tracks, p)
            moved = float(np.linalg.norm(v1.eye - v0.eye))
            dist = max(float(np.linalg.norm(v0.target - v0.eye)), 1e-6)
            if moved / dist * per_s > eye:
                eye, eye_ms, eye_at = moved / dist * per_s, moved * per_s, t
            if _angle(v0, v1) * per_s > turn:
                turn, turn_at = _angle(v0, v1) * per_s, t
        ratio = max(eye / eye_limit, turn / turn_limit)
        suggest = math.ceil(L * ratio * 10 - 1e-9) / 10 if ratio > 1 else L
        out.append(BlendRate(i, shot.start, L, eye, eye_ms, eye_at, turn, turn_at, suggest))
    return out


def _runs(flags: np.ndarray, times: np.ndarray, step: float) -> list[tuple[float, float]]:
    out = []
    k = 0
    while k < len(flags):
        if not flags[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(flags) and flags[j + 1]:
            j += 1
        out.append((float(times[k]), float(times[j]) + step))
        k = j + 1
    return out


def lost_aircraft(
    director: Director,
    tracks: Tracks,
    size: tuple[int, int],
    start: float,
    end: float,
    min_px: float = MIN_SIZE_PX,
    step: float = SAMPLE_S,
) -> list[Lost]:
    """Every stretch of the clip ``start`` to ``end`` in which an aircraft
    that the active shot frames is out of the picture or smaller than
    ``min_px``. During a blend, the aircraft a keeping blend keeps fully in
    view are checked (``Director.kept``), whether the blend keeps them or
    not."""
    w, h = size
    times = np.arange(start, end, step)
    keys = tracks.keys
    n = len(keys)
    out_f = np.zeros((len(times), n), bool)
    small = np.zeros((len(times), n), bool)
    shot_at = np.zeros(len(times), int)
    for k, t in enumerate(times):
        t = float(t)
        i = director.active(t)
        shot_at[k] = i
        share = director.blending(t)
        if share is None:
            idx = director.shots[i].camera.framed(tracks)
        else:
            idx, weight = director.kept(i, share, tracks)
            idx = [j for j, wt in zip(idx, weight, strict=True) if wt >= 1.0]
        view = director.view(t, tracks)
        points = tracks.positions(idx, np.array([t]))[:, 0]
        f = view.basis()[0]
        depth = (points - view.eye) @ f
        xy, _ = view.project(points, w / h)
        tan = math.tan(math.radians(view.fov) / 2)
        for j, a in enumerate(idx):
            if not np.isfinite(points[j]).all():
                continue
            if depth[j] <= 0 or abs(xy[j, 0]) > 1 or abs(xy[j, 1]) > 1:
                out_f[k, a] = True
            elif tracks.radius[a] * h / (depth[j] * tan) < min_px:
                small[k, a] = True
    found = []
    for i in range(len(director.shots)):
        mine = shot_at == i
        for a in range(n):
            for kind, flags in (("out of frame", out_f), (f"smaller than {min_px:g} px", small)):
                for t0, t1 in _runs(flags[:, a] & mine, times, step):
                    found.append(Lost(i, keys[a], kind, t0, min(t1, end)))
    return sorted(found, key=lambda x: (x.start, x.shot, x.key))


def changes_in_scoring(director: Director, ev: dict) -> list[str]:
    """Shot changes that fall in a scoring interval or on the win, from the
    facts of ``scene.events.fight_events``: a cut inside an interval, or a
    blend that overlaps one. The viewer loses the picture just when the
    duel is decided."""
    d = ev.get("duel")
    if not d:
        return []
    names = {a["key"]: a["name"] for a in ev["aircraft"]}

    def who(k: str) -> str:
        return f"{k} ({names[k]})" if names.get(k, k) != k else k

    lines = []
    for i, shot in enumerate(director.shots):
        if i == 0:
            continue
        a, b = shot.start, director.blend_end(i)
        kind = f"blend {a:.2f}-{b:.2f} s" if shot.blend > 0 else f"cut at {a:.2f} s"
        what = f"shot {i + 1} ({shot.camera.name}): {kind}"
        for sc in d["scoring"]:
            if (shot.blend > 0 and sc["start"] < b and sc["end"] > a) or (
                shot.blend <= 0 and sc["start"] < a < sc["end"]
            ):
                lines.append(
                    f"{what} during the scoring of {who(sc['aircraft'])}, "
                    f"{sc['start']:.2f}-{sc['end']:.2f} s"
                )
        w = d.get("winner")
        if w and _video_gap(director, a, b, w["t"]) <= WIN_MARGIN_S:
            lines.append(f"{what} at the win of {who(w['aircraft'])}, {w['t']:.2f} s")
    return lines


WIN_MARGIN_S = 0.5  # video seconds: a shot change this close to the win hides it


def _video_gap(director: Director, a: float, b: float, t: float) -> float:
    """Video seconds between flight time ``t`` and a shot change from ``a`` to
    ``b`` (flight times), with the slow motion and holds between them: the
    win frozen by a hold stays on screen for the hold. 0 when ``t`` lies in
    the change."""
    tm = director.tempo
    if t > b:
        return (tm.pace(t, "left") - tm.pace(b, "right")) / tm.speed
    if t < a:
        return (tm.pace(a, "left") - tm.pace(t, "left")) / tm.speed
    return 0.0


def tempo_in_blends(director: Director) -> list[str]:
    """Blends counted in flight seconds that run through slow motion or a
    hold: the camera's move slows with the flight, or stops in mid-blend."""
    tm = director.tempo
    lines = []
    for i, shot in enumerate(director.shots):
        if i == 0 or shot.blend <= 0 or shot.clock == "video":
            continue
        a, b = shot.start, shot.start + shot.blend
        what = f"shot {i + 1} ({shot.camera.name}): blend {a:.2f}-{b:.2f} s"
        for tp in tm.tempos:
            lo, hi = tp.start - tp.ease, tp.end + tp.ease
            if lo < b and hi > a:
                lines.append(
                    f"{what} runs through the tempo {tp.start:g}-{tp.end:g} s (with its eases "
                    f"{lo:.2f}-{hi:.2f} s): its pace changes on the way; move it, or set "
                    'blend_clock = "video" to keep its pace'
                )
        for h in tm.holds:
            if a < h.at < b:
                lines.append(
                    f"{what} contains the hold at {h.at:g} s: the camera stops in mid-blend; "
                    'move it, or set blend_clock = "video" to let it run on through the hold'
                )
    return lines


def describe(
    director: Director,
    rates: list[BlendRate],
    lost: list[Lost],
    names: dict[str, str] | None = None,
    shot_end=None,
    eye_limit: float = EYE_RATE_LIMIT,
    turn_limit: float = TURN_RATE_LIMIT,
) -> list[str]:
    """The warnings as lines of text."""
    names = names or {}
    lines = []

    def shot_name(i: int) -> str:
        return f"shot {i + 1} ({director.shots[i].camera.name})"

    for r in rates:
        if not r.fast:
            continue
        # the blend's own clock: flight seconds, or video seconds (blend_clock)
        video = director.shots[r.shot].clock == "video"
        unit = "s of video" if video else "s"
        line = (
            f"blend into {shot_name(r.shot)}, {r.start:.2f}-{director.blend_end(r.shot):.2f} s "
            f"({r.length:g} {unit}): eye up to {r.eye:.1f} view distances/s ({r.eye_ms:.0f} m/s) "
            f"at {r.eye_at:.2f} s, view turns up to {r.turn:.0f} deg/s at {r.turn_at:.2f} s "
            f"(comfortable: {eye_limit:g} /s, {turn_limit:g} deg/s); a blend of about "
            f"{r.suggest:.1f} {unit} stays under both"
        )
        if shot_end is not None:
            end = shot_end(r.shot)
            room = end - r.start
            if video:
                tm = director.tempo
                room = (tm.pace(end, "left") - tm.pace(r.start, "left")) / tm.speed
            if r.suggest > room + 1e-9:
                line += (
                    f", longer than the shot ({room:.2f} {unit}): start it "
                    "earlier or choose views closer to each other"
                )
        lines.append(line)
    for x in lost:
        who = names.get(x.key, x.key)
        lines.append(f"{shot_name(x.shot)}: {x.key} ({who}) {x.kind} {x.start:.2f}-{x.end:.2f} s")
    return lines

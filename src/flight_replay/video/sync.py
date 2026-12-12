"""Time alignment of footage and log, from the picture and the log alone.

1. ``scan``: find the horizon in frames of the footage (its analysis copy).
2. ``align``: the bank of the horizon in the picture follows the logged
   attitude. A cross-correlation over every possible offset finds where the
   two agree; a robust fit then refines the offset and a clock drift.

    log time = offset + footage time * (1 + drift_ppm * 1e-6)

Footage time is the time in the files played back to back (see ``Footage``).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import multiprocessing as mp
import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np

from flight_replay.cache import cache_root
from flight_replay.hud.projection import Camera
from flight_replay.timeline import FlightData
from flight_replay.video.fit import robust_lsq
from flight_replay.video.horizon import HorizonFinder
from flight_replay.video.probe import Footage

DEG = math.pi / 180
SCAN_VERSION = 1  # bump when scan results change meaning
MIN_OVERLAP = 30.0  # seconds of footage and log that must overlap
HUBER = 3 * DEG  # residuals beyond this count linearly in the fine fit
WINDOW = 60.0  # seconds, for the per-window offset check
MARGIN = 0.5  # seconds of log needed on each side of a frame used in the fine fit


class SyncError(RuntimeError):
    """The footage could not be aligned with the log; the message says why."""


# --- scanning ------------------------------------------------------------------


@dataclass(frozen=True)
class Track:
    """Horizon found in frames: footage times, "up" in camera axes, scores."""

    t: np.ndarray
    up: np.ndarray
    score: np.ndarray

    @property
    def roll(self) -> np.ndarray:
        return np.arctan2(-self.up[:, 0], -self.up[:, 1])

    @property
    def pitch(self) -> np.ndarray:
        return np.arcsin(np.clip(self.up[:, 2], -1, 1))

    def good(self) -> np.ndarray:
        """Frames where a clear horizon was found."""
        s = self.score
        pos = s[s > 0]
        return s > (0.3 * np.median(pos) if len(pos) else 1.0)


@contextlib.contextmanager
def single_threaded():
    """Worker processes inherit this: one maths thread each, no oversubscription."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    old = {n: os.environ.get(n) for n in names}
    os.environ.update({n: "1" for n in names})
    try:
        yield
    finally:
        for n, v in old.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v


def _scan_chunk(args) -> list[tuple[float, np.ndarray, float]]:
    from flight_replay.video.decode import footage_frames

    paths, camera, valid, t0, t1, step = args
    footage = Footage(paths)
    finder = HorizonFinder(camera, valid)
    out = []
    for t, frame in footage_frames(footage, start=t0, end=t1, step=step):
        h = finder.find(frame)
        out.append((t, h.up, h.score))
    return out


def _scan_key(proxy: Footage, camera: Camera, valid: np.ndarray | None, step: int) -> Path:
    h = hashlib.sha256()
    for p in proxy.parts:
        h.update(str(p.path.resolve()).encode())
    h.update(repr(camera).encode())
    h.update(b"none" if valid is None else np.packbits(valid).tobytes())
    h.update(f"{step}|{SCAN_VERSION}".encode())
    return cache_root() / "horizon" / f"{h.hexdigest()[:20]}.npz"


def scan(
    proxy: Footage,
    camera: Camera,
    valid: np.ndarray | None = None,
    step: int = 5,
    jobs: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> Track:
    """Horizon in every ``step``-th frame of the analysis copy (cached)."""
    camera = camera.scaled(*proxy.size)
    path = _scan_key(proxy, camera, valid, step)
    if path.exists():
        d = np.load(path)
        return Track(d["t"], d["up"], d["score"])
    # Chunks start on frames that are multiples of the step.
    n_frames = proxy.frames
    n_chunks = max(1, jobs * 4)
    edges = np.linspace(0, n_frames, n_chunks + 1)
    edges = np.round(edges / step) * step / proxy.fps
    edges[-1] = proxy.duration
    paths = [str(p.path) for p in proxy.parts]
    work = [(paths, camera, valid, float(a), float(b), step) for a, b in pairwise(edges)]
    work = [w for w in work if w[4] > w[3]]
    rows: list = []
    if jobs <= 1:
        for i, w in enumerate(work, 1):
            rows += _scan_chunk(w)
            if progress:
                progress(i, len(work))
    else:
        with single_threaded(), mp.get_context("spawn").Pool(jobs) as pool:
            for i, part in enumerate(pool.imap(_scan_chunk, work), 1):
                rows += part
                if progress:
                    progress(i, len(work))
    rows.sort(key=lambda r: r[0])
    t = np.array([r[0] for r in rows])
    up = np.array([r[1] for r in rows]).reshape(-1, 3)
    score = np.array([r[2] for r in rows])
    from flight_replay.outputs import write_atomic

    buf = io.BytesIO()
    np.savez(buf, t=t, up=up, score=score)
    with contextlib.suppress(OSError):  # a cache that cannot be written only costs time
        write_atomic(path, buf.getvalue())  # whole or not at all: workers may scan alike
    return Track(t, up, score)


# --- what the log says the picture shows ---------------------------------------


class Expected:
    """The horizon the log predicts for a camera, at any log time.

    The attitude is read as the HUD reads it (the timeline's interpolation),
    so a gap in the log is a gap here too.
    """

    def __init__(self, flight: FlightData, camera: Camera) -> None:
        if not flight.has("attitude.q"):
            raise SyncError("the log has no attitude; footage cannot be aligned with it")
        s = flight["attitude.q"]
        self.t0, self.t1 = float(s.t[0]), float(s.t[-1])
        self._flight, self._camera = flight, camera

    def at(self, t: np.ndarray) -> np.ndarray:
        """Unit "up" in camera axes at log times ``t``; NaN where the log has no attitude."""
        t = np.asarray(t, dtype=np.float64)
        q = self._flight.sample_many(t.ravel(), ["attitude.q"])["attitude.q"]
        w, x, y, z = q.T
        # Earth "up" in body axes: minus the last row of the body-to-earth matrix.
        up_body = -np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
        return self._camera.body_to_optical(up_body).reshape(*t.shape, 3)


def _roll_pitch(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.arctan2(-up[..., 0], -up[..., 1]), np.arcsin(np.clip(up[..., 2], -1, 1))


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


# --- alignment -------------------------------------------------------------------


@dataclass
class Sync:
    offset: float  # log time at footage time 0, seconds
    drift_ppm: float = 0.0
    correlation: float = math.nan  # of image and log bank at the offset found
    runner_up: float = math.nan  # best correlation more than 2 s away from it
    rms_deg: float = math.nan  # agreement after the fit (frames within 3x the Huber scale)
    samples: int = 0
    windows: list[tuple[float, float, float]] = field(default_factory=list)  # t0, t1, offset
    files: list[str] = field(default_factory=list)  # footage file names, in order
    manual: bool = False  # the offset was set by a person

    def log_time(self, t: np.ndarray | float) -> np.ndarray | float:
        return self.offset + np.asarray(t) * (1 + self.drift_ppm * 1e-6)

    def footage_time(self, t: np.ndarray | float) -> np.ndarray | float:
        return (np.asarray(t) - self.offset) / (1 + self.drift_ppm * 1e-6)


def _ncc_all_offsets(
    a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray, min_n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted normalised cross-correlation of footage features ``a`` (n, k)
    against log features ``b`` (m, k) for every shift: log index = footage
    index + shift. Returns (shifts, correlations).

    The weighted sums over each overlap are cross-correlations, so every
    shift is done at once with FFTs (the time grows as n log n, not n^2).
    """
    n, m = len(a), len(b)
    shifts = np.arange(-(n - min_n), m - min_n + 1)
    size = 1 << (n + m).bit_length()  # no wrap-around

    def xcorr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """sum_i x[i] y[i + s] for each shift s (columns summed separately)."""
        fx, fy = np.fft.rfft(x, size, axis=0), np.fft.rfft(y, size, axis=0)
        return np.fft.irfft(np.conj(fx) * fy, size, axis=0)[shifts % size]

    wa2, wb2 = wa[:, None], wb[:, None]
    sw = xcorr(wa, wb)
    sx, sy = xcorr(wa2 * a, wb2), xcorr(wa2, wb2 * b)
    sxx, syy = xcorr(wa2 * a * a, wb2), xcorr(wa2, wb2 * b * b)
    sxy = xcorr(wa2 * a, wb2 * b)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = (sxy - sx * sy / sw[:, None]).sum(1)
        vx = (sxx - sx * sx / sw[:, None]).sum(1)
        vy = (syy - sy * sy / sw[:, None]).sum(1)
        out = cov / np.sqrt(vx * vy)
    tiny = 1e-9 * np.maximum(sw, 1.0)  # FFT rounding: a variance of 0 is not exactly 0
    out[(sw < min_n - 1e-6) | (vx <= tiny) | (vy <= tiny)] = np.nan
    return shifts, out


def align(
    track: Track,
    flight: FlightData,
    camera: Camera | None = None,
    use_pitch: bool | None = None,
) -> Sync:
    """Find the offset (and drift) between footage and log.

    Without a calibrated ``camera`` only the bank of the horizon is used (it
    hardly depends on the lens); with one, the horizon's height too.
    """
    cam = camera or Camera(640, 360)
    use_pitch = camera is not None if use_pitch is None else use_pitch
    expected = Expected(flight, cam)
    good = track.good()
    if good.sum() < 50:
        raise SyncError("the horizon was found in fewer than 50 frames; is it in view?")
    t_img = track.t
    roll_img, pitch_img = track.roll, track.pitch

    # Coarse: correlate on a uniform grid over every offset.
    dt = float(np.median(np.diff(t_img)))
    log_grid = np.arange(expected.t0, expected.t1, dt)
    roll_log, _ = _roll_pitch(expected.at(log_grid))
    w_log = np.isfinite(roll_log).astype(float)  # no weight in a gap of the log
    roll_log = np.where(np.isfinite(roll_log), roll_log, 0.0)
    feat_log = np.stack([np.sin(roll_log), np.cos(roll_log)], -1)
    feat_img = np.stack([np.sin(roll_img), np.cos(roll_img)], -1)
    idx = np.round((t_img - t_img[0]) / dt).astype(int)
    a = np.zeros((idx[-1] + 1, 2))
    wa = np.zeros(idx[-1] + 1)
    a[idx], wa[idx] = feat_img, good.astype(float)
    min_n = int(min(MIN_OVERLAP / dt, 0.5 * min(len(a), len(log_grid))))
    shifts, corr = _ncc_all_offsets(a, wa, feat_log, w_log, min_n)
    if np.all(np.isnan(corr)):
        raise SyncError("footage and log do not overlap by 30 s at any offset")
    k = int(np.nanargmax(corr))
    offset0 = float(log_grid[0] + shifts[k] * dt - t_img[0])
    far = np.abs(shifts - shifts[k]) * dt > 2.0
    runner_up = float(np.nanmax(np.where(far, corr, np.nan))) if far.any() else math.nan

    # Fine: robust fit of offset, drift and constant biases. The frames are
    # chosen once: those with log attitude within MARGIN around them at the
    # coarse offset, so moving the offset cannot drop frames from the fit.
    sel = good.copy()
    for d in np.linspace(-MARGIN, MARGIN, 11):
        sel &= np.isfinite(expected.at(offset0 + t_img + d)).all(-1)
    if sel.sum() < 50:
        raise SyncError("fewer than 50 frames with a clear horizon fall inside the log")

    def residuals(p: np.ndarray) -> np.ndarray:
        up = expected.at(p[0] + t_img[sel] * (1 + p[1] * 1e-6))
        r_log, p_log = _roll_pitch(up)
        r = [_wrap(roll_img[sel] - r_log - p[2])]
        if use_pitch:
            r.append(pitch_img[sel] - p_log - p[3])
        res = np.concatenate(r)
        return np.where(np.isfinite(res), res, 0.0)  # only past MARGIN, not in practice

    x0 = np.array([offset0, 0.0, 0.0, 0.0])
    steps = np.array([1e-3, 1.0, 1e-3, 1e-3])
    x, res = robust_lsq(residuals, x0, HUBER, steps)
    inl = np.abs(res) < 3 * HUBER
    rms = float(np.degrees(np.sqrt(np.mean(res[inl] ** 2)))) if inl.any() else math.nan

    # Check: the offset in each window with the drift held.
    windows = []
    for w0 in np.arange(t_img[0], t_img[-1], WINDOW):
        m = sel & (t_img >= w0) & (t_img < w0 + WINDOW)
        if m.sum() < 20:
            continue

        def res_w(p: np.ndarray, m=m) -> np.ndarray:
            up = expected.at(p[0] + t_img[m] * (1 + x[1] * 1e-6))
            r_log, p_log = _roll_pitch(up)
            r = [_wrap(roll_img[m] - r_log - x[2])]
            if use_pitch:
                r.append(pitch_img[m] - p_log - x[3])
            res = np.concatenate(r)
            return np.where(np.isfinite(res), res, 0.0)

        xw, _ = robust_lsq(res_w, x[:1], HUBER, np.array([1e-3]))
        windows.append((float(w0), float(min(w0 + WINDOW, t_img[-1])), float(xw[0])))
    return Sync(
        offset=float(x[0]),
        drift_ppm=float(x[1]),
        correlation=float(corr[k]),
        runner_up=runner_up,
        rms_deg=rms,
        samples=int(sel.sum()),
        windows=windows,
    )


# --- sync files -------------------------------------------------------------------


def save_sync(sync: Sync, path: str | Path, log: str = "") -> None:
    lines = [
        f"# Written by flight-replay hud sync on {date.today().isoformat()}.",
        "# log time = offset + footage time * (1 + drift_ppm * 1e-6); footage time runs",
        "# through the files below played back to back. To override, add",
        "# manual_offset = <seconds> (it replaces offset).",
        f"offset = {sync.offset:.4f}",
        f"drift_ppm = {sync.drift_ppm:.1f}",
        f"files = [{', '.join(repr(f) for f in sync.files)}]".replace("'", '"'),
        "",
        "[fit]",
        f'log = "{log}"',
        f"correlation = {sync.correlation:.4f}",
        f"runner_up = {sync.runner_up:.4f}",
        f"rms_deg = {sync.rms_deg:.2f}",
        f"samples = {sync.samples}",
        "windows = [",
        *(f"  [{a:.1f}, {b:.1f}, {o:.4f}]," for a, b, o in sync.windows),
        "]",
    ]
    from flight_replay.outputs import write_atomic

    write_atomic(path, ("\n".join(lines) + "\n").encode())  # beside it, then moved into place


def load_sync(path: str | Path) -> Sync:
    try:
        d = tomllib.loads(Path(path).read_text())
    except FileNotFoundError:
        raise SyncError(f"sync file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise SyncError(f"{path}: {e}") from None
    if "offset" not in d and "manual_offset" not in d:
        raise SyncError(f"{path} has no offset")
    fit = d.get("fit", {})
    manual = "manual_offset" in d
    return Sync(
        offset=float(d["manual_offset"] if manual else d["offset"]),
        drift_ppm=float(d.get("drift_ppm", 0.0)),
        correlation=float(fit.get("correlation", math.nan)),
        runner_up=float(fit.get("runner_up", math.nan)),
        rms_deg=float(fit.get("rms_deg", math.nan)),
        samples=int(fit.get("samples", 0)),
        windows=[tuple(w) for w in fit.get("windows", [])],
        files=list(d.get("files", [])),
        manual=manual,
    )

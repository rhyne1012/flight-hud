"""Camera calibration from footage and log: lens, mounting and a mask.

The log says where the horizon is relative to the aircraft; the picture
shows where it is in the image. Fitting one to the other gives the lens
(field of view, distortion, principal point) and the camera's mounting
angles. Nothing but the picture and the log is used.

Steps (``calibrate``):

1. With a guessed lens, find the horizon in the footage and align footage
   and log by its bank (see ``sync``); bank hardly depends on the lens.
2. Mask: the black border around a fisheye image, and the parts of the
   aircraft in view (their colour does not follow which side of the horizon
   they are on, unlike the outside world's).
3. Fit the camera so the horizon the log predicts best splits each of a few
   hundred frames into sky and ground.
4. Find the horizon again with the fitted camera and mask, and align again,
   now with the horizon's height as well as its bank.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import skia

from flight_replay.hud.layout import CameraConfig
from flight_replay.hud.projection import Camera
from flight_replay.timeline import FlightData
from flight_replay.video.decode import footage_frames
from flight_replay.video.fit import nelder_mead
from flight_replay.video.probe import Footage
from flight_replay.video.proxy import proxy_footage
from flight_replay.video.sync import Expected, Sync, SyncError, Track, align, scan

DEG = math.pi / 180
BORDER_BRIGHTNESS = 0.25  # pixels never brighter than this see nothing (fisheye border)
FIT_FRAMES = 300
FIT_PIXELS = (4000, 16000)  # pixels used per frame: first search, then refinement
SOFT_EDGE = 0.5 * DEG  # the predicted horizon is a soft edge this wide when fitting
PARAMS = ("hfov", "k1", "center_x", "center_y", "mount_pitch", "mount_roll", "mount_yaw")


class CalibrationError(RuntimeError):
    """The camera could not be calibrated; the message says why."""


# --- camera files -------------------------------------------------------------


@dataclass
class CameraFile:
    camera: CameraConfig
    mask: np.ndarray | None = None  # (H, W) bool, True where the outside world is seen
    fit: dict | None = None

    def valid_at(self, width: int, height: int) -> np.ndarray | None:
        """The mask resized (nearest pixel) to an analysis frame size."""
        if self.mask is None:
            return None
        h0, w0 = self.mask.shape
        if (w0, h0) == (width, height):
            return self.mask
        ys = np.minimum((np.arange(height) + 0.5) * h0 / height, h0 - 1).astype(int)
        xs = np.minimum((np.arange(width) + 0.5) * w0 / width, w0 - 1).astype(int)
        return self.mask[np.ix_(ys, xs)]


# Decimals a camera file keeps, far finer than a fit can tell apart.
DECIMALS = {"hfov": 2, "k1": 5, "k2": 5, "center_x": 5, "center_y": 5,
            "mount_pitch": 2, "mount_roll": 2, "mount_yaw": 2}  # fmt: skip


def as_saved(c: CameraConfig) -> CameraConfig:
    """The camera as its file will read back, so a scan made with it is found
    in the cache again when the file is used."""
    return c.model_copy(update={k: round(getattr(c, k), n) for k, n in DECIMALS.items()})


def save_camera(path: str | Path, cam: CameraFile, note: str = "") -> None:
    """Write the camera file (and its mask beside it), each written beside
    its place and moved there when complete."""
    from flight_replay.outputs import write_atomic
    from flight_replay.preview import save_png

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = cam.camera
    lines = [
        f"# Camera for the HUD overlay, written by `flight-replay hud calibrate` on "
        f"{date.today().isoformat()}.",
        "# Lens and mounting: reuse it for footage from the same camera mounted the same way.",
    ]
    if note:
        lines.append(f"# {note}")
    lines += [
        f'lens = "{c.lens}"',
        f"hfov = {c.hfov:.2f}           # degrees seen across the image width",
        f"k1 = {c.k1:.5f}",
        f"k2 = {c.k2:.5f}",
        f"center_x = {c.center_x:.5f}     # principal point, fraction of the width",
        f"center_y = {c.center_y:.5f}",
        f"mount_pitch = {c.mount_pitch:.2f}    # degrees, camera up from the nose",
        f"mount_roll = {c.mount_roll:.2f}",
        f"mount_yaw = {c.mount_yaw:.2f}",
    ]
    if cam.mask is not None:
        mask_path = path.with_suffix(".mask.png")
        a = np.where(cam.mask, 255, 0).astype(np.uint8)
        rgba = np.dstack([a, a, a, np.full(a.shape, 255, np.uint8)])
        save_png(rgba, mask_path)  # beside it first, then moved into place
        lines.append(f'mask = "{mask_path.name}"   # white: the outside world; black: ignored')
    if cam.fit:
        lines += ["", "[fit]"]
        for k, v in cam.fit.items():
            lines.append(f"{k} = {v!r}" if not isinstance(v, str) else f'{k} = "{v}"')
    write_atomic(path, ("\n".join(lines) + "\n").encode())


def camera_files(path: str | Path) -> list[Path]:
    """The files loading the camera file ``path`` reads: the file and the
    mask it names (for the output guard; a file that cannot be read names
    nothing more)."""
    path = Path(path)
    try:
        mask = tomllib.loads(path.read_text()).get("mask")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return [path]
    return [path, path.parent / mask] if isinstance(mask, str) and mask else [path]


def load_camera(path: str | Path) -> CameraFile:
    path = Path(path)
    try:
        d = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"camera file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: {e}") from None
    mask_name = d.pop("mask", None)
    fit = d.pop("fit", None)
    try:
        cfg = CameraConfig(**d)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    mask = None
    if mask_name:
        mp = path.parent / mask_name
        if not mp.exists():
            raise FileNotFoundError(f"mask {mp} named in {path} not found")
        img = skia.Image.open(str(mp)).toarray(colorType=skia.kRGBA_8888_ColorType)
        mask = img[..., 0] > 127
    return CameraFile(cfg, mask, fit)


# --- masks --------------------------------------------------------------------------


def border_mask(frames: np.ndarray) -> np.ndarray:
    """True where a pixel is never bright: outside a fisheye's image circle."""
    return frames.mean(axis=-1).max(axis=0) < BORDER_BRIGHTNESS * 255


def _grow(m: np.ndarray, k: int = 1) -> np.ndarray:
    out = m.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            shifted = np.zeros_like(m)
            ys = slice(max(0, dy), m.shape[0] + min(0, dy))
            yd = slice(max(0, -dy), m.shape[0] + min(0, -dy))
            xs = slice(max(0, dx), m.shape[1] + min(0, dx))
            xd = slice(max(0, -dx), m.shape[1] + min(0, -dx))
            shifted[ys, xs] = m[yd, xd]
            out |= shifted
    return out


def airframe_mask(
    frames: np.ndarray, ups: np.ndarray, camera: Camera, border: np.ndarray
) -> np.ndarray:
    """Pixels that see the outside world (True), from frames and the horizon in each.

    A pixel of the world is sky-coloured when it is above the horizon and
    ground-coloured below it; a pixel of the aircraft keeps its colour
    whichever side the horizon puts it on.
    """
    n, h, w, _ = frames.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = camera.scaled(w, h).rays_optical(u, v)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    side = np.einsum("hwk,nk->nhw", rays, ups) > 0
    f = frames.astype(np.float32) / 255
    x = np.empty((n, h, w), np.float32)  # 0 = ground colour, 1 = sky colour
    seen = ~border
    for i in range(n):
        sky, ground = seen & side[i], seen & ~side[i]
        if sky.sum() < 10 or ground.sum() < 10:
            x[i] = side[i]
            continue
        cs, cg = f[i][sky].mean(0), f[i][ground].mean(0)
        d = cs - cg
        x[i] = ((f[i] - cg) @ d) / max(float(d @ d), 1e-6)
    ok = (x > 0.5) == side  # the colour matches the side
    n_sky = side.sum(0)
    agree_sky = (ok & side).sum(0) / np.maximum(n_sky, 1)
    agree_ground = (ok & ~side).sum(0) / np.maximum(n - n_sky, 1)
    share = n_sky / n
    switches = (share > 0.03) & (share < 0.97)
    # A pixel the horizon moves across must match on both sides; one of the
    # aircraft, keeping its colour, matches on one side only (about 0.5).
    both = (agree_sky + agree_ground) / 2
    aircraft = np.where(switches, both < 0.75, ok.mean(0) < 0.8) & seen
    aircraft = _grow(~_grow(~_grow(aircraft)))  # close small holes, then grow a pixel
    return seen & ~aircraft


# --- the camera fit -------------------------------------------------------------------


def _camera(p: np.ndarray, lens: str, w: int, h: int) -> Camera:
    return Camera(
        w, h, p[0], p[6], p[4], p[5], lens=lens,
        k1=p[1] if lens == "fisheye" else 0.0, center_x=p[2], center_y=p[3],
    )  # fmt: skip


def fit_camera(
    frames: np.ndarray,
    up_body: np.ndarray,
    valid: np.ndarray,
    lens: str = "fisheye",
    starts: tuple[float, ...] | None = None,
    pixels: tuple[int, int] = FIT_PIXELS,
) -> tuple[CameraConfig, float]:
    """Lens and mounting that make the log's horizon split each frame best.

    ``frames`` (n, H, W, 3), ``up_body`` (n, 3) "up" in body axes from the
    log at each frame's time, ``valid`` (H, W) the mask. Returns the camera
    and the mean separation score.
    """
    n, h, w, _ = frames.shape
    vy, vx = np.nonzero(valid)
    if len(vy) < 1000:
        raise CalibrationError("the mask leaves fewer than 1000 pixels to fit with")
    colours = frames[:, vy, vx, :].astype(np.float32) / 255

    def objective(px: np.ndarray, fr: np.ndarray):
        u, v = vx[px] + 0.5, vy[px] + 0.5
        c = colours[np.ix_(fr, px)]
        total = c.sum(1, dtype=np.float64)
        ub = up_body[fr]

        def score(p: np.ndarray) -> float:
            try:
                cam = _camera(p, lens, w, h)
            except ValueError:
                return 0.0
            r = cam.rays_optical(u, v)
            r /= np.linalg.norm(r, axis=-1, keepdims=True)
            # Weight of each pixel on the sky side: a sigmoid of its angle above
            # the log's horizon. The sine stands in for the angle (they differ
            # only where the sigmoid is flat), in single precision, in place.
            wgt = cam.body_to_optical(ub).astype(np.float32) @ r.T.astype(np.float32)
            wgt *= -1 / SOFT_EDGE
            with np.errstate(over="ignore"):  # far below the horizon: exp is inf, weight 0
                np.exp(wgt, out=wgt)
            wgt += 1
            np.reciprocal(wgt, out=wgt)
            ns = wgt.sum(1, dtype=np.float64)
            m = wgt.shape[1]
            ng = m - ns
            ss = np.matmul(wgt[:, None, :], c)[:, 0, :].astype(np.float64)
            ms = ss / np.maximum(ns, 1e-6)[:, None]
            mg = (total - ss) / np.maximum(ng, 1e-6)[:, None]
            j = ns * ng / (m * m) * ((ms - mg) ** 2).sum(1)
            return float(np.where(ms.sum(1) > mg.sum(1), j, 0.0).mean())

        return score

    rng = np.random.default_rng(0)
    px_all = rng.permutation(len(vy))
    few = objective(px_all[: min(pixels[0], len(vy))], np.arange(0, n, max(1, n // 100)))
    full = objective(px_all[: min(pixels[1], len(vy))], np.arange(n))
    steps = np.array([10.0, 0.02, 0.01, 0.01, 3.0, 3.0, 3.0])
    if lens == "pinhole":
        steps[1] = 0.0
    starts = starts or ((150.0, 190.0, 230.0) if lens == "fisheye" else (70.0, 100.0, 130.0))
    best = None
    for hfov in starts:
        p, val = nelder_mead(lambda x: -few(x), np.array([hfov, 0, 0, 0, 0, 0, 0.0]), steps, 800)
        if best is None or val < best[1]:
            best = (p, val)
    p = best[0]
    for k in range(2):
        p, val = nelder_mead(lambda x: -full(x), p, steps / (2 + 2 * k), 1500, tol=1e-9)
    cfg = CameraConfig(
        lens=lens,
        **{name: float(x) for name, x in zip(PARAMS, p, strict=True) if name != "k1"},
        k1=float(p[1]) if lens == "fisheye" else 0.0,
    )
    return cfg, -val


# --- the whole calibration -------------------------------------------------------------


@dataclass
class Calibration:
    camera: CameraFile
    sync: Sync
    track: Track
    median_deg: float  # angle between the horizon seen and the one predicted
    p90_deg: float
    frames: int


def _frames_at(proxy: Footage, times: np.ndarray, step: int) -> np.ndarray:
    """Frames of the analysis copy at (frame-exact) times, in one pass."""
    want = set(np.round(times * proxy.fps).astype(int).tolist())
    out = {}
    for t, fr in footage_frames(proxy, step=step):
        k = round(t * proxy.fps)
        if k in want:
            out[k] = fr.copy()
    return np.stack([out[k] for k in sorted(out)])


def horizon_errors(track: Track, sync: Sync, expected: Expected) -> np.ndarray:
    """Degrees between the horizon found and the one predicted, good frames only."""
    good = track.good()
    pred = expected.at(np.asarray(sync.log_time(track.t[good])))
    ok = np.all(np.isfinite(pred), axis=1)
    cos = np.clip((track.up[good][ok] * pred[ok]).sum(1), -1, 1)
    return np.degrees(np.arccos(cos))


@dataclass
class FirstAlignment:
    camera: Camera  # the guessed lens, mounted straight
    border: np.ndarray  # (h, w) bool, outside the picture
    track: Track
    sync: Sync


def first_alignment(
    proxy: Footage, flight: FlightData, lens: str = "fisheye", step: int = 1, jobs: int = 1
) -> FirstAlignment:
    """Align footage and log without a calibrated camera: a guessed lens of
    the given model, the picture's dark border masked, the bank alone."""
    if lens not in ("fisheye", "pinhole"):
        raise ValueError("the lens must be fisheye or pinhole")
    w, h = proxy.size
    cam = CameraConfig(lens=lens, hfov=180.0 if lens == "fisheye" else 100.0).camera(w, h)
    sample = np.stack([f for _, f in footage_frames(proxy, step=max(1, round(proxy.fps * 5)))])
    border = border_mask(sample)
    track = scan(proxy, cam, ~border, step=step, jobs=jobs)
    return FirstAlignment(cam, border, track, align(track, flight))


def calibrate(
    footage: Footage,
    flight: FlightData,
    lens: str = "fisheye",
    jobs: int = 1,
    progress: Callable[[str], None] | None = None,
    fit_frames: int = FIT_FRAMES,
    fit_pixels: tuple[int, int] = FIT_PIXELS,
    hwaccel: str | None = None,
) -> Calibration:
    """``hwaccel`` (for example "cuda") decodes on the GPU to make the analysis copy."""
    say = progress or (lambda _msg: None)
    say("making the analysis copy of the footage (once per file)")
    proxy = proxy_footage(footage, hwaccel=hwaccel)
    w, h = proxy.size
    coarse_step = max(1, round(proxy.fps / 5))  # about 5 frames a second

    say("finding the horizon with a guessed lens")
    first = first_alignment(proxy, flight, lens, coarse_step, jobs)
    guess_cam, border, track0, sync0 = first.camera, first.border, first.track, first.sync
    say(f"first alignment: log time = footage time {sync0.offset:+.3f} s "
        f"(correlation {sync0.correlation:.3f})")  # fmt: skip
    if sync0.correlation < 0.5:
        raise CalibrationError(
            f"the horizon's bank matches the log poorly (correlation {sync0.correlation:.2f}); "
            "is this footage from this flight, and is the horizon in view?"
        )

    expected_body = Expected(flight, Camera(w, h))  # aligned camera: optical "up" of the body
    good = track0.good()
    lt = np.asarray(sync0.log_time(track0.t))
    inside = good & np.isfinite(expected_body.at(lt)).all(-1)
    cand = np.flatnonzero(inside)
    if len(cand) < 30:
        raise CalibrationError("fewer than 30 frames show the horizon while the log runs")
    pick = cand[np.unique(np.linspace(0, len(cand) - 1, fit_frames).round().astype(int))]
    say(f"fitting the camera to {len(pick)} frames")
    frames = _frames_at(proxy, track0.t[pick], coarse_step)
    valid = airframe_mask(frames, track0.up[pick], guess_cam, border)
    up_opt = expected_body.at(lt[pick])
    up_body = Camera(w, h).optical_to_body(up_opt)
    cfg, score = fit_camera(frames, up_body, valid, lens, pixels=fit_pixels)
    cfg = as_saved(cfg)
    cam = cfg.camera(w, h)

    say("finding the horizon again with the fitted camera")
    track = scan(proxy, cam, valid, step=max(1, round(proxy.fps / 10)), jobs=jobs)
    try:
        sync = align(track, flight, camera=cam)
    except SyncError as e:
        raise CalibrationError(f"alignment with the fitted camera failed: {e}") from None
    sync.files = [p.path.name for p in footage.parts]
    err = horizon_errors(track, sync, Expected(flight, cam))
    med, p90 = float(np.median(err)), float(np.percentile(err, 90))
    fit = {
        "frames": len(pick),
        "score": round(score, 5),
        "median_error_deg": round(med, 2),
        "p90_error_deg": round(p90, 2),
        "footage": ", ".join(sync.files),
    }
    return Calibration(CameraFile(cfg, valid, fit), sync, track, med, p90, len(pick))

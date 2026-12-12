"""Command-line entry point: ``flight-replay``."""

from __future__ import annotations

import csv
import functools
import json
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from pyulog.core import ULogException

from flight_replay import __version__
from flight_replay.channels.mapping import ProfileError, stock_profile
from flight_replay.channels.registry import CHANNELS, GROUPS, Kind
from flight_replay.hud.background import PALETTES
from flight_replay.hud.elements.moving_map import MapError, MovingMap
from flight_replay.hud.layout import LayoutError, check_unit_sets, load_layout
from flight_replay.source.report import build_report, format_report
from flight_replay.source.ulog import load_ulog
from flight_replay.timeline import build_flight, load_flight, resolve_profile
from flight_replay.video.encode import FfmpegError

# Help text is plain text: names in brackets ([tracks], [[tempo]]) are table
# names, not markup (Rich markup would swallow them).
MARKUP = None

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=MARKUP,
    help="Flight replays. `hud`: instruments drawn over onboard footage from a PX4 log. "
    "`scene`: a 3D replay of a fight from an ACMI file, or of many simulated flights from "
    "tracks. `inspect`, `export` and `channels` read a PX4 log; `model` makes an aircraft "
    "mesh from CAD.",
)
hud_app = typer.Typer(
    no_args_is_help=True,
    rich_markup_mode=MARKUP,
    help="The instrument overlay (HUD): frames and clips from a PX4 log over a synthetic "
    "background, and the overlay over onboard footage (sync, calibrate, check, render). "
    "`hud elements` lists the instruments and their options.",
)
app.add_typer(hud_app, name="hud")

ProfileOpt = Annotated[
    list[Path] | None,
    typer.Option(
        "--profile",
        "-p",
        help="User mapping profile (TOML), merged over the stock PX4 profile. Repeatable.",
    ),
]
LogArg = Annotated[Path, typer.Argument(help="PX4 ULog file (.ulg)")]
LayoutOpt = Annotated[
    Path | None, typer.Option("--layout", "-l", help="Layout file (default: built-in).")
]
SizeOpt = Annotated[str, typer.Option(help="Frame size WIDTHxHEIGHT.")]
UnitsOpt = Annotated[
    str | None,
    typer.Option(
        help="Unit sets, overriding the layout: metric (km/h, m), aviation (kt, ft), "
        "or two separated by a comma, the first shown large."
    ),
]
BACKGROUNDS = [*PALETTES, "none"]


def _size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"size must look like 1920x1080, got {text!r}") from None
    if not (16 <= w <= 8192 and 16 <= h <= 8192):
        raise ValueError(f"size {w}x{h} is out of range")
    return w, h


def _layout(path: Path | None, units: str | None, camera: Path | None = None):
    """The layout, with ``--units`` and the lens and mounting of a camera file."""
    layout = load_layout(path)
    if units is not None:
        names = [u.strip() for u in units.split(",") if u.strip()]
        check_unit_sets(names)
        layout = layout.model_copy(update={"units": names})
    cam_file = _camera_file(camera)
    if cam_file is not None:
        layout = layout.model_copy(update={"camera": cam_file.camera})
    return layout


def _out(out: Path, kind: str, inputs, flag: str = "--out") -> Path:
    """The output, refused when it is one of the inputs or its extension does not
    fit what is written (``outputs.check_output``)."""
    from flight_replay.outputs import check_output

    return check_output(out, kind, inputs, flag)


def _log_inputs(log, profile=None, layout=None, camera=None, videos=(), sync=None) -> list:
    """What a HUD command reads, as (what, path) pairs for ``_out``: with the
    files the layout and the camera file name (extensions, the mask)."""
    from flight_replay.hud.layout import layout_files
    from flight_replay.video.calibrate import camera_files

    lay = layout_files(layout)
    cam = camera_files(camera) if camera is not None else []
    return [
        ("the flight log", log), *(("a mapping profile", p) for p in profile or []),
        ("the layout file", layout), *(("a layout extension", p) for p in lay[1:]),
        ("the camera file", camera), *(("the camera's mask", p) for p in cam[1:]),
        ("the sync file", sync), *(("the footage", v) for v in videos),
    ]  # fmt: skip


def _background(name: str) -> str | None:
    if name not in BACKGROUNDS:
        raise ValueError(f"unknown background {name!r}; choose from {', '.join(BACKGROUNDS)}")
    return None if name == "none" else name


def _version(value: bool) -> None:
    if value:
        typer.echo(f"flight-replay {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = None,
) -> None:
    pass


@app.command()
def inspect(
    log: LogArg,
    profile: ProfileOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the report as JSON.")] = False,
) -> None:
    """List what the log contains: every channel with its source, rate and coverage."""
    with _errors():
        raw = load_ulog(log)
        flight = build_flight(raw, resolve_profile(profile or []))
        report = build_report(raw, flight)
    if as_json:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        typer.echo(format_report(report))


@app.command()
def export(
    log: LogArg,
    profile: ProfileOpt = None,
    channels: Annotated[
        str | None,
        typer.Option(help="Comma-separated channel names (default: all with data)."),
    ] = None,
    rate: Annotated[float, typer.Option(min=0.01, help="Sample rate in Hz.")] = 50.0,
    start: Annotated[float | None, typer.Option(help="Start, seconds from log start.")] = None,
    end: Annotated[float | None, typer.Option(help="End, seconds from log start.")] = None,
    degrees: Annotated[
        bool, typer.Option("--degrees", help="Write angles in deg and rates in deg/s.")
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="CSV file (default: stdout).")
    ] = None,
) -> None:
    """Write channels sampled at a fixed rate to CSV, for checking against other tools."""
    with _errors():
        if out is not None:
            _out(out, "csv", _log_inputs(log, profile))
        flight = load_flight(log, profile or [])
        if channels:
            names = [c.strip() for c in channels.split(",") if c.strip()]
            unknown = [n for n in names if n not in flight.resolutions]
            if unknown:
                raise ValueError(
                    "unknown channel(s): " + ", ".join(unknown) + " (see: flight-replay channels)"
                )
        else:
            names = [n for n in flight.resolutions if flight.has(n)]
        t0 = 0.0 if start is None else start
        t1 = flight.duration if end is None else end
        if t1 <= t0:
            raise ValueError(f"end ({t1}) must be after start ({t0})")
        times = np.arange(t0, t1 + 1e-9, 1.0 / rate)
        values = flight.sample_many(times, names)

    header = ["time_s"]
    columns: list[np.ndarray] = [times]
    label_columns: list[tuple[int, dict[int, str]]] = []
    for name in names:
        spec = flight[name].spec if flight.has(name) else CHANNELS.get(name)
        unit = spec.unit if spec else ""
        v = values[name]
        if degrees and unit in ("rad", "rad/s"):
            v = np.degrees(v)
            unit = "deg" if unit == "rad" else "deg/s"
        if v.ndim == 2:
            for i in range(v.shape[1]):
                header.append(f"{name}[{i}]")
                columns.append(v[:, i])
        else:
            header.append(f"{name} [{unit}]" if unit not in ("", "-") else name)
            columns.append(v)
            labels = flight[name].labels if flight.has(name) else None
            if labels:
                header.append(f"{name}.label")
                label_columns.append((len(columns), labels))
                columns.append(v)

    label_index = dict(label_columns)

    def write(stream) -> None:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in range(len(times)):
            writer.writerow(_cell(columns[i][row], label_index.get(i)) for i in range(len(columns)))

    if out is None:
        write(sys.stdout)
        return
    from flight_replay.outputs import partial_path

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(out)  # moved over ``out`` once complete
    try:
        with partial.open("w", newline="") as stream:
            write(stream)
        partial.replace(out)
    finally:
        partial.unlink(missing_ok=True)
    typer.echo(f"{len(times)} rows, {len(header) - 1} columns written to {out}", err=True)


def _cell(x: float, labels: dict[int, str] | None) -> str:
    if not np.isfinite(x):
        return ""
    if labels is not None:
        return labels.get(round(x), str(round(x)))
    return f"{x:.10g}"


@app.command(name="channels")
def list_channels() -> None:
    """List every channel: unit, interpolation, and its stock PX4 source."""
    rules = stock_profile().channel
    width = max(len(n) for n in CHANNELS)
    for group in GROUPS:
        typer.echo(group)
        for spec in (c for c in CHANNELS.values() if c.group == group):
            rule = rules.get(spec.name)
            if rule is not None:
                src = " | ".join(rule.sources)
            elif spec.reserved:
                src = "(reserved: user profile)"
            else:
                src = "(derived)"
            kind = spec.kind.value if spec.kind is not Kind.LINEAR else ""
            typer.echo(
                f"  {spec.name:<{width}}  {spec.unit:<6} {kind:<10} {spec.description:<44} {src}"
            )
        typer.echo("")


@hud_app.command(name="elements")
def list_elements(
    layout: LayoutOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the list as JSON.")] = False,
) -> None:
    """List every HUD element type and its options (with --layout: its extensions too)."""
    from flight_replay.hud.catalogue import catalogue

    with _errors():
        if layout is not None:
            load_layout(layout)  # loads the layout's extensions
    items = catalogue()
    if as_json:
        typer.echo(json.dumps(items, indent=2, ensure_ascii=False, default=str))
        return
    for item in items:
        origin = "" if item["module"].startswith("flight_replay.") else "  (extension)"
        typer.echo(f"{item['type']}{origin}")
        if item["summary"]:
            typer.echo(f"  {item['summary']}")
        if item["needs"]:
            typer.echo(f"  needs: {', '.join(item['needs'])}")
        for o in item["options"]:
            default = json.dumps(o["default"], ensure_ascii=False, default=str)
            line = f"    {o['name']} = {default}"
            typer.echo(f"{line:<40} {o['type']:<22} {o['help']}".rstrip())
        typer.echo("")


@hud_app.command()
def frame(
    log: LogArg,
    at: Annotated[float, typer.Option("--at", help="Log time in seconds.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="PNG file to write.")],
    profile: ProfileOpt = None,
    layout: LayoutOpt = None,
    background: Annotated[
        str, typer.Option(help="Synthetic background: " + ", ".join(BACKGROUNDS))
    ] = "clear",
    size: SizeOpt = "1920x1080",
    units: UnitsOpt = None,
) -> None:
    """Render one HUD frame at a log time to PNG."""
    from flight_replay.preview import render_frame, save_png

    with _errors():
        _out(out, "picture", _log_inputs(log, profile, layout))
        flight = load_flight(log, profile or [])
        rgba = render_frame(
            flight, _layout(layout, units), at, _size(size), _background(background)
        )
        save_png(rgba, out)
    typer.echo(f"wrote {out}", err=True)


@hud_app.command()
def sheet(
    log: LogArg,
    times: Annotated[str, typer.Option(help="Comma-separated log times in seconds.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="PNG file to write.")],
    profile: ProfileOpt = None,
    layout: LayoutOpt = None,
    backgrounds: Annotated[
        str, typer.Option(help="Comma-separated backgrounds (columns).")
    ] = "clear,bright,overcast,dusk",
    size: SizeOpt = "1920x1080",
    cell_width: Annotated[int, typer.Option(min=160, help="Width of each cell in pixels.")] = 960,
    columns: Annotated[
        int | None, typer.Option(min=1, help="Cells per row (default: one per background).")
    ] = None,
    units: UnitsOpt = None,
) -> None:
    """Render a contact sheet: rows are times, columns are backgrounds."""
    from flight_replay.preview import contact_sheet, save_png

    with _errors():
        _out(out, "picture", _log_inputs(log, profile, layout))
        flight = load_flight(log, profile or [])
        ts = [float(x) for x in times.split(",") if x.strip()]
        for t in ts:
            if not 0.0 <= t <= flight.duration:
                raise ValueError(f"time {t} s is outside the log (0 to {flight.duration:.1f} s)")
        bgs = [_background(b.strip()) for b in backgrounds.split(",") if b.strip()]
        rgba = contact_sheet(
            flight, _layout(layout, units), ts, bgs, _size(size), cell_width, columns
        )
        save_png(rgba, out)
    typer.echo(f"wrote {out}", err=True)


@hud_app.command()
def clip(
    log: LogArg,
    start: Annotated[float, typer.Option("--from", help="Start, log time in seconds.")],
    end: Annotated[float, typer.Option("--to", help="End, log time in seconds.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="MP4 file to write.")],
    profile: ProfileOpt = None,
    layout: LayoutOpt = None,
    background: Annotated[
        str, typer.Option(help="Synthetic background: " + ", ".join(BACKGROUNDS))
    ] = "clear",
    size: SizeOpt = "1920x1080",
    units: UnitsOpt = None,
    fps: Annotated[float, typer.Option(min=1, max=240, help="Frames per second.")] = 50.0,
    encoder: ClipEncoderOpt = "auto",
    preset: PresetOpt = None,
    jobs: JobsOpt = None,
) -> None:
    """Render a short HUD video over a synthetic background (H.264 MP4)."""
    from flight_replay.machine import jobs_note
    from flight_replay.preview import render_clip
    from flight_replay.video.encode import choose_encoder, codec_args, ffmpeg_path

    with _errors():
        _out(out, "video", _log_inputs(log, profile, layout))
        ffmpeg_path()
        if encoder != "auto":
            codec_args(encoder, preset)  # nvenc with --preset: refused before the probe
        encoder, note = choose_encoder(encoder, preset)
        codec_args(encoder, preset)  # an unknown preset
        _say(note)
        flight = load_flight(log, profile or [])
        if not 0.0 <= start < end <= flight.duration:
            raise ValueError(
                f"--from/--to must satisfy 0 <= from < to <= {flight.duration:.1f} s (log length)"
            )
        jobs = _jobs(jobs)
        _say(jobs_note(jobs))
        n = render_clip(
            log, profile or [], _layout(layout, units), start, end, out, _size(size),
            _background(background), fps, jobs,
            progress=lambda i, n: typer.echo(f"frame {i}/{n}", err=True), preset=preset,
            encoder=encoder,
        )  # fmt: skip
    typer.echo(f"wrote {out} ({n} frames, {n / fps:.1f} s)", err=True)


VideosArg = Annotated[
    list[Path], typer.Argument(help="Video files of the flight, in recording order.")
]
CameraOpt = Annotated[
    Path | None,
    typer.Option("--camera", "-c", help="Camera file from `flight-replay hud calibrate`."),
]
LensOpt = Annotated[str, typer.Option(help="Lens model: fisheye or pinhole.")]
HwaccelOpt = Annotated[
    str | None,
    typer.Option(
        help="Decode on the GPU when making the analysis copy, for example cuda "
        "(`ffmpeg -hwaccels` lists them). The copy is the same; only the first run is faster."
    ),
]
EncoderOpt = Annotated[
    str,
    typer.Option(
        help="Video encoder: x264 (on the CPU) or nvenc (on an NVIDIA GPU, at most 8 "
        "workers; on the development machine about 3 times as fast as x264 medium, "
        "with a file about a quarter larger at the same quality)."
    ),
]
ClipEncoderOpt = Annotated[
    str,
    typer.Option(
        help="Video encoder: auto (nvenc when ffmpeg has it and the GPU opens it, else "
        "x264; the command says which), x264 (on the CPU) or nvenc (on an NVIDIA GPU)."
    ),
]
PresetOpt = Annotated[
    str | None,
    typer.Option(
        help="x264 speed, ultrafast ... veryslow (default medium). Faster ones finish "
        "sooner but give a larger file (or, with --size-mb, a slightly worse picture). "
        "Not for --encoder nvenc."
    ),
]
JobsOpt = Annotated[
    int | None,
    typer.Option(
        min=1,
        help="Worker processes making frames side by side (default: about 3/4 of the CPUs "
        "this process may use). Each keeps about one CPU core busy. The first line printed "
        "names the jobs, the usable CPUs and the load average: on a busy machine (load "
        "average near the usable CPU count) fewer jobs are as fast.",
    ),
]


def _jobs(jobs: int | None) -> int:
    from flight_replay.preview import default_jobs

    return jobs or default_jobs()


def _camera_file(path: Path | None):
    from flight_replay.video.calibrate import load_camera

    return None if path is None else load_camera(path)


def _sync_for(videos: list[Path], sync_path: Path | None, offset: float | None):
    from flight_replay.video.sync import Sync, load_sync

    if sync_path is None and offset is None:
        raise ValueError("give --sync (from `flight-replay hud sync` or `calibrate`) or --offset")
    sync = load_sync(sync_path) if sync_path is not None else Sync(offset=offset)
    names = [v.name for v in videos]
    if sync.files and sync.files != names:
        raise ValueError(
            f"{sync_path} was made for {', '.join(sync.files)}; got {', '.join(names)} "
            "(the same files in the same order are needed)"
        )
    if offset is not None:
        sync.offset, sync.manual = offset, True
    return sync


def _say(msg: str) -> None:
    typer.echo(msg, err=True)


@hud_app.command()
def sync(
    log: LogArg,
    videos: VideosArg,
    out: Annotated[Path, typer.Option("--out", "-o", help="Sync file (TOML) to write.")],
    profile: ProfileOpt = None,
    camera: CameraOpt = None,
    lens: LensOpt = "fisheye",
    hwaccel: HwaccelOpt = None,
    jobs: JobsOpt = None,
) -> None:
    """Find the time offset between footage and log from the horizon in the picture.

    Without --camera the lens is guessed (--lens) and only the bank is used.
    """
    from flight_replay.video.calibrate import first_alignment
    from flight_replay.video.probe import Footage
    from flight_replay.video.proxy import proxy_footage
    from flight_replay.video.sync import SyncError, align, save_sync, scan

    with _errors():
        _out(out, "toml", _log_inputs(log, profile, camera=camera, videos=videos))
        try:
            flight = load_flight(log, profile or [])
            footage = Footage(videos)
            _say("making the analysis copy of the footage (once per file)")
            proxy = proxy_footage(footage, hwaccel=hwaccel)
            w, h = proxy.size
            step = max(1, round(proxy.fps / 10))  # about 10 frames a second
            cam_file = _camera_file(camera)
            _say("finding the horizon")
            if cam_file is not None:
                cam = cam_file.camera.camera(w, h)
                track = scan(proxy, cam, cam_file.valid_at(w, h), step=step, jobs=_jobs(jobs))
                result = align(track, flight, camera=cam)
            else:
                result = first_alignment(proxy, flight, lens, step, _jobs(jobs)).sync
        except SyncError as e:
            raise ValueError(str(e)) from None
        result.files = [v.name for v in videos]
        save_sync(result, out, log.name)
    _report_sync(result)
    typer.echo(f"wrote {out}", err=True)


def _report_sync(s) -> None:
    typer.echo(
        f"log time = footage time {s.offset:+.4f} s (drift {s.drift_ppm:+.1f} ppm); "
        f"correlation {s.correlation:.3f}, best elsewhere {s.runner_up:.3f}; "
        f"rms {s.rms_deg:.2f} deg over {s.samples} frames"
    )
    if s.windows:
        offs = np.array([w[2] for w in s.windows])
        typer.echo(
            f"per-minute offsets: {offs.min():+.4f} to {offs.max():+.4f} s "
            f"(spread {1000 * (offs.max() - offs.min()):.0f} ms)"
        )


@hud_app.command()
def calibrate(
    log: LogArg,
    videos: VideosArg,
    out: Annotated[Path, typer.Option("--out", "-o", help="Camera file (TOML) to write.")],
    profile: ProfileOpt = None,
    sync_out: Annotated[
        Path | None,
        typer.Option("--sync", help="Sync file to write (default: sync.toml beside --out)."),
    ] = None,
    lens: LensOpt = "fisheye",
    hwaccel: HwaccelOpt = None,
    layout: LayoutOpt = None,
    jobs: JobsOpt = None,
) -> None:
    """Estimate the camera (lens, mounting, mask) and the time offset; write check frames."""
    from flight_replay.preview import save_png
    from flight_replay.video.calibrate import CalibrationError, calibrate, save_camera
    from flight_replay.video.check import check_sheet, check_times
    from flight_replay.video.probe import Footage
    from flight_replay.video.sync import SyncError, save_sync

    with _errors():
        if lens not in ("fisheye", "pinhole"):
            raise ValueError("--lens must be fisheye or pinhole")
        reads = _log_inputs(log, profile, layout, videos=videos)
        _out(out, "toml", reads)
        sync_path = _out(sync_out or out.parent / "sync.toml", "toml", reads, "--sync")
        sheet_path = _out(out.with_suffix(".check.png"), "picture", reads, "the check sheet")
        _out(out.with_suffix(".mask.png"), "picture", reads, "the mask")
        from flight_replay.outputs import same_file

        if same_file(out, sync_path):
            raise ValueError(f"--out and --sync are both {out}: give them different files")
        try:
            flight = load_flight(log, profile or [])
            footage = Footage(videos)
            cal = calibrate(footage, flight, lens, _jobs(jobs), progress=_say, hwaccel=hwaccel)
        except (CalibrationError, SyncError) as e:
            raise ValueError(str(e)) from None
        save_camera(out, cal.camera, note=f"From {', '.join(v.name for v in videos)}.")
        save_sync(cal.sync, sync_path, log.name)
        lay = load_layout(layout).model_copy(update={"camera": cal.camera.camera})
        save_png(
            check_sheet(footage, flight, lay, cal.sync, check_times(footage, flight, cal.sync)),
            sheet_path,
        )
    c = cal.camera.camera
    typer.echo(
        f"camera: {c.lens} {c.hfov:.1f} deg, k1 {c.k1:+.4f}, principal point "
        f"({c.center_x:+.4f}, {c.center_y:+.4f}) of the width; mounted pitch {c.mount_pitch:+.2f}, "
        f"roll {c.mount_roll:+.2f}, yaw {c.mount_yaw:+.2f} deg"
    )
    typer.echo(
        f"horizon seen vs predicted: median {cal.median_deg:.2f} deg, 90 % within "
        f"{cal.p90_deg:.2f} deg ({cal.frames} frames fitted)"
    )
    _report_sync(cal.sync)
    typer.echo(f"wrote {out}, {sync_path} and {sheet_path}", err=True)


@hud_app.command()
def check(
    log: LogArg,
    videos: VideosArg,
    out: Annotated[Path, typer.Option("--out", "-o", help="PNG file to write.")],
    camera: CameraOpt = None,
    sync_path: Annotated[Path | None, typer.Option("--sync", help="Sync file.")] = None,
    offset: Annotated[
        float | None, typer.Option(help="Log time at the first frame, overriding --sync.")
    ] = None,
    at: Annotated[
        str | None,
        typer.Option(help="Comma-separated log times (default: steepest banks over the flight)."),
    ] = None,
    offsets: Annotated[
        bool,
        typer.Option(
            "--offsets",
            help="Instead: one frame at the fastest roll with the log shifted -2..+2 frames.",
        ),
    ] = False,
    profile: ProfileOpt = None,
    layout: LayoutOpt = None,
    units: UnitsOpt = None,
    cell_width: Annotated[int, typer.Option(min=160, help="Width of each cell.")] = 960,
) -> None:
    """Render check frames: the HUD over real frames, to confirm lens and timing."""
    from flight_replay.preview import save_png
    from flight_replay.video.check import check_sheet, check_times, offset_sheet
    from flight_replay.video.probe import Footage

    with _errors():
        _out(out, "picture", _log_inputs(log, profile, layout, camera, videos, sync_path))
        flight = load_flight(log, profile or [])
        footage = Footage(videos)
        s = _sync_for(videos, sync_path, offset)
        lay = _layout(layout, units, camera)
        if offsets:
            minimal = lay.model_copy(
                update={"element": [e for e in lay.element if e.type == "pitch_ladder"]}
            )
            at_t = float(at.split(",")[0]) if at else None
            rgba = offset_sheet(footage, flight, minimal, s, at_t, cell_width=cell_width)
        else:
            ts = [float(x) for x in at.split(",") if x.strip()] if at else None
            ts = ts or check_times(footage, flight, s)
            rgba = check_sheet(footage, flight, lay, s, ts, cell_width)
        save_png(rgba, out)
    typer.echo(f"wrote {out}", err=True)


@hud_app.command()
def render(
    log: LogArg,
    videos: VideosArg,
    out: Annotated[Path, typer.Option("--out", "-o", help="MP4 file to write.")],
    camera: CameraOpt = None,
    sync_path: Annotated[Path | None, typer.Option("--sync", help="Sync file.")] = None,
    offset: Annotated[
        float | None, typer.Option(help="Log time at the first frame, overriding --sync.")
    ] = None,
    start: Annotated[
        float | None, typer.Option("--from", help="Start, log time (default: footage start).")
    ] = None,
    end: Annotated[
        float | None, typer.Option("--to", help="End, log time (default: footage end).")
    ] = None,
    width: Annotated[
        int | None, typer.Option(min=320, help="Output width (default: the footage's).")
    ] = None,
    quality: Annotated[
        str, typer.Option(help="high, good or small (x264 CRF 18/22/26, NVENC CQ 23/27/31).")
    ] = "high",
    size_mb: Annotated[
        float | None,
        typer.Option("--size-mb", help="Target file size in MB, instead of --quality."),
    ] = None,
    encoder: EncoderOpt = "x264",
    preset: PresetOpt = None,
    audio: Annotated[bool, typer.Option("--audio/--no-audio", help="Keep the sound.")] = True,
    profile: ProfileOpt = None,
    layout: LayoutOpt = None,
    units: UnitsOpt = None,
    jobs: JobsOpt = None,
) -> None:
    """Render the HUD over the footage as an H.264 MP4."""
    from flight_replay.machine import jobs_note
    from flight_replay.video.check import overlap
    from flight_replay.video.encode import codec_args
    from flight_replay.video.probe import Footage
    from flight_replay.video.render import frame_range, plan_output, render_video

    with _errors():
        _out(out, "video", _log_inputs(log, profile, layout, camera, videos, sync_path))
        codec_args(encoder, preset)
        flight = load_flight(log, profile or [])
        footage = Footage(videos)
        s = _sync_for(videos, sync_path, offset)
        lay = _layout(layout, units, camera)
        a, b = overlap(footage, flight, s)
        t0 = a if start is None else start
        t1 = b if end is None else end
        if not a <= t0 < t1 <= b + 1e-6:
            raise ValueError(f"--from/--to must lie within {a:.2f} to {b:.2f} s (log time)")
        k0, k1 = frame_range(footage, s, t0, t1)
        has_sound = audio and all(p.audio for p in footage.parts)
        plan = plan_output(
            footage.size, footage.fps, (k1 - k0) / footage.fps, width, quality, size_mb, has_sound
        )
        _say(f"{k1 - k0} frames, {plan.describe(encoder)}")
        jobs = _jobs(jobs)
        _say(jobs_note(jobs))
        n = render_video(
            footage, log, profile or [], lay, s, t0, t1, out, plan, has_sound, jobs,
            progress=lambda i, n: _say(f"frame {i}/{n}"), preset=preset, encoder=encoder,
        )  # fmt: skip
    size = out.stat().st_size / 1e6
    typer.echo(f"wrote {out} ({n} frames, {n / footage.fps:.1f} s, {size:.1f} MB)", err=True)


@hud_app.command(name="tiles")
def get_tiles(
    log: Annotated[Path | None, typer.Argument(help="PX4 ULog file (.ulg)")] = None,
    profile: ProfileOpt = None,
    layout: LayoutOpt = None,
    size: SizeOpt = "1920x1080",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only count the tiles.")] = False,
    max_tiles: Annotated[
        int, typer.Option(min=1, help="Refuse to download more tiles than this at once.")
    ] = 300,
    user_agent: Annotated[
        str | None,
        typer.Option(help="HTTP User-Agent; add contact details if a source asks for them."),
    ] = None,
    sources: Annotated[
        bool, typer.Option("--sources", help="List the built-in tile sources and stop.")
    ] = False,
) -> None:
    """Download the map tiles a layout's map needs for one flight into the cache.

    Rendering reads tiles only from the cache and never uses the network.
    """
    from flight_replay.map.tiles import PRESETS, USER_AGENT, cache_dir, download, tile_path

    if sources:
        for name, src in PRESETS.items():
            typer.echo(f"{name:20} {src.licence}; zoom {src.min_zoom}-{src.max_zoom}")
            typer.echo(f"{'':20} attribution: {src.attribution}")
            typer.echo(f"{'':20} terms: {src.terms}")
        if not PRESETS:
            typer.echo("no built-in sources; give a source table as the map's background")
        return
    with _errors():
        if log is None:
            raise ValueError("give a log file (or --sources)")
        flight = load_flight(log, profile or [])
        w, h = _size(size)
        maps = [e for e in _layout(layout, None).build(w, h) if isinstance(e, MovingMap)]
        needs = [n for n in (m.tiles_needed(flight, h) for m in maps) if n is not None]
        if not needs:
            raise ValueError("the layout has no map with a tile background")
        todo = []
        for src, zoom, tiles in needs:
            missing = [t for t in tiles if not tile_path(src, zoom, *t).exists()]
            typer.echo(
                f"{src.name}, zoom {zoom}: {len(tiles)} tiles, {len(missing)} not cached "
                f"({cache_dir() / src.name})"
            )
            todo.append((src, zoom, missing))
        total = sum(len(m) for _, _, m in todo)
        if dry_run or total == 0:
            return
        if total > max_tiles:
            raise ValueError(
                f"{total} tiles to download, more than --max-tiles {max_tiles}; "
                "use a smaller range or a lower zoom, or raise --max-tiles if the source allows"
            )
        failed = []
        for src, zoom, missing in todo:
            n = len(missing)
            result = download(
                src, zoom, missing, user_agent=user_agent or USER_AGENT,
                progress=lambda i, n=n: typer.echo(f"tile {i}/{n}", err=True),
            )  # fmt: skip
            typer.echo(f"{src.name}, zoom {zoom}: downloaded {result.fetched}")
            failed += result.failed
        for z, x, y, why in failed[:10]:
            typer.echo(f"failed: zoom {z} tile {x},{y}: {why}", err=True)
        if failed:
            raise typer.Exit(1)


scene_app = typer.Typer(
    no_args_is_help=True,
    rich_markup_mode=MARKUP,
    help="3D replay from an outside camera: aircraft, trails, ground and sky. A scene is "
    "described by one TOML file (--scene; see docs/SCENE.md) or by options alone. Options "
    "given on the command line override the scene file, which overrides the built-in "
    "defaults. Rendering needs the extra flight-replay[scene] and a GPU (or a software Vulkan "
    "driver); `scene check` and `scene cameras` need no GPU.",
)
app.add_typer(scene_app, name="scene")

AcmiArg = Annotated[
    Path | None,
    typer.Argument(
        help="Tacview ACMI 2.2 text file (.acmi). Overrides the scene file's input; "
        "optional when the scene file names one."
    ),
]
SceneOpt = Annotated[
    Path | None,
    typer.Option("--scene", "-s", help="Scene file (TOML); the other options override it."),
]
ModelOpt = Annotated[
    Path | None,
    typer.Option(
        "--model",
        "-m",
        help="Aircraft mesh (GLB/glTF, OBJ, STL, PLY) in metres, for every aircraft "
        "(replaces the scene file's models). Default: a plain placeholder.",
    ),
]
NoseOpt = Annotated[
    str | None,
    typer.Option(
        help="With --model: model axis that points to the nose: +x, -x, +y ... Default: +x."
    ),
]
UpOpt = Annotated[
    str | None,
    typer.Option(
        help="With --model: model axis that points to the top of the aircraft. Default: +z."
    ),
]
ScaleOpt = Annotated[
    float | None,
    typer.Option(
        min=0.01, help="Draw every aircraft this many times larger than life. Default: 1."
    ),
]
SpanOpt = Annotated[
    float | None,
    typer.Option(min=0.1, help="Wing span of the placeholder model, metres. Default: 2."),
]
TrailOpt = Annotated[
    float | None,
    typer.Option(
        min=0, help="Trail length of every aircraft, seconds of flight; 0 = none. Default: 10."
    ),
]
SceneCameraOpt = Annotated[
    str | None,
    typer.Option(
        help="Camera mode for the whole time, replacing the scene file's shots: "
        "orbit, fit, chase, fixed, top (`flight-replay scene cameras` lists their options). "
        "Default: the scene file's shots, else orbit."
    ),
]
_IN_SHOTS = " Set in every shot whose camera has it."
TargetOpt = Annotated[
    str | None,
    typer.Option(
        help="Aircraft the camera looks at, by its ACMI id. Default: the first." + _IN_SHOTS
    ),
]
RangeOpt = Annotated[
    float | None,
    typer.Option("--range", min=0.5, help="Camera distance, metres. Default: 30." + _IN_SHOTS),
]
BearingOpt = Annotated[
    float | None,
    typer.Option(
        help="Where the camera stands, seen from the aircraft: degrees from north (orbit, "
        "fit) or clockwise from straight behind seen from above, + to the aircraft's left "
        "(chase). Default: 200, chase 0." + _IN_SHOTS
    ),
]
ElevationOpt = Annotated[
    float | None,
    typer.Option(
        min=-89,
        max=89.9,
        help="Camera height angle above the aircraft, degrees. Default: 20." + _IN_SHOTS,
    ),
]
FovOpt = Annotated[
    float | None,
    typer.Option(min=1, max=150, help="Vertical field of view, degrees. Default: 40." + _IN_SHOTS),
]
TurnOpt = Annotated[
    float | None,
    typer.Option(
        help="Orbit circling rate, degrees per second of flight. Default: 0." + _IN_SHOTS,
    ),
]
GroundOpt = Annotated[
    float | None,
    typer.Option(help="Ground level, metres AMSL (default: the file's reference, usually 0)."),
]
SceneBgOpt = Annotated[
    str | None, typer.Option(help="Sky and ground: " + ", ".join(PALETTES) + ". Default: clear.")
]
SceneSizeOpt = Annotated[
    str | None, typer.Option(help="Frame size WIDTHxHEIGHT. Default: 1920x1080.")
]
NoOverlayOpt = Annotated[
    bool,
    typer.Option(
        "--no-overlay",
        help="Leave out the 2D overlay (labels, line of sight, title, clock) the scene file's "
        "[overlay] table asks for.",
    ),
]


def _scene_extra():
    try:
        import pygfx  # noqa: F401
        import trimesh  # noqa: F401
    except ModuleNotFoundError as e:
        raise ValueError(
            f"the 3D scene needs the extra packages ({e.name} is missing): "
            "install flight-replay[scene]"
        ) from None


def _load_scene(scene: Path | None, overrides):
    """A duel scene, or a fleet scene when the scene file has [tracks]."""
    from flight_replay.scene.config import load_scene

    if overrides.palette is not None and overrides.palette not in PALETTES:
        choices = ", ".join(PALETTES)
        raise ValueError(f"unknown background {overrides.palette!r}; choose from {choices}")
    from flight_replay.scene.fleet.config import peek

    if peek(scene) is not None:
        return _load_fleet(scene, overrides)
    return load_scene(scene, overrides)


def _load_fleet(scene: Path, o):
    """A fleet scene with the command-line options that apply to it over the file."""
    import dataclasses

    from flight_replay.scene.config import Overrides, SceneError, apply_overrides, name_flags
    from flight_replay.scene.fleet.config import load_fleet_scene, read_fleet_data

    duel_only = {
        "the ACMI argument": o.input, "--model": o.model, "--nose": o.nose, "--up": o.up,
        "--scale": o.scale, "--span": o.span, "--trail": o.trail, "--ground": o.ground,
    }  # fmt: skip
    given = [k for k, v in duel_only.items() if v is not None]
    if given:
        raise ValueError(
            f"{', '.join(given)}: not for a fleet scene (the scene file has [tracks]); set the "
            "fleet's model and trail in its [fleet] and [models.NAME] tables"
        )
    data = read_fleet_data(scene)
    panels = [p for p in data.get("panel") or [] if isinstance(p, dict)]
    if o.camera:
        for p in panels:  # --camera replaces the shots for the whole time, in every panel
            p.pop("shot", None)
    if not data.get("shot") and (o.shot or o.camera):
        data["shot"] = [{"camera": "follow"}]
    data = apply_overrides(data, dataclasses.replace(o, shot={}))
    if o.shot:
        # the camera options go into every shot of the frame: the scene's and the panels' own
        panels = [p for p in data.get("panel") or [] if isinstance(p, dict)]
        own = [p for p in panels if p.get("shot") is not None]
        for p in own:
            if not p["shot"]:
                p["shot"] = [{"camera": "follow"}]
        lists = ([data["shot"]] if len(own) < max(len(panels), 1) else []) + [
            p["shot"] for p in own
        ]
        done = apply_overrides({"shot": [s for shots in lists for s in shots]},
                               Overrides(shot=o.shot))["shot"]  # fmt: skip
        k = 0
        for shots in lists:
            shots[:] = done[k : k + len(shots)]
            k += len(shots)
    if o.no_overlay:
        data.setdefault("annotations", {})["show"] = False
    try:
        return load_fleet_scene(scene, data)
    except SceneError as e:
        raise SceneError(name_flags(str(e), o)) from None


def _scene_inputs(scene_path: Path | None, s, acmi: Path | None = None, model=None) -> list:
    """What a scene command reads, as (what, path) pairs for ``_out``: the scene
    file, the ACMI or track files and the model files."""
    items = [("the scene file", scene_path), ("the ACMI file", acmi), ("the model file", model)]
    if getattr(s, "is_fleet", False):
        configs = [p.config for p in s.panels]
        items += [("the track file", c.tracks.file) for c in configs]
    else:
        configs = [s.config]
        items.append(("the ACMI file", s.file.path))
    from flight_replay.scene.model import model_files

    for c in configs:
        for m in c.models.values():
            if m.file:
                f, *named = model_files(m.file)
                items += [("a model file", f), *(("a file the model file names", p) for p in named)]
    if model is not None:
        items += [("a file the model file names", p) for p in model_files(model)[1:]]
    return items


def _overrides(acmi, model, nose, up, scale, span, trail, camera, target, range_m, bearing,
               elevation, fov, turn_rate, ground, background, size, no_overlay=False,
               **output):  # fmt: skip
    from flight_replay.scene.config import Overrides

    shot = {
        "target": target, "range": range_m, "bearing": bearing, "elevation": elevation,
        "fov": fov, "turn_rate": turn_rate,
    }  # fmt: skip
    return Overrides(
        input=acmi, size=size, palette=background, ground=ground, model=model, nose=nose,
        up=up, span=span, scale=scale, trail=trail, camera=camera, no_overlay=no_overlay,
        shot={k: v for k, v in shot.items() if v is not None}, **output,
    )  # fmt: skip


@scene_app.command(name="frame")
def scene_frame(
    acmi: AcmiArg = None,
    at: Annotated[
        float | None,
        typer.Option(
            "--at",
            help="Flight time, seconds from the file's start (at a hold: its first frame).",
        ),
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="PNG file to write.")] = ...,
    video: Annotated[
        float | None,
        typer.Option(
            "--video",
            help="Video time instead of --at: seconds from the clip's first frame, with its "
            "slow motion and holds ([[tempo]], [[hold]]); reaches the frames inside a hold.",
        ),
    ] = None,
    scene: SceneOpt = None,
    camera: SceneCameraOpt = None,
    target: TargetOpt = None,
    range_m: RangeOpt = None,
    bearing: BearingOpt = None,
    elevation: ElevationOpt = None,
    fov: FovOpt = None,
    turn_rate: TurnOpt = None,
    model: ModelOpt = None,
    nose: NoseOpt = None,
    up: UpOpt = None,
    scale: ScaleOpt = None,
    span: SpanOpt = None,
    trail: TrailOpt = None,
    ground: GroundOpt = None,
    background: SceneBgOpt = None,
    size: SceneSizeOpt = None,
    no_overlay: NoOverlayOpt = False,
) -> None:
    """Render one frame of the 3D scene, to check a shot before a clip.

    The frame shows the shot that is active at --at (blended, if it is
    within a shot's blend) and the overlay, exactly as the clip shows them
    then. --video picks the frame by its time in the clip's video instead.
    """
    from flight_replay.preview import save_png
    from flight_replay.scene.clip import render_frame

    with _errors():
        _scene_extra()
        s = _load_scene(
            scene,
            _overrides(
                acmi, model, nose, up, scale, span, trail, camera, target, range_m, bearing,
                elevation, fov, turn_rate, ground, background, size, no_overlay,
            ),
        )  # fmt: skip
        _out(out, "picture", _scene_inputs(scene, s, acmi, model))
        tm = s.tempo
        if (at is None) == (video is None):
            raise ValueError("give the frame's time with either --at (flight) or --video")
        if at is not None:
            if not 0.0 <= at <= s.file.duration:
                raise ValueError(f"--at must be within 0 to {s.file.duration:.1f} s (file length)")
            pace = tm.flight_to_pace(at, s.start, s.end, s.fps)  # the clip's frame there
        else:
            length = s.video_s
            if not 0.0 <= video <= length:
                raise ValueError(f"--video must be within 0 to {length:.2f} s (the clip's video)")
            pace = tm.video_to_pace(video, s.start)
        t = float(tm.flight(pace))
        renderer = s.renderer()
        save_png(render_frame(renderer, pace, s.overlay(renderer)), out)
        director = renderer.director
        i = director.active(t)
        share = director.blending(t, pace)
        blend = "" if share is None else f", {share:.0%} blended from shot {i}"
        when = f"t = {t:g} s"
        if not tm.identity:
            from flight_replay.scene.tempo import rate_text

            held = tm.held(pace)
            rate = "hold" if held is not None else rate_text(tm.rate(pace) or 0.0, "decimal")
            when += f", video {(pace - tm.clip_span(s.start, s.end)[0]) / s.speed:.3f} s, {rate}"
    typer.echo(f"wrote {out} ({when}: shot {i + 1}, {s.shots[i].camera.name}{blend})", err=True)


@scene_app.command(name="clip")
def scene_clip(
    acmi: AcmiArg = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="MP4 file to write.")] = ...,
    scene: SceneOpt = None,
    start: Annotated[
        float | None,
        typer.Option("--from", help="Start, flight seconds from the file's start. Default: 0."),
    ] = None,
    end: Annotated[
        float | None, typer.Option("--to", help="End, flight seconds. Default: the file's end.")
    ] = None,
    speed: Annotated[
        float | None,
        typer.Option(
            min=0.01, help="Playback speed: 2 shows the flight twice as fast. Default: 1."
        ),
    ] = None,
    fps: Annotated[
        float | None, typer.Option(min=1, max=240, help="Frames per second. Default: 30.")
    ] = None,
    encoder: ClipEncoderOpt = "auto",
    camera: SceneCameraOpt = None,
    target: TargetOpt = None,
    range_m: RangeOpt = None,
    bearing: BearingOpt = None,
    elevation: ElevationOpt = None,
    fov: FovOpt = None,
    turn_rate: TurnOpt = None,
    model: ModelOpt = None,
    nose: NoseOpt = None,
    up: UpOpt = None,
    scale: ScaleOpt = None,
    span: SpanOpt = None,
    trail: TrailOpt = None,
    ground: GroundOpt = None,
    background: SceneBgOpt = None,
    size: SceneSizeOpt = None,
    no_overlay: NoOverlayOpt = False,
    jobs: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Processes making frames side by side, each with its own renderer on the GPU "
            "(default: 4, fewer on a small machine; 1: this process alone). The frames are the "
            "same either way. Each takes about one CPU core and 0.5 GB of GPU memory, and "
            "starts in 2 to 5 s: on a busy machine (load average near the core count, GPU in "
            "use) 1 or 2 is as fast; on an idle one more can help.",
        ),
    ] = None,
) -> None:
    """Render a stretch of the flight as a 3D scene video (H.264 MP4).

    Rendering does not wait for the clock: the time it takes depends on the
    number of frames only.
    """
    from flight_replay.video.encode import choose_encoder, ffmpeg_path

    with _errors():
        _scene_extra()
        ffmpeg_path()
        encoder, note = choose_encoder(encoder)
        typer.echo(note, err=True)
        s = _load_scene(
            scene,
            _overrides(
                acmi, model, nose, up, scale, span, trail, camera, target, range_m, bearing,
                elevation, fov, turn_rate, ground, background, size, no_overlay,
                start=start, end=end, speed=speed, fps=fps,
            ),
        )  # fmt: skip
        _out(out, "video", _scene_inputs(scene, s, acmi, model))
        from flight_replay.scene.clip import render_scene_clip
        from flight_replay.scene.pool import default_jobs, jobs_note

        jobs = jobs or default_jobs()
        typer.echo(jobs_note(jobs), err=True)
        stats = render_scene_clip(
            s, out, encoder, progress=lambda i, n: typer.echo(f"frame {i}/{n}", err=True),
            jobs=jobs,
        )  # fmt: skip
    typer.echo(
        f"wrote {out} ({stats.frames} frames, {stats.video_s:.1f} s of video showing "
        f"{stats.flight_s:.1f} s of flight, made in {stats.wall_s:.1f} s)",
        err=True,
    )


@scene_app.command(name="preview")
def scene_preview(
    acmi: AcmiArg = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="PNG file to write.")] = ...,
    scene: SceneOpt = None,
    count: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Number of panels, spread evenly with both ends included. Default: 12 "
            "(a strip: 12).",
        ),
    ] = None,
    every: Annotated[
        float | None,
        typer.Option(
            min=0.001,
            help="Seconds between panels, instead of --count. In a strip: the step between "
            "frames (default: one video frame). With slow motion or holds these are video "
            "seconds times the speed (flight seconds at the normal rate).",
        ),
    ] = None,
    start: Annotated[
        float | None,
        typer.Option("--from", help="First panel, flight seconds. Default: the clip's start."),
    ] = None,
    end: Annotated[
        float | None,
        typer.Option("--to", help="Last panel, flight seconds. Default: the clip's end."),
    ] = None,
    strip: Annotated[
        float | None,
        typer.Option(
            help="Consecutive frames around this flight time instead of the whole clip, to "
            "judge a blend or a label move."
        ),
    ] = None,
    at: Annotated[
        str | None,
        typer.Option(
            "--at",
            help="Panels at these flight times (comma-separated, e.g. the times "
            "`scene events` gives), instead of evenly spread ones.",
        ),
    ] = None,
    events: Annotated[
        bool,
        typer.Option(
            "--events/--no-events",
            help="Mark the fight's scoring intervals, merges and win under the timeline.",
        ),
    ] = True,
    video: Annotated[
        bool,
        typer.Option(
            "--video",
            help="--at and --strip are video seconds from the clip's first frame (with its "
            "slow motion and holds), not flight seconds: to see frames inside a hold.",
        ),
    ] = False,
    panel_width: Annotated[
        int, typer.Option(min=64, max=1920, help="Width of each panel, pixels.")
    ] = 480,
    columns: Annotated[int, typer.Option(min=1, help="Panels per row.")] = 4,
    overlay: Annotated[
        bool, typer.Option("--overlay/--no-overlay", help="Draw the scene file's [overlay].")
    ] = True,
    supersample: Annotated[
        float, typer.Option(min=0.5, max=4, help="Samples per pixel each way (1 = cheapest).")
    ] = 1.0,
) -> None:
    """Render a contact sheet of the clip, to check its shots in seconds.

    Small panels (the clip's frames at those times, only smaller), each
    captioned with its number, flight time, shot number and camera, and
    during a blend the share done; a panel whose shot changed is marked CUT
    or NEW (through a blend). A timeline of the shots runs across the top
    with a tick for each panel. With slow motion or holds, evenly spread
    panels are spread over the video, each caption names its rate or hold,
    and the timeline shows the ranges and holds.
    """
    from flight_replay.preview import save_png
    from flight_replay.scene.config import Overrides
    from flight_replay.scene.sheet import render_sheet, sheet_times, strip_times
    from flight_replay.scene.tempo import on_grid

    with _errors():
        _scene_extra()
        s = _load_scene(scene, Overrides(input=acmi, no_overlay=not overlay))
        _out(out, "picture", _scene_inputs(scene, s, acmi))
        lo = s.start if start is None else start
        hi = s.end if end is None else end
        if not 0.0 <= lo < hi <= s.file.duration + 1e-9:
            raise ValueError(
                f"--from and --to must lie within 0 to {s.file.duration:.2f} s, from before to"
            )
        # Panels are chosen by pace (video time at the normal rate; the flight time
        # unless the scene has slow motion or holds, scene/tempo.py).
        tm = getattr(s, "tempo", None)
        if tm is None or tm.identity:
            from flight_replay.scene.tempo import TimeMap

            tm = TimeMap(speed=s.speed)
        p_lo, p_hi = tm.pace(lo, "left"), tm.pace(hi, "right")
        length = tm.video_length(s.start, s.end)

        def pace_of(x: float, what: str) -> float:
            if video:
                if not 0.0 <= x <= length + 1e-9:
                    raise ValueError(f"{what} needs video times within 0 to {length:.2f} s")
                return tm.video_to_pace(x, s.start)  # the frame rule (scene/tempo.py)
            if not 0.0 <= x <= s.file.duration:
                raise ValueError(f"{what} needs times within 0 to {s.file.duration:.2f} s")
            return tm.flight_to_pace(x, s.start, s.end, s.fps)

        name = scene.name if scene else s.file.path.name
        unit = "s of video" if video else "s"
        if at is not None:
            given = sorted(float(x) for x in at.split(",") if x.strip())
            if not given:
                raise ValueError("--at needs at least one time")
            times = [pace_of(x, "--at") for x in given]
            title = f"{name}: {len(times)} panels at chosen times"
            span = (min(lo, float(tm.flight(times[0]))), max(hi, float(tm.flight(times[-1]))))
        elif strip is not None:
            step = every or s.speed / s.fps
            times = strip_times(pace_of(strip, "--strip"), step, count or 12, p_lo, p_hi)
            title = f"{name}: strip around {strip:g} {unit}, every {step:.3g} s"
            span = (float(tm.flight(times[0])), float(tm.flight(times[-1])))
            if span[1] - span[0] < 0.2:  # a strip inside a hold: show where it is
                span = (max(0.0, span[0] - 0.5), min(s.file.duration, span[1] + 0.5))
        else:
            times = sheet_times(p_lo, p_hi, count, every)
            title = f"{name}: {len(times)} panels, {lo:.2f} - {hi:.2f} s"
            if not tm.identity:
                title += f" ({(p_hi - p_lo) / s.speed:.2f} s of video)"
            span = (lo, hi)
        fleet = getattr(s, "is_fleet", False)
        times = [float(x) for x in on_grid(np.asarray(times, float))]  # frame times (tempo.py)
        rgba, took = render_sheet(
            s, times, panel_width, columns, overlay, supersample, title, span,
            events and not fleet,
        )  # fmt: skip
        save_png(rgba, out)
    typer.echo(
        f"wrote {out} ({took.panels} panels in {took.total_s:.1f} s: set-up {took.setup_s:.1f} s, "
        f"overlay plan {took.plan_s:.1f} s, first frame {took.first_s:.1f} s, the others "
        f"{took.render_s:.1f} s)",
        err=True,
    )


@scene_app.command(name="check")
def scene_check(
    scene: Annotated[Path, typer.Argument(help="Scene file (TOML).")],
    acmi: Annotated[
        Path | None, typer.Option("--input", "-i", help="ACMI file instead of the file's input.")
    ] = None,
    max_eye_rate: Annotated[
        float,
        typer.Option(
            min=0.01,
            help="Warn about a blend whose eye moves faster than this many viewing distances "
            "(eye to the point looked at) per second of video.",
        ),
    ] = 1.0,
    max_turn_rate: Annotated[
        float,
        typer.Option(
            min=1,
            help="Warn about a blend whose view turns faster than this, degrees per "
            "second of video.",
        ),
    ] = 45.0,
    min_pixels: Annotated[
        float,
        typer.Option(
            min=0,
            help="Warn when an aircraft a shot frames is drawn smaller than this, pixels "
            "(diameter of its model's bounding sphere).",
        ),
    ] = 4.0,
) -> None:
    """Check a scene file against its ACMI file and print what will be rendered.

    Checks every key, that the objects exist, that the models load, that the
    shots are in order and inside the file. Then warns (without failing)
    about blends that move or turn the camera fast, with the blend length
    that would be comfortable; about aircraft a shot frames that leave the
    picture or are drawn very small, with the time ranges; and about shot
    changes during a scoring interval or at the win. Needs no GPU.
    """
    from flight_replay.scene import shotcheck
    from flight_replay.scene.config import Overrides, load_scene
    from flight_replay.scene.fleet.config import peek

    if peek(scene) is not None:
        with _errors():
            warnings = _check_fleet(scene, acmi, max_eye_rate, max_turn_rate)
        typer.echo(f"ok, {len(warnings)} warnings" if warnings else "ok", err=True)
        return
    with _errors():
        s = load_scene(scene, Overrides(input=acmi))
        try:
            models = s.load_models()
        except ModuleNotFoundError as e:
            raise ValueError(
                f"loading models needs flight-replay[scene] ({e.name} is missing)"
            ) from None
        typer.echo(f"scene     {scene}")
        typer.echo(s.summary())
        for name, m in models.items():
            typer.echo(
                f"model     {name}: {m.triangles} triangles, span {m.span:.2f} m, "
                f"radius {m.radius:.2f} m from its origin"
            )
        tracks = s.tracks(models)
        director = s.director()
        rates = shotcheck.blend_rates(director, tracks, s.speed, max_eye_rate, max_turn_rate)
        lost = shotcheck.lost_aircraft(director, tracks, s.size, s.start, s.end, min_pixels)
        for r in rates:
            typer.echo(
                f"blend     into shot {r.shot + 1}: {r.length:g} s, eye up to {r.eye:.1f} "
                f"view distances/s, turn up to {r.turn:.0f} deg/s"
            )
        from flight_replay.scene.events import fight_events, from_scene

        warnings = shotcheck.describe(
            director, rates, lost, {a.key: a.name for a in s.aircraft}, s.shot_end,
            max_eye_rate, max_turn_rate,
        )  # fmt: skip
        warnings += shotcheck.changes_in_scoring(director, fight_events(from_scene(s)))
        warnings += shotcheck.tempo_in_blends(director)
        for w in warnings:
            typer.echo(f"warning   {w}")
    typer.echo(f"ok, {len(warnings)} warnings" if warnings else "ok", err=True)


def _check_fleet(scene: Path, acmi, max_eye_rate: float, max_turn_rate: float) -> list[str]:
    """`scene check` of a fleet scene: summary, model, blend warnings."""
    from flight_replay.scene import shotcheck
    from flight_replay.scene.config import Overrides

    s = _load_fleet(scene, Overrides(input=acmi))
    try:
        models = s.load_models()
    except ModuleNotFoundError as e:
        raise ValueError(
            f"loading models needs flight-replay[scene] ({e.name} is missing)"
        ) from None
    typer.echo(f"scene     {scene}")
    typer.echo(s.summary())
    many = len(s.panels) > 1
    warnings = []
    for k, model in enumerate(models):
        head = f"panel {k + 1}: " if many else ""
        typer.echo(
            f"model     {head}{model.triangles} triangles as drawn for the fleet, span "
            f"{model.span:.2f} m"
        )
        # each panel's shots on its own flights, at its own shape
        director = s.director(k)
        tracks = s.tracks(model, panel=k)
        rates = shotcheck.blend_rates(director, tracks, s.speed, max_eye_rate, max_turn_rate)
        for r in rates:
            typer.echo(
                f"blend     {head}into shot {r.shot + 1}: {r.length:g} s, eye up to "
                f"{r.eye:.1f} view distances/s, turn up to {r.turn:.0f} deg/s"
            )
        found = shotcheck.describe(
            director, rates, [], {}, lambda i, k=k: s.panel_shot_end(k, i), max_eye_rate,
            max_turn_rate,
        )  # fmt: skip
        warnings += [f"{head}{w}" for w in found]
    for w in warnings:
        typer.echo(f"warning   {w}")
    return warnings


@scene_app.command(name="events")
def scene_events(
    source: Annotated[
        Path, typer.Argument(help="Scene file (TOML) or ACMI file (.acmi, .txt.acmi).")
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Print the facts as JSON.")] = False,
    pair: Annotated[
        str | None,
        typer.Option(
            help="The duel's two aircraft, ACMI ids separated by a comma (default: the scene "
            "file's [scoring] pair, else the first two shown)."
        ),
    ] = None,
) -> None:
    """Print the facts of a fight, for planning its shots. Needs no GPU.

    Per aircraft: data span, height above ground and altitude, speed, peak
    load factor, turns and reversals. For the duel: closest approach, when
    the range crosses the zone's limits, scoring intervals and who scores,
    time on target, the winner and when, merges, who is behind whom. And
    the extent of the fight in metres. Facts only: no shot is suggested.
    With an ACMI file alone, every object with a position is an aircraft,
    the ground is the file's reference and the scoring rule is the default
    (or the file's own scoring channels).
    """
    from flight_replay.scene.config import Overrides, load_scene
    from flight_replay.scene.events import events_text, fight_events, from_scene
    from flight_replay.scene.fleet.config import peek

    with _errors():
        if source.suffix.lower() == ".toml" and peek(source) is not None:
            raise ValueError(
                f"{source} is a fleet scene (it has [tracks]): `scene events` reads the fight "
                "of a duel scene or an ACMI file, so it does not apply here"
            )
        if source.suffix.lower() == ".toml":
            s = load_scene(source)
        else:
            s = load_scene(None, Overrides(input=source))
        keys = None
        if pair is not None:
            keys = tuple(k.strip() for k in pair.split(","))
            if len(keys) != 2 or not all(keys):
                raise ValueError(f"--pair needs two ACMI ids separated by a comma, got {pair!r}")
        ev = fight_events(from_scene(s, keys, clip=source.suffix.lower() == ".toml"))
    if as_json:
        typer.echo(json.dumps(ev, indent=2, ensure_ascii=False))
    else:
        typer.echo(events_text(ev))


@scene_app.command(name="cameras")
def scene_cameras(
    as_json: Annotated[bool, typer.Option("--json", help="Print the list as JSON.")] = False,
) -> None:
    """List the camera modes a shot of a scene file can use, with their options."""
    from flight_replay.scene.camera import describe_cameras

    items = describe_cameras()
    if as_json:
        typer.echo(json.dumps(items, indent=2, ensure_ascii=False, default=str))
        return
    typer.echo(
        "Every [[shot]] also takes: from (start, s), camera (the mode), blend (s, 0 = cut),\n"
        "blend_keep (true: during the blend keep both shots' aircraft in view).\n"
    )
    for item in items:
        typer.echo(item["camera"])
        typer.echo(f"  {item['summary']}")
        for o in item["options"]:
            default = json.dumps(o["default"], ensure_ascii=False, default=str)
            line = f"    {o['name']} = {default}"
            typer.echo(f"{line:<34} {o['type']:<22} {o['help']}".rstrip())
        typer.echo("")


@scene_app.command(name="fleet")
def scene_fleet(
    as_json: Annotated[bool, typer.Option("--json", help="Print the list as JSON.")] = False,
) -> None:
    """List the tables and options of a fleet scene file ([tracks], [fleet], ...).

    A scene file with a [tracks] table shows many flights from a track file
    in local metres (docs/TRACKS.md) instead of an ACMI file; scene frame,
    clip, preview and check take it as they take a duel scene.
    """
    from flight_replay.scene.fleet.config import describe_fleet

    items = describe_fleet()
    if as_json:
        typer.echo(json.dumps(items, indent=2, ensure_ascii=False, default=str))
        return
    for item in items:
        typer.echo(f"[{item['table']}]")
        typer.echo(f"  {item['summary']}")
        for o in item["options"]:
            default = json.dumps(o["default"], ensure_ascii=False, default=str)
            line = f"    {o['name']} = {default}"
            typer.echo(f"{line:<44} {o['help']}".rstrip())
        typer.echo("")


@scene_app.command(name="overlay")
def scene_overlay(
    as_json: Annotated[bool, typer.Option("--json", help="Print the list as JSON.")] = False,
) -> None:
    """List the tables and options of a scene file's [overlay] (the 2D layer)."""
    from flight_replay.scene.overlay.config import describe_overlay

    items = describe_overlay()
    if as_json:
        typer.echo(json.dumps(items, indent=2, ensure_ascii=False, default=str))
        return
    for item in items:
        typer.echo(f"[{item['table']}]")
        typer.echo(f"  {item['summary']}")
        for o in item["options"]:
            default = json.dumps(o["default"], ensure_ascii=False, default=str)
            line = f"    {o['name']} = {default}"
            typer.echo(f"{line:<44} {o['help']}".rstrip())
        typer.echo("")


model_app = typer.Typer(
    no_args_is_help=True,
    rich_markup_mode=MARKUP,
    help="Make an aircraft mesh from CAD (STEP), once per model. Needs the extra "
    "flight-replay[cad]. The scene then loads the mesh with `scene ... --model`.",
)
app.add_typer(model_app, name="model")

StepArg = Annotated[Path, typer.Argument(help="CAD file (.step, .stp)")]


def _box_text(bounds) -> str:
    lo, hi = bounds
    return " x ".join(f"{h - l_:.3f}" for l_, h in zip(lo, hi, strict=True))


@model_app.command(name="parts")
def model_parts(src: StepArg) -> None:
    """List the solids of a STEP file, to choose what to leave out.

    A part that lies inside another one's box is often a leftover body of the
    CAD model; the last column names such parts.
    """
    from flight_replay.scene.convert import CadDependencyError, list_parts

    with _errors():
        try:
            parts = list_parts(src)
        except CadDependencyError as e:
            raise ValueError(str(e)) from None
    typer.echo(f"{'#':>3}  {'size x, y, z (m)':<24}{'faces':>6}  name  [inside]")
    for part in parts:
        inside = ", ".join(f"#{i} {f:.0%}" for i, f in part.overlaps)
        typer.echo(
            f"{part.index:>3}  {_box_text(part.bounds_m):<24}{part.faces:>6}  {part.name}"
            + (f"  [{inside}]" if inside else "")
        )


@model_app.command(name="convert")
def model_convert(
    src: StepArg,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="GLB file to write. Default: a file in $FLIGHT_REPLAY_DATA/models/<name>/ that "
            "is made once and reused while the STEP file and the options stay the same.",
        ),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option("--exclude", "-x", help="Part to leave out, by number or name. Repeatable."),
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option("--include", "-i", help="Convert only these parts. Repeatable."),
    ] = None,
    max_triangles: Annotated[
        int, typer.Option(min=200, help="Triangle budget for the whole model.")
    ] = 150_000,
    crease_angle: Annotated[
        float, typer.Option(min=0, max=180, help="Edges sharper than this stay sharp, degrees.")
    ] = 35.0,
    unit_m: Annotated[
        float | None,
        typer.Option(help="Length of one file unit in metres (default: as the file says)."),
    ] = None,
) -> None:
    """Convert a STEP file to a mesh in metres, keeping the CAD axes.

    Prints the mesh file, its size and a guess of the axes; give the scene the
    nose and up axes with --nose and --up.
    """
    from flight_replay.cache import cache_root, data_dir
    from flight_replay.scene.convert import (
        CadDependencyError,
        ConversionReport,
        convert_step,
        ensure_mesh,
        report_path,
    )

    options = {
        "max_triangles": max_triangles, "crease_angle": crease_angle, "unit_m": unit_m,
        "exclude": tuple(exclude or ()), "include": tuple(include) if include else None,
    }  # fmt: skip
    with _errors():
        if out is not None:
            _out(out, "mesh", [("the CAD file", src)])
        try:
            if out is None:
                folder = (data_dir() or cache_root()) / "models" / src.stem
                glb = ensure_mesh(src, folder, **options)
            else:
                glb = Path(convert_step(src, out, **options).output)
        except CadDependencyError as e:
            raise ValueError(str(e)) from None
        report = ConversionReport.from_json(report_path(glb).read_text(encoding="utf-8"))
    typer.echo(str(glb))
    size = " x ".join(f"{e:.3f}" for e in report.extents_m)
    typer.echo(f"{report.triangles} triangles, {len(report.parts)} parts, {size} m", err=True)
    guess = report.axis_guess or {}
    if guess.get("span_axis"):
        nose, up = guess.get("nose_line") or "?", guess.get("up_line") or "?"
        typer.echo(
            f"axes (a guess from the shape, check it with one frame): span along "
            f"{guess['span_axis']}, nose along {nose}, top along {up}; which end is the "
            "nose and which side is up is not guessed",
            err=True,
        )


# The HUD commands were top-level before 0.4.0 (under the name flight-hud). The old
# forms still work, hidden from the help, with a note naming the new form; they and
# the flight-hud command will be removed in a later version.
HUD_COMMANDS = {
    "frame": frame, "sheet": sheet, "clip": clip, "sync": sync, "calibrate": calibrate,
    "check": check, "render": render, "tiles": get_tiles, "elements": list_elements,
}  # fmt: skip
_prog = "flight-replay"  # the name the command was run as, for the notes


def _old_form(name: str, command):
    @functools.wraps(command)
    def alias(*args, **kwargs):
        typer.echo(
            f"note: `{_prog} {name}` is now `flight-replay hud {name}`; "
            "the old form will be removed in a later version",
            err=True,
        )
        return command(*args, **kwargs)

    return alias


for _name, _command in HUD_COMMANDS.items():
    app.command(name=_name, hidden=True)(_old_form(_name, _command))


class _errors:
    """Turn expected failures into a one-line message and exit code 2."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            return False
        if isinstance(
            exc,
            FileNotFoundError
            | ProfileError
            | LayoutError
            | ValueError
            | ULogException
            | FfmpegError
            | MapError,
        ):
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2) from None
        return False


def main() -> None:
    app(prog_name="flight-replay")


def main_old_name() -> None:
    """The ``flight-hud`` command: the former name, kept for one release."""
    global _prog
    _prog = "flight-hud"
    args = sys.argv[1:]
    if not (args and args[0] in HUD_COMMANDS):  # those print their own note
        typer.echo(
            "note: `flight-hud` is now `flight-replay`; "
            "the old name will be removed in a later version",
            err=True,
        )
    app(prog_name="flight-replay")

"""Command-line entry point: ``flight-hud``."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from pyulog.core import ULogException

from flight_hud import __version__
from flight_hud.channels.mapping import ProfileError, stock_profile
from flight_hud.channels.registry import CHANNELS, GROUPS, Kind
from flight_hud.hud.background import PALETTES
from flight_hud.hud.elements.moving_map import MapError, MovingMap
from flight_hud.hud.layout import LayoutError, check_unit_sets, load_layout
from flight_hud.source.report import build_report, format_report
from flight_hud.source.ulog import load_ulog
from flight_hud.timeline import build_flight, load_flight, resolve_profile
from flight_hud.video.encode import FfmpegError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="HUD overlay for flight videos from PX4 ULog.",
)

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


def _layout(path: Path | None, units: str | None):
    layout = load_layout(path)
    if units is not None:
        names = [u.strip() for u in units.split(",") if u.strip()]
        check_unit_sets(names)
        layout = layout.model_copy(update={"units": names})
    return layout


def _background(name: str) -> str | None:
    if name not in BACKGROUNDS:
        raise ValueError(f"unknown background {name!r}; choose from {', '.join(BACKGROUNDS)}")
    return None if name == "none" else name


def _version(value: bool) -> None:
    if value:
        typer.echo(f"flight-hud {__version__}")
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
        flight = load_flight(log, profile or [])
        if channels:
            names = [c.strip() for c in channels.split(",") if c.strip()]
            unknown = [n for n in names if n not in flight.resolutions]
            if unknown:
                raise ValueError(
                    "unknown channel(s): " + ", ".join(unknown) + " (see: flight-hud channels)"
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
    stream = out.open("w", newline="") if out else sys.stdout
    try:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in range(len(times)):
            writer.writerow(_cell(columns[i][row], label_index.get(i)) for i in range(len(columns)))
    finally:
        if out:
            stream.close()
    if out:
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


@app.command(name="elements")
def list_elements(
    layout: LayoutOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the list as JSON.")] = False,
) -> None:
    """List every HUD element type and its options (with --layout: its extensions too)."""
    from flight_hud.hud.catalogue import catalogue

    with _errors():
        if layout is not None:
            load_layout(layout)  # loads the layout's extensions
    items = catalogue()
    if as_json:
        typer.echo(json.dumps(items, indent=2, ensure_ascii=False, default=str))
        return
    for item in items:
        origin = "" if item["module"].startswith("flight_hud.") else "  (extension)"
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


@app.command()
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
    from flight_hud.preview import render_frame, save_png

    with _errors():
        flight = load_flight(log, profile or [])
        rgba = render_frame(
            flight, _layout(layout, units), at, _size(size), _background(background)
        )
        save_png(rgba, out)
    typer.echo(f"wrote {out}", err=True)


@app.command()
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
    from flight_hud.preview import contact_sheet, save_png

    with _errors():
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


@app.command()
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
    jobs: Annotated[
        int | None, typer.Option(min=1, help="Worker processes (default: about 3/4 of the CPUs).")
    ] = None,
) -> None:
    """Render a short HUD video over a synthetic background (H.264 MP4)."""
    from flight_hud.preview import render_clip
    from flight_hud.video.encode import ffmpeg_path

    with _errors():
        ffmpeg_path()
        flight = load_flight(log, profile or [])
        if not 0.0 <= start < end <= flight.duration:
            raise ValueError(
                f"--from/--to must satisfy 0 <= from < to <= {flight.duration:.1f} s (log length)"
            )
        n = render_clip(
            log, profile or [], _layout(layout, units), start, end, out, _size(size),
            _background(background), fps, jobs,
            progress=lambda i, n: typer.echo(f"frame {i}/{n}", err=True),
        )  # fmt: skip
    typer.echo(f"wrote {out} ({n} frames, {n / fps:.1f} s)", err=True)


@app.command(name="tiles")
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
    from flight_hud.map.tiles import PRESETS, USER_AGENT, cache_dir, download, tile_path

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
    app()

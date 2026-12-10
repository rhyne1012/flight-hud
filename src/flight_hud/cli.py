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
from flight_hud.source.report import build_report, format_report
from flight_hud.source.ulog import load_ulog
from flight_hud.timeline import build_flight, load_flight, resolve_profile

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


class _errors:
    """Turn expected failures into a one-line message and exit code 2."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            return False
        if isinstance(exc, FileNotFoundError | ProfileError | ValueError | ULogException):
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2) from None
        return False


def main() -> None:
    app()

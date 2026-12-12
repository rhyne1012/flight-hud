"""What a log contains, as seen by flight-replay: the ``inspect`` report.

The report is a plain dictionary (stable keys, JSON-serialisable) so an agent
can read it with ``--json``; ``format_report`` renders the same content as
text for people.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

import numpy as np

from flight_replay.channels.registry import CHANNELS, GROUPS
from flight_replay.source.ulog import DEBUG_TOPICS, RawLog, stock_topics
from flight_replay.timeline import FlightData

COVERAGE_RATE_HZ = 10.0

VEHICLE_TYPES = {1: "rotary wing", 2: "fixed wing", 3: "rover", 4: "airship"}

# Channels without which the core HUD cannot be drawn.
KEY_CHANNELS = ("roll", "pitch", "heading", "airspeed.ias", "alt.amsl", "vs")

LOW_ATTITUDE_RATE_HZ = 25.0


def build_report(raw: RawLog, flight: FlightData) -> dict:
    info = raw.info
    names = raw.names()
    stock = stock_topics()
    unknown = [n for n in names if n not in stock]
    debug = [n for n in names if n in DEBUG_TOPICS]

    channels = [_channel_entry(flight, name) for name in _channel_order(flight)]
    report = {
        "file": str(info.path),
        "system": {
            "name": info.sys_name,
            "hardware": info.hardware,
            "software_version": info.software_version,
            "software_hash": info.software_hash,
            "vehicle_type": _vehicle_type(raw),
        },
        "duration_s": round(info.duration_s, 3),
        "start_utc": _start_utc(flight),
        "topic_instances": len(raw.topics),
        "dropouts": {"count": info.dropouts, "total_s": round(info.dropout_s, 3)},
        "messages": dict(Counter(m.level for m in info.messages)),
        "flavour": {
            "kind": "custom" if unknown else "stock",
            "unknown_topics": unknown,
            "debug_topics": debug,
        },
        "profile": flight.profile,
        "channels": channels,
    }
    report["warnings"] = _warnings(report, flight)
    return report


def _channel_order(flight: FlightData) -> list[str]:
    registry = [c.name for g in GROUPS for c in CHANNELS.values() if c.group == g]
    user = sorted(n for n in flight.resolutions if n not in CHANNELS)
    return registry + user


def _channel_entry(flight: FlightData, name: str) -> dict:
    res = flight.resolutions[name]
    s = flight.series.get(name)
    spec = s.spec if s is not None else CHANNELS.get(name)
    entry = {
        "name": name,
        "group": spec.group if spec else "user",
        "unit": spec.unit if spec else None,
        "status": res.status,
        "source": res.source,
        "tried": list(res.tried),
        "note": res.note,
        "rate_hz": None,
        "start_s": None,
        "end_s": None,
        "coverage": 0.0,
    }
    if s is not None:
        grid = np.arange(0.0, flight.duration, 1.0 / COVERAGE_RATE_HZ)
        values = flight.sample_many(grid, [name])[name]
        ok = np.isfinite(values) if values.ndim == 1 else np.all(np.isfinite(values), axis=1)
        entry.update(
            rate_hz=round(s.rate_hz, 2),
            start_s=round(float(s.t[0]), 3),
            end_s=round(float(s.t[-1]), 3),
            coverage=round(float(ok.mean()) if len(ok) else 0.0, 3),
        )
    return entry


def _vehicle_type(raw: RawLog) -> str | None:
    status = raw.get("vehicle_status")
    if status is None or not status.has("vehicle_type") or len(status) == 0:
        return None
    code = int(status.fields["vehicle_type"][0])
    text = VEHICLE_TYPES.get(code, f"type {code}")
    if status.has("is_vtol") and int(status.fields["is_vtol"][0]):
        text = f"VTOL ({text})"
    return text


def _start_utc(flight: FlightData) -> str | None:
    s = flight.series.get("utc")
    if s is None:
        return None
    start = float(s.v[0] - s.t[0])
    return datetime.fromtimestamp(start, UTC).isoformat(timespec="milliseconds")


def _warnings(report: dict, flight: FlightData) -> list[str]:
    out: list[str] = []
    flavour = report["flavour"]
    if flavour["unknown_topics"]:
        out.append(
            "topics not defined by stock PX4 1.14-1.18: "
            + ", ".join(flavour["unknown_topics"])
            + "; their meaning is firmware specific, map fields in a user profile"
        )
    if flavour["debug_topics"]:
        out.append(
            "debug topics present ("
            + ", ".join(flavour["debug_topics"])
            + "); their content is firmware specific"
        )
    missing = [n for n in KEY_CHANNELS if not flight.has(n)]
    if missing:
        out.append("core HUD channels without data: " + ", ".join(missing))
    if flight.has("attitude.q") and flight["attitude.q"].rate_hz < LOW_ATTITUDE_RATE_HZ:
        out.append(
            f"attitude logged at {flight['attitude.q'].rate_hz:.0f} Hz; "
            "values between samples are interpolated"
        )
    if report["dropouts"]["count"]:
        d = report["dropouts"]
        out.append(f"{d['count']} logging dropouts, {d['total_s']} s in total")
    return out


def format_report(report: dict) -> str:
    sysinfo = report["system"]
    lines = [f"Log        {report['file']}"]
    parts = [
        f"{sysinfo['name'] or 'unknown system'} {sysinfo['software_version'] or ''}".strip(),
        (sysinfo["software_hash"] or "")[:12],
        sysinfo["hardware"],
        sysinfo["vehicle_type"],
    ]
    lines.append("System     " + ", ".join(p for p in parts if p))
    start = report["start_utc"]
    lines.append(
        f"Duration   {report['duration_s']:.1f} s"
        + (
            f", log start {start.replace('T', ' ').removesuffix('+00:00')} UTC"
            if start
            else ", log start time unknown (no GPS time)"
        )
    )
    d = report["dropouts"]
    lines.append(f"Topics     {report['topic_instances']} instances, {d['count']} dropouts")
    flavour = report["flavour"]
    if flavour["kind"] == "custom":
        lines.append("Flavour    custom: " + ", ".join(flavour["unknown_topics"]))
    else:
        lines.append("Flavour    stock")
    lines.append(f"Profile    {report['profile']}")

    width = max(len(c["name"]) for c in report["channels"])
    group = None
    for c in report["channels"]:
        if c["group"] != group:
            group = c["group"]
            lines.append("")
            lines.append(group)
        lines.append("  " + _channel_line(c, width))

    if report["warnings"]:
        lines.append("")
        lines.append("Warnings")
        lines.extend(f"  - {w}" for w in report["warnings"])
    return "\n".join(lines)


def _channel_line(c: dict, width: int) -> str:
    head = f"{c['name']:<{width}}  {c['unit'] or '':<6} {c['status']:<8}"
    if c["status"] in ("mapped", "derived"):
        span = f"{_secs(c['start_s'])} to {_secs(c['end_s'])} s"
        return (
            f"{head} {c['source']:<45} {c['rate_hz']:>7.1f} Hz  {span:>17}"
            f"  {100 * c['coverage']:>3.0f}%"
        )
    if c["status"] == "missing":
        text = "tried " + ", ".join(c["tried"])
        return f"{head} {text}" + (f" ({c['note']})" if c["note"] else "")
    return f"{head} {c['note'] or ''}".rstrip()


def _secs(x: float) -> str:
    """Seconds with one decimal; tiny negatives (state logged at start) print as 0.0."""
    return f"{0.0 if abs(x) < 0.05 else x:.1f}"

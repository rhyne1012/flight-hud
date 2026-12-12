import csv
import io
import json
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from tests.conftest import UTC0

runner = CliRunner()


def test_help_and_version():
    assert runner.invoke(app, ["--help"]).exit_code == 0
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and "flight-replay" in result.output


def test_inspect_text(flight_log):
    result = runner.invoke(app, ["inspect", flight_log])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "PX4 1.15.4 (dev)" in out
    assert "fixed wing" in out
    assert "Flavour    custom: my_custom_topic" in out
    assert "cmd.airspeed" in out and "tecs_status.equivalent_airspeed_sp" in out
    assert "battery.v" in out and "missing" in out


def test_inspect_json(flight_log):
    result = runner.invoke(app, ["inspect", flight_log, "--json"])
    assert result.exit_code == 0
    report = json.loads(result.output)
    assert report["flavour"] == {
        "kind": "custom",
        "unknown_topics": ["my_custom_topic"],
        "debug_topics": [],
    }
    channels = {c["name"]: c for c in report["channels"]}
    assert channels["roll"]["status"] == "derived"
    assert channels["roll"]["rate_hz"] == pytest.approx(20.0)
    assert channels["aoa"]["status"] == "unmapped"
    assert report["start_utc"].startswith("2026-05-28T")  # UTC0
    assert not any("core HUD channels without data" in w for w in report["warnings"])


def test_export(flight_log, tmp_path):
    out = tmp_path / "out.csv"
    result = runner.invoke(
        app,
        [
            "export",
            flight_log,
            "--channels",
            "roll,mode,utc,attitude.q",
            "--rate",
            "10",
            "--start",
            "1",
            "--end",
            "2",
            "--degrees",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    rows = list(csv.reader(io.StringIO(out.read_text())))
    assert rows[0] == [
        "time_s",
        "roll [deg]",
        "mode",
        "mode.label",
        "utc [s]",
        "attitude.q[0]",
        "attitude.q[1]",
        "attitude.q[2]",
        "attitude.q[3]",
    ]
    assert len(rows) == 12
    first = rows[1]
    assert float(first[0]) == pytest.approx(1.0)
    assert float(first[1]) == pytest.approx(np.degrees(0.5 * np.sin(0.5)), abs=0.2)
    assert first[3] == "MANUAL"
    assert float(first[4]) == pytest.approx(UTC0 + 1.0, abs=1e-3)


def test_export_unknown_channel(flight_log):
    result = runner.invoke(app, ["export", flight_log, "--channels", "rol"])
    assert result.exit_code == 2
    assert "unknown channel(s): rol" in result.output


def test_errors_exit_2(tmp_path, flight_log):
    assert runner.invoke(app, ["inspect", str(tmp_path / "missing.ulg")]).exit_code == 2
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "x"\n[channel.nope]\nsource = "a.b"\n')
    result = runner.invoke(app, ["inspect", flight_log, "--profile", str(bad)])
    assert result.exit_code == 2
    assert "unknown channel 'nope'" in result.output


def test_channels_command():
    result = runner.invoke(app, ["channels"])
    assert result.exit_code == 0
    assert "vehicle_attitude.q" in result.output
    assert "(reserved: user profile)" in result.output


def test_command_layout():
    """HUD commands sit under `hud`; the log commands, `scene` and `model` at the top."""
    help_text = runner.invoke(app, ["--help"]).output
    for name in ("hud", "scene", "model", "inspect", "export", "channels"):
        assert name in help_text
    assert "  calibrate " not in help_text  # the old top-level forms are hidden
    hud_help = runner.invoke(app, ["hud", "--help"]).output
    for name in ("frame", "sheet", "clip", "sync", "calibrate", "check", "render", "tiles"):
        assert f"\n  {name} " in hud_help


def test_old_hud_commands_still_work_with_a_note():
    result = runner.invoke(app, ["elements"])
    assert result.exit_code == 0, result.output
    assert "flight_director" in result.output
    assert "`flight-replay elements` is now `flight-replay hud elements`" in result.stderr
    assert "is now" not in runner.invoke(app, ["hud", "elements"]).stderr


def test_old_command_name(monkeypatch, capsys):
    from flight_replay import cli

    monkeypatch.setattr("sys.argv", ["flight-hud", "--version"])
    with pytest.raises(SystemExit) as stop:
        cli.main_old_name()
    assert stop.value.code == 0
    out = capsys.readouterr()
    assert "flight-replay 0.1.0" in out.out
    assert out.err.count("\n") == 1 and "`flight-hud` is now `flight-replay`" in out.err

    monkeypatch.setattr(cli, "_prog", "flight-replay")
    monkeypatch.setattr("sys.argv", ["flight-hud", "elements"])
    with pytest.raises(SystemExit):
        cli.main_old_name()
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "`flight-hud elements` is now" in err


def test_data_folder_variable_and_its_old_name(monkeypatch, tmp_path):
    from flight_replay.cache import cache_root, data_dir

    monkeypatch.delenv("FLIGHT_REPLAY_DATA", raising=False)
    monkeypatch.setenv("FLIGHT_HUD_DATA", str(tmp_path / "old"))
    assert data_dir() == tmp_path / "old" and cache_root() == tmp_path / "old" / "cache"
    monkeypatch.setenv("FLIGHT_REPLAY_DATA", str(tmp_path / "new"))
    assert data_dir() == tmp_path / "new"
    monkeypatch.delenv("FLIGHT_REPLAY_DATA")
    monkeypatch.delenv("FLIGHT_HUD_DATA")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert data_dir() is None and cache_root() == tmp_path / "xdg" / "flight-replay"


def test_fontconfig_warnings_about_unknown_elements_are_dropped_only():
    from flight_replay.hud.fontmgr import passed_on

    noise = (
        'Fontconfig warning: "/usr/share/fontconfig/conf.avail/05-reset-dirs-sample.conf", '
        'line 6: unknown element "reset-dirs"'
    )
    assert passed_on(f"{noise}\nFontconfig error: cannot load default config file\n") == [
        "Fontconfig error: cannot load default config file"
    ]


def test_a_command_that_draws_text_prints_no_fontconfig_warning(tmp_path):
    import subprocess

    code = (
        "from flight_replay.hud.style import load_typeface; "
        "from flight_replay.hud.typeset import typeface; "
        "load_typeface('B612-Bold.ttf'); typeface('B612-Regular.ttf')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Fontconfig warning" not in r.stderr


def test_cpu_count_is_the_cpus_this_process_may_use(monkeypatch):
    import os

    from flight_replay import machine

    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 14, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(14)), raising=False)
    assert machine.usable_cpus() == 14
    assert "14 CPUs usable" in machine.jobs_note(2)


def test_hud_clip_prints_the_jobs_note(tmp_path):
    from pathlib import Path

    log = Path(__file__).parent / "anchors" / "stab-30s" / "flight.ulg"
    out = tmp_path / "c.mp4"
    r = runner.invoke(app, ["hud", "clip", str(log), "--from", "1", "--to", "1.1", "--size",
                            "160x90", "--jobs", "1", "-o", str(out)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "1 job: " in r.output and "CPUs usable, load average" in r.output
    assert out.stat().st_size > 0

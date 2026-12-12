"""The example scripts as a first-time user runs them."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


def test_scripts_make_missing_folders(tmp_path):
    duel = tmp_path / "new" / "deeper" / "duel.acmi"
    r = _run("scripts/make_duel_acmi.py", str(duel))
    assert r.returncode == 0, r.stderr
    assert duel.is_file()
    fleet = tmp_path / "other" / "fleet.npz"
    r = _run("scripts/make_fleet.py", str(fleet), "--n", "4")
    assert r.returncode == 0, r.stderr
    assert fleet.is_file()


def test_make_fleet_help_names_the_channels_and_which_score_is_good():
    r = _run("scripts/make_fleet.py", "--help")
    assert r.returncode == 0
    text = " ".join(r.stdout.split())
    for name in ("north", "east", "up", "roll", "pitch", "yaw", "score", "lost", "pitch_error"):
        assert name in text, name
    assert "lower is better" in text and "0 is trim" in text

"""scripts/check_dist.py on small hand-made archives: what it lets through and what not."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import tomllib
import zipfile
from pathlib import Path

import flight_replay

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_dist", ROOT / "scripts" / "check_dist.py")
check_dist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_dist)

FONTS = "src/flight_replay/hud/fonts"
GOOD_SDIST = [
    "PKG-INFO",
    "pyproject.toml",
    "LICENSE",
    "README.md",
    "src/flight_replay/__init__.py",
    f"{FONTS}/OFL.txt",
    f"{FONTS}/OFL-Barlow.txt",
    f"{FONTS}/OFL-NotoSansTC.txt",
    "docs/SCENE.md",
]
INFO = "flight_replay-9.9.9.dist-info"
GOOD_WHEEL = [
    "flight_replay/__init__.py",
    f"{INFO}/METADATA",
    f"{INFO}/licenses/LICENSE",
    f"{INFO}/licenses/{FONTS}/OFL.txt",
    f"{INFO}/licenses/{FONTS}/OFL-Barlow.txt",
    f"{INFO}/licenses/{FONTS}/OFL-NotoSansTC.txt",
]


def _build(folder: Path, sdist: list[str], wheel: list[str], pad: int = 0) -> Path:
    folder.mkdir()
    with tarfile.open(folder / "flight_replay-9.9.9.tar.gz", "w:gz") as tar:
        for name in sdist:
            data = b"x"
            info = tarfile.TarInfo(f"flight_replay-9.9.9/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with zipfile.ZipFile(folder / "flight_replay-9.9.9-py3-none-any.whl", "w") as whl:
        for name in wheel:
            whl.writestr(name, b"x")
        if pad:
            whl.writestr("flight_replay/pad.bin", bytes(pad))  # stored, not compressed
    return folder


def test_clean_archives_pass(tmp_path):
    assert check_dist.check(_build(tmp_path / "d", GOOD_SDIST, GOOD_WHEEL)) == []


def test_unexpected_and_denied_entries_and_missing_licences_fail(tmp_path):
    sdist = [
        *GOOD_SDIST,
        "work/notes.txt",
        ".claude/x",
        "docs/images/duel.gif",
        "tests/anchors/a/flight.ulg",
    ]
    sdist.remove(f"{FONTS}/OFL-Barlow.txt")
    wheel = [*GOOD_WHEEL, "flight_replay/demo.mp4", "extra/thing.py"]
    problems = "\n".join(check_dist.check(_build(tmp_path / "d", sdist, wheel)))
    for expected in [
        "unexpected top-level entry 'work'",
        "unexpected top-level entry '.claude'",
        "docs/images/duel.gif is on the deny list",
        "flight.ulg is on the deny list (anchors/)",
        "sdist: licence file OFL-Barlow.txt is missing",
        "flight_replay/demo.mp4 is on the deny list (*.mp4)",
        "wheel: unexpected top-level entry 'extra'",
    ]:
        assert expected in problems


def test_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(check_dist, "SIZE_LIMIT", 10_000)
    problems = check_dist.check(_build(tmp_path / "d", GOOD_SDIST, GOOD_WHEEL, pad=20_000))
    assert any("above the limit" in p for p in problems)


def test_package_version_matches_the_project():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert flight_replay.__version__ == project["version"]

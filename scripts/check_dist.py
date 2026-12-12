"""Check the built sdist and wheel before they are published.

    uv build && python scripts/check_dist.py dist

Fails (exit status 1, one line per problem) when an archive has a top-level entry
outside its allowlist, a file on the deny list (the README's pictures, workflows,
working folders, anchors, flight logs, videos, GIFs), lacks a licence file, or is
larger than its size limit. The release workflow runs it before publishing; CI runs
it on every push.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from fnmatch import fnmatch
from pathlib import Path

# Archive sizes as built, in bytes. Both are about 1.8 MB at 0.4.0.
SIZE_LIMIT = 4_000_000

# Entries allowed directly under the sdist's root folder (pyproject.toml's
# allowlist, plus what the build backend adds).
SDIST_TOP = {
    "src",
    "docs",
    "examples",
    "scripts",
    "LICENSE",
    "README.md",
    "README.zh-TW.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "PKG-INFO",
    ".gitignore",
}
# Entries allowed at the wheel's top level; {version} is filled in.
WHEEL_TOP = {"flight_replay", "flight_replay-{version}.dist-info"}

# Never in either archive. Patterns match the path inside the archive (below the
# sdist's root folder); a pattern ending in / matches a folder anywhere in the path.
DENY = [
    "docs/images/",
    ".github/",
    ".claude/",
    "work/",
    "build/",
    "dist/",
    "anchors/",
    "tests/",
    ".venv/",
    "__pycache__/",
    "CLAUDE.md",
    "*.ulg",
    "*.ulog",
    "*.acmi",
    "*.npz",
    "*.mp4",
    "*.mov",
    "*.mkv",
    "*.avi",
    "*.gif",
    "*.webp",
    "*.part",
    "*.pyc",
]

# Licence files each archive must carry (the code's and the bundled fonts').
LICENCES = ["LICENSE", "OFL.txt", "OFL-Barlow.txt", "OFL-NotoSansTC.txt"]


def denied(path: str) -> str | None:
    parts = path.split("/")
    for pattern in DENY:
        if pattern.endswith("/"):
            folder = pattern[:-1].split("/")
            n = len(folder)
            if any(parts[i : i + n] == folder for i in range(len(parts) - n)):
                return pattern
        elif fnmatch(parts[-1], pattern):
            return pattern
    return None


def check_names(kind: str, names: list[str], top: set[str]) -> list[str]:
    problems = []
    for name in names:
        first = name.split("/", 1)[0]
        if first not in top:
            problems.append(f"{kind}: unexpected top-level entry {first!r} ({name})")
        rule = denied(name)
        if rule:
            problems.append(f"{kind}: {name} is on the deny list ({rule})")
    have = {name.rsplit("/", 1)[-1] for name in names}
    problems += [f"{kind}: licence file {lic} is missing" for lic in LICENCES if lic not in have]
    return problems


def check_sdist(path: Path) -> list[str]:
    with tarfile.open(path) as tar:
        members = [m for m in tar.getmembers() if not m.isdir()]
    root = path.name.removesuffix(".tar.gz")
    names, problems = [], []
    for m in members:
        if not m.name.startswith(root + "/"):
            problems.append(f"sdist: {m.name} is outside the root folder {root}/")
            continue
        names.append(m.name[len(root) + 1 :])
    return problems + check_names("sdist", names, SDIST_TOP)


def check_wheel(path: Path) -> list[str]:
    version = path.name.split("-")[1]
    with zipfile.ZipFile(path) as whl:
        names = [n for n in whl.namelist() if not n.endswith("/")]
    top = {t.format(version=version) for t in WHEEL_TOP}
    return check_names("wheel", names, top)


def check(folder: Path) -> list[str]:
    sdists = sorted(folder.glob("*.tar.gz"))
    wheels = sorted(folder.glob("*.whl"))
    problems = []
    if len(sdists) != 1 or len(wheels) != 1:
        problems.append(
            f"expected one sdist and one wheel in {folder}, found "
            f"{[p.name for p in sdists + wheels]}"
        )
    for path in sdists + wheels:
        size = path.stat().st_size
        if size > SIZE_LIMIT:
            problems.append(f"{path.name}: {size:,} bytes, above the limit {SIZE_LIMIT:,}")
    for path in sdists:
        problems += check_sdist(path)
    for path in wheels:
        problems += check_wheel(path)
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, nargs="?", default=Path("dist"))
    args = parser.parse_args()
    problems = check(args.folder)
    for line in problems:
        print(line)
    if problems:
        return 1
    for path in sorted(args.folder.glob("*.tar.gz")) + sorted(args.folder.glob("*.whl")):
        print(f"{path.name}: {path.stat().st_size:,} bytes, contents as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())

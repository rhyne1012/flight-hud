"""The guard every command that writes a file goes through.

A command refuses, before any work, an output that is (or links to) one of the
files it reads, and an output whose extension does not fit what it writes: a
mistyped ``-o`` must never replace a flight log, a scene file or footage.
The inputs include the files an input names: a camera file's mask
(``calibrate.camera_files``), a layout's extensions (``layout.layout_files``),
a model file's buffers, textures and material libraries
(``model.model_files``).
Pictures are written to a hidden file beside the output and moved into place
when complete (``write_picture``), as the video encoder does.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterable
from pathlib import Path

# What a command writes -> (a name for it, the extensions it may have).
KINDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "picture": ("a picture", (".png", ".jpg", ".jpeg")),
    "video": ("a video", (".mp4", ".mov", ".mkv", ".m4v")),
    "csv": ("a CSV table", (".csv",)),
    "toml": ("a TOML file", (".toml",)),
    "mesh": ("a GLB mesh", (".glb",)),
}


def same_file(a: str | Path, b: str | Path) -> bool:
    """Whether two names are one file: links, hard links and relative paths too."""
    a, b = Path(a), Path(b)
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return a.resolve() == b.resolve()


def check_output(
    out: str | Path,
    kind: str,
    inputs: Iterable[str | Path | tuple[str, str | Path | None] | None] = (),
    flag: str = "--out",
) -> Path:
    """``out`` as a Path, or ValueError naming both files when ``out`` is one of
    the ``inputs`` (paths, or (what it is, path) pairs), symlinks and relative
    paths resolved, or when its extension does not fit ``kind`` (a key of
    ``KINDS``). ``flag`` is the option the output was given with."""
    out = Path(out)
    what, suffixes = KINDS[kind]
    for item in inputs:
        label, p = item if isinstance(item, tuple) else ("an input", item)
        if p is None:
            continue
        p = Path(p)
        if same_file(out, p):
            raise ValueError(
                f"{flag} {out} is {label} ({p}), which this command reads: writing {what} "
                "there would destroy it; choose another file"
            )
    if out.suffix.lower() not in suffixes:
        *rest, last = suffixes
        endings = f"{', '.join(rest)} or {last}" if rest else last
        raise ValueError(
            f"{flag} {out}: this command writes {what}, so the file name must end in {endings}"
        )
    if out.is_dir():
        raise ValueError(f"{flag} {out} is a folder; give a file name")
    return out


def partial_path(path: Path) -> Path:
    """A hidden file beside ``path`` to write first, with the same extension."""
    tag = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    return path.with_name(f".{path.stem}.{tag}.partial{path.suffix}")


def write_atomic(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to a hidden file beside ``path`` and move it into place:
    a failure leaves an earlier file of that name as it was."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_path(path)
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path

"""Start skia's font manager without Fontconfig's noise about newer system files.

skia's wheels carry their own Fontconfig, older than many systems' configuration
files. On its first use it reads them and prints, for each element it does not
know, a line such as ``Fontconfig warning: ".../05-reset-dirs-sample.conf",
line 6: unknown element "reset-dirs"`` to the process's standard error. The
fonts work all the same. ``ready()`` makes the font manager once with standard
error captured, and passes on every captured line except those warnings, so
real errors still show.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from functools import cache

import skia

# Fontconfig's warning about an element of a configuration file it does not know.
_NOISE = re.compile(r'^Fontconfig warning: ".*", line \d+: unknown element ".*"$')


@cache
def ready() -> None:
    """Make skia's default font manager (once); call before any font lookup."""
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):  # no real stderr (captured in tests)
        fd = 2
    sys.stderr.flush()
    with tempfile.TemporaryFile() as caught:
        saved = os.dup(fd)
        try:
            os.dup2(caught.fileno(), fd)
            skia.FontMgr().countFamilies()
        finally:
            os.dup2(saved, fd)
            os.close(saved)
        caught.seek(0)
        text = caught.read().decode(errors="replace")
    kept = passed_on(text)
    if kept:
        print("\n".join(kept), file=sys.stderr)


def passed_on(text: str) -> list[str]:
    """The lines of captured standard error that are not Fontconfig's warnings
    about unknown elements."""
    return [line for line in text.splitlines() if line.strip() and not _NOISE.match(line)]

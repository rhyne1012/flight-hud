"""Where regenerable files go: ``$FLIGHT_HUD_DATA/cache``, else the user's
cache folder. Everything here can be deleted; it is made again when needed."""

from __future__ import annotations

import os
from pathlib import Path


def cache_root() -> Path:
    data = os.environ.get("FLIGHT_HUD_DATA")
    if data:
        return Path(data) / "cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "flight-hud"

"""The working-data folder and where regenerable files go.

The working-data folder is named by ``FLIGHT_REPLAY_DATA``; ``FLIGHT_HUD_DATA``, the
variable's name before 0.1.0, is still read when the new one is not set (to be removed
in a later version). Regenerable files go to ``<data>/cache``, else to the user's cache
folder. Everything in the cache can be deleted; it is made again when needed."""

from __future__ import annotations

import os
from pathlib import Path

DATA_VARIABLE = "FLIGHT_REPLAY_DATA"
OLD_DATA_VARIABLE = "FLIGHT_HUD_DATA"  # the former name, read as a fallback


def data_dir() -> Path | None:
    """The working-data folder from the environment, or None if neither variable is set."""
    data = os.environ.get(DATA_VARIABLE) or os.environ.get(OLD_DATA_VARIABLE)
    return Path(data) if data else None


def cache_root() -> Path:
    data = data_dir()
    if data is not None:
        return data / "cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "flight-replay"

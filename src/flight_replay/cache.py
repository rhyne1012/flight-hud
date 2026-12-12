"""The working-data folder and where regenerable files go.

The working-data folder is named by ``FLIGHT_REPLAY_DATA``. ``FLIGHT_HUD_DATA``, the
variable's name before 0.4.0, is no longer read; when only it is set, a warning names
the new one. Regenerable files go to ``<data>/cache``, else to the user's cache
folder. Everything in the cache can be deleted; it is made again when needed."""

from __future__ import annotations

import os
import sys
from pathlib import Path

DATA_VARIABLE = "FLIGHT_REPLAY_DATA"
OLD_DATA_VARIABLE = "FLIGHT_HUD_DATA"  # the former name, no longer read


def data_dir() -> Path | None:
    """The working-data folder from the environment, or None if the variable is not set."""
    data = os.environ.get(DATA_VARIABLE)
    if not data and os.environ.pop(OLD_DATA_VARIABLE, None):
        # Dropped from the environment once warned about, so that later calls and the
        # worker processes started from here do not repeat the warning.
        print(
            f"warning: {OLD_DATA_VARIABLE} is no longer read; set {DATA_VARIABLE} instead",
            file=sys.stderr,
        )
    return Path(data) if data else None


def cache_root() -> Path:
    data = data_dir()
    if data is not None:
        return data / "cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "flight-replay"

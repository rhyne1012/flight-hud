"""Shared by the reference-image tests: reading, updating and showing differences.

``FLIGHT_REPLAY_UPDATE_REFERENCE=1`` makes the tests write their renders as the
new references instead of comparing. A failing comparison writes
expected | actual | changed to build/reference-diff/.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import skia

from flight_replay.preview import save_png

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "reference"
DIFF_DIR = ROOT / "build" / "reference-diff"
UPDATE = os.environ.get("FLIGHT_REPLAY_UPDATE_REFERENCE") == "1"


def read_png(path: Path) -> np.ndarray:
    return skia.Image.open(str(path)).toarray(colorType=skia.kRGBA_8888_ColorType)


def write_diff(name: str, expected: np.ndarray, actual: np.ndarray, changed: np.ndarray) -> Path:
    marked = (actual.astype(np.float32) * 0.3).astype(np.uint8)
    marked[..., 3] = 255
    marked[changed] = (255, 40, 40, 255)
    gap = np.zeros((expected.shape[0], 8, 4), np.uint8)
    gap[..., 3] = 255
    return save_png(np.hstack([expected, gap, actual, gap, marked]), DIFF_DIR / f"{name}.png")


def reference_or_update(name: str, path: Path, actual: np.ndarray) -> np.ndarray | None:
    """The reference image to compare with, or None after writing ``actual``
    as the new reference (update mode)."""
    if UPDATE:
        save_png(actual, path)
        return None
    if not path.is_file():
        pytest.fail(f"no reference image {path}; create it with FLIGHT_REPLAY_UPDATE_REFERENCE=1")
    expected = read_png(path)
    assert expected.shape == actual.shape, f"{name}: size {expected.shape} != {actual.shape}"
    return expected

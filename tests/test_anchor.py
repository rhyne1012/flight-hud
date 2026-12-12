"""Anchors: real flight pieces every version is compared with (tests/anchors/README.md).

For each folder in tests/anchors/ with an anchor.toml: the inspect report, every
channel's values and a few HUD frames must match its expected/ files. After a
deliberate change, regenerate and look at the result:

    FLIGHT_REPLAY_UPDATE_ANCHOR=1 uv run pytest tests/test_anchor.py
"""

from __future__ import annotations

import csv
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest

from flight_replay.hud.layout import load_layout
from flight_replay.hud.renderer import Hud
from flight_replay.preview import save_png
from flight_replay.source.report import build_report, format_report
from flight_replay.source.ulog import load_ulog
from flight_replay.timeline import build_flight, resolve_profile
from tests.reference_images import read_png, write_diff
from tests.test_reference import ALLOWED, BACKGROUND, DIFF_LEVEL

ANCHORS = Path(__file__).resolve().parent / "anchors"
UPDATE = os.environ.get("FLIGHT_REPLAY_UPDATE_ANCHOR") == "1"
RTOL, ATOL = 1e-6, 1e-9  # values: the same computation, so only rounding may differ


def _anchors() -> list[str]:
    return sorted(p.parent.name for p in ANCHORS.glob("*/anchor.toml"))


class Anchor:
    def __init__(self, name: str) -> None:
        self.name = name
        self.dir = ANCHORS / name
        self.spec = tomllib.loads((self.dir / "anchor.toml").read_text())
        self.expected = self.dir / "expected"
        self.raw = load_ulog(self.dir / self.spec["log"])
        self.flight = build_flight(self.raw, resolve_profile())


@pytest.fixture(scope="module", params=_anchors())
def anchor(request) -> Anchor:
    return Anchor(request.param)


def _check_text(path: Path, actual: str) -> None:
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual)
        return
    assert path.is_file(), f"no {path}; create it with FLIGHT_REPLAY_UPDATE_ANCHOR=1"
    expected = path.read_text()
    if expected != actual:
        diff = [
            f"- {a}\n+ {b}"
            for a, b in zip(expected.splitlines(), actual.splitlines(), strict=False)
            if a != b
        ]
        pytest.fail(f"{path.name} changed:\n" + "\n".join(diff[:20]))


def test_report(anchor):
    text = format_report(build_report(anchor.raw, anchor.flight))
    lines = [ln for ln in text.splitlines() if not ln.startswith("Log ")]  # the path varies
    _check_text(anchor.expected / "inspect.txt", "\n".join(lines) + "\n")


def _values(anchor: Anchor) -> tuple[list[str], np.ndarray]:
    step = anchor.spec["values_step"]
    times = np.arange(0.0, anchor.flight.duration + 1e-9, step)
    sampled = anchor.flight.sample_many(times)
    names, cols = ["t"], [times]
    for name, v in sampled.items():
        if v.ndim == 1:
            names.append(name)
            cols.append(v)
        else:
            for i in range(v.shape[1]):
                names.append(f"{name}[{i}]")
                cols.append(v[:, i])
    return names, np.column_stack(cols)


def test_values(anchor):
    names, actual = _values(anchor)
    path = anchor.expected / "values.csv"
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(names)
            w.writerows([[f"{x:.9g}" for x in row] for row in actual])
        return
    assert path.is_file(), f"no {path}; create it with FLIGHT_REPLAY_UPDATE_ANCHOR=1"
    with path.open() as f:
        rows = list(csv.reader(f))
    exp_names = rows[0]
    expected = np.array([[float(x) for x in r] for r in rows[1:]])
    gone = sorted(set(exp_names) - set(names))
    new = sorted(set(names) - set(exp_names))
    assert not gone and not new, f"channels gone: {gone}; new: {new}"
    assert expected.shape[0] == actual.shape[0], "number of samples changed"
    bad = []
    for j, name in enumerate(exp_names):
        a, e = actual[:, names.index(name)], expected[:, j]
        if not np.allclose(a, e, rtol=RTOL, atol=ATOL, equal_nan=True):
            worst = np.nanmax(np.abs(a - e)) if np.isfinite(a - e).any() else float("nan")
            bad.append(f"{name} (largest difference {worst:.3g})")
    assert not bad, "values changed: " + ", ".join(bad)


def _frame_cases() -> list[tuple[str, int]]:
    return [
        (name, i)
        for name in _anchors()
        for i in range(len(tomllib.loads((ANCHORS / name / "anchor.toml").read_text())["frames"]))
    ]


@pytest.mark.parametrize(("name", "index"), _frame_cases())
def test_frame(name, index):
    a = Anchor(name)
    frame = a.spec["frames"][index]
    w, h = a.spec["size"]
    background = np.empty((h, w, 3), np.uint8)
    background[:] = BACKGROUND
    actual = Hud(load_layout(frame["layout"]), w, h).render(
        a.flight.sample(frame["at"]), background, flight=a.flight
    )
    path = a.expected / f"{frame['layout']}-{frame['at']:.1f}s.png"
    if UPDATE:
        save_png(actual, path)
        return
    assert path.is_file(), f"no {path}; create it with FLIGHT_REPLAY_UPDATE_ANCHOR=1"
    expected = read_png(path)
    assert expected.shape == actual.shape, f"size {expected.shape} != {actual.shape}"
    diff = np.abs(expected[..., :3].astype(np.int16) - actual[..., :3].astype(np.int16))
    changed = diff.max(axis=2) > DIFF_LEVEL
    if changed.mean() > ALLOWED:
        out = write_diff(f"anchor-{name}-{path.stem}", expected, actual, changed)
        pytest.fail(
            f"{path.name}: {changed.sum()} pixels changed ({changed.mean():.2%}); see {out}. "
            "If the change is intended, regenerate with FLIGHT_REPLAY_UPDATE_ANCHOR=1."
        )

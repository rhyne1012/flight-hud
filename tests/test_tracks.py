"""Track files in local metres (source/tracks.py, docs/TRACKS.md), on synthetic fleets."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from flight_hud.source.tracks import (
    TrackError,
    continuous,
    grid_offsets,
    load_tracks,
    moving_frame,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def make():
    return runpy.run_path(str(ROOT / "scripts" / "make_fleet.py"))


def straight(n=3, length=11, dt=0.1, speed=10.0):
    """Wide arrays: n flights north at ``speed``, 5 m apart east, at 50 m."""
    t = np.arange(length) * dt
    north = np.repeat((t * speed)[None], n, axis=0)
    east = np.repeat((np.arange(n) * 5.0)[:, None], length, axis=1)
    up = np.full((n, length), 50.0)
    return {"t": t, "north": north, "east": east, "up": up}


def test_npz_wide_layout(tmp_path):
    d = straight()
    d["group"] = np.array(["a", "b", "a"])
    d["score"] = np.ones((3, 11))
    np.savez(tmp_path / "f.npz", **d)
    tr = load_tracks(tmp_path / "f.npz")
    assert tr.count == 3 and tr.position.shape == (3, 11, 3)
    assert tr.position[1, 0] == pytest.approx([0.0, 5.0, -50.0])  # NED: up 50 = down -50
    assert list(tr.meta["group"]) == ["a", "b", "a"]
    assert "score" in tr.channels
    assert tr.duration == pytest.approx(1.0)
    # no attitude: level, nose along the path (north)
    _, q = tr.sample(np.array([0.5]))
    assert np.abs(q[0, 0]) == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert "path" in tr.attitude


def test_csv_long_layout_and_columns(tmp_path):
    rows = ["run,time,x,y,z,yaw_deg,label"]
    for run, east in (("r1", 0.0), ("r2", 10.0)):
        for k in range(5):
            rows.append(f"{run},{k * 0.5},{east},{k * 4.0},20,90,{run}-label")
    (tmp_path / "f.csv").write_text("\n".join(rows))
    tr = load_tracks(
        tmp_path / "f.csv",
        columns={"flight": "run", "yaw": "yaw_deg"},
        axes="enu",
        angles="deg",
    )
    assert tr.ids == ["r1", "r2"]
    # ENU: x east, y north, z up
    assert tr.position[1, 2] == pytest.approx([8.0, 10.0, -20.0])
    assert tr.meta["label"][0] == "r1-label"
    w, _x, _y, z = tr.quat[0, 0]
    assert np.degrees(2 * np.arctan2(z, w)) == pytest.approx(90.0)


def test_folder_of_files_on_a_common_grid(tmp_path):
    a = straight(1, length=11, dt=0.1)
    b = straight(1, length=6, dt=0.2)
    np.savez(tmp_path / "a.npz", **{k: v[0] if v.ndim == 2 else v for k, v in a.items()})
    np.savez(tmp_path / "b.npz", **{k: v[0] if v.ndim == 2 else v for k, v in b.items()})
    tr = load_tracks(tmp_path)
    assert tr.count == 2
    assert np.diff(tr.t) == pytest.approx(0.1)  # the finer step
    assert tr.position[1, 5, 0] == pytest.approx(5.0)  # b interpolated at 0.5 s


def test_unknown_axes_and_missing_columns(tmp_path):
    np.savez(tmp_path / "f.npz", t=np.arange(3.0), speed=np.ones(3))
    with pytest.raises(TrackError):
        load_tracks(tmp_path / "f.npz")
    np.savez(tmp_path / "g.npz", **straight())
    with pytest.raises((TrackError, ValueError)):
        load_tracks(tmp_path / "g.npz", axes="xyz")


def test_quaternion_sign_continuity():
    q = np.array([[1.0, 0, 0, 0], [-1.0, 0, 0, 0], [-0.99, 0.1, 0, 0]])
    c = continuous(q)
    assert np.all(np.sum(c[1:] * c[:-1], axis=-1) > 0)


def test_grid_and_lane_layouts(tmp_path):
    d = straight(6)
    d["lane"] = np.array([0, 1, 0, 1, 0, 1])
    np.savez(tmp_path / "f.npz", **d)
    tr = load_tracks(tmp_path / "f.npz")
    off = grid_offsets(tr, "grid", columns=3, spacing=(7.0, 4.5))
    assert sorted(set(np.round(off[:, 0], 6))) == [-7.0, 0.0]  # two rows, the first in front
    assert sorted(np.round(off[off[:, 0] == 0, 1], 6)) == [-4.5, 0.0, 4.5]  # centred
    off = grid_offsets(tr, "lanes", columns=3, spacing=(7.0, 4.5), lane_by="lane")
    assert len(set(off[d["lane"] == 0, 1])) == 1  # one lane, one east
    assert off[d["lane"] == 0, 1][0] < off[d["lane"] == 1, 1][0]  # lane 0 west of lane 1
    assert sorted(off[d["lane"] == 0, 0]) == [-14.0, -7.0, 0.0]


def test_moving_frame_keeps_places(tmp_path):
    d = straight(3)
    d["north"] = d["north"] * np.array([[0.8], [1.0], [1.2]])  # 8, 10, 12 m/s
    d["v0"] = np.array([8.0, 10.0, 12.0])
    np.savez(tmp_path / "f.npz", **d)
    tr = load_tracks(tmp_path / "f.npz")
    shift = moving_frame(tr, "v0")
    north = (tr.position + shift)[..., 0]
    assert north[:, -1] == pytest.approx(north[1, -1])  # all at the median's place


def test_synthetic_fleet_npz_and_csv_agree(tmp_path, make):
    arrays = make["simulate"](8, 2)
    np.savez(tmp_path / "f.npz", **arrays)
    make["write_csv"](arrays, tmp_path / "f.csv")
    a = load_tracks(tmp_path / "f.npz")
    b = load_tracks(tmp_path / "f.csv")
    assert a.ids == b.ids and a.count == 8
    assert np.nanmax(np.abs(a.position - b.position)) < 1e-3
    assert set(a.meta) >= {"group", "gain", "outcome"}
    assert {"score", "lost"} <= set(a.channels)

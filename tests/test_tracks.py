"""Track files in local metres (source/tracks.py, docs/TRACKS.md), on synthetic fleets."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from flight_replay.source.tracks import (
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


# --- review regressions: resampling, the common grid, sampling, malformed input -----------


def _yaw_deg(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _one(path, t, **arrays):
    np.savez(path, t=np.asarray(t, dtype=float), **{k: np.asarray(v) for k, v in arrays.items()})


def test_mixed_rate_euler_takes_the_short_way(tmp_path):
    # a: two samples, yaw 359 -> 1 deg; b: a finer clock that sets the common grid
    _one(tmp_path / "a.npz", [0, 2], north=[0.0, 20.0], yaw=[359.0, 1.0])
    _one(tmp_path / "b.npz", np.arange(5) * 0.5, north=np.arange(5.0), yaw=np.zeros(5))
    tr = load_tracks(tmp_path, angles="deg")
    k = int(np.flatnonzero(np.isclose(tr.t, 1.0))[0])
    assert abs(_yaw_deg(tr.quat[0, k])) < 1.0  # not 180


def test_mixed_rate_quaternion_signs_before_resampling(tmp_path):
    q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # 90 deg yaw
    _one(tmp_path / "a.npz", [0, 2], north=[0.0, 20.0], q=np.stack([q, -q]))
    _one(tmp_path / "b.npz", np.arange(5) * 0.5, north=np.arange(5.0))
    tr = load_tracks(tmp_path)
    k = int(np.flatnonzero(np.isclose(tr.t, 1.0))[0])
    assert np.linalg.norm(tr.quat[0, k]) == pytest.approx(1.0)
    assert _yaw_deg(tr.quat[0, k]) == pytest.approx(90.0)
    _, qs = tr.sample([1.0], [0])
    assert _yaw_deg(qs[0, 0]) == pytest.approx(90.0)


def test_zero_quaternion_is_refused(tmp_path):
    _one(tmp_path / "a.npz", [0, 1], north=[0.0, 1.0], q=np.zeros((2, 4)))
    with pytest.raises(TrackError, match="quaternion"):
        load_tracks(tmp_path / "a.npz")


def test_common_grid_keeps_every_flights_ends(tmp_path):
    _one(tmp_path / "a.npz", [0, 1, 2], north=[0.0, 1.0, 2.0])
    _one(tmp_path / "b.npz", [0.5, 1.5, 2.5], north=[5.0, 6.0, 7.0])
    _one(tmp_path / "c.npz", [0.25], north=[9.0])  # one sample only
    tr = load_tracks(tmp_path)
    spans = tr.spans()
    assert spans[0] == pytest.approx([0.0, 2.0])
    assert spans[1] == pytest.approx([0.5, 2.5])
    assert spans[2] == pytest.approx([0.25, 0.25])
    assert tr.t[-1] == pytest.approx(2.5)
    p, _ = tr.sample([0.5, 2.5, 0.25])
    assert p[1, 0, 0] == pytest.approx(5.0) and p[1, 1, 0] == pytest.approx(7.0)
    assert p[2, 2, 0] == pytest.approx(9.0)


def test_ends_a_hair_apart_are_both_kept(tmp_path):
    """An end closer to another end than the grid's merge distance but farther
    than a sample's own tolerance is still a sample of the grid."""
    _one(tmp_path / "a.npz", [0, 1, 2], north=[0.0, 1.0, 2.0])
    _one(tmp_path / "b.npz", [2.0000005], north=[9.0])  # one sample only, just after a's end
    _one(tmp_path / "c.npz", [1.0000005], north=[8.0])  # one sample next to a grid step
    _one(tmp_path / "d.npz", [2.0 + 1e-12, 3.0], north=[4.0, 5.0])  # the same time as a's end
    tr = load_tracks(tmp_path)
    assert np.isfinite(tr.position[1]).any() and np.isfinite(tr.position[2]).any()
    spans = tr.spans()
    assert spans[1] == pytest.approx([2.0000005, 2.0000005], abs=1e-12)
    assert spans[2] == pytest.approx([1.0000005, 1.0000005], abs=1e-12)
    p, _ = tr.sample([2.0000005, 1.0000005, 2.0, 3.0])
    assert p[1, 0, 0] == 9.0 and p[2, 1, 0] == 8.0
    assert p[0, 2, 0] == 2.0 and p[3, 2, 0] == 4.0 and p[3, 3, 0] == 5.0
    assert (np.diff(tr.t) > 1e-9).all()


def test_same_clock_keeps_its_grid(tmp_path):
    np.savez(tmp_path / "f.npz", **straight())
    tr = load_tracks(tmp_path / "f.npz")
    assert tr.t == pytest.approx(np.arange(11) * 0.1)


def test_exact_samples_at_a_flights_end_are_not_nan():
    from flight_replay.source.tracks import TrackSet

    t = np.array([0.0, 1.0, 2.0])
    pos = np.array([[[0.0, 0, -10], [1.0, 0, -10], [np.nan] * 3]])
    quat = np.array([[[1.0, 0, 0, 0], [1.0, 0, 0, 0], [np.nan] * 4]])
    tr = TrackSet(t, pos, quat, ["a"], {"s": np.array([[1.0, 2.0, np.nan]])})
    p, q = tr.sample([1.0, 1.0 + 1e-12, 0.5])
    assert p[0, 0] == pytest.approx([1.0, 0, -10])
    assert p[0, 1] == pytest.approx([1.0, 0, -10])
    assert p[0, 2] == pytest.approx([0.5, 0, -10])
    assert q[0, 0] == pytest.approx([1.0, 0, 0, 0])
    assert tr.channel("s", [1.0])[0, 0] == pytest.approx(2.0)
    assert np.isnan(tr.sample([1.5])[0]).all()  # half-way to no data stays unknown


def test_a_single_sample_track_set_can_be_sampled():
    from flight_replay.source.tracks import TrackSet

    tr = TrackSet(np.array([3.0]), np.array([[[1.0, 2, -3]]]), np.array([[[1.0, 0, 0, 0]]]),
                  ["a"], {"s": np.array([[4.0]])})  # fmt: skip
    p, _ = tr.sample([3.0, 4.0])
    assert p[0, 0] == pytest.approx([1.0, 2, -3]) and np.isnan(p[0, 1]).all()
    assert tr.channel("s", [3.0])[0, 0] == pytest.approx(4.0)


def _csv(path, rows):
    path.write_text("\n".join(",".join(str(c) for c in r) for r in rows) + "\n")


def test_malformed_position_is_an_error_not_metadata(tmp_path):
    _csv(tmp_path / "f.csv", [["flight", "time", "north", "east"], ["a", 0, 0, 1],
                              ["a", 1, "oops", 2], ["a", 2, 2, 3]])  # fmt: skip
    with pytest.raises(TrackError, match=r"north.*row 3|row 3.*north"):
        load_tracks(tmp_path / "f.csv")


def test_malformed_time_is_an_error(tmp_path):
    _csv(tmp_path / "f.csv", [["time", "north"], [0, 0], ["x", 1]])
    with pytest.raises(TrackError, match="time"):
        load_tracks(tmp_path / "f.csv")


def test_duplicate_or_nonfinite_times_are_errors(tmp_path):
    _csv(tmp_path / "f.csv", [["flight", "time", "north"], ["a", 0, 0], ["a", 1, 1], ["a", 1, 2]])
    with pytest.raises(TrackError, match=r"flight a: time 1 appears twice"):
        load_tracks(tmp_path / "f.csv")
    _one(tmp_path / "g.npz", [0.0, np.nan, 2.0], north=[0.0, 1.0, 2.0])
    with pytest.raises(TrackError, match="time"):
        load_tracks(tmp_path / "g.npz")


def test_empty_or_misshapen_npz_is_an_error(tmp_path):
    np.savez(tmp_path / "e.npz", t=np.arange(3.0), north=np.zeros((0, 3)))
    with pytest.raises(TrackError, match="no flights"):
        load_tracks(tmp_path / "e.npz")
    np.savez(tmp_path / "m.npz", t=np.arange(3.0), north=np.zeros((2, 3)), east=np.zeros((2, 4)))
    with pytest.raises(TrackError, match="east"):
        load_tracks(tmp_path / "m.npz")
    np.savez(tmp_path / "w.npz", t=np.arange(4.0), north=np.zeros((2, 3)))
    with pytest.raises(TrackError, match="time"):
        load_tracks(tmp_path / "w.npz")

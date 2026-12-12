# Anchors

An anchor is a short piece of real flight kept in the repository so that every
version of flight-replay can be compared with the same data. `tests/test_anchor.py`
runs every anchor here and checks, against the files in its `expected/`:

- `inspect.txt`: what `flight-replay inspect` reports (channels, sources, rates)
- `values.csv`: every channel, every `values_step` seconds
- `<layout>-<time>s.png`: HUD frames over a plain background, with the same
  tolerance as the reference images

A failing frame writes expected | actual | changed pixels to
`build/reference-diff/`. After a deliberate change, regenerate and look at the
result:

    FLIGHT_REPLAY_UPDATE_ANCHOR=1 uv run pytest tests/test_anchor.py

## Making or replacing an anchor

Each anchor is one folder with `anchor.toml` (see `stab-30s/`), its log and
`expected/`. To replace one, cut a new log with `scripts/make_anchor.py`, which
keeps only the fields flight-replay reads and nothing that gives a position, write
its `anchor.toml`, regenerate as above, and delete the old folder.

Rules: a few tens of seconds, never a whole flight; no latitude, longitude, GPS
or home position; logs from flights whose data may be published.

An anchor with footage will add a `[video]` table (the video files, camera and
expected offset) and the test will then also compare the time alignment, the
calibration and HUD frames over the video. No anchor has footage yet.

## Anchors

- `stab-30s`: 30 s in Stabilized from a test flight on 2026-12-06 (PX4 1.18,
  Cube Orange+), no footage.

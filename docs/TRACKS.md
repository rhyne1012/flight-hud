# Track input contract

> **First version.** This describes what a fleet scene (`flight-replay
> scene ...` with a scene file that has a `[tracks]` table) reads from a
> track file: many flights in local metres, such as Monte-Carlo runs,
> training episodes or a parameter sweep. The reader is
> `src/flight_replay/source/tracks.py`; the scene options are in
> [SCENE.md](SCENE.md), "Fleet", and `flight-replay scene fleet`.

A track file is the neutral input next to ACMI ([ACMI.md](ACMI.md)): no
geodetic coordinates, no simulator; time, a position in metres from a local
origin, an attitude, any further channels, and a few facts per flight. The
task that makes the file decides what the numbers mean (a deviation from
trim, a score); flight-replay only draws them.

## 1. Files

One file, or a folder of files:

| Input | What it holds |
|---|---|
| `NAME.npz` | NumPy arrays, one per quantity ("wide"): many flights or one |
| `NAME.csv` | one row per sample ("long"); a `flight` column tells the flights apart |
| a folder | every `*.npz` and `*.csv` in it, in name order, plus an optional `flights.csv` with one row of metadata per flight |

### NPZ ("wide")

| Array | Shape | Meaning |
|---|---|---|
| `t` (or `time`) | (T,) or (N, T) | seconds; one clock for all flights, or one row per flight |
| a position (see 2.) | (N, T) | metres |
| an attitude (see 3.) | (N, T), or `q` (N, T, 4) | radians (or degrees, `angles = "deg"`) |
| any other | (N, T) | a channel: sampled with the positions, NaN where unknown |
| any other | (N,) | per-flight metadata: text (a group, a label, an outcome) or numbers |
| `flight` (optional) | (N,) | flight ids (default: `0`, `1`, ..., or `FILE/0`, ... in a folder) |

A file whose position arrays are one-dimensional (T,) is one flight; its
0-d arrays are its metadata. Other arrays of any other shape are left out;
a time, position or attitude array whose shape does not fit the positions
is an error, and so is a file with no flights.

### CSV ("long")

A header row, then one row per sample. Columns:

- `flight` (optional): the flight id; all rows of one id are one flight,
  in time order. Without it the file is one flight (id: the file name in a
  folder).
- `time` (or `t`), the position and the attitude (2. and 3.).
- Any other numeric column is a channel. Time, position and attitude
  columns must be numbers (empty or `nan` for unknown); any other text in
  them is an error that names the row and the column, not metadata.
- Text columns are per-flight metadata (the first value of each flight).
  Numeric columns named in `[tracks] meta = [...]` are metadata too.

### Folder

Each file is read as above. `flights.csv` (column `flight` plus any others)
adds metadata to flights by id. Flight ids must be unique over the folder.

### Names

`[tracks] columns` maps the canonical names to the file's own, so files
written for another tool are read as they are:

```toml
[tracks]
file = "runs.npz"
columns = { north = "final_x", up = "final_z", pitch = "final_pitch" }
```

Canonical names: `time`, `flight`, `north`, `east`, `down`, `up`, `x`,
`y`, `z`, `q`, `qw`, `qx`, `qy`, `qz`, `roll`, `pitch`, `yaw`. A renamed
column is no longer a channel under its own name; every other array or
column keeps its name as a channel or metadata field.

## 2. Position

Metres from a local origin on flat ground; the ground is at height 0.

- **`north`, `east`, and `down` or `up`**: any of them may be missing
  (then 0). This needs no convention.
- **`x`, `y`, `z`** with `[tracks] axes`:

  | `axes` | x | y | z |
  |---|---|---|---|
  | `ned` (default) | north | east | down |
  | `enu` | east | north | up |
  | `nwu` | north | west | up |

`[tracks] origin = [north, east, up]` is the file point put at the scene's
origin; its `up` sets where the ground is (a file whose ground is at
`z = 100` m uses `origin = [0, 0, 100]`).

## 3. Attitude

Of the body axes (forward, right, down) against north-east-down, in this
order of preference:

1. `q` (N, T, 4) or `qw`, `qx`, `qy`, `qz`: a unit quaternion [w, x, y, z]
   from body to NED (scalar first). Signs are made continuous.
2. `roll`, `pitch`, `yaw`: Euler angles, yaw-pitch-roll order (Z-Y-X), in
   radians (default) or degrees (`angles = "deg"`). Missing ones are 0,
   except yaw:
3. without `yaw`, the heading is taken from the path (the direction of
   horizontal travel; held where slower than 0.5 m/s).
4. With no attitude at all, the aircraft is drawn level, nose along its path.

`flight-replay scene check` names which of these was used.

## 4. Time

Seconds, finite and increasing within each flight (a time that appears
twice in one flight is an error: it has no single position). Flights may
start and end at different times and use different steps: all are put on
one grid, from the earliest sample to the latest, with the finest median
step among them plus every flight's own first and last time (so none loses
its ends, nor a one-sample flight its only sample, however close it
lies to another time: only ends within 1 ns are one time); a flight is NaN outside
its own data. Each flight's attitude is made a sign-continuous unit
quaternion on its own clock before it is resampled, so a heading from 359°
to 1° passes through 0°; a zero quaternion is an error. Between samples,
positions are linear and attitudes are normalised linear blends of
quaternions; a time on a sample gives that sample, also at the last sample
of a flight. Scene time 0 is the file's first sample;
`[annotations.clock] time = "file"` shows the file's own times (negative
ones too).

## 5. Channels and metadata in the scene

- Colour: `[fleet.color] by = "channel"` maps a channel through a colormap
  over a range, every sample (`over = "time"`) or once per flight (`peak`,
  `final`, `mean`); `by = "field"` maps numeric metadata; `by = "group"`
  gives each value of a text field (`group`, default) a palette colour.
- Visibility: `[fleet.show] lost = CHANNEL` (above 0.5: the flight is lost
  from then on; `after_lost` keeps, fades or hides it) and `visible =
  CHANNEL` (drawn only where above 0.5).
- Counters: `[[annotations.counter]]` counts flights whose channel is at or
  below / above a value, in all or per value of a metadata field, out of
  every flight of the groups drawn (`among = "selected"`) or only those on
  screen at that moment (`among = "shown"`).
- Layout: `[tracks.layout]` places flights side by side by metadata
  (`order`, `lane_by`) and moves each in a frame at its own speed (a
  metadata field, `frame_speed`).

## 6. Writing a file for flight-replay

The simplest file: an NPZ with `t` (T,), `north`, `east`, `up` (N, T),
`roll`, `pitch`, `yaw` (N, T) in radians, one or two channels (N, T) for
colour and counters, and `group`, `label` (N,) as text.
`scripts/make_fleet.py` writes such a file (and the same as CSV) from a
synthetic fleet:

```sh
uv run python scripts/make_fleet.py work/fleet/synthetic.npz [--n 60] [--seed 0]
```

Arrays laid out for another tool (a forward distance `x` and a height `z`
per flight, say) need no converter: name them in `columns` (`north =
"x"`, `up = "z"`), and the rest is read as channels and metadata.

# History

How flight-replay was built, stage by stage, with the decisions taken along
the way. What exists now is described in [ARCHITECTURE.md](ARCHITECTURE.md),
[SCENE.md](SCENE.md) and the README; what comes next is in
[ROADMAP.md](ROADMAP.md). Commands are given here in their current form
(`flight-replay hud frame` where the command was `flight-hud frame` at the
time).

## The name

The project started as **flight-hud**, a HUD overlay for flight videos from
PX4 logs, and was tagged as flight-hud 0.1.0 (2026-12-10), 0.2.0 and 0.3.0
(2026-12-11) in this repository. The 3D replay scene was then built on the
branch `scene-3d`; the plan was to keep the name until the scene had proven
itself (after stage S3). With the scene and the fleet views built, the
project became **flight-replay** and kept the version line: flight-replay
0.4.0 is the first release under the new name and the first on PyPI (the
tags `v0.1.0` to `v0.3.0` stay on flight-hud's releases). The HUD commands moved
under `flight-replay hud`; see [CHANGELOG.md](../CHANGELOG.md). The old forms,
kept through 0.4.x, were removed for 0.5.0.

## The instrument overlay (stages 0 to 6)

Each stage ended with something that could be run and checked, and was done
when its acceptance points passed.

### Stage 0 — Project skeleton (done)

- `pyproject.toml` (package `flight_hud`, console script `flight-hud`), `uv`
  lock file, `src/` layout, `ruff`, `pytest`, GitHub Actions running lint and
  tests on Linux

Accept: `uv run flight-hud --help` works; CI is green.

### Stage 1 — Log core (done)

1. `source/ulog.py`: load a `.ulg` into raw topics with multi-instance support
2. `channels/registry.py`: channel list with units, kinds, descriptions
3. `channels/mapping.py` and the built-in stock PX4 profile; user profile
   merged on top; fallbacks, `scale`, `offset`, array indexing
4. `channels/derive.py`: Euler angles from the quaternion, ground speed,
   track, flight path angle, vertical speed, load factor
5. `timeline.py`: `FlightData`, `sample(t)`, interpolation by kind, gaps
6. `source/report.py` and `flight-replay inspect`: channel table and flavour
7. `flight-replay export`: sampled channels to CSV
8. Test helper that writes a minimal `.ulg`; unit tests for all of the above

Accept:
- `inspect` on the development log lists every channel as found (with source
  and rate) or missing, reports the flavour as custom, and does not fail
- Roll, pitch and heading exported at 50 Hz are smooth (no steps from the
  20 Hz source, no wrap jumps)
- Tests pass with no flight data in the repository

### Stage 2 — HUD drawing (done)

0. Bundled font (B612) with its licence file — done
1. `hud/style.py`, `hud/draw.py`: outlined strokes and text, scaling — done
2. `hud/projection.py`: pinhole projection — done
3. `hud/background.py`: synthetic sky/ground palettes — done
4. Elements, in this order: `pitch_ladder` with horizon line, `roll_scale`,
   `speed_tape`, `altitude_tape`, `heading_tape`, `vertical_speed`,
   `flight_path_marker`, `mode_annunciator`, `readout` — done; two unit sets
   shown together
5. `hud/layout.py` and a default layout following DESIGN.md section 4 — done
6. `flight-replay hud frame`, `sheet`, `clip` — done (clip renders frames in worker
   processes and pipes them to ffmpeg)
7. Reference-image tests — done, as four whole-frame scenes rather than one
   per element (`tests/test_reference.py`)
8. README demo images rendered from synthetic flight data — done
   (`scripts/make_demo.py`: hero frame, labelled parts, four layouts, four
   backgrounds; images are in English only, README.zh-TW.md uses the same)

Accept:
- A contact sheet of the default layout over all background palettes is
  readable everywhere (the user reviews and approves the look)
- The horizon line of the ladder coincides with the synthetic horizon at any
  roll and pitch
- A 30 s clip from the development log plays smoothly at 50 fps

### Stage 3 — Commanded versus actual (done)

- Command channels in the stock profile and in a user profile for the
  development log
- Bugs on speed and altitude tapes, flight director on the ladder, command
  readouts; cyan for commands (tape bugs and readouts done in stage 2)
- Strip chart of command against response (`strip_chart`, done early at the
  user's request; built-in layout `command-chart`)
- Angle of attack and sideslip from the vanes: built-in layout `aoa-chart`
  (done; the vane is the only series for now, the ESKF estimate is added once
  its field is known)
- Trend indicators where conventional (speed trend) — done: arrow to the
  speed in 10 s, from a straight-line fit over the last 1.5 s
- Flight director — done: `flight_director`, V-bar by default (the user's
  choice), crossbars and ghost aircraft kept as styles
- Every element listed with its options (`flight-replay hud elements`) and new ones
  addable as extensions — done (the user's requirement)

Accept: a clip of a manoeuvre shows command and response moving separately
and legibly. — accepted by the user on the development log, 210–240 s (STAB,
roll commands to ±35°, pitch to ±30°, `command-chart` layout).

### Stage 4 — Map (done)

- Tile sources as presets with attribution; download for the flight bounding
  box into the cache; offline afterwards — done: `flight-replay hud tiles`,
  presets `eox-s2-2016`, `nlsc-emap`, `nlsc-emap-contours`; any other
  source as a table in the layout
- `map` element: track, current position, heading, north-up or track-up —
  done, also heading-up, fixed range or whole flight, rectangle or circle,
  trail and dashed rest of the flight; built-in layout `map`
- Verify and document the terms of each preset source — done:
  [MAP_SOURCES.md](MAP_SOURCES.md) (OpenStreetMap's tile servers forbid
  downloading ahead, so they are not a preset)
- README image with the map (the user asked for one): the simulated flight's
  track, never a real one — done (`docs/images/map.jpg`), track only: the
  user wants no real place on GitHub, only illustrations

Accept: the map element renders from cache with the network disabled. —
accepted by the user: `tests/test_map.py`, and both presets rendered for the
development flight from real tiles on the development machine (images kept
there, not in the repository).

### Stage 5 — Video (done, released as flight-hud 0.1.0 on 2026-12-10)

1. Probe and decode, footage in several files joined in order — done
2. Lens model: pinhole and fisheye (odd polynomial), principal point,
   mounting angles; aircraft-fixed symbols centred on the nose — done
3. Horizon in the image, analysis copies, time alignment against logged roll
   (no camera-side sensor file), `flight-replay hud sync` — done
4. Camera calibration from the horizon and the logged attitude, aircraft
   mask, `flight-replay hud calibrate` — done
5. `flight-replay hud check`: check frames at the steepest banks, and the fastest
   roll with the log shifted −2..+2 frames — done
6. `flight-replay hud render`: finished MP4 with sound, output chosen by resolution
   and quality or by target file size (DESIGN.md section 7) — done
7. Transparent layer — next, after 0.1.0

Synthetic footage for the tests (`tests/fake_footage.py`): the simulated
flight with continuous rolling and pitching, ray-traced through a known
fisheye, with a fake wing and fuselage. Sync finds the offset within a frame;
calibration puts the horizon and ±10° pitch lines within about a degree of
the true camera's and masks the wing and fuselage.

On the development footage (three files, 671 s, 2560×1440 at 50 fps; kept
off the repository):

- Calibration took 6 minutes on 12 processes in 0.1.0, about 4 minutes in
  0.2.0 from an empty cache with `--hwaccel cuda`: fisheye, 202° across the
  width, horizon found within 1.2° of the logged one (median; 3.1° at the
  90th percentile).
- Offset −3.676 s, drift −24 ppm, correlation 0.996 against 0.70 for the
  next-best offset. Fitted per minute, the offset stays within 18 ms (under
  one frame of 20 ms).
- At the fastest roll (162°/s, about 3° per frame) the ladder sits on the
  horizon at the offset found; one frame either way visibly misses it.
- Through a full 360° turn (log 501–518 s) the ladder stays on the horizon.
- `render` of log 210–240 s at full size: 1500 frames in 68 s on 12
  processes, 77 MB with sound.

Accept: on the development footage the ladder stays on the real horizon
through a full turn, and the offset found automatically matches a manual
check within one frame.

### Stage 6 — Public release

The repository is public since 2026-12-11, at flight-hud 0.1.0. Version 0.2.0
(2026-12-11) adds the anchor and the fixes and speed-ups of a code review
(architecture and speed, two independent reviewers). Version 0.3.0
(2026-12-11) adds encoding on an NVIDIA GPU (`--encoder nvenc`). A sample log
is in `tests/anchors/stab-30s/` (30 s of real flight, no position), which is
also the first anchor: every version is compared with it in CI. Still open:
sample footage, and the items below not marked done. When a flight with
stock PX4 firmware and onboard video is available, a new anchor with footage
replaces it.

- Publishable sample log and footage, example configurations
- README demo from real footage — done in 0.1.0: the user agreed to show the
  development flight's 210–240 s segment (the stage 3 acceptance clip) with
  the HUD over the matching onboard video, next to the synthetic-background
  version, and on 2026-12-11 that the real scenery may be seen in a still.
  The README has a still of log 214 s over the onboard video and a GIF of
  log 218–230 s over the synthetic background; no video of the real footage
  is published. Only that segment, never the whole flight; no map with the
  real track in it, no coordinates.
- User documentation, README translation updated
- Review of names, licences (font, tiles), and repository history for data
  that must not be published

## The 3D replay scene (stages S1 to S6)

A 3D view from an outside camera, for flights and for fights between several
aircraft, with ACMI files as input. Its design is in [SCENE.md](SCENE.md).

### S1: minimum scene (built)

One aircraft from an ACMI file, its trail, ground, sky and haze, an orbit
camera; a PNG and an MP4; rendering speed measured.

Check: the frame shows the aircraft with the attitude the data says, over a
horizon that is level when the camera is level; the clip plays smoothly.

### S2: models and scene file

STEP conversion as a command (`flight-replay model`, built): made once and
reused while the file, the options and the converter stay the same. The
scene file (TOML, built, see SCENE.md): aircraft, models, colours, display
scale, environment, camera shots over time, playback speed. Several aircraft
and several models (built). Ground shadows (built, see SCENE.md, "Shadows").

### S3: 2D layer (built)

The 2D information layer over the rendered frame, from the look the owner
chose among three studied directions (mock-ups in the working files):
direction B, "ATC data block", with the title of direction C. Details in
[SCENE.md](SCENE.md), "Overlay". The scoring cone in 3D (`scene/cone.py`) is built too and
shares the overlay's scoring (`scene/scoring.py`, SCENE.md "Scoring"). Not
built yet: user channels in labels and the head-to-head strip
(`[overlay.strip]` is listed but refuses `show = true`).

### S6: fleet and comparison views (first version built)

Built (details in [SCENE.md](SCENE.md), "Fleet"): track files in local metres
([TRACKS.md](TRACKS.md)); many aircraft sharing one model, instanced;
colour from a group or a channel through a colormap; opacity, highlight and
fades from data; line or ribbon trails; a grid ground; group framing by
percentile and a follow camera that can follow a reference path; title,
clock, legend, counters and labels of highlighted flights; panels side by
side with captions. Not built yet: a "ghost" run drawn half transparent
next to a solid one in the same picture (possible today only as two groups
with their own opacity in one track file), values that belong to the whole
scene rather than to a flight, labels for every flight, moving control
surfaces.

The plan, as asked for:

A second use of the scene (asked for by the user on 2026-12-11): the
animations of training and hardware-in-the-loop results that were made with
Blender scripts. Three kinds of picture:

- **Fleet.** A hundred aircraft at once, each on its own place of a grid or
  in its own lane, each showing its deviation from its own trim; the camera
  follows the middle of the fleet; an aircraft that is lost disappears.
- **Comparison.** Two or more runs from the same start in one picture, one
  solid and the others half transparent.
- **Captions and counters.** A title, lines of explanation, a bar that fills
  ("7 / 100 near trim"), one bar per lane.

What the scene needs for them, beyond S1 to S3:

- **Tracks in local metres.** A neutral input next to ACMI: time, position
  north-east-down in metres, attitude, and any further channels, one table
  per aircraft (NPZ or CSV). Where each aircraft stands on the grid, and what
  its deviation from trim is, is worked out by the task that makes the file,
  not by flight-replay.
- **Colour from a channel.** The colour of an aircraft and of its trail
  follows a channel through a colour scale (green near trim, red far from it).
- **Opacity** per aircraft, and visibility from a channel.
- **Trails as ribbons** with a width in metres, as well as lines with a width
  in pixels.
- **A grid ground** as an environment variant: dark, with lines every few
  metres, fading into the horizon.
- **A camera that follows a group**: the median or the bounding box of chosen
  aircraft.
- **Scene-level overlays** in the 2D layer: text, counter and bar elements
  that read scene channels (values that belong to the whole scene, not to one
  aircraft).
- **Many copies of one model** drawn efficiently.

The moving control surfaces ([ROADMAP.md](ROADMAP.md)) are part of the same family: one of the
Blender animations shows the ailerons moving, a failed one in red.

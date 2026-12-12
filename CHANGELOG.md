# Changelog

## Unreleased

### Duel overlay

- Calmer data blocks. A block no longer jumps: before anything is drawn,
  each block's way through the whole file is worked out so that it goes
  round an aircraft, another block or a designator square in time and never
  moves faster than `max_speed` (360 px per second of video at 1080 lines).
  The jumps of 0.4 (up to 485 px in one frame on the duel, a block thrown to
  the other side of its aircraft and back) came from a moving block being
  pushed off an aircraft the shortest way in each frame on its own.
- Blocks stay put longer: they rest `dwell` (1 s) after arriving, moving
  costs more (`switch_cost` 400) and moves gather and lose speed.
- At a camera cut a block keeps its place on the screen when it can
  (`cut = "hold"`), else fades out and in (`fade`, 0.2 s); `cut = "fade"`
  and `cut = "jump"` are the other choices.
- New `[overlay.placement]` options `max_speed`, `switch_cost`,
  `correction`, `cut` and `fade`; the placement of 0.4 is
  `correction = "shortest"`, `cut = "jump"`, `max_speed = 0`,
  `switch_cost = 150`, `dwell = 0.2`. `dwell` now counts from a block's
  arrival.
- `scripts/measure_blocks.py` reports, per block, the largest per-frame
  change of its offset, moves per minute, the shortest rest, overlaps and
  flips.

### Removed

What the rename to flight-replay kept for the 0.4 releases is gone, so the
next release is 0.5.0.

- The `flight-hud` command is no longer installed; use `flight-replay`.
  Upgrading removes the script, so there is nothing left to print a note:
  a shell then says the command is not found.
- The HUD commands at the top level (`flight-replay frame`, `sheet`, `clip`,
  `sync`, `calibrate`, `check`, `render`, `tiles`, `elements`) no longer
  run. Each exits with code 2 and one line naming its new form, for
  example ``error: frame moved to `flight-replay hud frame` in 0.4.0``.
- `FLIGHT_HUD_DATA` is no longer read. Set alone (without
  `FLIGHT_REPLAY_DATA`), it brings one warning naming `FLIGHT_REPLAY_DATA`,
  and the working files go to the user's cache folder.

### Fixed

- The tests of STEP length units no longer depend on their order. The
  test helper that writes STEP files asked for inches or metres before
  OpenCascade's STEP settings existed in the process, so the first file
  was written in millimetres. `model convert` itself was right: files in
  different units converted one after another in one process keep their
  own unit, report and scale (now tested in every order).

## 0.4.1

No change to the program. The README's moving pictures are animated WebP
(full colour, 1280 px, 24 frames a second) instead of GIF, the duel picture
rises to the view from above in one camera move, and the HUD animation is
shown in the page, drawn from the sample log in the repository. Released so
that the project page on PyPI shows them.

## 0.4.0

The first release as **flight-replay**, and the first on PyPI. The project
was called flight-hud before and was tagged 0.1.0 to 0.3.0 in the
repository only; this release continues that version line under the new
name, with the 3D replay scene added. Install with
`pip install flight-replay`, or `flight-replay[scene]` for the 3D scene and
`flight-replay[cad]` for making aircraft meshes from CAD.

### Instrument overlay (`flight-replay hud`)

- Aviation instruments drawn from a PX4 log: pitch ladder and horizon, roll
  scale, speed, altitude and heading tapes, vertical speed, flight path
  marker, flight director, mode annunciator, readouts, strip charts of
  command against response, and a moving map. Every instrument is optional
  in the layout and lists its options with `flight-replay hud elements`;
  new ones can be added as extensions. Built-in layouts `default`,
  `command-chart`, `aoa-chart` and `map`.
- Two unit sets shown together (aviation and metric); commanded values in
  cyan next to the actual ones.
- Preview without footage: single frames, contact sheets and clips over a
  synthetic sky and ground (`hud frame`, `hud sheet`, `hud clip`).
- Over onboard footage: time alignment from the horizon in the picture
  (`hud sync`), camera calibration including fisheye lenses and the
  aircraft mask (`hud calibrate`), check frames (`hud check`) and the
  finished video with sound (`hud render`), on x264 or NVENC.
- Map tiles from documented sources, downloaded once into the cache and
  read offline afterwards (`hud tiles`).

### 3D replay scene (`flight-replay scene`, extra `[scene]`)

- A fight between a few aircraft from a Tacview ACMI 2.x file, seen from an
  outside camera: aircraft models, trails, ground, sky, haze and ground
  shadows, rendered on the GPU or on a software Vulkan driver.
- One TOML scene file: aircraft, models, colours, display scale,
  environment, camera shots with blends (orbit, fit, chase, fixed, top,
  follow), slow motion and holds.
- A 2D layer in the HUD's style: data blocks pinned to the aircraft, the
  line of sight with range and angles, title and clock; the duel's scoring
  rule, with the scoring cone drawn in 3D.
- Tools for directing a clip without watching it: `scene events` (facts of
  the fight), `scene check` (warnings about fast blends and lost aircraft)
  and `scene preview` (a captioned contact sheet of the clip).
- Fleet scenes: many simulated flights from track files in local metres
  (NPZ, CSV or a folder), sharing one model, coloured by group or by a
  channel, with legends, counters and panels side by side.
- Aircraft meshes from CAD (STEP) with `flight-replay model` (extra `[cad]`).

### Log tools

- `flight-replay inspect` (what a PX4 log contains, channel by channel),
  `export` (channels sampled at a fixed rate to CSV) and `channels` (every
  channel with its unit and stock PX4 source). Mapping profiles adapt
  custom logs.

### Every command

- A command refuses to write over a file it reads (log, footage, scene
  file, ACMI or track file, model) and an output whose extension does not
  fit what it writes, naming both. Pictures, CSV tables and videos are
  written beside the output and moved into place when complete.
- The clip commands (`hud clip`, `scene clip`) encode with NVENC where one
  test frame encodes with it and with x264 otherwise (`--encoder auto`, the
  default), and print which; `--encoder x264` or `nvenc` chooses.

### Changes from flight-hud 0.3.0

- The command is `flight-replay`; the HUD commands moved under
  `flight-replay hud` (`flight-hud frame` is now `flight-replay hud frame`).
  The old top-level forms and a `flight-hud` command still work, with a
  one-line note naming the new form; they will be removed in a later
  version.
- The working-data folder is named by `FLIGHT_REPLAY_DATA`;
  `FLIGHT_HUD_DATA` is still read when it is not set. Without either, the
  cache is `~/.cache/flight-replay` (it was `~/.cache/flight-hud`; the old
  folder can be deleted).
- The import package is `flight_replay` (HUD element extensions import
  from `flight_replay.hud.elements.base`).
- `hud clip` defaults to `--encoder auto` (it was x264); `hud render`
  still defaults to x264.
- Help is plain text (no boxes), so names in brackets such as `[tracks]`
  show as written.

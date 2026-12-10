# flight-hud architecture

Status: plan, not yet implemented. Read together with [DESIGN.md](DESIGN.md)
(what the tool does) and [ROADMAP.md](ROADMAP.md) (in which order it is built).

## 1. Principles

1. **Log first, video last.** The log reader and the HUD drawing are complete
   and testable without any video. Video is only the last stage that puts
   pixels behind the HUD.
2. **The HUD never reads a log.** Elements draw from a `FlightState`, a plain
   snapshot of named values at one instant. Where the values came from is not
   their concern.
3. **Nothing is mandatory.** A missing value hides the element that needs it.
   A layout lists only what the user wants on screen.
4. **Operable by an agent.** Every step is a command with text or image
   output that can be checked without a GUI. Errors say what to change.
5. **No hidden data.** Footage, logs and map tiles stay outside the repository.

## 2. Data flow

```
 .ulg ──> source ──> raw topics ──> channel mapping ──> FlightData
                                          ▲                 │
                                   mapping profile          │ sample(t)
                                                            ▼
 layout file ──> elements ──────────────────────────> FlightState
 style file  ──┘     │                                      │
                     ▼                                      │
                  renderer  <───────────────────────────────┘
                     │  RGBA frame
        ┌────────────┼────────────────┐
        ▼            ▼                ▼
   preview PNG   contact sheet   video stage (later): background + encode
```

## 3. Package layout

```
src/flight_hud/
  cli.py                 command-line entry point
  config.py              configuration models and loading (one TOML file)
  source/
    ulog.py              read .ulg into raw topics (pyulog)
    report.py            what the log contains: topics, rates, gaps, flavour
  channels/
    registry.py          the fixed list of channels: name, unit, kind
    mapping.py           apply a mapping profile to raw topics
    profiles/            built-in mapping profiles, one TOML per PX4 line
    derive.py            derived channels (Euler angles, load factor, track ...)
  timeline.py            FlightData, sampling into FlightState
  hud/
    style.py             colours, line widths, outline, font, unit choice
    draw.py              outlined lines, outlined text, clipping helpers
    projection.py        angle -> pixel; pinhole now, calibrated lens later
    layout.py            layout file -> placed element instances
    elements/            one module per element, registered by name
    renderer.py          draw all elements for one FlightState -> RGBA array
    background.py        synthetic sky/ground background for previews
  preview.py             single frame and contact sheet
  # later stages
  sync/                  time alignment (camera gyro log, horizon fallback)
  camera/                lens profile, mounting angles, calibration
  map/                   tile download, cache, track drawing
  video/                 probe, decode, composite, encode (ffmpeg)
```

## 4. Channels

A channel is a named physical quantity with a fixed unit and sign convention.
The registry is the contract between the log side and the HUD side.

| Group | Channels |
|---|---|
| Attitude | `attitude.q` (quaternion), derived `roll`, `pitch`, `heading` (rad) |
| Rates | `rate.p`, `rate.q`, `rate.r` (rad/s) |
| Position | `lat`, `lon` (deg), `alt.amsl`, `alt.rel` (m) |
| Velocity | `vel.n`, `vel.e`, `vel.d` (m/s), derived `groundspeed`, `track`, `vs`, `fpa` |
| Air data | `airspeed.ias`, `airspeed.tas` (m/s), `aoa`, `aos` (rad, reserved) |
| Load | `accel.x/y/z` (m/s²), derived `nz` (g) |
| Commands | `cmd.roll`, `cmd.pitch`, `cmd.heading`, `cmd.airspeed`, `cmd.alt`, `cmd.vs`, `cmd.throttle` |
| Actuation | `throttle`, `surface.*` |
| Status | `mode` (text), `armed`, `vtol_state`, `landed` |
| Energy | `battery.v`, `battery.a`, `battery.pct` |
| Environment | `wind.n`, `wind.e` |
| Time | `utc` |

Each channel has a kind that fixes how it is sampled between log points:
`linear`, `angle` (wraps), `quaternion` (slerp), `step` (hold last, for modes).

### Mapping profiles

A mapping profile says where each channel comes from in a log:

```toml
# profiles/px4-1.15.toml (illustrative)
[channel."airspeed.ias"]
source = "airspeed_validated.indicated_airspeed_m_s"

[channel."cmd.airspeed"]
source = ["tecs_status.true_airspeed_sp", "tecs_status.airspeed_sp"]  # first that exists

[channel.aoa]
source = "debug_array.data[12]"     # user profile for a custom build
scale = 0.0174533                   # deg -> rad
```

- Built-in profiles cover stock PX4. A user profile is merged on top and is
  the place for custom topics.
- `source` may be a list of fallbacks. `scale`, `offset` and `instance` are
  the only transforms; anything more complex belongs in `derive.py`.
- The mapping result records, per channel: the source actually used, the
  sample rate, and time coverage. `flight-hud inspect` prints this table.

### Log flavour

Logs written by firmware that is not stock PX4 (for example code generated
from Simulink) can differ: topics missing, extra custom topics, different
rates. The reader does not try to guess meanings. It:

- detects and reports the flavour as `stock` or `custom` (unknown topics,
  expected topics missing) in the inspect report,
- never fails on a missing topic,
- relies on a user mapping profile for custom topics.

The development log is of this kind: PX4 1.15 line on FMU-v6C, attitude at
20 Hz, no `tecs_status`, and custom topics `debug_array`, `debug_vect`,
`my_angle_data`. Their field meanings come from the user profile.

## 5. Timeline

- `FlightData`: channels on the log clock (seconds from log start), each with
  its own timestamps. No global resampling at load time.
- `FlightData.sample(t) -> FlightState`: interpolates each channel by its
  kind. A channel with no data within a configurable gap of `t` is `None`.
- `FlightState` also carries short histories where an element needs a trend
  (speed trend arrow, vertical speed), provided by the timeline, not computed
  by elements.
- The mapping from video time to log time is one number (offset) plus an
  optional rate factor, held in the configuration. Until the sync stage
  exists it is set by hand or left at zero.

## 6. HUD

### Elements

Every element is a class with the same small interface:

```python
class Element:
    name: str                       # used in layout files
    needs: tuple[str, ...]          # channels; missing -> element not drawn
    optional: tuple[str, ...]       # channels that add detail when present
    def draw(self, canvas, state, box, style, projection): ...
```

First set: `pitch_ladder`, `roll_scale`, `flight_path_marker`,
`flight_director`, `speed_tape`, `altitude_tape`, `vertical_speed`,
`heading_tape`, `mode_annunciator`, `readout` (generic value with label, used
for g, throttle, battery, wind), `aoa_indexer` (reserved), `map` (later).

Commanded values are drawn by the element that owns the scale: bugs on the
tapes, the flight director on the ladder. They are optional channels.

### Layout

```toml
[canvas]
width = 2560
height = 1440

[[element]]
type = "speed_tape"
anchor = "left"          # named anchor or [x, y] in fractions of the canvas
offset = [0.12, 0.0]
size = [0.09, 0.55]
source = "airspeed.ias"  # element options
unit = "m/s"
```

Positions and sizes are fractions of the canvas, so one layout works at any
resolution. Line widths and text sizes scale with canvas height.

### Style

One style object shared by all elements: primary colour, command colour
(magenta), caution colour, outline colour and width, font, text sizes.
Every stroke and glyph is drawn twice: dark outline first, colour on top.
This is the single mechanism that keeps the HUD readable over sky and ground,
so elements must use the helpers in `draw.py` and never stroke directly.

Font: B612 (designed for cockpit displays, SIL Open Font License), bundled.

### Projection

Conformal elements (pitch ladder, horizon line, flight path marker, flight
director) ask the projection where a direction in body axes falls on the
image. Stage one ships a pinhole projection with a configurable field of view.
The video stage adds a calibrated lens model and mounting angles behind the
same interface, so elements do not change.

### Preview background

Without a video, frames are drawn over a synthetic background: sky and ground
split at the true horizon computed from the same projection and attitude, in
selectable palettes (bright sky, overcast, dark ground, snow, sunset). This is
how readability and horizon alignment are checked before any video exists.

## 7. Commands

| Command | Stage | Output |
|---|---|---|
| `flight-hud inspect LOG` | 1 | channel table: source, rate, coverage; flavour; warnings |
| `flight-hud export LOG --channels ... ` | 1 | CSV of sampled channels, for checking against other tools |
| `flight-hud frame CONFIG --at T` | 2 | one PNG |
| `flight-hud sheet CONFIG --times ...` | 2 | contact sheet PNG across times and backgrounds |
| `flight-hud clip CONFIG --from T0 --to T1` | 2 | short HUD-only video over the synthetic background |
| `flight-hud sync`, `calibrate`, `render` | later | see ROADMAP |

`inspect` and `sheet` are the two commands an agent uses to decide what to do
next, so their output must be complete and stable.

## 8. Technology

| Need | Choice | Reason |
|---|---|---|
| Language | Python 3.11+ | pyulog, fast to change, easy for agents |
| Environment | `uv`, `pyproject.toml`, `src/` layout | reproducible, one command |
| Log parsing | `pyulog` | reference parser from the PX4 project |
| Arrays | `numpy` | |
| Drawing | `skia-python` | anti-aliased vector drawing, text, clipping, fast on CPU |
| Config | TOML + `pydantic` | readable errors that tell an agent what to fix |
| CLI | `typer` | |
| Video (later) | `ffmpeg` through pipes | |
| Tests | `pytest`, image comparison with tolerance | |
| Lint/format | `ruff` | |

Drawing calls go through `hud/draw.py` so the library can be replaced if
needed, but no general abstraction layer is built up front.

## 9. Testing

- Unit tests build `FlightData` from synthetic arrays; no log file needed.
- The log reader is tested with a tiny `.ulg` written by a test helper
  (ULog is a simple format), so the test suite carries no flight data.
- A local development log can be pointed to with `FLIGHT_HUD_DEV_ULOG`;
  tests that need it are skipped when it is unset.
- Each element has reference images at fixed states; comparison allows a
  small tolerance. Reference images are synthetic and are committed.

## 10. Later stages (outline only)

- **Sync.** The development camera writes a Gyroflow `.gcsv` gyro log next
  to each video. Primary method: cross-correlate camera gyro with log gyro
  (`sensor_combined`), which also yields the camera-to-body rotation.
  Fallback for cameras without gyro: horizon roll from the image against
  logged roll.
- **Camera.** Lens model from Gyroflow lens profiles where available;
  mounting angles from the gyro alignment, refined against the visible
  horizon.
- **Map.** Tiles for the flight bounding box downloaded once into the cache;
  attribution drawn on the map; background `none` draws the track only.
- **Video.** Decode with ffmpeg, composite, encode; or write a transparent
  layer.

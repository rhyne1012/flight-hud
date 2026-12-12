# flight-replay architecture

Read together with [DESIGN.md](DESIGN.md) (what the instrument overlay does),
[SCENE.md](SCENE.md) (the 3D replay scene) and [ROADMAP.md](ROADMAP.md)
(what comes next); how it was built is in [HISTORY.md](HISTORY.md).

## Two halves and what they share

flight-replay makes two kinds of picture from flight data:

- **The instrument overlay (HUD)**, `flight-replay hud ...`: aviation
  instruments drawn from a PX4 log over the onboard footage of the same
  flight, or over a synthetic sky and ground. Code: `hud/`, `map/`,
  `video/`, `preview.py`. Sections 2 to 7 below.
- **The 3D replay scene**, `flight-replay scene ...`: aircraft seen from an
  outside camera, either a fight between a few aircraft read from an ACMI
  file or many simulated flights read from track files (a fleet). Code:
  `scene/`, `source/acmi.py`, `source/tracks.py`; it needs the optional
  extra `flight-replay[scene]` (a GPU library and a mesh loader). Section 11
  and [SCENE.md](SCENE.md).

What they share:

- **Channels and `FlightData`** (sections 4 and 5): every source (ULog,
  ACMI, tracks) is read into the same named channels with fixed units, so
  the HUD and the scene's readouts measure the same quantities the same way.
  `flight-replay inspect`, `export` and `channels` work on this layer.
- **Drawing** (`hud/draw.py`, `hud/style.py`, `hud/typeset.py`, the bundled
  fonts): every stroke and glyph of the HUD and of the scene's 2D layer goes
  through the same outlined helpers.
- **Palettes** (`hud/background.py`): the HUD's synthetic sky and ground
  are also the scene's sky, ground and haze.
- **Encoding** (`video/encode.py`): frames piped to ffmpeg, x264 or NVENC.
- **The working-data folder and cache** (`cache.py`): `FLIGHT_REPLAY_DATA`
  names the folder for working files, `<data>/cache` holds everything that
  can be made again (analysis copies, map tiles, scene textures, overlay
  plans, converted models); without the variable the cache is the user's
  cache folder (`~/.cache/flight-replay`). `FLIGHT_HUD_DATA`, the
  variable's name before 0.4.0, is no longer read; set alone, it brings a
  warning that names the new one.
- **One command**, `flight-replay` (`cli.py`, section 8), and one aircraft
  model converter, `flight-replay model` (`scene/convert.py`, extra
  `flight-replay[cad]`).

## 1. Principles

1. **Log first, video last.** The log reader and the HUD drawing are complete
   and testable without any video. Video is only the last stage that puts
   pixels behind the HUD.
2. **The HUD never reads a log.** Elements draw from a `FlightState`, a plain
   snapshot of named values at one instant; elements that show history (strip
   chart, map track, trend arrows) also read channels from `FlightData`.
   Both are channels, independent of the log format; no element touches the
   log source.
3. **Nothing is mandatory.** A missing value hides the element that needs it.
   A layout lists only what the user wants on screen.
4. **Operable by an agent.** Every step is a command with text or image
   output that can be checked without a GUI. Errors say what to change.
5. **No hidden data.** Footage, logs and map tiles stay outside the repository.
6. **Rendering is offline.** Only `flight-replay hud tiles` uses the network; every
   other command works with it switched off.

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
   preview PNG   contact sheet   video: over decoded footage, encoded to MP4
```

## 3. Package layout

```
src/flight_replay/
  cli.py                 command-line entry point
  source/
    ulog.py              read .ulg into raw topics (pyulog)
    px4_topics.txt       topic names of stock PX4 1.14-1.18 (generated)
    report.py            what the log contains: topics, rates, gaps, flavour
  channels/
    registry.py          the fixed list of channels: name, unit, kind
    series.py            one channel's samples; interpolation by kind
    mapping.py           profiles: load, validate, merge, apply to raw topics
    profiles/px4.toml    the stock PX4 profile, fallbacks across 1.14-1.18
    derive.py            derived channels (Euler angles, load factor, track ...)
  timeline.py            FlightData, sampling into FlightState
  hud/
    style.py             colours, line widths, outline, font, unit choice
    draw.py              outlined lines, outlined text, clipping helpers, layers
    typeset.py           faces: cap-height sizing, tabular digits, fallback fonts
    projection.py        angle -> pixel: pinhole, or the calibrated lens
    layout.py            layout file -> placed element instances
    elements/            one module per element, registered by name
    renderer.py          draw all elements for one FlightState -> RGBA array
    background.py        synthetic sky/ground background for previews
  map/
    geo.py               Web Mercator: lat/lon -> pixels, tile ranges
    tiles.py             tile sources and presets, cache, download, mosaic
  preview.py             single frame, contact sheet, clip
  cache.py               working-data folder ($FLIGHT_REPLAY_DATA) and cache folder
  video/
    probe.py             ffprobe: size, rate, frames, sound; footage of several files
    decode.py            frames from ffmpeg as arrays, by exact frame time
    encode.py            frames to H.264 through ffmpeg (x264 or NVENC)
    proxy.py             320-pixel analysis copy of each file, cached
    horizon.py           the horizon in one frame: best "up" direction
    sync.py              horizon over the footage, time offset and drift, sync file
    fit.py               robust least squares and Nelder-Mead (numpy only)
    calibrate.py         aircraft mask, lens and mounting fit, camera file
    check.py             check frames and the offset sheet
    render.py            output size, chunked rendering, sound
```

## 4. Channels

A channel is a named physical quantity with a fixed unit and sign convention.
The registry is the contract between the log side and the HUD side.

| Group | Channels |
|---|---|
| Group | Channels |
|---|---|
| Attitude | `attitude.q` (quaternion), derived `roll`, `pitch`, `heading` (rad); `rate.p`, `rate.q`, `rate.r` (rad/s) |
| Position | `lat`, `lon` (deg), `alt.amsl`, `alt.rel` (m) |
| Velocity | `vel.n`, `vel.e`, `vel.d` (m/s), derived `groundspeed`, `track`, `vs`, `fpa` |
| Air data | `airspeed.ias`, `airspeed.tas` (m/s), `aoa`, `aos` (rad, reserved) |
| Load | `accel.x/y/z` (m/s²), derived `nz` (g) |
| Commands | `cmd.q` (quaternion), `cmd.roll`, `cmd.pitch`, `cmd.heading`, `cmd.airspeed`, `cmd.alt`, `cmd.vs` |
| Actuation | `throttle` (0 to 1) |
| Status | `mode` (enumerated, with labels), `armed`, `vtol_state`, `landed` |
| Energy | `battery.v`, `battery.a`, `battery.remaining` (0 to 1) |
| Environment | `wind.n`, `wind.e`, derived `wind.speed`, `wind.from` |
| Time | `utc` (s since 1970) |

`flight-replay channels` prints the full list with units and stock sources.
Conventions: SI units, angles in radians, body axes forward-right-down, earth
axes north-east-down, quaternions [w, x, y, z] from body to earth.

Each channel has a kind that fixes how it is sampled between log points:
`linear`, `angle` (shortest way round, then wrapped to [-pi, pi) or
[0, 2 pi)), `quaternion` (slerp), `step` (last value holds; flight mode).

Samples are cleaned when a channel is built: times sorted, duplicates
removed, non-finite values dropped. Between two samples further apart than
max(0.25 s, 3 × the nominal interval) there is no value, so a stretch of NaN
in the log (PX4 writes NaN for inactive setpoints) becomes a gap instead of
being bridged. Values are never extrapolated beyond the first or last sample;
step channels hold to the end of the log.

Sample times use `timestamp_sample` when a topic has it, else `timestamp`.

Channels named `user.*` are declared by a user profile (with unit and kind)
and are carried through like registry channels.

### Mapping profiles

A mapping profile says where each channel comes from in a log:

```toml
name = "my-airframe"

[channel."cmd.airspeed"]
source = [
    "fixed_wing_longitudinal_setpoint.equivalent_airspeed",  # first that exists
    "tecs_status.equivalent_airspeed_sp",
]

[channel.aoa]
source = "debug_array.data[12]"     # user profile for a custom build
scale = 0.017453292519943295        # deg -> rad

[channel."user.vane_left"]
source = "my_topic.vane[0]"
unit = "deg"
kind = "angle"
```

- One stock profile (`profiles/px4.toml`) covers PX4 1.14 to 1.18 through
  fallback lists. User profiles (`--profile`, repeatable) are merged on top;
  a user rule replaces the stock rule for the same channel.
- Rule options: `source` (one or a list), `instance`, `scale`, `offset`,
  `valid` (a field of the same topic; samples where it is 0 are dropped),
  `zero_is_invalid`, `labels` (a `[labels.*]` table for step channels).
  Anything more complex belongs in `derive.py`.
- A derived channel is computed only when no rule mapped it, so a logged
  value always wins.
- Unknown keys and channel names are errors that name the problem.
- The mapping result records, per channel: the source actually used, the
  sources tried, the sample rate, and time coverage. `flight-replay inspect`
  prints this table.

### Log flavour

Logs written by firmware that is not stock PX4 (for example code generated
from Simulink) can differ: topics missing, extra custom topics, different
rates. The reader does not try to guess meanings. It:

- reports the flavour as `custom` when the log has topics that no stock PX4
  release 1.14 to 1.18 defines (list in `source/px4_topics.txt`, regenerated
  by `scripts/update_px4_topics.py`), and lists debug topics, whose content
  is firmware specific,
- never fails on a missing topic,
- relies on a user mapping profile for custom topics.

The development log is of this kind: PX4 1.15.4 (dev) on FMU-v6C, attitude
at 20 Hz, no `tecs_status`, the custom topic `my_angle_data`, and the debug
topics `debug_array` and `debug_vect`. Their field meanings come from a user
profile.

## 5. Timeline

- `FlightData`: channels on the log clock (seconds from log start), each with
  its own timestamps. No global resampling at load time.
- `FlightData.sample(t) -> FlightState`: interpolates each channel by its
  kind. A channel with no data within a configurable gap of `t` is `None`.
- Elements that need a history or a trend (strip chart, map track, speed
  trend arrow) sample the channels they need from `FlightData`, which the
  frame carries; they never read the log source.
- The mapping from video time to log time is one number (offset) plus an
  optional rate factor (drift), held in the sync file that `flight-replay
  hud sync` or `calibrate` writes, or given by hand with `--offset`.

## 6. HUD

### Elements

Every element is a class with the same small interface
(`hud/elements/base.py`):

```python
class Element:
    name: str  # used in layout files
    needs: tuple[str, ...]  # channels; missing -> element not drawn
    Options: type[pydantic.BaseModel]  # the element's table in the layout

    def draw(self, frame: Frame) -> None: ...
```

`Frame` carries the pen, the `FlightState`, the resolved style, the view
(projection with the current attitude), the frame size, the unit sets and,
for elements that show history, the whole `FlightData`.

Done: `pitch_ladder`, `roll_scale`, `flight_path_marker`,
`aircraft_reference`, `flight_director` (styles `vbar`, `crossbars`,
`aircraft`), `speed_tape` (with a trend arrow), `altitude_tape`,
`vertical_speed`, `heading_tape`, `mode_annunciator`, `readout` (generic value
with label, used for g, throttle, battery, wind, log time), `strip_chart`
(channels against time around the current moment), `map` (see below).
Later: `aoa_indexer` (reserved). `flight-replay hud elements [--layout L] [--json]` prints the
current list with every option; `hud/catalogue.py` builds it from the
classes, taking each option's help from the comment after it.

Commanded values are drawn by the element that owns the scale: bugs on the
tapes, the flight director around the aircraft symbol. They are optional
channels.

### Adding an element

Rules, so the list stays complete for whoever chooses elements next:

- One class per instrument; variants are options (e.g. `style`), not copies.
- A docstring whose first paragraph says what it shows, `needs` listing the
  channels, and an `Options` class with a short comment after every option
  (a test fails if one is missing).
- Draw only through the `Pen` in `frame.pen`, so every stroke has an outline;
  sizes in reference pixels through `style.px`.
- Built-in elements go in `hud/elements/` and into the layouts that should
  show them. Others can stay outside the package as an extension: a Python
  file with the class decorated by `@register`, named in a layout:

```toml
extensions = ["elements/throttle_bar.py"]   # relative to the layout file

[[element]]
type = "throttle_bar"
box = [0.03, 0.62, 0.045, 0.76]
```

`examples/elements/throttle_bar.py` and `examples/layouts/throttle-bar.toml`
are a complete example. Extensions run when the layout is loaded (also in
each worker process of `clip`), so layouts with extensions must come from a
trusted source. An extension cannot reuse the name of an existing element.

### Layout

```toml
units = ["aviation", "metric"]   # first set large, second small; or one set

[camera]
hfov = 90.0                      # without a camera file from `hud calibrate`

[style]
command = [40, 215, 255]         # any StyleConfig field

[[element]]
type = "speed_tape"
box = [0.085, 0.27, 0.15, 0.73] # [x0, y0, x1, y1], fractions of the frame
source = "airspeed.ias"          # element options, checked per element
```

Boxes are fractions of the frame, so one layout works at any resolution.
Line widths and text sizes are given for a 1080-pixel-high frame and scale
with its height. Unit sets: `metric` (km/h, m, m/s) and `aviation` (kt, ft,
fpm); an element's own `unit` option overrides the first set for it. Built-in
layouts (`hud/layouts/`) can be named instead of a path: `default`,
`command-chart` (the default plus a roll and pitch strip chart) and
`aoa-chart` (the default plus angle of attack and sideslip; a panel without a
source says NO DATA).

### Style

One style object shared by all elements: primary colour (white), command
colour (cyan), caution colour, outline colour and width, font, text sizes.
Every stroke and glyph is drawn twice: dark outline first, colour on top.
This is the single mechanism that keeps the HUD readable over sky and ground,
so elements must use the helpers in `draw.py` and never stroke directly.

Font: B612 (designed for cockpit displays, SIL Open Font License), bundled.

### Projection

Conformal elements (pitch ladder, horizon line, flight path marker, flight
director) ask the projection (`hud/projection.py`) where a direction in body
axes falls on the image. A `Camera` holds the lens (`pinhole`, or `fisheye`
with r = f (θ + k1 θ³ + k2 θ⁵)), the field of view across the width, the
principal point and the mounting angles; `rays_optical` is the inverse
(pixel to direction, by Newton's method for the fisheye) used to trace the
preview background and by the video analysis. A fisheye wider than 180
degrees sees behind the camera, so the horizon is sampled all the way round
and drawn as separate pieces where it leaves the image. Aircraft-fixed
symbols centre on `Frame.centre`, the nose.

The layout's `[camera]` table sets these values for previews; with video,
the camera file from `flight-replay hud calibrate` replaces it.

### Map

`map` (`hud/elements/moving_map.py`) draws the track flown so far, the
aircraft as an arrow pointing along its heading, a scale bar and, unless the
map is north up, a north arrow. Options choose north, track or heading up;
the whole flight or a fixed `range` in metres around the aircraft; a
rectangle or a circle; how much track to keep (`trail`) and whether to show
the rest of the flight dashed (`ahead`).

Positions are Web Mercator pixels at zoom 20, so the track and tiles of any
zoom share one grid. What depends only on the flight (track at 0.5 s steps,
scale, tiles) is prepared once per flight; each frame moves and rotates it.

`background` is `"none"` (track only), a preset, or a source table (name,
URL template, attribution, maximum zoom). Presets are only sources whose
terms allow downloading a flight's area, rendering offline and publishing
the video; [MAP_SOURCES.md](MAP_SOURCES.md) records what each source allows
and why OpenStreetMap's own tiles are not offered. The zoom is chosen so that
a tile pixel is about a pixel of a 1080-line frame, capped at the source's
maximum. The source's attribution is always drawn, wrapped to the map's
width, and the map is fitted above it.

Tiles live in `$FLIGHT_REPLAY_DATA/cache/tiles/<source>/<z>/<x>/<y>.tile`
(else `~/.cache/flight-replay/tiles`). Rendering only reads the cache: a
missing tile stops the render with the command that downloads it.
`flight-replay hud tiles LOG -l LAYOUT` works out the tiles each map of the layout
needs for that flight (the same calculation the renderer makes), downloads
the missing ones one request at a time with a `flight-replay/<version>`
User-Agent, and refuses more than `--max-tiles` (300) at once.

### Preview background

Without a video, frames are drawn over a synthetic background: sky and ground
split at the true horizon computed from the same projection and attitude, in
selectable palettes (bright sky, overcast, dark ground, snow, sunset). This is
how readability and horizon alignment are checked before any video exists.

## 7. Video

**Footage.** `Footage` joins video files in the order given; footage time
runs through them back to back. All parts must share size and frame rate,
and the rate must be constant (a variable-rate file is refused with the
ffmpeg command that converts it). Frames are the clock: each part's frame
count comes from the container, frame `k` of the footage is at `k / rate`
with the exact rate (for example 30000/1001), and a part starts at the
frame after the previous part's last one. Decoding goes by frame number, so
chunks read across a join lose or repeat none.

**Analysis copy.** Every frame of each file is copied once at 320 pixels
wide (`$FLIGHT_REPLAY_DATA/cache/proxy/`, keyed by path, size and modification
time). The horizon search reads only these copies, so a full flight is
analysed in minutes; the horizon found is cached too (`cache/horizon/`).
`--hwaccel cuda` (calibrate, sync) decodes on the GPU for the copy: the
frames are the same and the copy is made about 2.5 times faster. It is not
offered for `render`: at full size the GPU decoder loses the footage's
full colour range, which shifts colours.

**Horizon.** For one frame, `HorizonFinder` scores candidate "up" directions
in camera axes: each splits the frame's world pixels into a sky side and a
ground side, and the score is the between-side colour variance (the sky side
must be brighter, each side at least 3 % of the pixels). A coarse grid over
pitch ±76° on 3000 pixels is refined twice on all pixels. About 40 ms a
frame on one process.

**Sync and calibration.** See DESIGN sections 5 and 6. Both work on the
analysis copies in parallel chunks (`--jobs`). Numerical work uses numpy
only; `video/fit.py` has the two optimisers needed.

**Files.** A camera file (TOML: lens, field of view, distortion, principal
point, mounting, the name of the mask PNG, and how well it fitted) and a sync
file (TOML: offset, drift, the video file names it was made for, and the
fit: correlation, runner-up, residual, per-minute offsets). Both start with a
comment that says how they were made and how to override them. A sync file
is refused for other video files than the ones it was made for.

**Render.** The frames from `--from` to `--to` are split into chunks; each
worker decodes its own frames, draws the HUD and encodes its own segment.
Each frame is decoded as RGBA into one reused array, the HUD is drawn into
that array (`Hud.render_into`) and the same array goes to the encoder, so a
frame is never copied. `render_frames` does this for any frame source: the
footage (`FootageSource`) or frames painted with the synthetic background
or black (`SyntheticSource`, used by `clip`); a transparent layer would be
another source. Workers run numpy on one thread each. The segments are
joined without re-encoding and the sound of the same span is added. Output
size follows DESIGN section 7.

`--encoder` picks the H.264 encoder: `x264` on the CPU, with `--preset`
for its speed (default `medium`), or `nvenc` on an NVIDIA GPU with fixed
settings (preset p5, tune hq; constant quality CQ = CRF + 5, or the same
bitrate rule as x264 for `--size-mb`). ffmpeg turns the frames into YUV on
the CPU for both, so the colours are the same. Before an NVENC run one
black frame is encoded (`check_nvenc`). The two clip commands (`hud clip`,
`scene clip`) default to `auto`: NVENC when that frame encodes, else x264
(also x264 when `--preset` is given), and they print one line saying which
encoder they use and, on x264, why NVENC was not taken; so the documented
commands run on a machine without an NVIDIA GPU. `hud render` keeps x264
as its default. An explicit `nvenc` whose test frame fails stops with a
message and does not fall back to x264. A GeForce card opens
only a few NVENC encoders at once (12 on the development machine), so NVENC
runs at most 8 workers; more would not help, since decoding and drawing on
the CPU are then the limit. 30 s at 2560×1440 and 50 fps, default workers,
while another program used 5 of the 13 CPUs: x264 `medium` 83 s (73 MB),
`veryfast` 48 s (67 MB), NVENC 29 s (91 MB); against `medium`, the other
two both have SSIM 0.991. Footage is decoded on the CPU (see "Analysis
copy" for why not on the GPU).

## 8. Commands

| Command | Output |
|---|---|
| `flight-replay inspect LOG [--json]` | channel table: source, rate, coverage; flavour; warnings |
| `flight-replay export LOG --channels ... ` | CSV of sampled channels, for checking against other tools |
| `flight-replay channels` | every channel with unit, kind and stock source |
| `flight-replay hud frame LOG --at T -o F.png [-l LAYOUT] [--background B] [--units U]` | one PNG |
| `flight-replay hud sheet LOG --times T1,T2 -o F.png [--backgrounds ...] [--columns N]` | contact sheet PNG across times and backgrounds |
| `flight-replay hud clip LOG --from T0 --to T1 -o F.mp4 [--fps 50] [--jobs N] [--encoder auto\|x264\|nvenc] [--preset P]` | short H.264 video over the synthetic background |
| `flight-replay hud elements [--layout L] [--json]` | every element type with its options |
| `flight-replay hud tiles LOG -l LAYOUT [--dry-run] [--max-tiles N]` | downloads the map tiles the layout needs; `--sources` lists the presets |
| `flight-replay hud calibrate LOG VIDEO... -o CAMERA.toml [--sync S] [--lens L]` | camera file, mask PNG, sync file, check frames |
| `flight-replay hud sync LOG VIDEO... -o SYNC.toml [-c CAMERA \| --lens L]` | sync file; prints offset, drift and how sure it is (without a camera file: a guessed lens, the same first alignment as `calibrate`) |
| `flight-replay hud check LOG VIDEO... -o F.png [-c C] [--sync S] [--at T,...] [--offsets]` | HUD over real frames, to confirm lens and timing |
| `flight-replay hud render LOG VIDEO... -o F.mp4 [-c C] [--sync S] [--from] [--to] [--width] [--quality] [--size-mb] [--encoder E] [--preset P]` | finished MP4 with sound |
| `flight-replay scene frame [ACMI] [--scene F] --at T -o F.png [--camera C] [-m MODEL --nose A --up A] [--scale S] [--range R --bearing B --elevation E] [--no-overlay]` | one PNG of the 3D scene: the shot active at T, with the overlay |
| `flight-replay scene clip [ACMI] [--scene F] -o F.mp4 [--from T0 --to T1] [--speed X] [--fps N] [--turn-rate D] [--no-overlay] [--jobs N] [--encoder auto\|x264\|nvenc]` | H.264 video of the 3D scene with the overlay |
| `flight-replay scene check SCENE [--input ACMI] [--max-eye-rate R] [--max-turn-rate D] [--min-pixels P]` | checks a scene file against its ACMI file; prints aircraft, models and shots; warns about fast blends and aircraft a shot loses (no GPU) |
| `flight-replay scene events FILE_OR_SCENE [--json] [--pair A,B]` | facts of the fight for planning shots: scoring, closest approach, zone limits, merges, who is behind whom, turns, extent (no GPU) |
| `flight-replay scene preview [ACMI] --scene F -o F.png [--count N \| --every S] [--from T0 --to T1] [--strip T] [--panel-width W] [--columns C] [--no-overlay]` | contact sheet of the clip: small captioned frames under a timeline of the shots; `--strip` for consecutive frames |
| `flight-replay scene cameras [--json]` | every camera mode with its options |
| `flight-replay scene overlay [--json]` | every table and option of the scene file's `[overlay]` |
| `flight-replay scene fleet [--json]` | every table and option of a fleet scene file (`[tracks]`, `[fleet]`, `[annotations]`, `[[panel]]`, ...) |
| `flight-replay model parts STEP` | the solids of a STEP file, to choose what to leave out (extra `[cad]`) |
| `flight-replay model convert STEP [-o F.glb] [-x PART ...] [--max-triangles N] [--unit-m U]` | a mesh in metres with the CAD axes, made once and reused; prints a guess of the axes (extra `[cad]`) |

The scene commands take a scene file (`--scene`, see [SCENE.md](SCENE.md),
"Scene file"); an option given on the command line overrides the file,
which overrides the built-in default. A scene file with a `[tracks]` table
is a fleet scene ([SCENE.md](SCENE.md), "Fleet"; input in
[TRACKS.md](TRACKS.md)): `scene frame`, `clip`, `preview` and `check` take
it the same way. `scripts/make_fleet.py` writes a synthetic fleet;
`scripts/bench_fleet.py` measures frame time against the number of
aircraft. `scene events`, `scene check` and
`scene preview` are the loop an agent directs a clip with
([DIRECTING.md](DIRECTING.md)).

`inspect` and `sheet` are the two commands an agent uses to decide what to do
next, so their output must be complete and stable.

**Former names.** Before 0.4.0 the command was `flight-hud` and the HUD
commands were at the top level (`flight-hud frame`). The 0.4 releases kept
the old forms; they are removed since 0.5.0. The `flight-hud` command is no
longer installed. The nine old top-level names (`frame`, `sheet`, `clip`,
`sync`, `calibrate`, `check`, `render`, `tiles`, `elements`) stay as hidden
stubs that take any arguments, run nothing and exit with code 2 after one
line naming the new form (``error: frame moved to `flight-replay hud
frame` in 0.4.0``), so that an old script fails with a pointer rather than "No such
command".

## 9. Technology

| Need | Choice | Reason |
|---|---|
| Language | Python 3.11+ | pyulog, fast to change, easy for agents |
| Environment | `uv`, `pyproject.toml`, `src/` layout | reproducible, one command |
| Log parsing | `pyulog` | reference parser from the PX4 project |
| Arrays | `numpy` | |
| Drawing | `skia-python` | anti-aliased vector drawing, text, clipping, fast on CPU |
| Config | TOML (`tomllib`) + `pydantic` | readable errors that tell an agent what to fix |
| CLI | `typer` | |
| Video | `ffmpeg` through pipes | |
| Tests | `pytest`, image comparison with tolerance | |
| Lint/format | `ruff` | |

Drawing calls go through `hud/draw.py` so the library can be replaced if
needed, but no general abstraction layer is built up front.

## 10. Testing

- Unit tests build `FlightData` from synthetic arrays; no log file needed.
- The log reader is tested with a tiny `.ulg` written by a test helper
  (`tests/ulogwriter.py`, following the ULog file format), so the test suite
  carries no flight data.
- A local development log can be pointed to with `FLIGHT_REPLAY_DEV_ULOG`;
  tests that need it are skipped when it is unset.
- NVENC: the encoder options and the message when NVENC cannot work are
  tested everywhere; the real NVENC encodes (colours against x264, a clip)
  are skipped where NVENC is not available, as on CI.
- Reference images (`tests/test_reference.py`): a few whole-frame scenes of
  the simulated flight in `tests/demo_flight.py` (level, turn, command chart,
  metric units first), rendered over a plain background and compared with
  the committed PNGs in `tests/reference/`. A pixel counts as changed when a
  channel differs by more than 40; up to 0.01 % changed pixels are tolerated
  for anti-aliasing. A mismatch writes expected | actual | changed pixels to
  `build/reference-diff/` (uploaded by CI). After a deliberate change to the
  look, regenerate with `FLIGHT_REPLAY_UPDATE_REFERENCE=1 uv run pytest
  tests/test_reference.py` and review the new images. A few scenes rather
  than one per element, because the look is still changing.
- Map tiles in tests come from a local HTTP server started by the test
  (`tests/test_map.py`); rendering from the cache is checked with network
  connections refused.
- Video tests (`tests/test_sync.py`) use synthetic footage
  (`tests/fake_footage.py`): the simulated flight with continuous rolling and
  pitching, ray-traced through a known fisheye with a fake wing and fuselage,
  192×108 at 20 fps. They check that sync finds the offset within a frame,
  that calibration places the horizon and pitch lines like the true camera
  and masks the aircraft, and that `check` and `render` write what they
  should. Development footage is never used in tests.
- Anchors (`tests/test_anchor.py`, `tests/anchors/`): short pieces of real
  flight, cut with `scripts/make_anchor.py` so that only the fields flight-replay
  reads remain and nothing gives a position. Every version is compared with
  each anchor's expected inspect report, channel values and HUD frames, so a
  change in behaviour on real data shows up in CI. Regenerate after a
  deliberate change with `FLIGHT_REPLAY_UPDATE_ANCHOR=1`. An anchor can be
  replaced by another, later one with footage.

## 11. 3D replay scene

A second kind of picture: one or more aircraft seen from an outside camera,
read from Tacview ACMI files (`source/acmi.py`) and rendered on the GPU
(`scene/`), or many simulated flights read from track files
(`source/tracks.py`, `scene/fleet/`). It reuses channels, `FlightData`, the
palettes of the preview background and the encoder, and needs the optional
extra `flight-replay[scene]`. Its parts, scene file and options are in
[SCENE.md](SCENE.md).

Its 2D layer (`scene/overlay/`) draws over the rendered frame through
`hud/draw.py`, like the HUD: `draw.py` gained text with fallback faces
(`hud/typeset.py`), soft shadows, rectangles, filled shapes and a `Layer`
that can be cut by a coverage mask. The HUD's own output is unchanged. The
overlay's elements are options of the scene file's `[overlay]` table, each
with a `show` switch and, where variants were studied, a `style`; the
variants not chosen stay available (SCENE.md, "Overlay").

## 12. Later

- **Transparent layer.** The HUD alone, for a video editor.

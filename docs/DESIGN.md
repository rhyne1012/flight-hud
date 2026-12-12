# Instrument overlay (HUD): design

The design of flight-replay's first half, the HUD over onboard footage; the
3D replay scene has its own in [SCENE.md](SCENE.md). Status: draft for
discussion. Items marked **OPEN** are not decided.

## 1. Goal

Take one PX4 ULog file and one onboard video of the same flight and produce a
video with an aviation-style HUD drawn on it. The HUD must stay readable over
both sky and ground and follow common aviation display conventions.

## 2. Scope

In scope:

- PX4 ULog (`.ulg`) as the only log format
- A forward-facing onboard camera, rigidly mounted
- Command-line operation with a configuration file
- Operation by an AI agent: every step can be run and checked without a GUI

Out of scope for the first version:

- A graphical layout editor
- Other log formats
- Gimbal-stabilised or ground-based cameras

## 3. Data from ULog

| HUD item | ULog topic (planned) |
|---|---|
| Roll, pitch, heading | `vehicle_attitude` |
| Position, track for the map | `vehicle_global_position`, `vehicle_local_position` |
| Altitude, vertical speed | `vehicle_local_position`, `vehicle_global_position` |
| Airspeed | `airspeed_validated` |
| Ground speed | `vehicle_local_position` |
| Load factor (g) | `vehicle_acceleration` |
| Flight mode, arming, VTOL state | `vehicle_status` |
| Attitude command | `vehicle_attitude_setpoint` |
| Airspeed and altitude command | `tecs_status` |
| Throttle | `vehicle_thrust_setpoint` |
| Battery | `battery_status` |
| Wind | `wind` |
| Angle of attack, sideslip | reserved; shown only when a source is configured |
| UTC time | `vehicle_gps_position` |

A missing topic hides its HUD item; it never stops the run. Topic names vary
between PX4 versions, so each item has a list of fallbacks. Supported: PX4 1.14
to 1.18.

## 4. HUD layout

The HUD is a set of independent elements. A layout file lists which elements
are shown, where, how large, and in which style. Nothing is mandatory: a user
who does not want an item on screen (for example the map, or coordinates)
simply leaves it out. The intended workflow is that the user describes the
look they want to an AI agent, and the agent writes the layout file and shows
preview frames until the user is satisfied. A default layout is provided as a
starting point.

Every instrument stays selectable and extendable, so a person or an AI agent
taking over can choose and add without changing the package:

- Every element is optional and is chosen in the layout file.
- Variants of an instrument (for example the flight director's V-bar,
  crossbars or ghost-aircraft styles) are options of one element, not
  separate copies; unchosen variants are kept as options.
- `flight-replay hud elements` lists every element type with a summary, the
  channels it needs, and every option with its default and a one-line help.
- New element types can be added from a Python file that a layout names
  under `extensions`, with the same interface as the built-in ones.

Conventions followed by the default layout:

- Speed tape on the left, altitude tape on the right, each with a boxed readout
- Heading tape along the top
- Roll scale arc above the pitch ladder with a sky pointer
- Pitch ladder in the centre, aligned with the real horizon
- Flight path marker
- Flight mode annunciator in a row at the top
- Vertical speed next to the altitude tape
- Load factor, throttle, battery and wind as small readouts
- Corner map: flown track, current position, heading; position of the corner
  is configurable

Commanded versus actual:

- Commanded values are cyan (the colour of selected values on Airbus and
  Garmin displays), actual values are white
- Speed and altitude commands are bugs on the tapes, with the commanded value
  above the tape
- Attitude command is a flight director around the aircraft symbol: by
  default a cyan V-bar that tilts with the bank still to be made and moves up
  or down with the pitch still to be made (crossbars and a ghost aircraft are
  options); it sits on the symbol when the aircraft does what is commanded
- Speed trend: an arrow beside the speed tape to the speed expected in 10 s
- Optional strip chart (`strip_chart`): command against response over the last
  and the next few seconds, with a line at the current moment

Readability:

- Every line and character has a dark outline so it reads over sky and ground
- Viewers with and without an aviation background watch the same video, so
  speed, altitude and vertical speed are shown in two unit sets at once:
  by default kt, ft and fpm large, km/h, m and m/s small underneath. The
  order can be swapped or one set dropped. Scales are drawn in the first set
  only; no dual scales
- Colours checked for colour-blind readers

Map background:

- Real map tiles (street or satellite), not only the track line
- Only openly licensed sources are offered as presets; the tile source is a
  URL template in the configuration file, so other sources can be used at the
  user's own responsibility
- The attribution text required by the source is drawn on the map
- Tiles are downloaded once for the flight area and cached on disk; rendering
  works offline afterwards
- No tiles are bundled in the repository

Presets, after checking the terms (2026-12-10, [MAP_SOURCES.md](MAP_SOURCES.md)):
Sentinel-2 cloudless 2016 by EOX (CC BY 4.0, 10 m imagery, worldwide) and
the Taiwan e-Map open data of NLSC (Open Government Data License, Taiwan
only). OpenStreetMap's own tile servers do not allow downloading ahead for
offline use, and NLSC's aerial photographs are not open data, so neither is
a preset. No openly licensed worldwide imagery finer than about 10 m was
found.

The map background can be set to none, which leaves only the track line.

## 5. Horizon alignment

The pitch ladder is drawn where the real horizon is in the image. This needs a
camera model:

- Lens: `pinhole` (rectilinear, under 170 degrees) or `fisheye`. The fisheye
  maps the angle θ from the optical axis to a radius
  r = f (θ + k1 θ³ + k2 θ⁵); `hfov` is the angle seen across the image width,
  and the principal point may sit off centre (`center_x`, `center_y`, as
  fractions of the width).
- Mounting angles of the camera relative to the body axes (`mount_pitch`,
  `mount_roll`, `mount_yaw`, degrees).
- A mask of the pixels that see the outside world; wing, fuselage, propeller
  and the dark border of a fisheye image are left out.

The values live in a camera file (TOML, with the mask beside it as a PNG) and
are reused for the same camera mounted the same way. `flight-replay hud calibrate`
estimates them from one flight:

1. Find the horizon in frames every 0.2 s with a guessed lens: the direction
   "up" in camera axes whose great circle splits the frame into a brighter
   sky and a darker ground with the most different colours.
2. Align in time with roll alone (section 6).
3. Mask the aircraft: a pixel of the world is sky-coloured when the horizon
   puts it above and ground-coloured below; a pixel of the aircraft keeps its
   colour whichever side it is on.
4. Fit lens and mounting so that the horizon computed from the logged
   attitude splits 300 frames from across the flight best.
5. Find the horizon again every 0.1 s with the fitted camera and mask, align
   again with roll and pitch, and report how far the found horizon is from the logged
   one (median and 90th percentile, degrees).

Aircraft-fixed symbols (aircraft reference, roll scale, flight director) are
centred on the nose: where the body x axis falls in the image.

## 6. Time alignment

Alignment uses only the video image and the ULog. It does not depend on
any sensor file written by the camera, so it works the same for any camera.

- Model: log time = offset + footage time × (1 + drift), where footage time
  runs through the video files played back to back and drift allows for the
  camera clock running fast or slow (parts per million).
- Coarse: the normalised cross-correlation of the horizon roll in the image
  with the logged roll, tried at every offset that overlaps at least 30 s.
  The best and second-best peaks are reported.
- Fine: offset, drift and a roll and pitch bias fitted by robust least
  squares, so frames where the horizon is found wrongly do not pull the
  result. Only frames the log covers are used (with half a second of log on
  each side, read as the HUD reads it, so a gap in the log is a gap here);
  the set is fixed before the fit, so footage recorded after the log stops
  neither pulls the offset nor counts as agreement.
- Check: the offset is fitted again in each minute of footage; the spread
  shows whether the alignment holds through the flight.

The result is a sync file (TOML). A `manual_offset` added to it overrides the
offset found, and `--offset` overrides both. `flight-replay hud check --offsets`
draws the moment of fastest roll with the log shifted by −2 to +2 frames, so a
person or an agent can confirm the offset to a frame.

## 7. Pipeline

```
ULog ──> parse ──> sample at each frame's log time ──┐
                                                     ├─> draw HUD ──> encode ──> MP4
video ─> probe ─> decode ────────────────────────────┘
           └──> analysis copy ──> horizon ──> sync file, camera file
```

- Python, with `pyulog` for parsing, `skia-python` for the HUD, and `ffmpeg`
  for decoding and encoding. See ARCHITECTURE.md.
- Footage may be several files (cameras split long recordings); they are
  joined in the order given.
- Outputs: finished video (HUD baked in) as H.264 MP4 with the original
  sound; a transparent layer is a later option.
- Output size is chosen in one of two ways:
  - resolution first: the user gives a resolution (or keeps the source one)
    and a quality level (`high`, `good`, `small`); file size follows
  - file size first: the user gives a target file size; the tool picks the
    bitrate, and lowers the resolution when the bitrate would be too low for
    the source resolution (under 0.05 bits per pixel per frame)
- Slow steps keep their result in the cache folder: the 320-pixel analysis
  copy of each video file and the horizon found in it.

## 8. Command-line interface

```
flight-replay inspect       flight.ulg                        # what the log contains
flight-replay hud frame     flight.ulg --at 120 -o hud.png    # one preview image
flight-replay hud calibrate flight.ulg a.mp4 b.mp4 -o camera.toml   # camera, mask, sync file
flight-replay hud sync      flight.ulg a.mp4 b.mp4 -c camera.toml -o sync.toml
flight-replay hud check     flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml -o check.png
flight-replay hud render    flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml -o hud.mp4
```

## 9. Repository rules

- Documentation is in English. Only the README has a Traditional Chinese
  translation (`README.zh-TW.md`).
- Development footage and logs are not committed. Tests use synthetic data
  until publishable samples are added. The one exception is the README demo
  approved by the user from the development flight's log 210–240 s: a still
  of the HUD over the onboard video, and a GIF of the log over the synthetic
  background. No video of the real footage is published.
- No code is copied from other overlay tools.
- Every HUD element is selectable from the layout, listed with all its
  options by `flight-replay hud elements`, and new ones can be added as
  extensions (section 4).

## 10. Open questions

- Finer imagery under the map: NLSC aerial photographs would need NLSC's
  permission for published videos; no open worldwide source finer than
  10 m is known

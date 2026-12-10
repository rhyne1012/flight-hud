# flight-hud design draft

Status: draft for discussion. Items marked **OPEN** are not decided.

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
- `flight-hud elements` lists every element type with a summary, the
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

- Field of view and lens distortion (fisheye lenses are common)
- Mounting angles of the camera relative to the body axes

The values live in a camera profile file and are reused for the same camera
and mounting. A calibration command estimates them from a flight by fitting
the visible horizon against the logged attitude.

## 6. Time alignment

Alignment uses only the video image and the ULog. It does not depend on
any sensor file written by the camera, so it works the same for any camera.

1. Detect the horizon line in the video and get its roll angle over time.
2. Cross-correlate with the logged roll angle to find the offset.
3. Render a few check frames for a person or an AI agent to confirm.

A manual offset in the configuration file always overrides the automatic one.
Not yet tested on real footage.

## 7. Pipeline

```
ULog ──> parse ──> resample to video frames ──┐
                                              ├─> draw HUD ──> ffmpeg ──> output
video ─> probe ─> time alignment ─────────────┘
```

- Python, with `pyulog` for parsing, a vector drawing library for the HUD,
  and `ffmpeg` for decoding and encoding. See ARCHITECTURE.md.
- Outputs: finished video (HUD baked in) as MP4 for now; a transparent layer
  is a later option.
- Output size is chosen in one of two ways:
  - resolution first: the user gives a resolution (or keeps the source one)
    and a quality level; file size follows
  - file size first: the user gives a target file size; the tool picks the
    bitrate, and lowers the resolution when the bitrate would be too low for
    the source resolution
- Every stage writes its result to a cache folder so a later stage can be
  rerun alone.

## 8. Command-line interface (sketch)

```
flight-hud inspect  flight.ulg                 # list available HUD items
flight-hud sync     flight.ulg video.mp4       # find the time offset
flight-hud calibrate flight.ulg video.mp4      # estimate the camera profile
flight-hud frame    config.yaml --at 120.0     # one preview image
flight-hud render   config.yaml                # full video
```

## 9. Repository rules

- Documentation is in English. Only the README has a Traditional Chinese
  translation (`README.zh-TW.md`).
- Development footage and logs are not committed. Tests use synthetic data
  until publishable samples are added.
- No code is copied from other overlay tools.
- Every HUD element is selectable from the layout, listed with all its
  options by `flight-hud elements`, and new ones can be added as extensions
  (section 4).

## 10. Open questions

- Finer imagery under the map: NLSC aerial photographs would need NLSC's
  permission for published videos; no open worldwide source finer than
  10 m is known

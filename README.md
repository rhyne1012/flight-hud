# flight-hud

HUD overlay for flight videos from PX4 ULog.

[繁體中文](README.zh-TW.md)

> **Status: version 0.2.0.** Reading the log, drawing the HUD, lining up
> the video and rendering it all work. A 30 s
> real flight log to try it on is in
> [`tests/anchors/stab-30s/`](tests/anchors/stab-30s/) (no position data).
> See [docs/DESIGN.md](docs/DESIGN.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

`flight-hud` reads a PX4 `.ulg` flight log and an onboard video of the same
flight, lines the two up in time, and draws an aviation-style head-up display
on the video: a horizon-aligned pitch ladder, speed and altitude tapes, heading,
commanded-versus-actual markers, and a corner map.

It is a command-line tool driven by a configuration file. It has no graphical
editor; it is meant to be operated by a person or an AI agent from a terminal.

![The HUD over the onboard video of a real flight, in a left bank](docs/images/real-flight.jpg)

*A real flight: the HUD over the onboard fisheye video, banked 34° to the left
(log 214 s).*

![The same flight's data, from a left bank into a right bank, over a synthetic sky and ground](docs/images/real-flight-data.gif)

*The same flight's data (log 218–230 s, from a left bank into a right bank)
drawn over the synthetic sky and ground.*

![HUD in a 35° turn, with a chart of commanded against actual roll and pitch](docs/images/demo.jpg)

*The same layout on the simulated flight over a synthetic background.*

## What is on the screen

![Each part of the HUD labelled](docs/images/anatomy.jpg)

White is what the aircraft measured; cyan is what the controller asked for.
Speed and altitude are shown in two unit sets at once, so viewers with and
without an aviation background can both read them: knots and feet large,
km/h and metres underneath (or the other way round).

Every element is optional. A layout file lists the ones to draw and where;
leaving one out hides it. The same moment in four layouts:

![The same moment in a minimal layout, the default, with a command chart, and with metric units first](docs/images/layouts.jpg)

Every line and character has a dark outline, so the HUD stays readable over
bright sky, cloud, fields and dusk alike:

![The same frame over four synthetic backgrounds](docs/images/backgrounds.jpg)

Apart from the first two, which come from a real flight, the images here are
drawn from a simulated flight over a synthetic background
(`scripts/make_demo.py`).

## Features

- PX4 ULog input: attitude, heading, position, altitude, airspeed, load factor,
  flight mode, and controller setpoints (angle of attack and sideslip reserved)
- Pitch ladder aligned with the real horizon in the video: the lens (fisheye
  or ordinary) and camera mounting are estimated from the flight itself
- Commanded and actual values shown together
- Corner map with the flown track and the current position
- Automatic time alignment between video and log, from the picture alone
- Output as a finished video, sized by quality or by target file size
  (a transparent layer for a video editor is planned)

## Try it

Requires [uv](https://docs.astral.sh/uv/). On Linux the drawing library also
needs the EGL and GL system libraries (`libegl1`, `libgl1` on Debian and
Ubuntu), which desktop systems usually have.

```bash
uv sync                                         # in a clone of this repository
uv run flight-hud --version
uv run flight-hud inspect flight.ulg            # what the log contains
uv run flight-hud export flight.ulg --channels roll,pitch,heading --degrees -o att.csv
uv run flight-hud channels                      # every channel and its PX4 source
uv run flight-hud frame flight.ulg --at 120 -o hud.png          # one HUD frame
uv run flight-hud sheet flight.ulg --times 60,120,180 -o sheet.png  # several moments
uv run flight-hud clip flight.ulg --from 100 --to 130 -o clip.mp4    # short video
uv run flight-hud elements                      # every HUD element and its options
uv run flight-hud tiles flight.ulg -l my-map.toml   # download map tiles once
```

`clip` and the video commands below need [ffmpeg](https://ffmpeg.org/) on
the `PATH`.

Without a video, frames are drawn over a synthetic sky and ground.
`--layout command-chart` adds a chart of command against response;
`--layout aoa-chart` one of angle of attack and sideslip, when the profile
gives them a source.

`--layout map` adds a corner map of the flight. With a tile `background`
(`flight-hud tiles --sources` lists the built-in ones), `flight-hud tiles`
downloads the tiles for that flight once; rendering never uses the network.
The terms of each source are in [docs/MAP_SOURCES.md](docs/MAP_SOURCES.md).

![The map layout, and three map options](docs/images/map.jpg)

*The simulated flight with `--layout map`, and below three of the map's
options. Track only: no image in this repository shows a real flight's
map or coordinates.*

Every element and option can be chosen in a layout file, and new elements can
be added from a Python file without changing `flight-hud`; see
[`examples/`](examples/) and "Adding an element" in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Over the onboard video

Give the log and the video files of the same flight, in recording order
(cameras often split a flight into several files):

```bash
uv run flight-hud calibrate flight.ulg a.mp4 b.mp4 -o camera.toml   # once per camera and mounting
uv run flight-hud check flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml -o check.png
uv run flight-hud render flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml \
    --from 210 --to 240 -o hud.mp4                                  # times are log times
```

`calibrate` finds the horizon in the picture and fits it to the logged
attitude. It writes the camera file (lens, field of view, mounting angles,
and a mask of the wing and fuselage) and a sync file with the time offset
between video and log, which it finds by matching the horizon's roll with
the logged roll. No sensor file from the camera is needed. For another
flight with the same camera, `flight-hud sync ... -c camera.toml -o sync.toml`
finds the offset alone.

`check` draws the HUD over a few real frames to confirm the result;
`--offsets` shows the moment of fastest roll with the log one and two frames
early and late. A `manual_offset` added to the sync file, or `--offset`,
overrides the offset found. `render` keeps the sound; `--width` and
`--quality high|good|small`, or `--size-mb`, choose the output size, and
`--preset veryfast` encodes in about half the time for a picture that looks
the same. On a computer with an NVIDIA GPU, `--encoder nvenc` encodes on the
GPU, about three times as fast as the default, for a file about a quarter
larger.

`inspect` lists each channel with the topic it was read from, its rate and
coverage, and flags logs from custom firmware. Topics that stock PX4 does not
define can be mapped with a profile file passed as `--profile`; see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#mapping-profiles).

## License

BSD 3-Clause. See [LICENSE](LICENSE).

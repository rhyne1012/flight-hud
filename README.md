# flight-hud

HUD overlay for flight videos from PX4 ULog.

[繁體中文](README.zh-TW.md)

> **Status: design draft.** Nothing is implemented yet. See [docs/DESIGN.md](docs/DESIGN.md).

`flight-hud` reads a PX4 `.ulg` flight log and an onboard video of the same
flight, lines the two up in time, and draws an aviation-style head-up display
on the video: a horizon-aligned pitch ladder, speed and altitude tapes, heading,
commanded-versus-actual markers, and a corner map.

It is a command-line tool driven by a configuration file. It has no graphical
editor; it is meant to be operated by a person or an AI agent from a terminal.

## Planned features

- PX4 ULog input: attitude, heading, position, altitude, airspeed, load factor,
  flight mode, and controller setpoints (angle of attack and sideslip reserved)
- Pitch ladder aligned with the real horizon in the video (camera calibration)
- Commanded and actual values shown together
- Corner map with the flown track and the current position
- Automatic time alignment between video and log
- Output as a finished video or as a transparent layer for a video editor

## License

BSD 3-Clause. See [LICENSE](LICENSE).

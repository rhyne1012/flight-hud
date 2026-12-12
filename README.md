# flight-replay

Turn flight data into video that reads at a glance.

[繁體中文](https://github.com/rhyne1012/flight-replay/blob/main/README.zh-TW.md)

![A directed cut of a simulated one-on-one: over the attacker's shoulder through its scoring at a quarter speed, the camera rising to the view from above and coming back down behind the attacker, and the win frozen while the camera turns and moves in](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel-directed.webp)

*A simulated one-on-one, directed from a short scene file: over A's
shoulder through its scoring at a quarter speed, up to the view from
above and back down in one camera move each, and the win held while the
camera turns round it.*

`flight-replay` draws instruments over onboard footage from a PX4 log,
replays a one-on-one fight in 3D from an ACMI file, and shows hundreds of
simulated flights at once. It is a lightweight command-line tool that runs
on Linux without a desktop. There is no interactive editor: a scene is a
short text file, and an AI agent (or a person) writes it, checks it,
previews it and renders it with a few commands. The look follows aviation
displays, not games.

## Three uses

### 1. Instruments over onboard footage

A head-up display drawn over the video of the same flight, from its PX4
log: pitch ladder aligned with the real horizon, speed and altitude tapes,
heading, and the controller's commands next to the measured values. The
lens, the camera mounting and the time offset between video and log are
found from the picture itself.

![The HUD over the onboard video of a real flight, in a left bank, with a chart of commanded against actual roll and pitch](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/real-flight.jpg)

*A real flight, banked 34° to the left (log 214 s). Each part of the HUD
labelled: [anatomy](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/anatomy.jpg).*

![The HUD over a synthetic sky and ground, rolling into a 63° left bank and out again, with the chart of commanded against actual roll and pitch moving under it](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/hud.webp)

*Without footage the HUD is drawn over a synthetic sky and ground. This is
the sample log in the repository (`tests/anchors/stab-30s`), 9 s through a
63° left bank.*

```bash
flight-replay hud calibrate flight.ulg a.mp4 b.mp4 -o camera.toml   # once per camera and mounting
flight-replay hud render flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml \
    --from 210 --to 240 -o hud.mp4                                   # times are log times
```

`calibrate` writes the camera file and `sync.toml`. Without footage, the
HUD draws over a synthetic sky and ground. To try it, the repository
carries a 30 s sample log, `tests/anchors/stab-30s/flight.ulg` (times 0 to
30 s); from a clone:

```bash
uv run flight-replay hud frame tests/anchors/stab-30s/flight.ulg --at 12 -o hud.png
uv run flight-replay hud clip tests/anchors/stab-30s/flight.ulg --from 10 --to 15 -o hud.mp4
```

### 2. A one-on-one fight in 3D

An ACMI file in, a directed clip out: shots from chosen cameras (side view,
over the shoulder, from above), a data block per aircraft, range and
closure, scoring cones that turn colour when the target is inside, and the
winner when one aircraft has held the other long enough.

![A simulated one-on-one in 3D: the attacker's scoring cone around the other aircraft, a data block beside each aircraft, range and closure between them](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel.jpg)

*A simulated one-on-one at the moment A scores: A's cone (10° off the
nose, 20 to 40 m) holds B; each aircraft carries a data block, and the
plate between them gives range and closure.*

![Over the attacker's shoulder through its first pass, then the camera rising to the view from above](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel-scoring.webp)

*5.5 s around A's scoring: over A's shoulder, then the camera rises to
the view from above.*

![Close-up at the win: the cone round B with its rim, the box round the aircraft being scored on, AIM 1.0 s boxed in A's data block, range and closure](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel-details.jpg)

*The details at the win: the cone and the box round the aircraft being
scored on; AIM (time on target) and HIT (time being targeted) in each data
block, boxed when it decides the fight; range R and closure VC.*

A scene file (`duel.toml`, next to the ACMI file; this one uses the made-up
duel of [`scripts/make_duel_acmi.py`](https://github.com/rhyne1012/flight-replay/blob/main/scripts/make_duel_acmi.py)):

```toml
input = "duel.acmi"

[[aircraft]]
object = "101"
name = "A"
color = "#0072B2"

[[aircraft]]
object = "102"
name = "B"
color = "#D55E00"

[[shot]]                       # both aircraft from one side
from = 0.0
camera = "fit"
bearing = 100
elevation = 20

[[shot]]                       # over A's shoulder for the chase and the win
from = 12.0
camera = "chase"
target = "101"
range = 25
bearing = -30
elevation = 12
blend = 4.6

[overlay.title]
text = "Synthetic duel"

[cone]
look = "rim"
```

```bash
flight-replay scene clip --scene duel.toml -o duel.mp4
```

Slow motion and holds are a few lines more: this slows A's scoring to a
quarter and freezes the win for 2 s while the camera turns round A
([docs/SCENE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/SCENE.md), "Slow motion and holds"):

```toml
[[tempo]]                      # A's scoring at a quarter speed
from = 17.95
to = 18.85
rate = 0.25

[[hold]]                       # the win frozen, the camera turning round A
at = 18.85
hold = 2.0
orbit = 40
caption = "A wins"
```

### 3. Many simulated flights at once

Monte-Carlo runs, training episodes or a parameter sweep, from a track file
in local metres: every flight drawn with its own aircraft and trail,
coloured by a channel of the data, counted on screen, and laid out in a
grid or in lanes so that each one shows only its own deviation.

![A hundred simulated flights in a moving grid, going from red (away from trim) to green (near trim) as automatic control takes over](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/fleet.webp)

![Ten groups of ten flights in lanes, with a count of flights near trim under each lane](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/fleet.jpg)

`[[panel]]` puts runs side by side at the same moment, on one colour scale:

![The same hundred airframes flown two ways, side by side: mostly red on the left, mostly green on the right](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/compare.jpg)

A fleet scene is a scene file with a `[tracks]` table (`runs.npz` from
[`scripts/make_fleet.py`](https://github.com/rhyne1012/flight-replay/blob/main/scripts/make_fleet.py)):

```toml
[tracks]
file = "runs.npz"

[environment]
ground_style = "grid"

[fleet.color]
by = "channel"
channel = "score"
range = [1.0, 3.0]

[fleet.show]
lost = "lost"

[[annotations.counter]]
label = "near trim"
channel = "score"
below = 1.0

[[shot]]
camera = "follow"
range = 90
bearing = 230
elevation = 18

[[panel]]
caption = "Controller A"
fleet = { show = { groups = ["A"] } }

[[panel]]
caption = "Controller B"
fleet = { show = { groups = ["B"] } }
```

```bash
flight-replay scene clip --scene fleet.toml -o fleet.mp4
```

The aircraft model can be swapped in every scene: a GLB or OBJ file under
`[models.NAME]`, or a CAD file in STEP converted once with
`flight-replay model convert plane.step` (extra `cad`).

## For AI agents

Start with [docs/DIRECTING.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/DIRECTING.md): the loop for directing
a clip, the cameras, and the warnings. The commands give an agent facts and
pictures to judge, not taste:

```bash
flight-replay scene events fight.acmi            # duration, scoring, winner, merges, who is behind whom
flight-replay scene check duel.toml              # what will be rendered, with warnings; no GPU
flight-replay scene preview --scene duel.toml -o sheet.png --at 7.2,12.9   # a contact sheet to look at
flight-replay scene cameras                      # every camera and its options
flight-replay scene overlay                      # every overlay table and option
flight-replay scene fleet                        # every fleet table and option
flight-replay hud elements                       # every HUD element and option
```

`scene clip --jobs N` and `hud clip --jobs N` make frames in N processes
(`scene clip` 4 by default, `hud clip` about 3/4 of the CPUs). Each needs
about one CPU core, and a scene job also 0.5 GB of GPU memory; check
`uptime`, `nproc` and `nvidia-smi` first, and use fewer when the load
average is near the number of CPUs this process may use (what `nproc`
prints) or the GPU is busy. Both print the jobs, the usable CPUs and the
load at their start.

Speed: about real time on a desktop GPU. A 13 s 1080p fight clip takes
roughly 10 to 20 s depending on what else the machine is doing; a preview
sheet takes a few seconds. Picture quality comes first.

## Install

From PyPI, with [uv](https://docs.astral.sh/uv/) (which also fetches a
suitable Python if the system has none) or pip; it needs Python 3.11 or
newer:

```bash
uv tool install "flight-replay[scene]"      # the command, with the 3D scene
pip install "flight-replay[scene]"          # or into the current environment
flight-replay --help
```

Without `[scene]` it installs the HUD and the log tools only. From the
source, in a clone of the repository (this also gives the sample log and
the scripts that make the example data):

```bash
git clone https://github.com/rhyne1012/flight-replay
cd flight-replay
uv sync --extra scene
uv run flight-replay --help
```

The 3D scene (extra `scene`) needs a GPU with Vulkan, or a software Vulkan
driver; `scene check`, `scene events` and `scene cameras` need none. The
HUD's drawing needs the EGL and GL libraries (`libegl1`, `libgl1` on Debian
and Ubuntu). Video output needs [ffmpeg](https://ffmpeg.org/) on the
`PATH`; the clip commands encode with NVENC where the machine has an
NVIDIA encoder and with x264 otherwise, and say which (`--encoder x264` or
`nvenc` to choose). The extra `cad` (about 440 MB) is only for converting
STEP models. Working files (caches, converted models) go to the directory named by
`FLIGHT_REPLAY_DATA` when it is set; it is optional, and without it they go
to `~/.cache/flight-replay` (or `$XDG_CACHE_HOME/flight-replay`).
Coming from flight-hud (before 0.4.0): the command is `flight-replay`, the
HUD commands are under `flight-replay hud` (`flight-replay hud frame`), and
`FLIGHT_HUD_DATA` is no longer read.

## Inputs

| Input | For | Contract |
|---|---|---|
| PX4 ULog (`.ulg`) | `hud`, `inspect`, `export`, `channels` | [docs/ARCHITECTURE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ARCHITECTURE.md#4-channels); a 30 s log to try: [`tests/anchors/stab-30s/`](https://github.com/rhyne1012/flight-replay/tree/main/tests/anchors/stab-30s/) |
| ACMI 2.2 text (`.acmi`) | the one-on-one scene | [docs/ACMI.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ACMI.md) |
| tracks in local metres (NPZ or CSV) | fleet scenes | [docs/TRACKS.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/TRACKS.md) |

## Documentation

| Document | What is in it |
|---|---|
| [docs/DIRECTING.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/DIRECTING.md) | directing a fight clip: the loop, cameras, blends, warnings |
| [docs/SCENE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/SCENE.md) | the scene file: every table, the overlay, fleets, scoring |
| [docs/ACMI.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ACMI.md) | what is read from an ACMI file, and what to write |
| [docs/TRACKS.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/TRACKS.md) | the track file for fleet scenes |
| [docs/ARCHITECTURE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ARCHITECTURE.md) | how it is built; HUD elements, layouts, mapping profiles |
| [docs/DESIGN.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/DESIGN.md), [docs/ROADMAP.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ROADMAP.md) | design decisions and stages |
| [docs/MAP_SOURCES.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/MAP_SOURCES.md) | map tile sources for the HUD's corner map |

## Status

First release. The HUD over footage, the 3D one-on-one and fleet scenes
work as shown above. Not built yet:

- picture in picture (a second view inside the frame)
- a real map as the ground of the 3D scene
- moving control surfaces on the aircraft model
- encoding straight from the GPU's frames
- a head-to-head strip comparing the two aircraft over time

## Licence

`BSD-3-Clause AND OFL-1.1`, as the package metadata says:

- Everything except the fonts: BSD 3-Clause, see
  [LICENSE](https://github.com/rhyne1012/flight-replay/blob/main/LICENSE).
- The bundled fonts in `src/flight_replay/hud/fonts/`, under the SIL Open
  Font License 1.1, each with its licence text beside it (the package
  carries all of them): B612 Regular and Bold (HUD and data blocks;
  `OFL.txt`), Barlow Semi Condensed Medium (scene titles and clock;
  `OFL-Barlow.txt`), and a subset of Noto Sans TC Medium (Traditional
  Chinese in titles; `OFL-NotoSansTC.txt`). Sources and changes:
  [the fonts' README](https://github.com/rhyne1012/flight-replay/blob/main/src/flight_replay/hud/fonts/README.md).

The pictures above are from simulated flights, except the onboard
still and the HUD animation, which come from short stretches of real
flights with no map or coordinates.

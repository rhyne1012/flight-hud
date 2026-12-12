# Directing a fight clip

For the AI agent that chooses the cameras of a 3D scene clip
([SCENE.md](SCENE.md)). Read it every time you direct a clip.

There is no formula and no automatic director. You decide which camera to
use when, for this fight, and you judge the result by looking at the
preview. The tool gives you the facts, warnings and pictures; it does not
judge taste.

## The loop

```
scene events  ->  write [[shot]]s  ->  scene check  ->  scene preview  ->  fix  ->  scene clip
                                          ^                                 |
                                          +---------------------------------+
```

1. **Facts.** `flight-hud scene events FIGHT.acmi` (or the scene file):
   duration, every scoring interval and who scores, time on target and the
   winner with the time of the win, closest approach, when the range
   crosses the zone's limits, merges, who is behind whom, each aircraft's
   turns, and the extent of the fight in metres. `--json` for a program.
2. **Shots.** Mark the moments that matter (scoring, the win, merges, an
   aircraft getting behind the other) and give each a camera that shows it.
   Change shots between moments, not during them. Write the `[[shot]]`
   tables (`flight-hud scene cameras` lists every option).
3. **Check.** `flight-hud scene check duel.toml`, no GPU, a few seconds.
   Fix every warning or know why you keep it (below).
4. **Look.** `flight-hud scene preview --scene duel.toml -o sheet.png`,
   then open the PNG and look at it. 12 panels by default; `--at
   3.9,7.2,12.85` puts panels at the moments from step 1; `--strip 9.2
   --every 0.15` shows consecutive frames to judge a blend or a label
   move. About 7 to 12 s for a 13 s fight on an RTX 3090 (most of it
   start-up and the first frame's shader compilation; the overlay's plan
   takes about 1 s and is kept in the cache for the next run).
5. **Fix** what you saw and go back to 3. Two or three rounds are normal.
6. **Clip.** `flight-hud scene clip --scene duel.toml -o duel.mp4`
   (`--jobs N`: processes making frames side by side, 4 by default; see
   "Know the machine").

### Know the machine

Before a clip, look at what the machine is already doing: `uptime` and
`nproc` (load average against the number of cores) and `nvidia-smi` (GPU
use and free memory). Each job is one process with its own renderer: about
one CPU core while it works, about 0.5 GB of GPU memory, and 2 to 5 s to
start (imports, GPU device, shader compilation), longer on a busy CPU.
On an idle machine 4 jobs (the default) or more are fastest. When the load
average is near the core count, the GPU is busy with other work or its free
memory is short, use `--jobs 1` or `2`: more processes then only compete
with each other and start more slowly, and gain little or nothing.
`scene clip` prints one line at its start with the jobs used, the load and
the free GPU memory, and a hint when it looks crowded; it does not change
the number by itself.

### Reading the sheet

- The bar at the top is the timeline: one colour per shot (a gradient where
  a blend runs), a white tick per panel, seconds of flight under it.
- Under it, the fight's facts: a bar in the aircraft's colour for each of
  its scoring intervals, a tick for each merge and for the win.
- Each panel's caption: panel number, flight time, shot number and camera.
  `CUT` or `NEW` (through a blend) marks a panel whose shot changed since
  the previous panel; during a blend the caption bar is split in the two
  shots' colours and says how far the blend is.
- Look for: both aircraft visible when both matter; the attacker's nose
  and cone readable at a scoring moment; labels not cut by the frame's
  edge and not over each other; nothing filling the frame (a cone right in
  front of the camera); aircraft not reduced to dots.

## Cameras

| Camera | Good for | Bad for |
|---|---|---|
| `fit` | both aircraft at once from one side; approaches and merges; the default first shot | a tight circling fight: the circle turns in the picture; far apart aircraft become dots (they stay in frame, so the camera goes far) |
| `chase` | the attacker's view of the defender: getting behind, scoring, the win | the other aircraft is out of frame whenever it is not ahead; a hard turn spins the background |
| `top` | the geometry of a turning fight, who is inside whose turn | height differences vanish; aircraft are small; a blend into or out of it turns the view a lot |
| `orbit` | showing one aircraft's attitude, a slow reveal (`turn_rate`) | the other aircraft; the bearing is fixed to north, not to the aircraft |
| `fixed` | a spectator on the ground, a fly-by | most of a fight: it is far away |

Options worth knowing:

- `chase.bearing` is degrees clockwise from straight behind, seen from
  above: **+ moves the camera to the aircraft's left, - to its right**. In a
  left turn the opponent is ahead-left, so stand to the right
  (`bearing = -30` to `-40`) and widen `fov` (50 to 60) to keep it in the
  picture while the attacker pulls lead.
- `fit.margin` and `top.margin`: 0.25 to 0.3 leaves room for the labels.
- `fit.bearing` / `elevation`: choose a side from which the aircraft do not
  overlap; `scene events` gives the extent to judge distances.

## Blends and cuts

- A **cut** (`blend = 0`) is right for a big change of viewpoint (side view
  to chase, chase to top). Cut between moments, not inside one.
- A **blend** moves the camera from one shot's view to the next. It keeps
  both shots' aircraft in view (`blend_keep`, on by default): an aircraft of
  both shots throughout, one of the first shot over the first half, one of
  the second from the middle on; the eye moves back as far as needed. It
  starts and ends exactly on the two shots.
- `scene check` gives each blend's peak eye speed (viewing distances per
  second) and view turn (degrees per second), per second of video. Above
  1 /s or 45 deg/s it warns and names the blend length that would be
  comfortable. Sensible lengths: 1 to 2 s between similar views (two `fit`
  bearings), 3 to 5 s between different ones (side view to chase). If the
  length it asks for does not fit before the next moment, cut instead.

## Warnings

- `blend into shot N ... a blend of about X s stays under both`: lengthen
  the blend to X s (start the shot earlier, the blend runs from its
  `from`), or cut.
- `shot N (camera): ID out of frame T0-T1 s`: an aircraft the shot frames
  is not in the picture: widen `fov`, raise `range`, change the bearing,
  or `max_range` was too small.
- `... smaller than 4 px`: the camera is too far for the model's size:
  come closer, or raise the model's `scale`.
- `shot N: cut at T during the scoring of ID` / `blend ... during the
  scoring` / `at the win`: move the change before or after the interval.
- `scene check` only checks the aircraft a shot frames: a `chase` frames
  its target only. Whether the opponent is in the picture you see in the
  preview.

## Typical mistakes

- **Blend too short** for a big change: the picture whips round in a
  second. The check gives the length; otherwise cut.
- **Chase of the wrong aircraft at the decisive moment**: chase the
  aircraft that scores (the attacker), not the one being scored on; look up
  who scores in `scene events`.
- **Chase from straight behind in a hard turn**: the opponent is off to the
  side and out of the picture. Stand to the outside of the turn and widen
  the field of view.
- **Top view too far**: a `top` of two aircraft far apart makes dots. Use
  it when they are close (the range in `scene events`), or `fit` instead.
- **Cutting during a scoring interval**: the viewer loses the picture just
  when the score happens. The check warns.
- **Judging from the numbers alone**: open the sheet. Labels cut by the
  frame's edge or lying over each other show up only there.

## Worked example (synthetic)

`scripts/make_duel_acmi.py` writes a made-up duel: two aircraft pass nose
to nose, then A chases B round a left turn and wins.

```
uv run python scripts/make_duel_acmi.py $FLIGHT_HUD_DATA/work/example/duel.acmi
uv run flight-hud scene events $FLIGHT_HUD_DATA/work/example/duel.acmi
```

The facts that matter (abridged):

```
  range     starts 240 m, closest 11.6 m at 5.20 s, largest 240 m at 0.00 s
  scoring    10.20 -  10.30 s  101 (A) scores (0.10 s)
  scoring    17.95 -  18.90 s  101 (A) scores (0.95 s)
  winner    101 (A) at 18.85 s
  merge       5.20 s  range 11.6 m, closure up to 46 m/s at 2.20 s
  merge      11.30 s  range 18.4 m, closure up to 30 m/s at 9.90 s
  behind     13.90 -  20.00 s  101 (A) behind 102 (B) (6.10 s)
```

So: the approach and two passes up to about 12 s, then A behind B from
13.9 s, scoring from 17.95 s and the win at 18.85 s. A side view of both
for the first part; over A's shoulder for the chase and the win.

First try, `duel.toml` next to the ACMI file:

```toml
input = "duel.acmi"

[models.placeholder]
scale = 3.0

[[aircraft]]
object = "101"
color = "#0072B2"

[[aircraft]]
object = "102"
color = "#D55E00"

[[shot]]
from = 0.0
camera = "fit"
bearing = 100
elevation = 20

[[shot]]
from = 13.0
camera = "chase"
target = "101"
range = 25
elevation = 12
blend = 2.0

[overlay.title]
text = "Synthetic duel"

[cone]
look = "rim"
```

`scene check` warns:

```
warning   blend into shot 2 (chase), 13.00-15.00 s (2 s): eye up to 1.8 view
          distances/s (90 m/s) at 13.81 s, view turns up to 101 deg/s at 13.91 s
          (comfortable: 1 /s, 45 deg/s); a blend of about 4.6 s stays under both
```

There is room before the scoring at 17.95 s, so the second shot starts at
12.0 s with `blend = 4.6` (it ends at 16.6 s). In the preview B is ahead-
left of A in the left turn, so the chase stands to A's right with
`bearing = -30`:

```toml
[[shot]]
from = 12.0
camera = "chase"
target = "101"
range = 25
elevation = 12
bearing = -30
blend = 4.6
```

Now `scene check` prints no warning (`eye up to 0.6 view distances/s, turn
up to 31 deg/s`), and the sheet shows A's cone turning green round B in
the last row and A's AIM box at 1.0 s. The first panels show the two
aircraft as small marks 240 m apart: acceptable for an approach, or start
the clip later with `[output] from = 2`. Then:

```
uv run flight-hud scene preview --scene duel.toml -o sheet.png
uv run flight-hud scene clip --scene duel.toml -o duel.mp4
```

# 3D replay scene: plan

Status: stage S1 built and S2 in progress on the branch `scene-3d` (the scene
file, camera shots and several models are built; ground shadows are not). Read together with
[ARCHITECTURE.md](ARCHITECTURE.md). The project keeps its name for now; a
rename is decided once the scene has proven itself.

## 1. Goal

Render a recorded flight, or a fight between several aircraft, as a video seen
from an outside camera: aircraft models, their tracks, a simple ground and sky,
and flight information drawn in the same style as the HUD. It replaces a
desktop replay program and a screen recorder with one command that an AI agent
can run on a machine with no display.

What it must do:

1. **Operable by an agent.** Commands and one scene file; no GUI. A single
   frame can be rendered first to check the camera before a clip is made.
2. **Aviation look.** The 2D information uses the HUD's drawing helpers, font
   and colours. The ground, sky and horizon haze use the palettes of the HUD's
   synthetic background.
3. **Any aircraft shape.** A model is a mesh file made once from CAD (STEP)
   or taken as glTF/OBJ/STL. Each aircraft in a scene names its model, colour
   and display scale.
4. **Faster than real time.** Frames are rendered one by one on the GPU and
   piped to the encoder; rendering time does not depend on flight time.
5. **Picture in picture.** A corner of the frame can show one aircraft's
   cockpit view with the HUD, drawn by the existing renderer.

## 2. How it fits the existing design

The HUD is drawn over a background. Until now the background was the onboard
video or the synthetic sky. The scene adds a third background, the 3D view,
and a new kind of camera, one that is not fixed to the aircraft.

```
 .acmi ──> source/acmi ──> one FlightData per aircraft ──┐
 .ulg  ──> source/ulog ──> FlightData ───────────────────┤
                                                         ▼
 scene file ──> aircraft, models, environment, camera, overlays
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
   3D layer (GPU)                 2D layer (Skia)
   sky, ground, haze              labels pinned to aircraft
   aircraft, shadows              line of sight, range, angles
   tracks, scoring cones          title, clock
          │                       inset: cockpit HUD
          └──────────────┬──────────────┘
                         ▼
               frame ──> PNG or encoder (x264, NVENC)
```

- **Input.** ACMI 2.2 text (the Tacview format) is read by `source/acmi.py`
  into one `FlightData` per object, on the same channels as a ULog. The
  simulators that write ACMI need no change. A ULog can feed the scene too,
  once position is mapped.
- **Rule for the two layers.** Things that exist in the air are 3D: aircraft,
  ground, sky, shadows, tracks, scoring cones. Annotations for the reader are
  2D: labels, the line of sight and its box, title, clock. The 3D layer
  reports where each aircraft is on screen; the 2D layer draws next to it, so
  text keeps its size and sharpness at any camera distance.
- **Optional.** The scene needs a GPU library and a mesh loader. They are an
  optional extra (`flight-hud[scene]`); the HUD commands and their tests work
  without it.

## 3. Parts

```
src/flight_hud/
  source/acmi.py         ACMI 2.2 text -> FlightData per object
  scene/
    frames.py            NED <-> world axes, local tangent plane, body axes of a model
    model.py             load a mesh, apply its axes and scale; built-in placeholder
    environment.py       sky dome, ground, haze; palettes from hud/background.py
    shadow.py            the aircraft's shadows on the ground
    track.py             the trail behind an aircraft
    camera.py            camera modes (orbit, fit, chase, fixed, top), shots, blends
    renderer.py          builds the scene, renders one frame for a time
    clip.py              frame loop and encoder
    convert.py           STEP -> mesh (optional, needs a CAD kernel)   [S2]
    config.py            the scene file: check, resolve against the ACMI [S2]
    overlay.py           2D layer: labels, line of sight, title, clock [S3]
```

Technology: `pygfx` on `wgpu` (Vulkan), rendering to an offscreen canvas. On
the development machine (RTX 3090) a 1920x1080 frame of a simple scene,
including the copy back to memory, takes about 3 ms. If `pygfx` fails a later
requirement, the fallback is `moderngl`; only `renderer.py`, `environment.py`
and `track.py` would change.

Axes: the world is x east, y up, z south (right-handed, y up, the library's
default), with its origin at the scene's reference point on the ground. A
model file keeps its CAD axes; the model entry names which CAD axis points to
the nose and which points up.

## 4. Stages

### S1: minimum scene (now)

One aircraft from an ACMI file, its trail, ground, sky and haze, an orbit
camera; a PNG and an MP4; rendering speed measured.

Check: the frame shows the aircraft with the attitude the data says, over a
horizon that is level when the camera is level; the clip plays smoothly.

### S2: models and scene file

STEP conversion as a command (`flight-hud model`, built): made once and
reused while the file, the options and the converter stay the same. The
scene file (TOML, built, see below): aircraft, models, colours, display
scale, environment, camera shots over time, playback speed. Several aircraft
and several models (built). Ground shadow (not yet).

## Scene file

One TOML file describes a scene. Everything is optional except what the
ACMI file cannot supply; `flight-hud scene check FILE` checks it against its
ACMI file and prints what will be rendered (no GPU needed), and
`flight-hud scene frame --scene FILE --at T -o F.png` renders the shot active
at T. Paths are relative to the scene file.

```toml
input = "duel.acmi"            # the ACMI file; the command's ACMI argument overrides it

[output]
size = "1920x1080"
fps = 30
speed = 1.0                    # flight seconds per video second
from = 0.0                     # flight time; default the whole file
to = 12.9

[environment]
palette = "clear"              # clear, bright, overcast, dusk ... (the HUD background palettes)
ground = 0.0                   # ground level, m AMSL (default: the file's reference, 0)

[models.fighter]               # any number of named models
file = "models/fighter.glb"    # omitted: the built-in placeholder (then `span` applies)
nose = "-x"                    # model axes to the nose and to the top
up = "+z"
unit = 1.0                     # metres per file unit (0.001 for millimetres)
scale = 6.0                    # display scale: drawn this many times life size
# origin = [x, y, z]           # model point at the aircraft position, model axes, metres

[aircraft_defaults]            # every object unless its [[aircraft]] entry says otherwise
model = "fighter"              # default "placeholder": the built-in shape, 2 m span
trail = 10.0                   # seconds; 0 = none
trail_width = 3.0              # pixels

[[aircraft]]                   # optional; objects not listed use the defaults
object = "101"                 # ACMI id as in the file
name = "A"                     # default: CallSign, Name or id
color = "#2f7bd6"              # or an ACMI colour name; default: the object's Color
# show = false                 # leave the object out

[[shot]]                       # in time order; each runs until the next one's `from`
from = 0.0
camera = "fit"                 # keep the chosen aircraft in frame
aircraft = ["101", "102"]      # default: all
bearing = 200                  # where the camera stands, degrees from north
elevation = 30
margin = 0.25                  # share of the frame kept free around them
fov = 40

[[shot]]
from = 6.0
camera = "orbit"
target = "101"
range = 60
bearing = 200
elevation = 20
turn_rate = 5
blend = 1.0                    # seconds of smooth change from the previous shot (0 = cut)
```

`[aircraft_defaults]` is a table of its own because TOML cannot make
`aircraft` both a table (`[aircraft.defaults]`) and a list (`[[aircraft]]`).
Without shots the camera is one `orbit` shot; the first shot also covers any
time before its `from`.

**Cameras.** `flight-hud scene cameras` lists the modes and every option
with its help: `orbit` (fixed bearing, height angle and distance about one
aircraft, optional circling), `fit` (keeps chosen aircraft in frame from a
bearing and height angle, distance chosen for the frame's shape and field of
view, padded by each aircraft's drawn size), `chase` (behind and above one
aircraft, turning with its heading or track), `fixed` (stands at a ground
point given in metres north and east of the origin, looks at one aircraft or
the centre of several, optional zoom to keep them in frame) and `top`
(straight down, north or heading up, framed like `fit`). Rendering is
offline, so `fit`, `chase`, `fixed` and `top` look ahead: what they follow
is smoothed by a zero-phase low-pass over `smooth` seconds (a Hann-weighted
mean centred on the frame's time), and a distance or field of view that must
keep aircraft in frame is first raised to its maximum over half a window, so
smoothing never lets them out. Every view depends on the time only: a single
frame equals the clip's frame at that time. A mode is a small class in
`scene/camera.py` registered by name; a new one needs only `view(t, tracks)`
and options with a comment each.

**Blends.** The target moves in a straight line; the eye moves about it in
spherical coordinates (bearing the short way, height angle linearly,
distance geometrically), so it never passes through the target and stays at
least as high as the lower of the two height angles, and always above the
ground. When both views keep the world's up at the top of the picture the
horizon stays level. A view looking straight down (`top`) has north or a
heading as its up, so it has no look-at singularity; blending into or out of
it turns the picture by spherical interpolation of the two orientations, the
short way, so it never flips. The pace is smootherstep, which starts and
ends without a jolt.

**Command line over the file.** An option given on the command line wins
over the file, which wins over the built-in default. `--size`, `--fps`,
`--speed`, `--from`, `--to`, `--background`, `--ground` and the ACMI argument
replace their keys. `--model` (with `--nose`, `--up`) gives every aircraft
that mesh; `--scale` sets every model's display scale, `--span` every
placeholder's span, `--trail` every aircraft's trail. `--camera MODE`
replaces the shots with one shot of that mode. The camera options
(`--target`, `--range`, `--bearing`, `--elevation`, `--fov`, `--turn-rate`)
are set in every shot whose mode has them; one that no shot has is an error.

Shadows (built): each aircraft's meshes are drawn again, flattened onto the
ground along the sun direction by a matrix applied after the aircraft's own,
in a dark translucent material, after the ground and before the haze, so a
shadow fades with the fields and never covers an aircraft or the sky. It is
the shadow of the model as drawn (display scale included) under the true
position. A stencil test lets each layer darken a pixel once, so overlapping
parts and crossing shadows keep one tone. With a softness the sun is a disc
and the shadow is drawn in 12 layers spread over it: the edge blurs more the
higher the aircraft. A sun lower than 15 degrees fades the shadows out (none
below 5 degrees); an aircraft below the ground has none. `SceneRenderer`
takes `sun_azimuth` (222 deg) and `sun_elevation` (53.2 deg), which also
light the aircraft, `shadow_strength` (0.65, the share of light taken away;
0 switches shadows off) and `shadow_softness` (0.25 deg, the sun's angular
radius; 0 = hard edge). Library shadow maps were not used: the ground is
unlit, and one shadow camera would have to cover metres of aircraft in a
scene kilometres wide.

### S3: 2D layer

Labels pinned to aircraft (speed, altitude, load factor, range, user
channels), the line of sight with range and angle, title bar, clock. Label
placement that avoids the aircraft and other labels. Scoring cone in 3D.
The look is agreed with the user before it is built.

### S4: picture in picture

A cockpit view of a chosen aircraft in a corner: the same 3D scene from the
pilot's eye, with the existing HUD layout over it.

### S5: environment options

Map tiles on the ground (the tile cache already exists), terrain height,
markers for a runway or an arena. Each is a variant of the environment that
can be chosen in the scene file.

### S6: fleet and comparison views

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
  not by flight-hud.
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

The moving control surfaces below are part of the same family: one of the
Blender animations shows the ailerons moving, a failed one in red.

### Pending: moving control surfaces

Ailerons, elevator, rudder and flaps that move with the data (asked for by
the user on 2026-12-11; not yet placed in a stage). It needs three things:

- the model's surfaces as separate parts, each with a hinge line (two points
  in model axes). A CAD model often has only the cut lines of the surfaces, not
  the surfaces as separate solids; they must then be split off in CAD or cut
  from the mesh along those lines;
- deflection channels. A ULog has actuator outputs; an ACMI file needs the
  simulator to write them as extra properties;
- in the model entry of the scene file: which part turns about which hinge,
  driven by which channel, with sign and gain.

Until then a model is one rigid body.

## 5. Rules carried over

- No real positions in the repository. Tests and documentation images use
  synthetic tracks and the built-in placeholder model. Aircraft models made
  from proprietary CAD stay in `$FLIGHT_HUD_DATA/models/`.
- Everything the 2D layer draws goes through `hud/draw.py`.
- Every overlay and environment variant is optional and selectable.

## 6. Open points

- The project name, after S3.
- Whether the encoder should read frames straight from the GPU. Only worth
  doing if the copy to memory turns out to limit speed.

## 7. Moving to a newer graphics library

`pygfx` and `wgpu` release often and change how things are drawn, so
`pyproject.toml` holds them to one release line. The reference set
`tests/test_scene_reference.py` (images in `tests/reference/scene/`) says
in one run whether the scene still comes out the same: aircraft attitude
from several sides, sky, ground and haze in every palette, from high up and
from near the ground, two aircraft with trails, and a portrait frame.

1. Raise the bounds of `pygfx`, `wgpu` and, if needed, `rendercanvas` in
   `pyproject.toml`, then run `uv lock` and `uv sync`.
2. Run the whole test suite, the reference set included:
   `uv run pytest`. The reference set runs on any adapter; to choose one,
   set `WGPUPY_WGPU_ADAPTER_NAME` to part of its name (`NVIDIA`,
   `llvmpipe`).
3. If a shot fails, look at `build/reference-diff/scene-<shot>.png`
   (expected | actual | changed squares in red) and read the library's
   change log until the difference is explained.
4. Only when the change is understood and wanted, regenerate the references
   on the NVIDIA GPU, look at every new image, and commit them together with
   the new bounds and lock file:
   `FLIGHT_HUD_UPDATE_REFERENCE=1 WGPUPY_WGPU_ADAPTER_NAME=NVIDIA uv run pytest tests/test_scene_reference.py`.
   A change that is not wanted is fixed in the scene code, or the old
   bounds stay.

The comparison averages colours over 8 px and 32 px squares and over the
whole frame, so the differences between GPUs (edge anti-aliasing, the
mipmap level of the far ground, rounding) pass, while a moved camera or
aircraft, another colour, haze or texture fails. The tolerances and the
measurements behind them are at the top of the test file. CI renders the set
on Mesa's software Vulkan driver (llvmpipe), which also tells whether a new
release still runs without a GPU.

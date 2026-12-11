# 3D replay scene: plan

Status: stage S1 in progress on the branch `scene-3d`. Read together with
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
    track.py             the trail behind an aircraft
    camera.py            camera modes: orbit, chase, fixed, fit-all
    renderer.py          builds the scene, renders one frame for a time
    clip.py              frame loop and encoder
    convert.py           STEP -> mesh (optional, needs a CAD kernel)   [S2]
    overlay.py           2D layer: labels, line of sight, title, clock [S3]
    config.py            the scene file                                [S2]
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

STEP conversion as a command (`flight-hud model`), cached by file hash. The
scene file (TOML): aircraft, models, colours, display scale, environment,
camera shots over time, playback speed. Several aircraft. Ground shadow.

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

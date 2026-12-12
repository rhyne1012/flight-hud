# flight-replay roadmap

What comes next. Each stage ends with something that can be run and checked;
a stage is done when its acceptance points pass, and the next one does not
start before that. What exists now is described in
[ARCHITECTURE.md](ARCHITECTURE.md) and [SCENE.md](SCENE.md); the stages
already built, with their acceptance results, are in [HISTORY.md](HISTORY.md).

## Release

- 0.4.0, the first release as flight-replay (the version line continues
  flight-hud's 0.1.0 to 0.3.0): a tag `v*` builds the package
  and publishes it to PyPI (`.github/workflows/release.yml`), once PyPI
  knows the repository as a trusted publisher.
- A later version removes what the rename kept for one release: the
  `flight-hud` command, the HUD commands at the top level (now under
  `flight-replay hud`) and the `FLIGHT_HUD_DATA` variable.
- Publishable sample log and footage, example configurations. When a flight
  with stock PX4 firmware and onboard video is available, a new anchor with
  footage replaces `tests/anchors/stab-30s/`.

## Instrument overlay

- **Transparent layer.** The HUD alone, for a video editor.
- Angle of attack from the ESKF estimate in the `aoa-chart` layout, once its
  field in the log is known (the vane is the only series for now).

## 3D replay scene

### Picture in picture (S4)

A cockpit view of a chosen aircraft in a corner: the same 3D scene from the
pilot's eye, with the existing HUD layout over it.

### Environment options (S5)

Map tiles on the ground (the tile cache already exists), terrain height,
markers for a runway or an arena. Each is a variant of the environment that
can be chosen in the scene file.

### Fleet and overlay

- A "ghost" run drawn half transparent next to a solid one in the same
  picture (possible today only as two groups with their own opacity in one
  track file); values that belong to the whole scene rather than to a
  flight; labels for every flight.
- Calmer data blocks in the duel overlay (asked for by the owner): a block
  sometimes changes place too abruptly and the eye tires following it. Move
  blocks less often and more gently: a stronger preference for staying put,
  a minimum dwell before the next move, longer eased moves along a path that
  does not cross the aircraft, and across a cut or a fast blend a cross-fade
  (or holding the block's screen position) instead of a jump. Measure it:
  moves per minute and the largest per-frame displacement, before and after.
  Known cause of the worst jumps (300 px and more in one frame): the plan
  still routes a moving block across an aircraft, and the draw-time
  correction pushes it off by the shortest way, which flips from one frame
  to the next. Either the plan must not make such moves or a block in
  motion may pass over things.
- Camera work for fleet scenes: several shots, blends and holds as in the
  duel, plus ways to travel with the group.
- In the duel overlay: user channels in labels and the head-to-head strip.

### Moving control surfaces

Ailerons, elevator, rudder and flaps that move with the data (asked for by
the user; not yet placed in a stage). It needs three things:

- the model's surfaces as separate parts, each with a hinge line (two points
  in model axes). A CAD model often has only the cut lines of the surfaces, not
  the surfaces as separate solids; they must then be split off in CAD or cut
  from the mesh along those lines;
- deflection channels. A ULog has actuator outputs; an ACMI file needs the
  simulator to write them as extra properties;
- in the model entry of the scene file: which part turns about which hinge,
  driven by which channel, with sign and gain.

Until then a model is one rigid body.

## Open points to settle with the user

- Meaning of the custom topic fields in the development log (`debug_array`,
  `debug_vect`, `my_angle_data`), needed for a user profile for that log
- Where the airspeed, altitude and vertical speed commands are in the
  development log (it has no `tecs_status`)
- Default units (m/s and m proposed)

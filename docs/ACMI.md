# ACMI input contract

> **Draft proposal, for discussion.** This describes what the 3D scene
> (`flight-replay scene ...`) reads from an ACMI file today, what it works out
> itself when a property is missing, and what a simulator writing ACMI files
> for it should write. Nothing in the "Recommended output" section is fixed
> yet; parts marked *proposal* are not read by the tool today.

The format is Tacview's ACMI 2.2 text format. The reader is
`src/flight_replay/source/acmi.py`; the scene uses its channels through
`scene/poses.py` (positions and attitudes), `scene/overlay/measure.py`
(readouts), `scene/scoring.py` (the duel's scoring, which the overlay, the
cones and `scene/events.py` read) and `scene/events.py`.

## 1. What is read today

### File and header

- Plain UTF-8 text (a byte order mark is skipped). Zip-compressed files
  (`.zip.acmi`) are refused: unzip them first.
- First line `FileType=text/acmi/tacview`, second line `FileVersion=2.x`.
- Global object `0`:
  - `ReferenceTime` (ISO 8601, UTC): gives the `utc` channel; optional.
  - `ReferenceLongitude`, `ReferenceLatitude` (degrees): positions are
    offsets from these; they are also the scene's default origin (else the
    mean of the objects' first positions).
  - `Title`, `Author`, `Comments`: kept, not drawn.
  - `Event=...` lines (for example `Bookmark|102|text`): kept with their
    time and object ids; listed, not drawn.
  - Any other property of object 0 is kept as text.

### Time steps

- `#<seconds>` starts a frame: seconds from `ReferenceTime`. The first time
  stamp becomes t = 0 of the scene; all objects share one clock.
- Steps need not be even, but the tool assumes they usually are: the
  median step of each channel is its "usual step".
- A record is a keyframe. An object stays where it was last written until it
  is removed (`-<id>`) or the file ends: the last value is held to that
  time. Gaps between records are bridged, as Tacview does.
- A removed object ends at its removal: it has no position and no property
  values after it (a `Scoring` flag stops there; a `ScoreTime` keeps the
  value it had reached). Writing a removed id again is refused with the two
  line numbers: one id is one object with one lifetime, so give a new object
  a new id.

### Objects

- Ids are hexadecimal (`101` is 0x101); the scene names aircraft by the id
  as written.
- Text properties used: `Name`, `CallSign` (label; else `Name`, else the
  id), `Pilot` (the overlay's role text), `Color` (the aircraft colour unless
  the scene file sets one; Tacview's colour names), `Type`. Other text
  properties are kept and not used.
- `T=` is the transform, in any of the four forms:
  `lon|lat|alt`, `lon|lat|alt|u|v`, `lon|lat|alt|roll|pitch|yaw`,
  `lon|lat|alt|roll|pitch|yaw|u|v|heading`. Empty fields keep the previous
  value. Longitude and latitude are degrees (offsets from the reference),
  altitude metres above sea level, roll, pitch and yaw degrees. `u`, `v` and
  `heading` (flat-world coordinates) are kept as `user.T.U`, `user.T.V` and
  `user.T.Heading` but not used by the scene.
- The scene puts positions on a sphere of radius 6 371 008.8 m around the
  origin (the same as a simulator that writes ACMI from local metres) and
  uses the aircraft only while it has a position.

### Numeric properties

Standard ACMI properties that have a channel of their own:

| Property | Unit in the file | Channel | Used for |
|---|---|---|---|
| `IAS` | m/s | `airspeed.ias` | the label's speed (first choice of airspeed) |
| `CAS` | m/s | `airspeed.cas` | the label's speed (second choice) |
| `TAS` | m/s | `airspeed.tas` | the label's speed (third choice) |
| `AGL` | m | `alt.agl` | the label's height |
| `VerticalGForce` | g | `nz` | the label's load factor |
| `AOA`, `AOS` | deg | `aoa`, `aos` (rad) | kept; not shown in the scene |
| `Throttle` | ratio, 0 to 1 (above 1: afterburner) | `throttle` | read into the measurement; not drawn yet |
| `Flaps` | ratio | `flaps` | as throttle |
| `AileronLeft`, `AileronRight` | ratio | `aileron.left`, `aileron.right` | as throttle (for moving control surfaces, see SCENE.md) |
| `Elevator`, `Rudder` | ratio | `elevator`, `rudder` | as throttle |

Other standard ratio properties (`Throttle2`, `Afterburner`, `AirBrakes`,
`LandingGear`, `LandingGearHandle`, `RollControlInput`,
`PitchControlInput`, `YawControlInput`, `RollControlPosition`,
`PitchControlPosition`, `YawControlPosition`) become `user.<Name>` channels
with unit 1; `Mach`, `HDG`, `HDM`, the other g forces and the fuel and size
properties become user channels with their units. None of them is used by
the scene.

Custom properties the scene reads (any other numeric property becomes a
`user.<Name>` channel and is not used):

| Property | Unit | Used for |
|---|---|---|
| `Scoring` | 1 while the aircraft scores, else 0 | cones, the overlay's state, `scene events` (with `ScoreTime`) |
| `ScoreTime` | s, summed time on target so far | cones' fill, AIM and HIT times, the winner |
| `Nz`, `G`, `LoadFactor` | g | the label's load factor, after `VerticalGForce`, in this order |
| `Kts` | knots, airspeed | the label's speed, after `IAS`, `CAS` and `TAS` |
| `AglFt` | feet above ground | the label's height, after `AGL` |

`Scoring` and `ScoreTime` are used only when both aircraft of the duel have
both (`[scoring] source`). A user channel whose values in the whole
file are whole numbers with at most 16 different values (such as `Scoring`)
holds its value until the next record; other channels are interpolated
linearly. `scene check` and `scene events` print, for each aircraft, where
its shown speed, height and load factor come from.

## 2. What is computed when a property is missing

The numbers below come from the tests (`tests/test_poses.py`,
`tests/test_overlay_sources.py`) on synthetic manoeuvres with an exact
answer.

| Quantity | Computed from | How good |
|---|---|---|
| Velocity | central differences of position | within 0.01 % on a steady turn at 10 Hz; used for ground speed, closure rate, turns and merges |
| Speed | speed over the ground (horizontal: north and east only) | equals true airspeed only without wind; indicated airspeed is lower than true by about 2 % per 300 m of height |
| Height above ground | altitude minus the scene's ground level (`[environment] ground`) | right over flat ground only |
| Load factor | local quadratic fit to the positions over 0.8 s, along the body's vertical axis | steady 2 G turn at 10 Hz: within 0.002 G (0.007 G with positions rounded to 1 cm); pull-up: 0.005 G (0.011 G); a change from 1 to 2 G within one second: up to 0.19 G off at any sample rate (the fit's window smooths it); no value within 0.4 s of the ends of the data or across a gap |
| Scoring and time on target | the scoring rule of the scene file (`[scoring]`) on a 0.05 s grid that ends at the end of the recording, with each aircraft's appearance and removal as samples of their own (nothing scores after a removal) | as good as the rule matches the referee's; the start and end of scoring can differ by a grid step, the win is found inside its step |
| Pose between samples | a cubic curve through the samples (`[output] interpolation = "smooth"`, see SCENE.md) | 10 Hz data: position within 0.012 cm of the truth on a turn and a pull-up (straight lines: 1.4 and 1.9 cm), attitude within 0.03 deg in a roll reversal (slerp: 0.73 deg); no jumps of speed or turn rate at samples |
| Throttle, control surfaces | nothing | not shown |

## 3. Recommended output (proposal)

For whoever writes the simulator side.

### Sample rate: 60 Hz, at least 30 Hz

A video at 30 or 60 frames a second shows each sample of 10 Hz data on 3
or 6 frames; slow motion multiplies that (at a quarter of real speed and 60
fps, 24 frames a sample). Between samples the tool draws a smooth curve,
which removes the stepping, but it can only guess what happened inside a
step: a change of roll rate, a load-factor onset or a control movement
shorter than the step is smoothed away or missed. At 60 Hz there is one
sample per frame at 60 fps and real speed, and four frames per sample at a
quarter speed; at 30 Hz, two and eight. The difference shows most in slow
motion of fast manoeuvres (roll reversals, high-rate pull-ups), which is
where a replay is most often slowed down.

If the referee decides at 10 Hz, write its properties (`Scoring`,
`ScoreTime`) on every record anyway: they then repeat for several records,
which is fine (scoring holds its value; time on target is interpolated
between the referee's steps).

### Properties worth writing, per aircraft and record

| What | Property | Unit, precision |
|---|---|---|
| Position and attitude | `T=lon|lat|alt|roll|pitch|yaw` | see below |
| Load factor | `VerticalGForce` (standard; preferred over a custom `G`) | g, 2 decimals |
| Airspeed | `IAS` or `CAS`, and `TAS` | m/s, 2 decimals |
| Height above ground | `AGL` | m, 2 decimals |
| Throttle | `Throttle` | ratio, 3 decimals |
| Control surfaces | `AileronLeft`, `AileronRight`, `Elevator`, `Rudder`, `Flaps` | ratio of full travel, 3 decimals; say the sign convention in the header (`Comments`) |
| Scoring state | `Scoring` | 0 or 1 |
| Accumulated time on target | `ScoreTime` | s, 2 decimals, never decreasing |
| Angle of attack, sideslip (optional) | `AOA`, `AOS` | deg, 2 decimals |

Prefer the standard property names over custom ones (`AGL` over `AglFt`,
`IAS` over `Kts`): their units are fixed by the format, and Tacview shows
them too.

*Proposal, not read yet:* the scoring rule's parameters as global
properties in the header, so the tool need not be told them, for example
`0,ScoringHalfAngle=10,ScoringMinRange=20,ScoringMaxRange=40,ScoringWinTime=1`
(degrees, metres, metres, seconds). The scene would use them unless the
scene file sets its own.

### Numeric precision

- Longitude and latitude: 7 decimals of a degree. 1e-7 degree of latitude
  is 1.1 cm; of longitude, 1.1 cm times the cosine of the latitude (1.0 cm
  at 23 degrees). Since they are offsets from the reference point, the
  numbers stay short.
- Altitude: metres above sea level, 2 decimals (1 cm).
- Roll, pitch, yaw: degrees, 2 decimals (0.01 degree moves a wing tip 1 m
  out by 0.2 mm).
- Time stamps: at least 4 decimals at 60 Hz (1/60 s is 0.016667 s); the
  rounding then makes the steps uneven by under 0.1 ms, which does not
  matter.

### Attitude conventions

As ACMI defines them: roll positive right wing down, pitch positive nose
up, yaw the true heading (from true north, clockwise), all in degrees and
applied in the order yaw, pitch, roll (body axes forward, right, down). Any
range is accepted (-180 to 180 or 0 to 360); the tool takes the shorter way
between two samples, so a sample-to-sample rotation must stay under 180
degrees (at 60 Hz that allows 10 800 degrees a second). Write all six
fields of `T=` on every record (the shorter forms are read, but a full
record is easier to check).

### File size

Measured on synthetic files, two aircraft, one minute:

| Rate | Today's properties (`T`, `Scoring`, `ScoreTime`, `Dist`, `Ata`, `Kts`, `AglFt`) | Recommended set above |
|---|---|---|
| 10 Hz | 0.15 MB | 0.26 MB |
| 30 Hz | 0.44 MB | 0.78 MB |
| 60 Hz | 0.87 MB | 1.6 MB |

About 0.8 MB a minute per aircraft at 60 Hz with every recommended
property; reading such a file takes well under a second. Zipped files are
much smaller but must be unzipped before the tool reads them.

## 4. Where these come from in a PX4 log

The recommended output (section 3) is led by what this tool needs, and a
simulator can write whatever it is asked for. Later the same quantities
should come from real flights logged by PX4, so each is checked here
against what PX4 logs. The sources are those of the repository's own ULog
reader: the stock profile `src/flight_replay/channels/profiles/px4.toml`
(PX4 1.14 to 1.18; the first listed source present in a log wins) and the
derivations of `src/flight_replay/channels/derive.py`. `source/ulog.py`
reads the container only; `source/px4_topics.txt` lists topic names, not
fields. "To be verified" marks a topic that the repository does not map:
named because `px4_topics.txt` lists it, its field and meaning not yet
checked against a log.

| ACMI property | flight-replay channel | uORB topic and field | Notes |
|---|---|---|---|
| `T=` longitude, latitude | `lon`, `lat` | `vehicle_global_position.lon`, `.lat` | degrees; the estimator's fused position |
| `T=` altitude | `alt.amsl` | `vehicle_global_position.alt` | m above mean sea level |
| `T=` roll, pitch, yaw | `roll`, `pitch`, `heading` (derived) | `vehicle_attitude.q` | quaternion [w, x, y, z] body (FRD) to earth (NED); Euler angles ZYX derived in `derive.py`, radians (ACMI wants degrees). Yaw is the estimator's: true north only if its heading reference is |
| `VerticalGForce` | `nz` (derived) | `vehicle_acceleration.xyz[2]` | `nz = -accel.z / 9.80665`: specific force along body z, so level flight gives +1 g; check that this is the property the simulator writes (`VerticalGForce` is also along the body's vertical axis) |
| `IAS` | `airspeed.ias` | `airspeed_validated.indicated_airspeed_m_s` | m/s |
| `CAS` | `airspeed.cas` | not mapped by the repository | the channel exists; no source. Candidate: `airspeed_validated`, to be verified |
| `TAS` | `airspeed.tas` | `airspeed_validated.true_airspeed_m_s` | m/s |
| `AGL` | `alt.agl` | not mapped by the repository | no range-finder or terrain source and no derivation. Candidates: `distance_sensor`, `estimator_aid_src_terrain_range_finder`, or `vehicle_global_position.alt` minus `home_position` (flat field only), to be verified |
| `Throttle` | `throttle` | `vehicle_thrust_setpoint.xyz[0]` | the forward thrust command (a setpoint, not a measured output). On a VTOL this may not be the pusher; `vehicle_thrust_setpoint_virtual_fw` is a candidate, to be verified |
| `AileronLeft`, `AileronRight`, `Elevator`, `Rudder` | `aileron.left`, `aileron.right`, `elevator`, `rudder` | not mapped by the repository | which output drives which surface, with sign and travel, depends on the airframe: a user profile must say it. Candidates: `actuator_servos`, `actuator_outputs`, `actuator_servos_trim`, `control_allocator_status`, to be verified |
| `Flaps` | `flaps` | not mapped by the repository | candidate: `flaps_setpoint`, to be verified |
| `AOA`, `AOS` | `aoa`, `aos` | not mapped by the repository | reserved channels "filled only by a user profile". Candidate for sideslip only: `estimator_aid_src_sideslip`, to be verified; PX4 logs no angle-of-attack estimate the repository knows of |
| `Scoring`, `ScoreTime` | `user.Scoring`, `user.ScoreTime` | none: no PX4 source | computed by the referee (the simulator's, or this tool's rule in `[scoring]` from positions and attitudes), not logged by the autopilot |

All topics are read from instance 0 unless a user profile says otherwise.
A log of a real flight therefore gives position, attitude, airspeeds,
load factor and throttle directly; height above ground, control surfaces,
angle of attack and sideslip need a user profile (or a derivation) first,
and the scoring state always comes from the referee.

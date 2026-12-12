"""The scene file: one TOML file that says what a 3D scene shows and how.

The annotated example is in docs/SCENE.md ("Scene file"). Loading has three
steps, so that a mistake is reported early and names the key to change:

1. ``read_scene_data`` reads the TOML into a dict and ``apply_overrides``
   puts the command-line options over it (the command line wins).
2. ``parse_scene`` checks every key and value on its own (``SceneConfig``).
3. ``resolve`` checks the scene against its ACMI file (objects, models,
   times) and returns a ``Scene``, which can print a summary and build the
   renderer.

Steps 1 to 3 need no GPU; ``Scene.load_models`` needs ``trimesh`` and
``Scene.renderer`` a GPU.
"""

from __future__ import annotations

import difflib
import re
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from flight_replay.hud.background import PALETTES
from flight_replay.scene.camera import CAMERAS, CameraMode, Director, Orbit, Shot
from flight_replay.scene.overlay.config import OverlayConfig

if typing.TYPE_CHECKING:
    from flight_replay.scene.camera import Tracks
    from flight_replay.scene.model import Model
    from flight_replay.scene.overlay import Overlay
    from flight_replay.scene.renderer import Aircraft, SceneRenderer
    from flight_replay.scene.scoring import ScoringTimeline
    from flight_replay.scene.screen import Projector
    from flight_replay.scene.tempo import TimeMap
    from flight_replay.source.acmi import AcmiFile, AcmiObject

# ACMI colour names as the scene draws them.
SCENE_COLORS = {
    "blue": "#2f7bd6", "red": "#e0483a", "green": "#3fa557", "orange": "#ee8a2b",
    "violet": "#8e5bd0", "cyan": "#2bb6c8", "grey": "#c9d0d8",
}  # fmt: skip
PLACEHOLDER = "placeholder"  # the model of aircraft that name none
COMMAND_LINE_MODEL = "command-line"  # the model given with --model
PLACEHOLDER_SPAN_M = 2.0

Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
_HEX_COLOR = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


class SceneError(ValueError):
    """A scene file, or the command-line options over it, cannot be used; the
    message names each key and what to change."""


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in str(text).lower().split("x"))
    except ValueError:
        raise ValueError(f"size must look like 1920x1080, got {text!r}") from None
    if not (16 <= w <= 8192 and 16 <= h <= 8192):
        raise ValueError(f"size {w}x{h} is out of range (16 to 8192 pixels each way)")
    return w, h


def _check_color(v: str | None) -> str | None:
    if v is None or _HEX_COLOR.match(v):
        return v
    if v.lower() in SCENE_COLORS:
        return SCENE_COLORS[v.lower()]
    raise ValueError(f'colour must be "#rrggbb" or one of {", ".join(SCENE_COLORS)}, got {v!r}')


def _id_text(v):
    """ACMI ids may be written as TOML numbers: 101 -> "101"."""
    return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class _Table(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)


class OutputConfig(_Table):
    """[output]: the frames that are made."""

    size: str = "1920x1080"  # frame size WIDTHxHEIGHT, pixels
    fps: float = Field(30.0, ge=1, le=240)  # frames per second of the video
    speed: float = Field(1.0, gt=0, le=1000)  # flight seconds per video second
    start: float = Field(0.0, ge=0, alias="from")  # clip start, s of flight from the file start
    end: float | None = Field(None, gt=0, alias="to")  # clip end, s (default: the file end)
    interpolation: Literal["smooth", "linear"] = Field(
        "smooth",
        description=(
            "aircraft position and attitude between the file's samples: smooth (cubic, no jumps "
            "in speed or turn rate at samples) or linear (straight lines and slerp; moves in "
            "steps when frames outnumber samples)"
        ),
    )

    @field_validator("size")
    @classmethod
    def _size(cls, v: str) -> str:
        parse_size(v)
        return v

    @model_validator(mode="after")
    def _order(self):
        if self.end is not None and self.end <= self.start:
            raise ValueError(f"to ({self.end:g}) must be later than from ({self.start:g})")
        return self

    @property
    def frame_size(self) -> tuple[int, int]:
        return parse_size(self.size)


class GridConfig(_Table):
    """[environment.grid]: the metric grid of ground_style = "grid"."""

    minor: float = Field(10.0, gt=0)  # metres between minor lines
    major: float = Field(50.0, gt=0)  # metres between major lines (a whole multiple of minor)
    color: str = "#3c4148"  # the surface
    minor_color: str = "#596069"  # minor lines
    major_color: str = "#7b8590"  # major lines
    minor_width: float = Field(0.15, gt=0)  # metres
    major_width: float = Field(0.4, gt=0)  # metres

    @field_validator("color", "minor_color", "major_color")
    @classmethod
    def _colors(cls, v):
        return _check_color(v)

    @model_validator(mode="after")
    def _multiple(self):
        k = self.major / self.minor
        if abs(k - round(k)) > 1e-6 or round(k) < 1:
            raise ValueError(
                f"major ({self.major:g}) must be a whole multiple of minor ({self.minor:g})"
            )
        if self.major_width >= self.minor or self.minor_width >= self.minor:
            raise ValueError("line widths must be narrower than the minor spacing")
        return self

    def grid(self):
        from flight_replay.scene.environment import Grid

        return Grid(**self.model_dump())


class EnvironmentConfig(_Table):
    """[environment]: sky and ground."""

    palette: str = "clear"  # sky and ground colours (the HUD background palettes)
    ground: float | None = None  # ground level, metres above sea level (default: the file's 0)
    sun_azimuth: float = Field(222.0, ge=0, le=360)  # where the sun stands, degrees from north
    sun_elevation: float = Field(53.2, gt=0, le=90)  # sun's height above the horizon, degrees
    shadow: float = Field(0.65, ge=0, le=1)  # light a ground shadow takes away (0: no shadows)
    shadow_softness: float = Field(0.25, ge=0, le=5)  # sun's angular radius, degrees (0: hard)
    ground_style: Literal["fields", "grid"] = Field(
        "fields",
        description="fields: the HUD background's fields; grid: a plain test-range surface with "
        "a metric grid ([environment.grid])",
    )
    grid: GridConfig = Field(default_factory=GridConfig)  # [environment.grid]

    @field_validator("palette")
    @classmethod
    def _palette(cls, v: str) -> str:
        if v not in PALETTES:
            raise ValueError(f"unknown palette {v!r}; choose from {', '.join(PALETTES)}")
        return v


class ScoringConfig(_Table):
    """[scoring]: the duel's scoring, the one setting the overlay, the cones and
    `scene events` all use: the rule (an aircraft scores while the other is
    within half_angle of its nose and between min_range and max_range; the
    summed time that wins), where scoring comes from and which pair duels."""

    half_angle: float = Field(10.0, gt=0, lt=90)  # half angle of the zone, degrees off the nose
    min_range: float = Field(20.0, ge=0)  # nearest range that scores, m
    max_range: float = Field(40.0, gt=0)  # farthest range that scores, m
    win_time: float = Field(1.0, gt=0)  # summed time on target that wins, s
    caps: Literal["sphere", "flat"] = Field(
        "sphere",
        description=(
            "ends of the zone: sphere, at a straight-line range (the referee's rule); flat, at "
            "a distance along the nose axis (end discs, as an old replay add-on drew them)"
        ),
    )
    source: Literal["auto", "file", "computed"] = Field(
        "auto",
        description=(
            "auto: the file's user.Scoring and user.ScoreTime when both aircraft have them, else "
            "computed; file: only those; computed: always from the rule"
        ),
    )
    pair: list[str] | None = Field(
        None,
        description="ACMI ids of the two aircraft of the duel (default: the first two shown)",
    )

    @field_validator("pair", mode="before")
    @classmethod
    def _pair(cls, v):
        if v is None:
            return v
        v = [str(x) if isinstance(x, int) and not isinstance(x, bool) else x for x in v]
        if len(v) != 2 or v[0] == v[1]:
            raise ValueError('give two different ACMI ids, e.g. ["101", "102"]')
        return v

    def rule(self):
        from flight_replay.scene.scoring import ScoringRule

        return ScoringRule(self.half_angle, self.min_range, self.max_range, self.win_time,
                           self.caps)  # fmt: skip


# Deprecated places of [scoring]'s keys: (table, key there) per key. They
# still work; where two places set a key they must agree.
SCORING_ALIASES: dict[str, tuple[tuple[str, str], ...]] = {
    "half_angle": (("cone", "half_angle"), ("overlay.scoring", "half_angle")),
    "min_range": (("cone", "min_range"), ("overlay.scoring", "min_range")),
    "max_range": (("cone", "max_range"), ("overlay.scoring", "max_range")),
    "win_time": (("cone", "win_time"), ("overlay.scoring", "win_time")),
    "caps": (("cone", "caps"),),
    "source": (("overlay.scoring", "source"),),
    "pair": (("overlay", "pair"),),
}


class ConeConfig(_Table):
    """[cone]: the scoring zone of each aircraft, drawn in 3D as a translucent
    volume in front of its nose (the duel rule: the opponent scores against
    whoever is inside). The zone and the state are [scoring]'s; the rule's
    keys here are deprecated aliases of [scoring]'s."""

    show: bool = True  # draw the cones
    look: str = "rim"  # how it is drawn; the names are those of scene.cone.LOOKS
    state: str = "deepen"  # how scoring shows; green, deepen, fill, lock (scene.cone.STATES)
    win_time: float = Field(1.0, gt=0)  # deprecated: [scoring] win_time
    half_angle: float = Field(10.0, gt=0, lt=60)  # deprecated: [scoring] half_angle
    min_range: float = Field(20.0, gt=0)  # deprecated: [scoring] min_range
    max_range: float = Field(40.0, gt=0)  # deprecated: [scoring] max_range
    caps: Literal["sphere", "flat"] = "sphere"  # deprecated: [scoring] caps

    @field_validator("look")
    @classmethod
    def _look(cls, v: str) -> str:
        from flight_replay.scene.cone import LOOKS

        if v not in LOOKS:
            raise ValueError(f"unknown cone look {v!r}; choose from {', '.join(LOOKS)}")
        return v

    @field_validator("state")
    @classmethod
    def _state(cls, v: str) -> str:
        from flight_replay.scene.cone import STATES

        if v not in STATES:
            raise ValueError(f"unknown cone state {v!r}; choose from {', '.join(STATES)}")
        return v

    @model_validator(mode="after")
    def _ranges(self):
        both = {"min_range", "max_range"} <= self.model_fields_set
        if both and self.min_range >= self.max_range:
            raise ValueError("min_range must be below max_range")
        return self


class ModelConfig(_Table):
    """[models.NAME]: a mesh file, or the built-in placeholder when ``file`` is left out."""

    file: str | None = None  # mesh (GLB, glTF, OBJ, STL, PLY) relative to this file; none: built-in
    nose: Axis = "+x"  # model axis that points to the nose (with file)
    up: Axis = "+z"  # model axis that points to the top of the aircraft (with file)
    unit: float = Field(1.0, gt=0)  # length of one file unit in metres, e.g. 0.001 (with file)
    origin: tuple[float, float, float] | None = None  # model point at the aircraft position, metres
    scale: float = Field(1.0, ge=0.01, le=1000)  # display scale: drawn this many times life size
    span: float | None = Field(None, gt=0)  # wing span of the placeholder, metres (default 2)

    @model_validator(mode="after")
    def _consistent(self):
        if self.file is None:
            given = [k for k in ("nose", "up", "unit") if k in self.model_fields_set]
            if given:
                raise ValueError(
                    f"{', '.join(given)} describe a model file; this model has no file (it is "
                    'the built-in placeholder): add file = "..." or remove them'
                )
        else:
            if self.span is not None:
                raise ValueError(
                    "span sets the size of the built-in placeholder; a model file has its own "
                    "size: remove span (use unit for the file's length unit, scale to enlarge)"
                )
            if self.nose[1] == self.up[1]:
                raise ValueError(f"nose {self.nose!r} and up {self.up!r} must be different axes")
        return self


class AircraftDefaults(_Table):
    """[aircraft_defaults]: applies to every object unless its [[aircraft]] entry says otherwise."""

    model: str = PLACEHOLDER  # name of a [models.NAME] table
    color: str | None = None  # "#rrggbb" or an ACMI colour name (default: the object's Color)
    trail: float = Field(10.0, ge=0)  # trail length, seconds of flight (0: none)
    trail_width: float = Field(3.0, gt=0, le=50)  # trail width, pixels

    @field_validator("color")
    @classmethod
    def _color(cls, v):
        return _check_color(v)


class AircraftEntry(_Table):
    """[[aircraft]]: one object of the ACMI file; objects not listed use the defaults."""

    object: str  # ACMI id as written in the file, e.g. "101"
    name: str | None = None  # label (default: the file's CallSign, Name or id)
    role: str | None = None  # overlay: text after the callsign (default: the file's Pilot)
    show: bool = True  # false: leave this object out
    model: str | None = None  # name of a [models.NAME] table (default: aircraft_defaults)
    color: str | None = None  # "#rrggbb" or an ACMI colour name (default: aircraft_defaults)
    trail: float | None = Field(None, ge=0)  # trail length, seconds (default: aircraft_defaults)
    trail_width: float | None = Field(None, gt=0, le=50)  # trail width, pixels

    @field_validator("color")
    @classmethod
    def _color(cls, v):
        return _check_color(v)

    @field_validator("object", mode="before")
    @classmethod
    def _object(cls, v):
        return _id_text(v)


class ShotConfig(BaseModel):
    """[[shot]]: a camera from ``from`` until the next shot's ``from``; the
    camera mode's own options go in the same table."""

    model_config = ConfigDict(extra="allow", populate_by_name=True, allow_inf_nan=False)

    start: float = Field(0.0, ge=0, alias="from")  # shot start, s of flight from the file start
    camera: str = "orbit"  # camera mode: `flight-replay scene cameras` lists modes and options
    blend: float = Field(0.0, ge=0)  # seconds of smooth change from the previous shot (0: cut)
    keep: bool = Field(True, alias="blend_keep")  # blend: keep both shots' aircraft in view
    clock: Literal["flight", "video"] = Field(
        "flight",
        alias="blend_clock",
        description="what blend counts: flight seconds (a blend in slow motion lasts longer) or "
        "video seconds (it lasts as long whatever the tempo, and runs on through a hold)",
    )

    _mode: CameraMode = PrivateAttr()

    @field_validator("camera")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in CAMERAS:
            hint = _did_you_mean(v, CAMERAS)
            raise ValueError(
                f"unknown camera {v!r}{hint}; choose from {', '.join(sorted(CAMERAS))}"
            )
        return v

    @model_validator(mode="after")
    def _options(self):
        cls = CAMERAS[self.camera]
        try:
            self._mode = cls.model_validate(self.model_extra or {})
        except ValidationError as err:
            allowed = ["from", "camera", "blend", "blend_keep", "blend_clock", *_keys(cls)]
            lines = [_explain_error(e, allowed) for e in err.errors()]
            raise ValueError(f"camera {self.camera!r}: " + "; ".join(lines)) from None
        return self

    @property
    def mode(self) -> CameraMode:
        return self._mode


class TempoConfig(_Table):
    """[[tempo]]: a stretch of flight played slower (or faster)."""

    start: float = Field(alias="from")  # flight seconds where the rate is reached
    end: float = Field(alias="to")  # flight seconds where it starts to return to normal
    rate: float = Field(gt=0)  # flight seconds per video second relative to [output] speed
    ease: float = Field(
        0.5,
        ge=0,
        description="flight seconds over which the rate changes before from and after to "
        "(smootherstep, no jump in rate)",
    )
    caption: str = ""  # a line the overlay may show while the range plays ([overlay.tempo])

    def as_tempo(self):
        from flight_replay.scene.tempo import Tempo

        return Tempo(self.start, self.end, self.rate, self.ease, self.caption)


class HoldConfig(_Table):
    """[[hold]]: the flight frozen at one moment for some seconds of video."""

    at: float = Field(ge=0)  # flight seconds of the frozen moment
    hold: float = Field(gt=0)  # video seconds it stays frozen
    ease: float = Field(
        0.0,
        ge=0,
        description="video seconds of slowing to the stop before it and of starting again "
        "after it (0: a plain freeze)",
    )
    orbit: float = 0.0  # camera turns this many degrees about the point looked at (+: clockwise)
    push: float = Field(1.0, gt=0, le=4)  # camera distance at the hold's end, share of the shot's
    release: float = Field(1.0, ge=0)  # video seconds a camera move takes to return after it
    caption: str = ""  # a line the overlay shows during the hold (the decisive fact)

    def as_hold(self):
        from flight_replay.scene.tempo import Hold

        return Hold(self.at, self.hold, self.ease, self.orbit, self.push, self.release,
                    self.caption)  # fmt: skip


class SceneConfig(_Table):
    """The whole scene file."""

    input: str | None = None  # ACMI file, relative to the scene file
    output: OutputConfig = Field(default_factory=OutputConfig)  # [output]
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)  # [environment]
    models: dict[str, ModelConfig] = Field(default_factory=dict)  # [models.NAME]
    aircraft_defaults: AircraftDefaults = Field(default_factory=AircraftDefaults)  # the table
    aircraft: list[AircraftEntry] = Field(default_factory=list)  # [[aircraft]]
    shot: list[ShotConfig] = Field(default_factory=list)  # [[shot]] (none: one orbit shot)
    overlay: OverlayConfig | None = None  # [overlay]: the 2D layer (none: no overlay)
    cone: ConeConfig | None = None  # [cone]: the scoring zones in 3D (none: no cones)
    tempo: list[TempoConfig] = Field(default_factory=list)  # [[tempo]]: slow motion (none: off)
    hold: list[HoldConfig] = Field(default_factory=list)  # [[hold]]: freezes (none: no freeze)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)  # [scoring]: the duel's rule
    _scoring_aliases: list[str] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _scoring(self):
        """[scoring] with its deprecated aliases folded in: each key from
        wherever it is set; two places that disagree are an error."""
        tables = {"scoring": self.scoring, "cone": self.cone, "overlay": self.overlay,
                  "overlay.scoring": self.overlay.scoring if self.overlay else None}  # fmt: skip
        values = {}
        problems = []
        for key, aliases in SCORING_ALIASES.items():
            found = [(f"scoring.{key}", getattr(self.scoring, key))] * (
                key in self.scoring.model_fields_set
            )
            for table, name in aliases:
                t = tables[table]
                if t is not None and name in t.model_fields_set:
                    found.append((f"{table}.{name}", getattr(t, name)))
            if len({repr(v) for _, v in found}) > 1:
                said = ", ".join(f"{w} = {_value(v)}" for w, v in found)
                problems.append(
                    f"{said}: the same setting differs; set it once, as scoring.{key} "
                    f"({', '.join(w for w, _ in found if not w.startswith('scoring.'))} "
                    "is a deprecated alias)"
                )
            elif found:
                values[key] = found[0][1]
        if problems:
            raise ValueError("\n".join(problems))
        sc = ScoringConfig(**values)
        if sc.min_range >= sc.max_range:
            raise ValueError(
                f"scoring: max_range ({sc.max_range:g}) must be larger than min_range "
                f"({sc.min_range:g})"
            )
        if self.cone is not None and self.cone.show:
            if sc.half_angle >= 60:
                raise ValueError(
                    f"scoring.half_angle: the cones draw a zone up to 60 degrees, not "
                    f"{sc.half_angle:g}; make it smaller or set [cone] show = false"
                )
            if sc.min_range <= 0:
                raise ValueError(
                    "scoring.min_range: the cones draw a zone that starts beyond 0 m; make it "
                    "larger or set [cone] show = false"
                )
        self.scoring = sc
        self._scoring_aliases = [
            w for key, aliases in SCORING_ALIASES.items() for table, name in aliases
            if tables[table] is not None and name in tables[table].model_fields_set
            for w in [f"{table}.{name}"]
        ]  # fmt: skip
        return self

    @property
    def scoring_aliases(self) -> list[str]:
        """The deprecated places of [scoring]'s keys this file uses."""
        return self._scoring_aliases

    @model_validator(mode="after")
    def _references(self):
        problems = []
        models = {PLACEHOLDER, *self.models}
        uses = [("aircraft_defaults.model", self.aircraft_defaults.model)] + [
            (f"aircraft[{i}].model", a.model) for i, a in enumerate(self.aircraft) if a.model
        ]
        for key, name in uses:
            if name not in models:
                hint = _did_you_mean(name, models)
                problems.append(
                    f"{key}: no [models.{name}] table{hint}; models: {', '.join(sorted(models))}"
                )
        seen: dict[str, int] = {}
        for i, a in enumerate(self.aircraft):
            if a.object in seen:
                problems.append(
                    f"aircraft[{i}].object: {a.object!r} is already aircraft[{seen[a.object]}]"
                )
            seen.setdefault(a.object, i)
        starts = [s.start for s in self.shot]
        for i in range(1, len(starts)):
            if starts[i] <= starts[i - 1]:
                problems.append(
                    f"shot {i + 1} (shot[{i}].from): {starts[i]} must be later than shot {i}'s "
                    f"from ({starts[i - 1]}); shots are listed in time order"
                )
        if self.shot and self.shot[0].blend > 0:
            problems.append(
                "shot 1 (shot[0].blend): the first shot has nothing to blend from; remove it"
            )
        if self.tempo or self.hold:
            from flight_replay.scene.tempo import TimeMap

            for i, tp in enumerate(self.tempo):
                if tp.end <= tp.start:
                    problems.append(
                        f"tempo[{i}].to: {tp.end:g} must be later than from ({tp.start:g})"
                    )
            if not problems:
                try:
                    TimeMap([tp.as_tempo() for tp in self.tempo], [h.as_hold() for h in self.hold],
                            self.output.speed)  # fmt: skip
                except ValueError as e:
                    problems += [f"tempo and holds: {line}" for line in str(e).splitlines()]
        if problems:
            raise ValueError("\n".join(problems))
        return self

    def model_config_for(self, name: str) -> ModelConfig:
        return self.models.get(name) or ModelConfig()


# --- errors --------------------------------------------------------------------


def _did_you_mean(word: str, choices) -> str:
    close = difflib.get_close_matches(str(word), [str(c) for c in choices], n=1, cutoff=0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""


def _keys(cls: type[BaseModel]) -> list[str]:
    return [f.alias or name for name, f in cls.model_fields.items()]


def _path(loc) -> str:
    out = ""
    for p in loc:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out


def _explain_error(e: dict, allowed: list[str] | None) -> str:
    """One pydantic error as 'key: what to change'."""
    path = _path(e["loc"])
    kind = e["type"]
    if kind == "extra_forbidden":
        name = str(e["loc"][-1])
        msg = f"unknown key{_did_you_mean(name, allowed or [])}"
        if allowed:
            msg += f"; allowed here: {', '.join(allowed)}"
    elif kind == "missing":
        msg = "required, but missing"
    else:
        msg = e["msg"].removeprefix("Value error, ")
        given = e.get("input")
        if not isinstance(given, dict | list) and kind != "value_error":
            msg += f" (got {given!r})"
    return f"{_numbered(path)}: {msg}" if path else msg


def _numbered(path: str) -> str:
    """A shot's key path with the shot's number first, as every message counts
    shots: ``shot[2].range`` -> ``shot 3 (shot[2].range)``."""
    m = re.fullmatch(r"shot\[(\d+)\].*", path)
    return f"shot {int(m.group(1)) + 1} ({path})" if m else path


def _model_at(loc, root: type[BaseModel] | None = None) -> type[BaseModel] | None:
    """The model class whose keys are allowed at ``loc`` in a scene file
    (``root``: the whole file's model, default a duel scene's)."""
    cls: Any = root or SceneConfig
    for part in loc:
        if isinstance(part, int):
            continue
        if isinstance(cls, tuple):  # inside a dict: the part is the key
            cls = cls[1]
            continue
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            return None
        found = next((f for n, f in cls.model_fields.items() if part in (n, f.alias)), None)
        if found is None:
            return None
        cls = _inner(found.annotation)
    return cls if isinstance(cls, type) and issubclass(cls, BaseModel) else None


def _inner(annotation):
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (list, tuple):
        return _inner(args[0])
    if origin is dict:
        return ("dict", _inner(args[1]))
    if origin in (typing.Union, types.UnionType):
        for a in args:
            if a is not type(None):
                return _inner(a)
    return annotation


def _explain(where: str, err: ValidationError, root: type[BaseModel] | None = None) -> str:
    lines = [f"{where}: invalid scene"]
    for e in err.errors():
        if e["type"] == "value_error" and "\n" in e["msg"]:
            lines += [f"  {m}" for m in e["msg"].removeprefix("Value error, ").splitlines()]
            continue
        parent = _model_at(e["loc"][:-1], root) if e["type"] == "extra_forbidden" else None
        lines.append("  " + _explain_error(e, _keys(parent) if parent else None))
    return "\n".join(lines)


# --- loading -------------------------------------------------------------------


def read_scene_data(path: str | Path | None) -> dict[str, Any]:
    """The scene file as a dict (empty without a file). Relative paths in it
    are made absolute here, so the file's place stops mattering."""
    if path is None:
        return {}
    path = Path(path)
    try:
        text = path.read_text()
    except FileNotFoundError:
        raise SceneError(f"scene file not found: {path}") from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise SceneError(f"{path}: not valid TOML: {e}") from None
    base = path.resolve().parent
    if isinstance(data.get("input"), str):
        data["input"] = str(base / data["input"])
    for m in (data.get("models") or {}).values():
        if isinstance(m, dict) and isinstance(m.get("file"), str):
            m["file"] = str(base / m["file"])
    return data


@dataclass
class Overrides:
    """Command-line options over the scene file; None = not given."""

    input: Path | None = None
    size: str | None = None
    fps: float | None = None
    speed: float | None = None
    start: float | None = None
    end: float | None = None
    palette: str | None = None
    ground: float | None = None
    model: Path | None = None
    nose: str | None = None
    up: str | None = None
    span: float | None = None
    scale: float | None = None
    trail: float | None = None
    camera: str | None = None
    no_overlay: bool = False
    # Camera options by their scene-file key: target, range, bearing, ...
    shot: dict[str, Any] = field(default_factory=dict)


# Scene file keys a command-line option replaces: (key, Overrides field, option).
FLAG_KEYS = (
    ("output.size", "size", "--size"), ("output.fps", "fps", "--fps"),
    ("output.speed", "speed", "--speed"), ("output.from", "start", "--from"),
    ("output.to", "end", "--to"), ("environment.palette", "palette", "--background"),
    ("environment.ground", "ground", "--ground"),
)  # fmt: skip


def name_flags(message: str, o: Overrides) -> str:
    """``message`` with the scene file keys whose value came from a command-line
    option named by that option (``output.from`` -> ``--from``)."""
    for key, attr, flag in FLAG_KEYS:
        if getattr(o, attr) is not None:
            message = re.sub(rf"(?m)(^|\s){re.escape(key)}(?=[:\s])", rf"\g<1>{flag}", message)
    return message


def apply_overrides(data: dict[str, Any], o: Overrides) -> dict[str, Any]:
    """Put the command-line options over the scene file's data (a new dict).

    - The ACMI file, [output] and [environment] keys: replaced.
    - --model (with --nose, --up): every aircraft uses that mesh.
    - --scale: the display scale of every model; --span: the span of every
      placeholder model.
    - --trail: every aircraft's trail.
    - --camera: the file's shots are replaced by one shot of that mode.
    - Camera options (--target, --range, --bearing, --elevation, --fov,
      --turn-rate): set in every shot whose camera mode has that option.
    - --no-overlay: the [overlay] table is dropped.
    """
    import copy

    d = copy.deepcopy(data)
    if o.input is not None:
        d["input"] = str(Path(o.input).resolve())
    out = d.setdefault("output", {})
    for key, v in (("size", o.size), ("fps", o.fps), ("speed", o.speed), ("from", o.start),
                   ("to", o.end)):  # fmt: skip
        if v is not None:
            out[key] = v
    env = d.setdefault("environment", {})
    if o.palette is not None:
        env["palette"] = o.palette
    if o.ground is not None:
        env["ground"] = o.ground
    models = d.setdefault("models", {})
    if not isinstance(models, dict):
        return d  # reported when the data is checked
    models.setdefault(PLACEHOLDER, {})
    if o.model is not None:
        entry = {"file": str(Path(o.model).resolve())}
        entry.update({k: v for k, v in (("nose", o.nose), ("up", o.up)) if v is not None})
        models[COMMAND_LINE_MODEL] = entry
        d.setdefault("aircraft_defaults", {})["model"] = COMMAND_LINE_MODEL
        for a in d.get("aircraft") or []:
            if isinstance(a, dict):
                a.pop("model", None)
    elif o.nose is not None or o.up is not None:
        raise SceneError(
            "--nose and --up describe the --model file: give --model too, or set nose and up "
            "in the scene file's [models.NAME] table"
        )
    for m in models.values():
        if not isinstance(m, dict):
            continue
        if o.scale is not None:
            m["scale"] = o.scale
        if o.span is not None and "file" not in m:
            m["span"] = o.span
    if o.trail is not None:
        d.setdefault("aircraft_defaults", {})["trail"] = o.trail
        for a in d.get("aircraft") or []:
            if isinstance(a, dict):
                a.pop("trail", None)
    if o.no_overlay and isinstance(d.get("overlay"), dict):
        d["overlay"]["show"] = False  # not drawn; its deprecated [scoring] keys still count
    if o.camera is not None:
        d["shot"] = [{"camera": o.camera}]
    if o.shot:
        shots = d.get("shot") or [{"camera": "orbit"}]
        d["shot"] = shots
        for key, v in o.shot.items():
            used = False
            for s in shots:
                cls = CAMERAS.get(s.get("camera", "orbit")) if isinstance(s, dict) else None
                if cls is not None and key in _keys(cls):
                    s[key] = v
                    used = True
            if not used:
                modes = ", ".join(sorted({str(s.get("camera", "orbit")) for s in shots}))
                have = sorted(n for n, c in CAMERAS.items() if key in _keys(c))
                raise SceneError(
                    f"--{key.replace('_', '-')}: no shot's camera has the option {key} "
                    f"(the shots use {modes}; cameras that have it: {', '.join(have)})"
                )
    return d


def parse_scene(data: dict[str, Any], where: str = "scene") -> SceneConfig:
    try:
        return SceneConfig.model_validate(data)
    except ValidationError as e:
        raise SceneError(_explain(where, e)) from None


# --- the scene checked against its file ------------------------------------------


@dataclass(frozen=True)
class AircraftPlan:
    object: AcmiObject
    name: str
    color: str
    model: str
    trail: float
    trail_width: float
    role: str = ""

    @property
    def key(self) -> str:
        return self.object.id_text


@dataclass
class Scene:
    """A scene file checked against its ACMI file: what will be rendered."""

    config: SceneConfig
    file: AcmiFile
    origin: tuple[float, float, float]  # lat, lon (deg), ground (m AMSL)
    aircraft: list[AircraftPlan]
    hidden: list[AcmiObject]
    shots: list[Shot]
    start: float
    end: float
    path: Path | None = None  # the scene file (None: options only)
    _scoring: ScoringTimeline | None = field(default=None, repr=False, compare=False)

    @property
    def size(self) -> tuple[int, int]:
        return self.config.output.frame_size

    @property
    def fps(self) -> float:
        return self.config.output.fps

    @property
    def speed(self) -> float:
        return self.config.output.speed

    @property
    def palette(self) -> str:
        return self.config.environment.palette

    @property
    def tempo(self) -> TimeMap:
        """The clip's time map: slow motion and holds (``scene/tempo.py``)."""
        from flight_replay.scene.tempo import TimeMap

        c = self.config
        return TimeMap([tp.as_tempo() for tp in c.tempo], [h.as_hold() for h in c.hold],
                       self.speed)  # fmt: skip

    @property
    def frames(self) -> int:
        return len(self.frame_times())

    @property
    def video_s(self) -> float:
        """Length of the clip's video, seconds (holds and slow motion included)."""
        return self.tempo.video_length(self.start, self.end)

    def frame_times(self) -> np.ndarray:
        """The clip's frames by pace (``scene/tempo.py``); without tempo or
        holds the flight times ``start + k * speed / fps``."""
        return self.tempo.frame_paces(self.start, self.end, self.fps)

    def director(self) -> Director:
        return Director(self.shots, self.tempo)

    def scoring(self, pair: tuple[str, str] | None = None) -> ScoringTimeline:
        """The scene's one scoring timeline ([scoring]): what the overlay, the
        cones and `scene events` show. Made once; ``pair`` (ACMI ids) asks for
        another pair than [scoring]'s, not kept."""
        from flight_replay.scene.frames import flight_poses
        from flight_replay.scene.scoring import scene_timeline

        if pair is None and self._scoring is not None:
            return self._scoring
        sc = self.config.scoring
        how = self.config.output.interpolation
        flights = [a.object.flight for a in self.aircraft]
        try:
            timeline = scene_timeline(
                [a.key for a in self.aircraft], flights,
                [lambda times, fl=fl: flight_poses(fl, times, self.origin, how) for fl in flights],
                self.file.duration, pair or sc.pair, sc.rule(), sc.source,
            )  # fmt: skip
        except ValueError as e:
            raise SceneError(str(e)) from None
        if pair is None:
            self._scoring = timeline
        return timeline

    def shot_end(self, i: int) -> float:
        """Where shot ``i`` ends: the next shot's start, the last at the clip's end."""
        return self.shots[i + 1].start if i + 1 < len(self.shots) else self.end

    def tracks(self, models: dict[str, Model] | None = None) -> Tracks:
        """The aircraft as the cameras see them (no GPU): the same poses and
        drawn sizes as the renderer's, for checking shots and blends."""
        from flight_replay.scene.camera import Subject, Tracks
        from flight_replay.scene.frames import flight_poses

        models = models or self.load_models()
        how = self.config.output.interpolation
        subjects = []
        for a in self.aircraft:
            fl = a.object.flight
            t = fl["lat"].t
            radius = models[a.model].radius * self.config.model_config_for(a.model).scale
            subjects.append(
                Subject(
                    a.key, lambda times, fl=fl: flight_poses(fl, times, self.origin, how), radius,
                    (float(t[0]), float(t[-1])),
                )
            )  # fmt: skip
        w, h = self.size
        return Tracks(subjects, w / h)

    def load_models(self) -> dict[str, Model]:
        """The models the shown aircraft use, loaded (needs trimesh)."""
        from flight_replay.scene.model import load_model, placeholder_model

        out = {}
        for name in sorted({a.model for a in self.aircraft}):
            m = self.config.model_config_for(name)
            try:
                if m.file is None:
                    out[name] = placeholder_model(m.span or PLACEHOLDER_SPAN_M, m.origin)
                else:
                    out[name] = load_model(m.file, m.nose, m.up, m.unit, m.origin)
            except Exception as e:  # trimesh raises many kinds
                raise SceneError(f"models.{name}.file: cannot load {m.file}: {e}") from None
        return out

    def build_aircraft(self, models: dict[str, Model] | None = None) -> list[Aircraft]:
        from flight_replay.scene.renderer import Aircraft

        models = models or self.load_models()
        return [
            Aircraft(
                a.object.flight, models[a.model], name=a.name, color=a.color,
                scale=self.config.model_config_for(a.model).scale, trail_s=a.trail,
                trail_width=a.trail_width, key=a.key,
                interpolation=self.config.output.interpolation,
            )
            for a in self.aircraft
        ]  # fmt: skip

    @property
    def overlay_config(self) -> OverlayConfig | None:
        ov = self.config.overlay
        return ov if ov is not None and ov.show else None

    def renderer(self, supersample: float = 2.0) -> SceneRenderer:
        """The 3D renderer. With an overlay that draws its own 2D trails, the
        renderer's 3D trails are left out."""
        from flight_replay.scene.renderer import SceneRenderer

        aircraft = self.build_aircraft()
        ov = self.overlay_config
        if ov is not None and ov.trail.style != "3d":
            for ac in aircraft:
                ac.trail_s = 0.0
        env = self.config.environment
        renderer = SceneRenderer(
            aircraft, self.origin, self.size, self.palette, self.director(),
            supersample=supersample,
            sun_azimuth=env.sun_azimuth, sun_elevation=env.sun_elevation,
            shadow_strength=env.shadow, shadow_softness=env.shadow_softness,
            ground=env.ground_style, grid=env.grid.grid(),
        )  # fmt: skip
        cone = self.config.cone
        if cone is not None and cone.show:
            from flight_replay.scene.cone import ConeGeometry, attach_cones

            scoring = self.scoring()
            attach_cones(renderer, cone.look, ConeGeometry.from_rule(scoring.rule),
                         state=cone.state, scoring=scoring)  # fmt: skip
        return renderer

    def projector(self) -> Projector:
        """The aircraft as the renderer's camera sees them, without a GPU:
        the same aircraft, tracks and shots as ``renderer`` builds."""
        from flight_replay.scene.camera import Tracks
        from flight_replay.scene.screen import Projector, camera_view

        aircraft = self.build_aircraft()
        tracks = Tracks([ac.subject(self.origin, str(i)) for i, ac in enumerate(aircraft)],
                        self.size[0] / self.size[1])  # fmt: skip
        director = self.director()
        return Projector(aircraft, self.origin, self.size,
                         lambda p: camera_view(director, p, tracks, self.size),
                         tracks.keys)  # fmt: skip

    def overlay(self, renderer: SceneRenderer | None) -> Overlay | None:
        """The 2D layer for this scene and renderer, or None without [overlay].
        Without a renderer it can plan (not draw a frame's trails' coverage)."""
        from flight_replay.scene.overlay import Member, Overlay

        ov = self.overlay_config
        if ov is None:
            return None
        projector = self.projector() if renderer is None else renderer.projector
        members = [
            Member(a.key, a.name, a.role, a.color, a.trail, a.object.name or "")
            for a in self.aircraft
        ]
        flights = [a.object.flight for a in self.aircraft]
        cuts = [s.start for s in self.shots[1:] if s.blend <= 0]
        try:
            return Overlay(ov, members, projector, flights, self.file.duration, cuts,
                           self.tempo, self.scoring())  # fmt: skip
        except ValueError as e:
            raise SceneError(str(e)) from None

    def describe_shot(self, i: int) -> str:
        shot = self.shots[i]
        mode = shot.camera
        opts = mode.model_dump(by_alias=True, include=mode.model_fields_set)
        text = ", ".join(f"{k} {_value(v)}" for k, v in opts.items()) or "defaults"
        blend = f", blend {shot.blend:g} s" if shot.blend > 0 else ""
        if shot.blend > 0 and shot.clock == "video":
            blend += " of video"
        if shot.blend > 0 and not shot.keep:
            blend += " (blend_keep off)"
        return (
            f"{i + 1}  {shot.start:6.2f} - {self.shot_end(i):6.2f} s  {mode.name:<6} {text}{blend}"
        )

    def summary(self) -> str:
        """What will be rendered, for an agent to check before rendering."""
        from flight_replay.scene.frames import geodetic_to_ned

        f = self.file
        w, h = self.size
        lines = [
            f"input     {f.path}: {f.duration:.2f} s, {len(f.objects)} objects",
            f"origin    lat {self.origin[0]:.6f}, lon {self.origin[1]:.6f}, "
            f"ground {self.origin[2]:.1f} m above sea level",
            f"output    {w}x{h}, {self.fps:g} fps, speed {self.speed:g}: flight "
            f"{self.start:.2f} to {self.end:.2f} s -> {self.frames} frames, "
            f"{self.video_s:.2f} s of video"
            + (
                f" ({(self.end - self.start) / self.speed:.2f} s without tempo and holds)"
                if not self.tempo.identity
                else ""
            ),
            f"motion    {self.config.output.interpolation} between samples ("
            + ", ".join(_rates(a.object.flight) for a in self.aircraft)
            + ")",
            f"palette   {self.palette}",
            "aircraft  (id, name, colour, model, trail; first position north/east/height, m)",
        ]
        for a in self.aircraft:
            m = self.config.model_config_for(a.model)
            what = (
                Path(m.file).name if m.file else f"placeholder {m.span or PLACEHOLDER_SPAN_M:g} m"
            )
            fl = a.object.flight
            t0 = float(fl["lat"].t[0])
            s = fl.sample_many(np.array([t0]), ("lat", "lon", "alt.amsl"))
            ned = geodetic_to_ned(s["lat"], s["lon"], s["alt.amsl"], self.origin)[0]
            lines.append(
                f"  {a.key:<6} {a.name:<12} {a.color}  {a.model} ({what}, scale {m.scale:g})  "
                f"trail {a.trail:g} s  at {t0:.1f} s: {ned[0]:.0f} / {ned[1]:.0f} / "
                f"{-ned[2]:.0f}"
            )
        if self.hidden:
            lines.append("  hidden: " + ", ".join(f"{o.id_text} ({o.label})" for o in self.hidden))
        ov = self.overlay_config
        if ov is not None:
            from flight_replay.scene.overlay.measure import sources

            lines.append("readouts  (where each aircraft's shown quantities come from)")
            for a in self.aircraft:
                try:
                    src = sources(a.object.flight, ov.label.speed)
                except ValueError as e:
                    raise SceneError(f"overlay.label.{e}") from None
                text = "; ".join(f"{k}: {v}" for k, v in src.items())
                lines.append(f"  {a.key:<6} {text}")
        sc = self.scoring()
        r = sc.rule
        duel = (f"{self.aircraft[sc.pair[0]].key} vs {self.aircraft[sc.pair[1]].key}, scoring "
                f"from {sc.source}" if sc.pair else "no pair")  # fmt: skip
        lines.append(
            f"scoring   zone {r.half_angle_deg:g} deg off the nose, {r.min_range_m:g} to "
            f"{r.max_range_m:g} m ({r.caps} caps), win at {r.win_s:g} s on target; {duel}"
        )
        if self.config.scoring_aliases:
            lines.append(
                "  deprecated keys: " + ", ".join(self.config.scoring_aliases)
                + "; set them in [scoring]"
            )  # fmt: skip
        lines += self.tempo.describe(self.start, self.end)
        lines.append("shots     (number, from - to, camera, options set in the file)")
        lines += [f"  {self.describe_shot(i)}" for i in range(len(self.shots))]
        return "\n".join(lines)


def _rates(flight) -> str:
    """Sample rate of an aircraft's position, as text."""
    if not flight.has("lat"):
        return "no position"
    t = flight["lat"].t
    if len(t) < 2:
        return "1 sample"
    return f"{1.0 / float(np.median(np.diff(t))):.3g} Hz"


def _value(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list | tuple):
        return ",".join(_value(x) for x in v)
    return str(v)


def resolve(config: SceneConfig, file: AcmiFile | None = None) -> Scene:
    """Check the scene against its ACMI file (read from ``config.input``
    unless given) and work out what will be rendered."""
    from flight_replay.source.acmi import load_acmi

    if file is None:
        if config.input is None:
            raise SceneError(
                'no ACMI file: give it on the command line, or set input = "FILE.acmi" '
                "in the scene file"
            )
        file = load_acmi(config.input)
    problems: list[str] = []
    dur = file.duration
    flying = [o for o in file.objects.values() if o.flight.has("lat")]
    entries: dict[int, tuple[int, AircraftEntry]] = {}
    for i, e in enumerate(config.aircraft):
        try:
            o = file.object(e.object)
        except KeyError as err:
            problems.append(f"aircraft[{i}].object: {err.args[0]}")
            continue
        if not o.flight.has("lat"):
            problems.append(f"aircraft[{i}].object: {e.object!r} has no position in {file.path}")
        entries[o.id] = (i, e)
    d = config.aircraft_defaults
    shown, hidden = [], []
    for o in flying:
        e = entries.get(o.id, (None, None))[1]
        if e is not None and not e.show:
            hidden.append(o)
            continue
        color = (e and e.color) or d.color
        if color is None:
            color = SCENE_COLORS.get((o.color or "").lower(), SCENE_COLORS["grey"])
        shown.append(
            AircraftPlan(
                o,
                (e and e.name) or o.label,
                color,
                (e and e.model) or d.model,
                d.trail if e is None or e.trail is None else e.trail,
                d.trail_width if e is None or e.trail_width is None else e.trail_width,
                (e and e.role) if (e and e.role is not None) else (o.pilot or ""),
            )
        )
    if not shown:
        problems.append(
            f"no aircraft to show: {file.path} has no object with a position"
            if not flying
            else "no aircraft to show: every object has show = false"
        )
    for name in sorted({a.model for a in shown}):
        m = config.model_config_for(name)
        if m.file is not None and not Path(m.file).is_file():
            problems.append(f"models.{name}.file: file not found: {m.file}")
    out = config.output
    start, end = out.start, dur if out.end is None else out.end
    if not start < dur:
        problems.append(f"output.from: {start:g} s is not before the end of the file ({dur:.2f} s)")
    if end > dur + 1e-9:
        problems.append(f"output.to: {end:g} s is after the end of the file ({dur:.2f} s)")
    shown_keys = [a.key for a in shown]
    hidden_keys = {o.id_text for o in hidden}
    shots = [Shot(s.start, s.mode, s.blend, s.keep, s.clock) for s in config.shot] or [
        Shot(0.0, Orbit())
    ]
    for i, tp in enumerate(config.tempo):
        if tp.start >= dur or tp.end <= 0:
            problems.append(
                f"tempo[{i}]: {tp.start:g} - {tp.end:g} s is outside the file (0 to {dur:.2f} s)"
            )
    for i, h in enumerate(config.hold):
        if h.at > dur + 1e-9:
            problems.append(f"hold[{i}].at: {h.at:g} s is after the end of the file ({dur:.2f} s)")
    from flight_replay.scene.tempo import TimeMap

    try:  # (a wrong tempo or hold table is reported by the config itself)
        tm = TimeMap([tp.as_tempo() for tp in config.tempo], [h.as_hold() for h in config.hold],
                     out.speed)  # fmt: skip
    except ValueError:
        tm = TimeMap(speed=out.speed)
    for i, s in enumerate(shots):
        until = shots[i + 1].start if i + 1 < len(shots) else dur
        video_s = (tm.pace(until, "left") - tm.pace(s.start, "left")) / tm.speed
        if s.start >= dur:
            problems.append(
                f"shot {i + 1} (shot[{i}].from): {s.start:g} s is not before the end of the "
                f"file ({dur:.2f} s)"
            )
        elif until <= dur and s.blend > until - s.start + 1e-9 and s.clock == "flight":
            # (a shot whose start or end is wrong is reported above or below)
            problems.append(
                f"shot {i + 1} (shot[{i}].blend): {s.blend:g} s is longer than the shot "
                f"({until - s.start:.2f} s); make it shorter or the shot longer"
            )
        elif until <= dur and s.clock == "video" and s.blend > video_s + 1e-9:
            # the next shot would blend from this one's own view, not from where
            # the camera is in mid-blend: the picture would jump
            problems.append(
                f"shot {i + 1} (shot[{i}].blend): {s.blend:g} s of video is longer than the "
                f"shot ({video_s:.2f} s of video with its slow motion and holds); make it "
                "shorter or the shot longer"
            )
        for key in s.camera.aircraft_keys():
            if key in shown_keys:
                continue
            if key in hidden_keys:
                problems.append(
                    f"shot {i + 1} ({s.camera.name}; shot[{i}]): aircraft {key!r} has show = false"
                )
            else:
                hint = _did_you_mean(key, shown_keys)
                problems.append(
                    f"shot {i + 1} ({s.camera.name}; shot[{i}]): no aircraft {key!r}{hint}; "
                    f"aircraft: {', '.join(shown_keys)}"
                )
    pair = config.scoring.pair
    if pair is not None:
        where = "scoring.pair"
        ov = config.overlay
        if ov is not None and "pair" in ov.model_fields_set:
            where = "overlay.pair"
        for k in pair:
            if k not in shown_keys:
                hint = _did_you_mean(k, shown_keys)
                problems.append(
                    f"{where}: no aircraft {k!r}{hint}; aircraft: {', '.join(shown_keys)}"
                )
    if problems:
        raise SceneError("scene does not fit its file " + str(file.path) + ":\n  "
                         + "\n  ".join(problems))  # fmt: skip
    origin = file.origin()
    ground = origin.alt if config.environment.ground is None else config.environment.ground
    return Scene(config, file, (origin.lat, origin.lon, ground), shown, hidden, shots, start, end)


def load_scene(
    path: str | Path | None, overrides: Overrides | None = None, file: AcmiFile | None = None
) -> Scene:
    """Read, check and resolve a scene file with command-line options over it."""
    o = overrides or Overrides()
    data = apply_overrides(read_scene_data(path), o)
    try:
        config = parse_scene(data, str(path) if path else "command line")
        scene = resolve(config, file)
    except SceneError as e:
        raise SceneError(name_flags(str(e), o)) from None
    scene.path = Path(path) if path else None
    return scene

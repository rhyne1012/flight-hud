"""The fleet tables of a scene file, and the fleet scene they describe.

A scene file with a ``[tracks]`` table is a fleet scene: many flights from a
track file in local metres (docs/TRACKS.md) instead of an ACMI file. It
shares ``[output]``, ``[environment]``, ``[models.NAME]`` and ``[[shot]]``
with the duel scene and adds:

- ``[tracks]``: the file, how its names map and how flights are placed;
- ``[fleet]``: model, colour, visibility and trails of the flights;
- ``[annotations]``: title, clock, legend, counters, labels (2D);
- ``[[reference]]``: paths a camera can follow that are not drawn;
- ``[[panel]]`` and ``[comparison]``: the same time in panels side by side.

``flight-replay scene fleet`` lists every option with its help; the annotated
example is in docs/SCENE.md ("Fleet").
"""

from __future__ import annotations

import copy
import itertools
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from flight_replay.scene.config import (
    PLACEHOLDER,
    PLACEHOLDER_SPAN_M,
    EnvironmentConfig,
    ModelConfig,
    OutputConfig,
    SceneError,
    ShotConfig,
    _check_color,
    _explain,
)
from flight_replay.scene.fleet.style import COLORMAPS, PALETTES

_COLOR = r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$"
REFERENCE_HEIGHT = 1080.0


def panel_rects(width: int, height: int, count: int, gap: float) -> list[tuple[int, int, int, int]]:
    """Pixel rectangles (x0, y0, x1, y1) of ``count`` panels in a row."""
    g = round(gap)
    inner = width - g * (count - 1)
    edges = [round(inner * k / count) for k in range(count + 1)]
    return [(edges[k] + g * k, 0, edges[k + 1] + g * k, height) for k in range(count)]


class _Table(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --- [tracks] ------------------------------------------------------------------------


class LayoutOptions(_Table):
    """[tracks.layout]: flights side by side instead of where the file puts them."""

    mode: Literal["none", "grid", "lanes"] = Field(
        "none",
        description=(
            "none: as in the file; grid: rows of `columns` across the flight direction "
            "(north); lanes: one column per value of `lane_by`, west to east"
        ),
    )
    columns: int = Field(10, ge=1, le=1000)  # grid: flights per row
    spacing: tuple[float, float] = Field(
        (7.0, 4.5), description="metres between rows (along north) and between columns (east)"
    )
    order: str = Field(
        "file", description="place order: file, shuffle (with seed) or a metadata field to sort by"
    )
    seed: int = 0  # shuffle: random seed
    lane_by: str | None = None  # lanes: metadata field whose values are the lanes
    lanes: list[str | float] | None = None  # lanes: their order west to east (default: sorted)
    frame_speed: str | None = Field(
        None,
        description=(
            "metadata field with each flight's own speed, m/s: each flight is shown in a frame "
            "moving north at it, plus the median of all, so the places hold and each flight "
            "shows only its deviation from its own speed"
        ),
    )


class TracksConfig(_Table):
    """[tracks]: the track file (docs/TRACKS.md)."""

    file: str  # NPZ, CSV, or a folder of them, relative to the scene file
    columns: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "canonical name = the file's name, for names that differ: time, flight, north, east, "
            "down, up, x, y, z, q, qw, qx, qy, qz, roll, pitch, yaw"
        ),
    )
    axes: Literal["ned", "enu", "nwu"] = Field(
        "ned",
        description=(
            "what x, y, z mean: ned (north, east, down), enu (east, north, up), nwu (north, west, "
            "up); north/east/down/up columns need none"
        ),
    )
    angles: Literal["rad", "deg"] = "rad"  # unit of roll, pitch and yaw
    meta: list[str] = Field(
        default_factory=list,
        description="numeric CSV columns that are per-flight metadata (text columns always are)",
    )
    origin: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="file point (north, east, up m) put at the scene's origin; up 0 = the ground",
    )
    layout: LayoutOptions = Field(default_factory=LayoutOptions)  # [tracks.layout]


class ReferenceEntry(_Table):
    """[[reference]]: a path a camera can follow (target, aircraft) that is not drawn."""

    key: str  # name the shots use
    flight: str | None = None  # a flight of the file to follow; it is then not drawn
    start: tuple[float, float, float] | None = None  # straight path: start north, east, up (m)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # straight path: north, east, up m/s

    @model_validator(mode="after")
    def _one(self):
        if (self.flight is None) == (self.start is None):
            raise ValueError("give flight (a flight of the file) or start (a straight path)")
        return self


# --- [fleet] ------------------------------------------------------------------------


class ColorOptions(_Table):
    """[fleet.color]: what the colour of an aircraft and its trail shows."""

    by: Literal["group", "channel", "field", "flight", "fixed"] = Field(
        "group",
        description=(
            "group: a palette colour per value of `group`; channel: a channel through the colour "
            "map; field: a numeric metadata field through it; flight: a palette colour each; "
            "fixed: one colour"
        ),
    )
    group: str = "group"  # metadata field that names a flight's group
    palette: str | list[str] = Field(
        "okabe-ito", description="group colours: " + ", ".join(PALETTES) + " or a list of colours"
    )
    colors: dict[str, str] = Field(
        default_factory=dict, description="colour of named groups, over the palette"
    )
    channel: str | None = None  # by channel: the channel; by field: the metadata field
    colormap: str | list[str] = Field(
        "trim", description="colour map: " + ", ".join(COLORMAPS) + " or a list of colours"
    )
    range: tuple[float, float] | None = Field(
        None,
        description="values at the two ends of the colour map (default: 2nd-98th percentile, "
        "taken over all panels that colour the same channel the same way)",
    )
    over: Literal["time", "peak", "final", "mean"] = Field(
        "time",
        description=(
            "by channel: time (the colour follows the value), or one colour per flight from its "
            "peak (largest magnitude), final or mean value"
        ),
    )
    fixed: str = Field("#2f7bd6", description="by fixed: the colour")

    @field_validator("palette", "colormap")
    @classmethod
    def _names(cls, v, info):
        names = PALETTES if info.field_name == "palette" else COLORMAPS
        if isinstance(v, str):
            if v not in names:
                raise ValueError(f"unknown {info.field_name} {v!r}; choose from {', '.join(names)}")
            return v
        if len(v) < (1 if info.field_name == "palette" else 2):
            raise ValueError(f"{info.field_name}: give more colours")
        return [_check_color(c) for c in v]

    @field_validator("colors")
    @classmethod
    def _colors(cls, v):
        return {k: _check_color(c) for k, c in v.items()}

    @field_validator("fixed")
    @classmethod
    def _fixed(cls, v):
        return _check_color(v)

    @model_validator(mode="after")
    def _needs(self):
        if self.by in ("channel", "field") and not self.channel:
            raise ValueError(f'by = "{self.by}" needs channel = "NAME"')
        if self.range is not None and not self.range[0] < self.range[1]:
            raise ValueError("range: the first value must be below the second")
        return self


class ShowOptions(_Table):
    """[fleet.show]: which flights are drawn, and how strongly, over time."""

    groups: list[str] | None = None  # groups drawn (default: all)
    opacity: dict[str, float] = Field(
        default_factory=dict, description="opacity of named groups, 0 to 1 (default 1)"
    )
    highlight: list[str] = Field(
        default_factory=list,
        description="flight ids drawn fully, the others dimmed; they get labels",
    )
    dim: float = Field(0.25, ge=0, le=1)  # with a highlight: opacity of the other flights
    after_end: Literal["hold", "fade", "hide"] = Field(
        "fade", description="when a flight's data ends: stay, fade out over `fade` or vanish"
    )
    lost: str | None = Field(
        None, description="channel that marks a flight lost where it is above 0.5 (e.g. crashed)"
    )
    after_lost: Literal["keep", "fade", "hide"] = Field(
        "keep", description="once lost: keep drawing it, fade it out over `fade`, or hide it"
    )
    fade: float = Field(1.0, ge=0)  # seconds of a fade-out
    below_ground: Literal["hide", "show"] = "hide"  # aircraft below the ground plane
    visible: str | None = None  # channel: drawn only where it is above 0.5

    @field_validator("opacity")
    @classmethod
    def _opacity(cls, v):
        bad = [k for k, a in v.items() if not 0.0 <= a <= 1.0]
        if bad:
            raise ValueError(f"opacity of {', '.join(bad)} must be from 0 to 1")
        return v


class TrailOptions(_Table):
    """[fleet.trail]: the path behind each aircraft, all drawn as one batch."""

    length: float = Field(2.0, ge=0)  # seconds of flight (0: none)
    style: Literal["line", "ribbon"] = Field(
        "line",
        description="line: a line of `width` pixels; ribbon: a flat band along the wings that "
        "shows the bank",
    )
    width: float = Field(2.0, gt=0, le=50)  # line: width, pixels
    ribbon_width: float | None = Field(
        None, gt=0, description="ribbon: width in metres (default: the drawn wing span)"
    )
    color: Literal["current", "history"] = Field(
        "current",
        description="current: the whole trail in the aircraft's colour now; history: each point "
        "in the colour it had then",
    )
    fade: bool = True  # opacity falls to nothing at the oldest end
    opacity: float = Field(0.9, ge=0, le=1)  # at the newest end


class FleetOptions(_Table):
    """[fleet]: the aircraft of a fleet scene."""

    model: str = PLACEHOLDER  # name of a [models.NAME] table, shared by all flights
    triangles: int = Field(
        20000,
        ge=100,
        description="most triangles per aircraft: a bigger model is simplified for the fleet",
    )
    shadows: bool = True  # ground shadows ([environment] shadow sets the strength)
    color: ColorOptions = Field(default_factory=ColorOptions)  # [fleet.color]
    show: ShowOptions = Field(default_factory=ShowOptions)  # [fleet.show]
    trail: TrailOptions = Field(default_factory=TrailOptions)  # [fleet.trail]


# --- [annotations] -----------------------------------------------------------------


class TitleOptions(_Table):
    """[annotations.title]: title, subtitle and lines of explanation, top left."""

    text: str = ""  # first line
    subtitle: str = ""  # second line, smaller
    lines: list[str] = Field(default_factory=list)  # further lines, smaller still
    style: Literal["shadow", "plate"] = Field(
        "shadow", description="shadow: no plate, soft dark shadow (as the duel); plate: dark plate"
    )
    font: str = "BarlowSemiCondensed-Medium.ttf"  # face of the shadow style
    cap: float = Field(30.0, gt=4, le=200)  # cap height of the first line, px at 1080 lines
    subtitle_cap: float = Field(20.0, gt=4, le=200)  # second line, px at 1080 lines
    line_cap: float = Field(15.0, gt=4, le=200)  # further lines, px at 1080 lines


class ClockOptions(_Table):
    """[annotations.clock]: the time, top right."""

    show: bool = True  # draw the clock
    style: Literal["shadow", "plate"] = "shadow"  # as the title
    decimals: int = Field(1, ge=0, le=2)  # digits after the seconds' point
    time: Literal["scene", "file"] = Field(
        "scene",
        description="scene: seconds from the file's first sample; file: the file's own time "
        "(negative before its zero)",
    )
    cap: float = Field(30.0, gt=4, le=200)  # cap height, px at 1080 lines


class LegendOptions(_Table):
    """[annotations.legend]: what the colours mean, on a dark plate (one per
    panel when the panels' colours mean different things)."""

    show: bool = True  # draw the legend
    title: str = ""  # its heading (default: the colour's channel or nothing)
    position: Literal["bottom-left", "bottom-right", "top-right"] = Field(
        "bottom-left", description="corner of the frame (top-right: below the counters)"
    )
    names: dict[str, str] = Field(
        default_factory=dict, description="text shown for a group (default: its value)"
    )
    low: str = ""  # a colour scale's low end: a word after its value, e.g. "near trim"
    high: str = ""  # a colour scale's high end: a word after its value, e.g. "diverging"


class CounterEntry(_Table):
    """[[annotations.counter]]: "n / N" flights meeting a condition, with a bar."""

    label: str  # text before the count, e.g. "near trim"
    channel: str  # channel tested
    below: float | None = None  # counts flights whose value is at or below this
    above: float | None = None  # counts flights whose value is at or above this
    of: Literal["all", "group"] = Field(
        "all",
        description="all: one count out of the flights counted (see `among`); group: one bar "
        "per value of `by`",
    )
    among: Literal["selected", "shown"] = Field(
        "selected",
        description="flights counted: selected (every flight of the groups drawn, also while "
        "it is not on screen: before its data, lost and hidden, below the ground, invisible "
        "by its channel; a lost flight still counts against the total) or shown (only those "
        "drawn at that moment)",
    )
    by: str | None = None  # of = group: metadata field with one bar per value
    names: dict[str, str] = Field(default_factory=dict)  # of = group: text shown for a value
    color: str = Field("#22d65a", description="filled part of the bar")

    @model_validator(mode="after")
    def _one(self):
        if (self.below is None) == (self.above is None):
            raise ValueError("give below or above (one of them)")
        if self.of == "group" and not self.by:
            raise ValueError('of = "group" needs by = "FIELD"')
        self.color = _check_color(self.color)
        return self


class LabelsOptions(_Table):
    """[annotations.labels]: a small plate by each highlighted flight."""

    show: bool = True  # label the flights of [fleet.show] highlight
    text: str = Field("label", description="metadata field shown (falls back to the flight id)")


class AnnotationsConfig(_Table):
    """[annotations]: the 2D layer of a fleet scene."""

    show: bool = True  # draw the annotations
    safe_area: float = Field(
        0.05, ge=0, le=0.2, description="margin kept free at each edge, share of the frame"
    )
    title: TitleOptions = Field(default_factory=TitleOptions)  # [annotations.title]
    clock: ClockOptions = Field(default_factory=ClockOptions)  # [annotations.clock]
    legend: LegendOptions = Field(default_factory=LegendOptions)  # [annotations.legend]
    counter: list[CounterEntry] = Field(default_factory=list)  # [[annotations.counter]]
    labels: LabelsOptions = Field(default_factory=LabelsOptions)  # [annotations.labels]


# --- [[panel]] and [comparison] --------------------------------------------------------


class PanelEntry(_Table):
    """[[panel]]: one panel of a comparison: the same time, other flights or camera."""

    caption: str = ""  # text at the top of the panel
    tracks: dict[str, Any] = Field(
        default_factory=dict, description="keys of [tracks] that differ in this panel"
    )
    fleet: dict[str, Any] = Field(
        default_factory=dict, description="keys of [fleet] that differ (tables merged key by key)"
    )
    annotations: dict[str, Any] = Field(
        default_factory=dict,
        description="keys of [annotations] that differ: counter and labels are drawn per panel "
        "(a counter list here replaces the scene's for this panel)",
    )
    shot: list[dict[str, Any]] | None = None  # own [[shot]] list (default: the scene's)


class ComparisonOptions(_Table):
    """[comparison]: how panels are put side by side."""

    gap: float = Field(6.0, ge=0, le=200)  # between panels, px at 1080 lines
    caption_cap: float = Field(22.0, gt=4, le=200)  # caption cap height, px at 1080 lines
    gap_color: str = Field("#0b0f14", description="colour between panels")

    @field_validator("gap_color")
    @classmethod
    def _gap(cls, v):
        return _check_color(v)


class FleetSceneConfig(_Table):
    """A whole fleet scene file."""

    tracks: TracksConfig  # [tracks]
    output: OutputConfig = Field(default_factory=OutputConfig)  # [output]
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)  # [environment]
    models: dict[str, ModelConfig] = Field(default_factory=dict)  # [models.NAME]
    fleet: FleetOptions = Field(default_factory=FleetOptions)  # [fleet]
    annotations: AnnotationsConfig = Field(default_factory=AnnotationsConfig)  # [annotations]
    reference: list[ReferenceEntry] = Field(default_factory=list)  # [[reference]]
    shot: list[ShotConfig] = Field(default_factory=list)  # [[shot]] (none: one follow shot)
    panel: list[PanelEntry] = Field(default_factory=list)  # [[panel]] (none: one picture)
    comparison: ComparisonOptions = Field(default_factory=ComparisonOptions)  # [comparison]

    @model_validator(mode="after")
    def _model(self):
        if self.fleet.model != PLACEHOLDER and self.fleet.model not in self.models:
            raise ValueError(
                f"fleet.model: no [models.{self.fleet.model}] table; models: "
                f"{', '.join(sorted({PLACEHOLDER, *self.models}))}"
            )
        starts = [s.start for s in self.shot]
        if any(b <= a for a, b in itertools.pairwise(starts)):
            raise ValueError("shot: shots are listed in time order, each later than the last")
        return self

    def model_config_for(self, name: str) -> ModelConfig:
        return self.models.get(name) or ModelConfig()


def is_fleet(data: dict[str, Any]) -> bool:
    """Whether scene-file data describes a fleet scene."""
    return isinstance(data.get("tracks"), dict)


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def panel_data(data: dict[str, Any], i: int) -> dict[str, Any]:
    """The scene-file data of panel ``i``: the scene's, with the panel's
    tracks, fleet and shots over it."""
    p = data["panel"][i]
    d = {k: copy.deepcopy(v) for k, v in data.items() if k != "panel"}
    d["tracks"] = _merge(d.get("tracks", {}), p.get("tracks", {}))
    d["fleet"] = _merge(d.get("fleet", {}), p.get("fleet", {}))
    d["annotations"] = _merge(d.get("annotations", {}), p.get("annotations", {}))
    if p.get("shot") is not None:
        d["shot"] = p["shot"]
    return d


# Tables of a duel scene that a fleet scene does not take.
DUEL_ONLY = ("tempo", "hold")


def parse_fleet(data: dict[str, Any], where: str = "scene") -> FleetSceneConfig:
    duel = [k for k in DUEL_ONLY if k in data]
    if duel:
        raise SceneError(
            f"{where}: {', '.join(f'[[{k}]]' for k in duel)}: slow motion and holds are for "
            "duel scenes; a fleet scene plays at one speed ([output] speed)"
        )
    try:
        cfg = FleetSceneConfig.model_validate(data)
    except ValidationError as e:
        raise SceneError(_explain(where, e, FleetSceneConfig)) from None
    for i in range(len(cfg.panel)):
        try:
            FleetSceneConfig.model_validate(panel_data(data, i))
        except ValidationError as e:
            raise SceneError(_explain(f"{where}, panel[{i}]", e, FleetSceneConfig)) from None
    return cfg


def read_fleet_data(path: Path) -> dict[str, Any]:
    """Like ``config.read_scene_data``, with the track file's path made absolute."""
    from flight_replay.scene.config import read_scene_data

    data = read_scene_data(path)
    base = Path(path).resolve().parent
    tr = data.get("tracks")
    if isinstance(tr, dict) and isinstance(tr.get("file"), str):
        tr["file"] = str(base / tr["file"])
    for p in data.get("panel") or []:
        if isinstance(p, dict) and isinstance(p.get("tracks"), dict):
            f = p["tracks"].get("file")
            if isinstance(f, str):
                p["tracks"]["file"] = str(base / f)
    return data


def peek(path: Path | None) -> dict[str, Any] | None:
    """The scene file's data if it is a fleet scene, else None."""
    if path is None:
        return None
    try:
        data = tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return data if is_fleet(data) else None


# --- the resolved scene ---------------------------------------------------------------


@dataclass
class FleetPanel:
    """One picture of a fleet scene: its flights, their look and its camera."""

    config: FleetSceneConfig
    tracks: Any  # TrackSet, placed (layout applied)
    style: Any  # FleetStyle
    shots: list
    references: dict[str, tuple]  # key -> (positions (T, 3) NED, times (T,))
    caption: str = ""


@dataclass
class FleetScene:
    """A fleet scene file checked against its track file: what will be rendered.

    It offers what the scene commands use of a duel ``Scene`` (``size``,
    ``fps``, ``speed``, ``start``, ``end``, ``frames``, ``shots``,
    ``shot_end``, ``renderer``, ``overlay``, ``summary``, ``file.duration``),
    so ``scene frame``, ``clip``, ``preview`` and ``check`` take either.
    """

    config: FleetSceneConfig
    panels: list[FleetPanel]
    start: float
    end: float
    path: Path
    t0: float  # the file's first time: scene time 0
    aircraft: list = field(default_factory=list)  # none: `scene events` is for duels
    is_fleet: bool = True

    @property
    def file(self):
        return _FileInfo(self.path, self.duration)

    @property
    def duration(self) -> float:
        return max(p.tracks.duration for p in self.panels)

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
    def frames(self) -> int:
        return max(1, round((self.end - self.start) / self.speed * self.fps))

    @property
    def tempo(self):
        """The clip's time map: a fleet scene plays at one speed (no [[tempo]]
        or [[hold]]), so video time is flight time over the speed."""
        from flight_replay.scene.tempo import TimeMap

        return TimeMap(speed=self.speed)

    @property
    def video_s(self) -> float:
        """Length of the clip's video, seconds."""
        return self.tempo.video_length(self.start, self.end)

    def frame_times(self) -> np.ndarray:
        """Scene times of the clip's frames (one speed: no slow motion or holds)."""
        from flight_replay.scene.clip import frame_times

        return frame_times(self.start, self.end, self.fps, self.speed)

    @property
    def shots(self):
        return self.panels[0].shots

    def shot_end(self, i: int) -> float:
        """Where shot ``i`` ends: the next shot's start, the last at the clip's end."""
        shots = self.shots
        return shots[i + 1].start if i + 1 < len(shots) else self.end

    def director(self, panel: int = 0):
        from flight_replay.scene.camera import Director

        return Director(self.panels[panel].shots)

    def panel_shot_end(self, panel: int, i: int) -> float:
        shots = self.panels[panel].shots
        return shots[i + 1].start if i + 1 < len(shots) else self.end

    def panel_rects(self) -> list[tuple[int, int, int, int]]:
        """Pixel rectangles (x0, y0, x1, y1) of the panels in the frame."""
        w, h = self.size
        gap = self.config.comparison.gap * h / REFERENCE_HEIGHT
        return panel_rects(w, h, len(self.panels), gap)

    def load_model(self, panel: int = 0):
        """A panel's model (its own ``[fleet] model`` and ``triangles``),
        simplified to the triangle budget (needs trimesh)."""
        from flight_replay.scene.model import load_model, placeholder_model, simplified

        cfg = self.panels[panel].config
        f = cfg.fleet
        m = cfg.model_config_for(f.model)
        try:
            if m.file is None:
                model = placeholder_model(m.span or PLACEHOLDER_SPAN_M, m.origin)
            else:
                model = load_model(m.file, m.nose, m.up, m.unit, m.origin)
        except Exception as e:  # trimesh raises many kinds
            raise SceneError(f"models.{f.model}.file: cannot load {m.file}: {e}") from None
        return simplified(model, f.triangles)

    def load_models(self) -> list:
        """Every panel's model, each loaded once."""
        out, cache = [], {}
        for k, p in enumerate(self.panels):
            f = p.config.fleet
            key = (f.model, p.config.model_config_for(f.model).model_dump_json(), f.triangles)
            if key not in cache:
                cache[key] = self.load_model(k)
            out.append(cache[key])
        return out

    def tracks(self, model=None, panel: int = 0):
        """The cameras' view of a panel's flights, at that panel's shape (no GPU)."""
        from flight_replay.scene.fleet.renderer import camera_tracks

        p = self.panels[panel]
        model = model or self.load_model(panel)
        scale = p.config.model_config_for(p.config.fleet.model).scale
        x0, y0, x1, y1 = self.panel_rects()[panel]
        return camera_tracks(p, model.radius * scale, (x1 - x0) / (y1 - y0))

    def legends(self) -> list:
        """What the colours mean: one legend for the frame when every panel's
        says the same (titles aside: the scene's legend title, else theirs
        joined), else one per panel, drawn in that panel."""
        from flight_replay.scene.fleet.style import agree

        title = self.config.annotations.legend.title
        each = [p.style.legend(title) for p in self.panels]
        if all(agree(each[0], lg) for lg in each[1:]):
            one = each[0]
            one.title = title or " / ".join(dict.fromkeys(lg.title for lg in each if lg.title))
            return [one]
        return each

    def renderer(self, supersample: float = 2.0):
        from flight_replay.scene.fleet.compose import FleetComposer

        return FleetComposer(self, self.load_models(), supersample)

    def overlay(self, renderer):
        """None: the fleet's annotations are drawn by its renderer."""
        return None

    def summary(self) -> str:
        c = self.config
        w, h = self.size
        lines = [
            f"tracks    {self.path}: {self.duration:.2f} s from the first sample "
            f"(file time {self.t0:g} s = scene 0)",
            f"output    {w}x{h}, {self.fps:g} fps, speed {self.speed:g}: scene "
            f"{self.start:.2f} to {self.end:.2f} s -> {self.frames} frames, "
            f"{self.frames / self.fps:.1f} s of video",
            "motion    linear between samples (fleets)",
            f"ground    {c.environment.ground_style}, palette {c.environment.palette}",
        ]
        models = []
        for p in self.panels:
            f = p.config.fleet
            m = p.config.model_config_for(f.model)
            span = m.span or PLACEHOLDER_SPAN_M
            what = Path(m.file).name if m.file else f"placeholder {span:g} m"
            models.append(f"{f.model} ({what}, scale {m.scale:g}, at most {f.triangles} triangles)")
        if len(set(models)) == 1:
            lines.append(f"model     {models[0]}")
        else:
            lines += [f"model     panel {k + 1}: {m}" for k, m in enumerate(models)]
        for k, p in enumerate(self.panels):
            tr = p.tracks
            head = f"panel {k + 1}  {p.caption!r}: " if len(self.panels) > 1 else ""
            st = p.style
            shown = int((st.opacity(np.array([self.start]))[:, 0] > 0).sum())
            lines.append(
                f"{head}flights   {tr.count} ({shown} drawn at the start), "
                f"{len(tr.t)} samples each, attitude: {tr.attitude}"
            )
            lines.append(f"  channels  {', '.join(tr.channels) or 'none'}")
            lines.append(f"  metadata  {', '.join(tr.meta) or 'none'}")
            fc = p.config.fleet.color
            if fc.by == "group":
                cols = ", ".join(f"{g} {col}" for g, col in st.group_colors.items())
                lines.append(f"  colour    by {fc.group}: {cols}")
            elif fc.by in ("channel", "field"):
                lines.append(
                    f"  colour    {fc.channel} ({fc.by}, {fc.over}) through {fc.colormap}, "
                    f"{st.low:g} to {st.high:g}"
                )
            else:
                lines.append(f"  colour    {fc.by}")
            pos = tr.position[np.isfinite(tr.position).all(axis=-1)]
            if len(pos):
                lo, hi = pos.min(axis=0), pos.max(axis=0)
                lines.append(
                    f"  extent    north {lo[0]:.0f} to {hi[0]:.0f}, east {lo[1]:.0f} to "
                    f"{hi[1]:.0f}, height {-hi[2]:.0f} to {-lo[2]:.0f} m"
                )
            if p.references:
                lines.append(f"  reference {', '.join(p.references)}")
        lines.append("shots     (number, from - to, camera, options set in the file)")
        for i, s in enumerate(self.shots):
            mode = s.camera
            opts = mode.model_dump(by_alias=True, include=mode.model_fields_set)
            text = ", ".join(f"{k} {v}" for k, v in opts.items()) or "defaults"
            blend = f", blend {s.blend:g} s" if s.blend > 0 else ""
            lines.append(
                f"  {i + 1}  {s.start:6.2f} - {self.shot_end(i):6.2f} s  {mode.name:<6} "
                f"{text}{blend}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class _FileInfo:
    path: Path
    duration: float


def _references(cfg: FleetSceneConfig, tracks) -> tuple[dict[str, tuple], list[int]]:
    """Reference paths, and the flights they take out of the drawing."""
    out, taken = {}, []
    for r in cfg.reference:
        if r.flight is not None:
            i = tracks.index(r.flight)
            out[r.key] = (tracks.position[i], tracks.t)
            taken.append(i)
        else:
            start = np.array([r.start[0], r.start[1], -r.start[2]])
            vel = np.array([r.velocity[0], r.velocity[1], -r.velocity[2]])
            pos = start[None] + vel[None] * (tracks.t - tracks.t[0])[:, None]
            out[r.key] = (pos, tracks.t)
    return out, taken


def _panel(cfg: FleetSceneConfig, caption: str, cache: dict) -> FleetPanel:
    from flight_replay.scene.camera import Shot
    from flight_replay.scene.fleet.style import FleetStyle
    from flight_replay.source.tracks import TrackError, grid_offsets, load_tracks, moving_frame

    tc = cfg.tracks
    key = (tc.file, tuple(sorted(tc.columns.items())), tc.axes, tc.angles, tuple(tc.meta),
           tc.origin)  # fmt: skip
    try:
        if key not in cache:
            cache[key] = load_tracks(tc.file, tc.columns, tc.axes, tc.angles, tc.meta, tc.origin)
        tracks = copy.copy(cache[key])
        t0 = float(tracks.t[0])
        tracks.t = tracks.t - t0
        lay = tc.layout
        pos = (
            tracks.position
            + grid_offsets(
                tracks,
                lay.mode,
                lay.columns,
                lay.spacing,
                lay.order,
                lay.lane_by,
                lay.lanes,
                lay.seed,
            )[:, None, :]
        )
        if lay.frame_speed is not None:
            pos = pos + moving_frame(tracks, lay.frame_speed)
        tracks.position = pos
    except TrackError as e:
        raise SceneError(str(e)) from None
    refs, taken = _references(cfg, tracks)
    if taken:
        keep = [i for i in range(tracks.count) if i not in taken]
        tracks = tracks.subset(keep)
    try:
        style = FleetStyle(tracks, cfg.fleet.color, cfg.fleet.show)
    except (ValueError, KeyError) as e:
        raise SceneError(str(e.args[0] if isinstance(e, KeyError) else e)) from None
    _check_annotations(cfg, tracks)
    # one speed, no tempo: blend_clock and turn_clock "video" told in flight seconds
    shots = [Shot(s.start, s.mode, s.blend, s.keep, s.clock).at_one_speed(cfg.output.speed)
             for s in cfg.shot]  # fmt: skip
    if not shots:
        from flight_replay.scene.camera import Follow

        shots = [Shot(0.0, Follow())]
    p = FleetPanel(cfg, tracks, style, shots, refs, caption)
    p.t0 = t0  # type: ignore[attr-defined]
    return p


def _shot_problems(shots, dur: float, speed: float, head: str) -> list[str]:
    """What the duel's check says of shots, for one panel's: each starts
    before the end of the tracks, the first does not blend, and a blend is
    no longer than its shot."""
    out = []
    if shots and shots[0].blend > 0:
        out.append(f"{head}shot 1 (shot[0].blend): the first shot has nothing to blend from; "
                   "remove it")  # fmt: skip
    for i, s in enumerate(shots):
        until = shots[i + 1].start if i + 1 < len(shots) else dur
        # a blend counted in video seconds spans this many flight seconds
        blend = s.blend * (speed if getattr(s, "clock", "flight") == "video" else 1.0)
        if s.start >= dur:
            out.append(
                f"{head}shot {i + 1} (shot[{i}].from): {s.start:g} s is not before the end of "
                f"the tracks ({dur:.2f} s)"
            )
        elif i > 0 and until <= dur and blend > until - s.start + 1e-9:
            out.append(
                f"{head}shot {i + 1} (shot[{i}].blend): {s.blend:g} s is longer than the shot "
                f"({until - s.start:.2f} s); make it shorter or the shot longer"
            )
    return out


def _check_annotations(cfg: FleetSceneConfig, tracks) -> None:
    """What the 2D layer reads must be in the track file: found now, not
    while drawing."""
    for i, c in enumerate(cfg.annotations.counter):
        if c.channel not in tracks.channels:
            raise SceneError(
                f"annotations.counter[{i}].channel: no channel {c.channel!r} "
                f"({', '.join(tracks.channels) or 'none'})"
            )
        if c.of == "group" and c.by not in tracks.meta:
            raise SceneError(
                f"annotations.counter[{i}].by: no metadata field {c.by!r} "
                f"({', '.join(tracks.meta) or 'none'})"
            )


def load_fleet_scene(path: str | Path, data: dict[str, Any] | None = None) -> FleetScene:
    """Read, check and resolve a fleet scene file."""
    path = Path(path)
    if data is None:
        data = read_fleet_data(path)
    cfg = parse_fleet(data, str(path))
    cache: dict = {}
    if cfg.panel:
        panels = []
        for i, p in enumerate(cfg.panel):
            try:
                panels.append(
                    _panel(FleetSceneConfig.model_validate(panel_data(data, i)), p.caption, cache)
                )
            except SceneError as e:
                raise SceneError(f"panel[{i}]: {e}") from None
    else:
        panels = [_panel(cfg, "", cache)]
    from flight_replay.scene.fleet.style import share_scales

    share_scales([p.style for p in panels])
    problems = []
    dur = max(p.tracks.duration for p in panels)
    for k, p in enumerate(panels):
        problems += _shot_problems(p.shots, dur, cfg.output.speed, f"panel {k + 1} ")
        keys = set(p.references)
        for i, s in enumerate(p.shots):
            for key in s.camera.aircraft_keys():
                if key not in keys and key not in p.tracks.ids:
                    problems.append(
                        f"panel {k + 1} shot {i + 1} ({s.camera.name}; shot[{i}]): no flight "
                        f"or reference {key!r}"
                    )
    out = cfg.output
    start, end = out.start, dur if out.end is None else out.end
    if not start < dur:
        problems.append(
            f"output.from: {start:g} s is not before the end of the tracks ({dur:.2f} s)"
        )
    if end > dur + 1e-9:
        problems.append(f"output.to: {end:g} s is after the end of the tracks ({dur:.2f} s)")
    if problems:
        raise SceneError("scene does not fit its tracks:\n  " + "\n  ".join(problems))
    return FleetScene(cfg, panels, start, end, Path(cfg.tracks.file), panels[0].t0)


def describe_fleet() -> list[dict]:
    """Every fleet table with its options, for ``flight-replay scene fleet``."""
    import inspect

    from flight_replay.hud.catalogue import describe_options

    tables = [
        ("tracks", TracksConfig), ("tracks.layout", LayoutOptions), ("[reference]", ReferenceEntry),
        ("fleet", FleetOptions), ("fleet.color", ColorOptions), ("fleet.show", ShowOptions),
        ("fleet.trail", TrailOptions), ("annotations", AnnotationsConfig),
        ("annotations.title", TitleOptions), ("annotations.clock", ClockOptions),
        ("annotations.legend", LegendOptions), ("[annotations.counter]", CounterEntry),
        ("annotations.labels", LabelsOptions), ("[panel]", PanelEntry),
        ("comparison", ComparisonOptions),
    ]  # fmt: skip
    out = []
    for name, cls in tables:
        doc = inspect.getdoc(cls) or ""
        out.append(
            {
                "table": name,
                "summary": " ".join(doc.split("\n\n")[0].split()),
                "options": [o for o in describe_options(cls) if o["type"] != "object"],
            }
        )
    return out

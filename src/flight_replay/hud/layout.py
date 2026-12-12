"""Layout files: which elements are shown, where, and in which style."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

import flight_replay.hud.elements  # noqa: F401  (registers the elements)
from flight_replay.hud.elements.base import REGISTRY, UNIT_SYSTEMS, Element, load_extension
from flight_replay.hud.projection import Camera
from flight_replay.hud.style import StyleConfig

DEFAULT_LAYOUT = "default.toml"


class LayoutError(ValueError):
    """A layout file is invalid; the message says what to change."""


class CameraConfig(BaseModel):
    """The camera: lens and how it is mounted on the aircraft.

    The same keys are a layout's ``[camera]`` table or a camera file (see
    ``load_camera``), which ``flight-replay hud calibrate`` writes for real footage.
    """

    model_config = ConfigDict(extra="forbid")

    lens: Literal["pinhole", "fisheye"] = "pinhole"  # pinhole; fisheye (r = f(θ + k1 θ³ + k2 θ⁵))
    hfov: float = Field(90.0, gt=10, lt=360)  # degrees seen across the image width
    k1: float = 0.0  # fisheye distortion, θ³ term
    k2: float = 0.0  # fisheye distortion, θ⁵ term
    center_x: float = 0.0  # principal point right of the image centre, fraction of the width
    center_y: float = 0.0  # principal point below the image centre, fraction of the width
    mount_pitch: float = 0.0  # degrees, camera tilted up from the body's nose
    mount_roll: float = 0.0  # degrees, camera rolled right
    mount_yaw: float = 0.0  # degrees, camera turned right

    @model_validator(mode="after")
    def _lens_fits(self) -> CameraConfig:
        if self.lens == "pinhole" and self.hfov >= 170:
            raise ValueError("a pinhole lens needs hfov below 170 degrees; use lens = 'fisheye'")
        try:
            self.camera(1920, 1080)
        except ValueError as e:
            raise ValueError(str(e)) from None
        return self

    def camera(self, width: int, height: int) -> Camera:
        return Camera(
            width,
            height,
            self.hfov,
            self.mount_yaw,
            self.mount_pitch,
            self.mount_roll,
            lens=self.lens,
            k1=self.k1,
            k2=self.k2,
            center_x=self.center_x,
            center_y=self.center_y,
        )


class ElementConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    box: tuple[float, float, float, float]

    @field_validator("type")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in REGISTRY:
            raise ValueError(f"unknown element type {v!r}; known: {', '.join(sorted(REGISTRY))}")
        return v

    @field_validator("box")
    @classmethod
    def _box(cls, v):
        x0, y0, x1, y1 = v
        if not (x0 < x1 and y0 < y1):
            raise ValueError("box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
        return v

    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class Layout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    units: str | list[str] = "metric"
    # Python files that register more element types, relative to the layout
    # file. They are run when the layout is loaded: use only files you trust.
    extensions: list[str] = Field(default_factory=list)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    style: StyleConfig = Field(default_factory=StyleConfig)
    element: list[ElementConfig] = Field(default_factory=list)

    @field_validator("units")
    @classmethod
    def _units(cls, v: str | list[str]) -> str | list[str]:
        check_unit_sets(v)
        return v

    def unit_sets(self) -> tuple[dict[str, str], dict[str, str] | None]:
        """The first unit set and the second one (shown smaller), or None."""
        names = [self.units] if isinstance(self.units, str) else self.units
        first = dict(UNIT_SYSTEMS[names[0]])
        return first, (dict(UNIT_SYSTEMS[names[1]]) if len(names) > 1 else None)

    def build(self, width: int, height: int) -> list[Element]:
        for path in self.extensions:  # again in a new worker process, which has none yet
            load_extension(path)
        out: list[Element] = []
        for i, e in enumerate(self.element):
            cls = REGISTRY[e.type]
            try:
                opts = cls.Options(**e.options())
            except ValidationError as err:
                raise LayoutError(_explain(f"element[{i}] ({e.type})", err)) from None
            x0, y0, x1, y1 = e.box
            out.append(cls((x0 * width, y0 * height, x1 * width, y1 * height), opts))
        return out


def load_layout(path: str | Path | None = None) -> Layout:
    """Load a layout file, or a built-in layout by name (``default``, ``command-chart``)."""
    text, where = _layout_text(path)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise LayoutError(f"{where}: not valid TOML: {e}") from None
    if isinstance(data.get("extensions"), list):
        # Extensions register element types, so they run before the elements are
        # checked; their paths are kept absolute for worker processes.
        base = Path(where).parent if Path(where).is_file() else Path.cwd()
        data["extensions"] = [str((base / str(p)).resolve()) for p in data["extensions"]]
        for p in data["extensions"]:
            try:
                load_extension(p)
            except Exception as e:
                raise LayoutError(f"{where}: extension {p}: {e}") from None
    try:
        layout = Layout.model_validate(data)
        layout.build(1920, 1080)  # validates element options
    except ValidationError as e:
        raise LayoutError(_explain(where, e)) from None
    except LayoutError as e:
        raise LayoutError(f"{where}: {e}") from None
    return layout


def layout_files(path: str | Path | None) -> list[Path]:
    """The files of the user's that loading the layout ``path`` reads: the
    layout file and its extensions (none for a built-in layout), for the
    output guard."""
    if path is None:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    try:
        ext = tomllib.loads(path.read_text()).get("extensions")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return [path]
    names = [str(p) for p in ext] if isinstance(ext, list) else []
    return [path, *(path.parent / n for n in names)]


def _explain(where: str, err: ValidationError) -> str:
    lines = [f"{where}: invalid layout"]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        lines.append(f"  {loc}: {e['msg']}" if loc else f"  {e['msg']}")
    return "\n".join(lines)


def check_unit_sets(v: str | list[str]) -> None:
    names = [v] if isinstance(v, str) else list(v)
    if not 1 <= len(names) <= 2:
        raise ValueError('units takes one unit set or two, e.g. ["metric", "aviation"]')
    for n in names:
        if n not in UNIT_SYSTEMS:
            raise ValueError(f"unknown unit set {n!r}; choose from {', '.join(UNIT_SYSTEMS)}")
    if len(names) == 2 and names[0] == names[1]:
        raise ValueError("the two unit sets must differ")


def builtin_layouts() -> list[str]:
    files = resources.files("flight_replay.hud.layouts").iterdir()
    return sorted(p.name[:-5] for p in files if p.name.endswith(".toml"))


def _layout_text(path: str | Path | None) -> tuple[str, str]:
    builtin = resources.files("flight_replay.hud.layouts")
    if path is None:
        return builtin.joinpath(DEFAULT_LAYOUT).read_text(), DEFAULT_LAYOUT
    path = Path(path)
    if not path.exists() and path.suffix == "" and path.name in builtin_layouts():
        return builtin.joinpath(f"{path.name}.toml").read_text(), f"{path.name} (built-in)"
    try:
        return path.read_text(), str(path)
    except FileNotFoundError:
        names = ", ".join(builtin_layouts())
        raise LayoutError(f"layout not found: {path} (built-in layouts: {names})") from None

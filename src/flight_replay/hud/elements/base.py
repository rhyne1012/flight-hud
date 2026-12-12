"""Element interface and registry.

An element draws one part of the HUD from a ``FlightState``. It declares the
channels it needs; when one is missing the element is not drawn. Options come
from the element's table in the layout file and are validated by the
element's ``Options`` model.

New elements are classes registered with ``@register``: built in under
``hud/elements/``, or in a Python file a layout names under ``extensions``
(see ``load_extension``), so an element can be added without changing the
package.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from flight_replay.hud.draw import Pen
from flight_replay.hud.projection import View
from flight_replay.hud.style import Style
from flight_replay.timeline import FlightData, FlightState

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class Frame:
    """Everything an element may use to draw one frame."""

    pen: Pen
    state: FlightState
    style: Style
    view: View | None  # None when attitude is unavailable
    width: int
    height: int
    units: dict[str, str] = field(default_factory=lambda: dict(UNIT_SYSTEMS["metric"]))
    units2: dict[str, str] | None = None  # second unit set, shown smaller, or None
    flight: FlightData | None = None  # whole log, for elements that show history
    nose: tuple[float, float] | None = None  # the aircraft's nose in the image (None = centre)

    @property
    def centre(self) -> tuple[float, float]:
        """Where aircraft-fixed symbols are centred: the nose, else the image centre."""
        return self.nose if self.nose is not None else (self.width / 2, self.height / 2)


class Element:
    name: ClassVar[str]
    needs: ClassVar[tuple[str, ...]] = ()
    Options: ClassVar[type[Options]] = Options

    def __init__(self, box: Box, options: Options) -> None:
        self.box = box
        self.opt = options

    def missing(self, state: FlightState) -> list[str]:
        return [n for n in self.needs if n not in state]

    def draw(self, f: Frame) -> None:  # pragma: no cover - interface
        raise NotImplementedError


REGISTRY: dict[str, type[Element]] = {}


def register(cls: type[Element]) -> type[Element]:
    """Class decorator: make an element available to layouts under ``cls.name``."""
    name = getattr(cls, "name", "")
    if not name or not name.replace("_", "").isalnum() or not name[0].isalpha():
        raise ValueError(f"{cls.__qualname__}: name must be a word like 'throttle_bar'")
    old = REGISTRY.get(name)
    if old is not None and (old.__module__, old.__qualname__) != (cls.__module__, cls.__qualname__):
        raise ValueError(f"element name {name!r} is already used by {old.__module__}")
    REGISTRY[name] = cls
    return cls


_EXTENSIONS: dict[Path, object] = {}


def load_extension(path: str | Path) -> None:
    """Run a Python file that registers elements; each file is loaded once.

    This executes the file, so only use layouts whose extensions you trust.
    """
    path = Path(path).resolve()
    if path in _EXTENSIONS:
        return
    if not path.is_file():
        raise FileNotFoundError(f"extension not found: {path}")
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(f"flight_replay_ext_{path.stem}_{digest}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"not a Python file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[spec.name]
        raise
    _EXTENSIONS[path] = module


# Units for display. Values in channels are SI.
UNITS: dict[str, tuple[float, str]] = {
    "m/s": (1.0, "m/s"),
    "km/h": (3.6, "km/h"),
    "kt": (1.0 / 0.514444, "kt"),
    "m": (1.0, "m"),
    "ft": (1.0 / 0.3048, "ft"),
    "fpm": (60.0 / 0.3048, "fpm"),
}

# Unit sets chosen with ``units`` in the layout: one set, or two shown together
# (the first large, the second small). An element's own ``unit`` option
# overrides the first set for that element.
UNIT_SYSTEMS: dict[str, dict[str, str]] = {
    "metric": {"speed": "km/h", "altitude": "m", "vertical_speed": "m/s"},
    "aviation": {"speed": "kt", "altitude": "ft", "vertical_speed": "fpm"},
}
QUANTITIES = ("speed", "altitude", "vertical_speed")


def check_unit(value: str | None) -> str | None:
    if value is not None and value not in UNITS:
        raise ValueError(f"unknown unit {value!r}; known: {', '.join(UNITS)}")
    return value


def check_quantity(value: str | None) -> str | None:
    if value is not None and value not in QUANTITIES:
        raise ValueError(f"unknown quantity {value!r}; known: {', '.join(QUANTITIES)}")
    return value

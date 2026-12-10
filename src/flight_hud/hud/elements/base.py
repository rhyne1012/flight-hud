"""Element interface and registry.

An element draws one part of the HUD from a ``FlightState``. It declares the
channels it needs; when one is missing the element is not drawn. Options come
from the element's table in the layout file and are validated by the
element's ``Options`` model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from flight_hud.hud.draw import Pen
from flight_hud.hud.projection import View
from flight_hud.hud.style import Style
from flight_hud.timeline import FlightData, FlightState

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
    REGISTRY[cls.name] = cls
    return cls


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

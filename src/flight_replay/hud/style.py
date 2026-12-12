"""Colours, line widths, outline and fonts shared by every HUD element.

Sizes are given for a 1080-pixel-high canvas and scaled with the canvas
height, so one style works at any resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import skia
from pydantic import BaseModel, ConfigDict, Field

from flight_replay.hud import fontmgr

REFERENCE_HEIGHT = 1080.0

FONT_DIR = Path(__file__).parent / "fonts"

RGBA = tuple[int, int, int, int]


class StyleConfig(BaseModel):
    """The [style] table of a layout file."""

    model_config = ConfigDict(extra="forbid")

    primary: tuple[int, int, int] = (255, 255, 255)
    command: tuple[int, int, int] = (40, 215, 255)  # cyan, as selected values on Airbus/Garmin
    caution: tuple[int, int, int] = (255, 190, 0)
    warning: tuple[int, int, int] = (255, 70, 60)
    outline: tuple[int, int, int] = (0, 0, 0)
    outline_alpha: int = Field(190, ge=0, le=255)
    backing_alpha: int = Field(55, ge=0, le=255, description="Translucent tape backing")
    box_alpha: int = Field(170, ge=0, le=255, description="Readout box fill")
    line_width: float = 2.6
    thin_width: float = 1.8
    outline_width: float = 1.8
    text_small: float = 19.0
    text_normal: float = 25.0
    text_large: float = 33.0
    font: str = Field(
        "B612-Bold.ttf",
        description="Font file (.ttf/.otf, bundled or a path) or installed family name",
    )
    font_weight: int = 700


@dataclass(frozen=True)
class Style:
    """A style resolved for one canvas height: every size in pixels."""

    primary: RGBA
    command: RGBA
    caution: RGBA
    warning: RGBA
    outline: RGBA
    backing: RGBA
    box: RGBA
    line: float
    thin: float
    outline_width: float
    text_small: float
    text_normal: float
    text_large: float
    unit: float  # pixels per reference pixel
    typeface: skia.Typeface

    @classmethod
    def resolve(cls, cfg: StyleConfig, height: int) -> Style:
        u = height / REFERENCE_HEIGHT
        dark = (*cfg.outline,)
        return cls(
            primary=(*cfg.primary, 255),
            command=(*cfg.command, 255),
            caution=(*cfg.caution, 255),
            warning=(*cfg.warning, 255),
            outline=(*dark, cfg.outline_alpha),
            backing=(*dark, cfg.backing_alpha),
            box=(*dark, cfg.box_alpha),
            line=cfg.line_width * u,
            thin=cfg.thin_width * u,
            outline_width=cfg.outline_width * u,
            text_small=cfg.text_small * u,
            text_normal=cfg.text_normal * u,
            text_large=cfg.text_large * u,
            unit=u,
            typeface=load_typeface(cfg.font, cfg.font_weight),
        )

    def px(self, reference_pixels: float) -> float:
        """Convert a size given for a 1080-pixel canvas to pixels."""
        return reference_pixels * self.unit

    def with_primary(self, rgb: tuple[int, int, int]) -> Style:
        return replace(self, primary=(*rgb, 255))


@cache
def load_typeface(font: str, weight: int = 700) -> skia.Typeface:
    fontmgr.ready()
    path = Path(font)
    for candidate in (path, FONT_DIR / font):
        if candidate.suffix.lower() in (".ttf", ".otf") and candidate.is_file():
            tf = skia.Typeface.MakeFromFile(str(candidate))
            if tf is not None:
                return tf
    style = skia.FontStyle(weight, skia.FontStyle.kNormal_Width, skia.FontStyle.kUpright_Slant)
    tf = skia.Typeface(font, style)
    if tf is None or tf.getFamilyName() == "":
        tf = skia.Typeface("", style)
    return tf

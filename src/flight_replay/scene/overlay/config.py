"""The scene file's [overlay] table: which 2D elements are drawn, and how.

Each element is a sub-table with ``show`` and, where a look was studied in
more than one way, a ``style`` that chooses the variant by name; the
variants not chosen stay available. Every option has a help comment after
it: ``flight-replay scene overlay`` lists them. The annotated example is in
docs/SCENE.md ("Overlay").
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from flight_replay.scene.scoring import ScoringRule

LABEL_ROWS = ("speed", "height", "g", "off_angle")


class _Opts(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)


class TitleOptions(_Opts):
    """Title and subtitle at the top left of the safe area."""

    show: bool = True  # draw the title (nothing is drawn while text and subtitle are empty)
    text: str = ""  # first line, as written (any language; Chinese falls back to Noto Sans TC)
    subtitle: str = ""  # second line, smaller
    style: Literal["shadow", "plate", "outline"] = Field(
        "shadow",
        description=(
            "shadow: no plate, mixed case, two sizes on a soft dark shadow; plate: capitals on a "
            "flat dark plate; outline: capitals with the HUD's dark outline"
        ),
    )
    font: str = Field(
        "BarlowSemiCondensed-Medium.ttf",
        description="face of the shadow style: a bundled file or a .ttf/.otf path",
    )
    cap: float = Field(30.0, gt=4, le=200)  # cap height of the first line, px at 1080 lines
    subtitle_cap: float = Field(
        20.0,
        gt=4,
        le=200,
        description="cap height of the second line, px at 1080 lines",
    )


class ClockOptions(_Opts):
    """Flight time at the top right of the safe area, on the title's first baseline."""

    show: bool = True  # draw the clock
    style: Literal["shadow", "plate", "outline"] = Field(
        "shadow",
        description=(
            "as the title's styles: shadow matches the shadow title; plate is the data-block look"
        ),
    )
    decimals: int = Field(1, ge=0, le=2)  # digits after the seconds' point
    font: str = Field(
        "BarlowSemiCondensed-Medium.ttf",
        description="face of the shadow style (digits set in cells of one width)",
    )
    cap: float = Field(30.0, gt=4, le=200)  # cap height, px at 1080 lines


class TempoOptions(_Opts):
    """How slow motion ([[tempo]]) and holds ([[hold]]) show; nothing is
    drawn in a scene without them. Every cue eases in and out with the
    rate; nothing flashes."""

    show: bool = True  # show the tempo cue and captions
    style: Literal["readout", "boxed", "bars", "desaturate", "vignette", "tape", "none"] = Field(
        "readout",
        description=(
            "readout: the rate next to the clock only; boxed: and a box round the clock "
            "while slowed (a changed value); bars: and thin dark bars easing in at the top and "
            "bottom of the picture; desaturate: and the ground and sky lose some colour (the "
            "aircraft keep theirs); vignette: and the corners darken a little; tape: and a "
            "time tape at the bottom whose ticks (flight seconds) spread apart as the flight "
            "slows and stand still in a hold; none: no cue (captions only)"
        ),
    )
    readout: bool = True  # the rate next to the clock (all styles but none)
    format: Literal["fraction", "decimal"] = "fraction"  # rate as 1/4 or as 0.25, with a times sign
    hold_text: str = "FREEZE"  # the readout during a hold
    color: str = Field(
        "#4FE3F0",
        pattern=r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$",
        description=(
            "colour of the rate readout, #RRGGBB: cyan, which nothing else in the picture "
            "uses, so it reads as its own kind of information (#FFFFFF for the clock's white)"
        ),
    )
    cap: float = Field(24.0, gt=4, le=200)  # cap height of the readout, px at 1080 lines
    amount: float = Field(1.0, ge=0, le=2)  # picture treatment's strength at full cue (1: as made)
    captions: bool = True  # show the caption lines of [[tempo]] and [[hold]] tables
    caption_cap: float = Field(26.0, gt=4, le=200)  # cap height of a caption, px at 1080 lines


class LabelOptions(_Opts):
    """A data block next to each aircraft, joined to it by a leader."""

    show: bool = True  # draw the labels
    style: Literal["block", "outline", "chip"] = Field(
        "block",
        description=(
            "block: rows on a flat dark plate with an identity bar on the leader side; outline: "
            "the HUD's outlined type, no plate; chip: the callsign in a colour chip only"
        ),
    )
    rows: list[Literal["speed", "height", "g", "off_angle"]] = Field(
        default_factory=lambda: list(LABEL_ROWS),
        description="readouts, two to a row, in this order",
    )
    speed: Literal["auto", "air", "ground"] = Field(
        "auto",
        description=(
            "speed row: air (the file's airspeed: IAS, CAS, TAS or the custom Kts), ground "
            "(from the track), or auto (air when the file has it, else ground)"
        ),
    )
    role: Literal["pilot", "name", "none"] = Field(
        "pilot",
        description=(
            "small text after the callsign: the aircraft's role (its [[aircraft]] role, else the "
            "ACMI Pilot), its ACMI Name (the aircraft type), or nothing"
        ),
    )
    score: bool = Field(
        True,
        description=(
            "AIM row: own time on target with a rule to the winning time, once above zero; green "
            "while scoring, boxed in white on a win"
        ),
    )
    hit: bool = Field(
        True,
        description=(
            "HIT: time the opponent has had this aircraft in its zone, on the AIM row; amber "
            "identity bar and HIT value while it grows"
        ),
    )
    leaders: list[float] | None = Field(
        None,
        description=(
            "leader lengths tried, px at 1080 lines, in every style (default: the style's own: "
            "[70, 110, 150] for block and outline, [50] for chip)"
        ),
    )
    gap: float = Field(
        8.0,
        ge=0,
        description="space between the aircraft and the start of the leader, px at 1080 lines",
    )
    offscreen: Literal["edge", "hide"] = Field(
        "edge",
        description=(
            "an aircraft outside the frame but in front of the camera: edge keeps its label at "
            "the frame's edge, the leader pointing to where the aircraft left; hide leaves the "
            "label out (behind the camera there is never a label)"
        ),
    )

    @field_validator("leaders")
    @classmethod
    def _leaders(cls, v):
        if v is None:
            return v
        if not v or any(not math.isfinite(x) or x <= 0 for x in v):
            raise ValueError("give one or more positive lengths, e.g. [70, 110, 150]")
        return sorted(v)


class LineOfSightOptions(_Opts):
    """The line between the two aircraft of the duel, with range and closure."""

    show: bool = True  # draw the line
    readout: bool = True  # range and closure rate on the line
    style: Literal["plate", "outline"] = Field(
        "plate",
        description=(
            "plate: solid line, readout on a small plate; outline: dashed outlined line, outlined "
            "readout"
        ),
    )


class DesignatorOptions(_Opts):
    """A plain square around the aircraft being scored on (the fighter's target designator)."""

    show: bool = True  # draw it while an aircraft scores
    pad: float = Field(14.0, ge=0)  # space between the aircraft and the square, px at 1080 lines


class TrailOptions(_Opts):
    """Where each aircraft has been, drawn in 2D under the aircraft."""

    style: Literal["dots", "line", "ribbon", "3d", "none"] = Field(
        "dots",
        description=(
            "dots: a faint line with a dot every second (radar history); line: a fading outlined "
            "line; ribbon: a tapering band; 3d: the renderer's own trail; none"
        ),
    )
    every: float = Field(1.0, gt=0)  # dots: seconds between dots
    length: float | None = Field(None, ge=0)  # seconds of trail (default: each aircraft's trail)


class StripOptions(_Opts):
    """A head-to-head strip at the bottom: both aircraft's values in columns."""

    show: bool = Field(
        False,
        description="not built yet: true is refused (the table is kept for the element to come)",
    )

    @field_validator("show")
    @classmethod
    def _not_built(cls, v):
        if v:
            raise ValueError("the head-to-head strip is not built yet; leave show = false")
        return v


class ScoringOptions(_Opts):
    """Deprecated: the scene file's top-level [scoring] table. These keys still
    work there as aliases (they must agree with [scoring] and [cone]); an
    overlay made without a scene uses them as its rule."""

    half_angle: float = Field(10.0, gt=0, lt=90)  # deprecated: [scoring] half_angle
    min_range: float = Field(20.0, ge=0)  # deprecated: [scoring] min_range
    max_range: float = Field(40.0, gt=0)  # deprecated: [scoring] max_range
    win_time: float = Field(1.0, gt=0)  # deprecated: [scoring] win_time
    source: Literal["auto", "file", "computed"] = Field(
        "auto", description="deprecated: [scoring] source"
    )

    @model_validator(mode="after")
    def _ranges(self):
        both = {"min_range", "max_range"} <= self.model_fields_set
        if both and self.max_range <= self.min_range:
            raise ValueError(
                f"max_range ({self.max_range:g}) must be larger than min_range ({self.min_range:g})"
            )
        return self

    def rule(self) -> ScoringRule:
        return ScoringRule(self.half_angle, self.min_range, self.max_range, self.win_time)


class PlacementOptions(_Opts):
    """How labels and the readout find their place and move."""

    dwell: float = Field(
        1.0,
        ge=0,
        description=(
            "shortest rest of a block after it arrives before it moves again, video s, unless "
            "staying would cover an aircraft (0.2: as in 0.4, whose dwell 0.5 counted the 0.3 s "
            "move)"
        ),
    )
    ease: float = Field(0.3, ge=0)  # shortest time a block takes to move to a new place, video s
    max_speed: float = Field(
        360.0,
        ge=0,
        description=(
            "fastest a block moves relative to its aircraft, px at 1080 lines per video second: "
            "a move lasts long enough to stay under it, and the correction and the way back "
            "after a cut keep to it too (0: no limit, as in 0.4)"
        ),
    )
    switch_cost: float = Field(
        400.0,
        ge=0,
        description=(
            "how much the plan dislikes moving a block: the higher, the longer a block stays "
            "where it is (150: as in 0.4)"
        ),
    )
    correction: Literal["steady", "shortest"] = Field(
        "steady",
        description=(
            "what keeps blocks clear of what the plan could not avoid: steady works out each "
            "block's way over the whole file before drawing, so it sets off in time to go round "
            "an aircraft or another block and never moves faster than max_speed; shortest "
            "moves each box the least distance in each frame on its own, as in 0.4 (it may "
            "throw a block to the other side of an aircraft from one frame to the next; it "
            "needs cut = jump)"
        ),
    )
    cut: Literal["hold", "fade", "jump"] = Field(
        "hold",
        description=(
            "a block at a camera cut: hold keeps it where it was on the screen when that is "
            "clear and not far from its place after the cut, then glides it to its place "
            "(else it fades); fade fades it out before the cut and in at its new place "
            "after; jump puts it at its new place at once, as in 0.4"
        ),
    )
    fade: float = Field(
        0.2,
        gt=0,
        le=2,
        description=(
            "cut = fade (and hold when it cannot hold): video s of fading out, and again in"
        ),
    )
    safe_area: float = Field(
        0.05,
        ge=0,
        lt=0.25,
        description="margin kept free at each edge, share of the frame size",
    )
    cache: bool = Field(
        True,
        description=(
            "keep each plan in the cache folder ($FLIGHT_REPLAY_DATA/cache/overlay), keyed by "
            "everything it depends on, so a later frame, preview or clip of the scene starts "
            "at once"
        ),
    )

    @model_validator(mode="after")
    def _steady_or_as_before(self):
        if self.correction == "shortest" and self.cut != "jump":
            raise ValueError('correction = "shortest" needs cut = "jump"')
        if self.correction == "steady" and self.max_speed <= 0:
            raise ValueError('correction = "steady" needs max_speed > 0')
        return self


class OverlayConfig(_Opts):
    """[overlay]: the 2D information layer over the 3D scene."""

    show: bool = True  # false: no overlay (as --no-overlay)
    units: Literal["aviation", "metric"] = "aviation"  # aviation: kt and ft; metric: km/h and m
    range_unit: Literal["m", "ft"] = "m"  # unit of the range (the scoring rule is in metres)
    pair: list[str] | None = Field(
        None,
        description="deprecated: [scoring] pair, the ACMI ids of the duel's two aircraft",
    )
    digit_rate: float = Field(4.0, gt=0, le=30)  # most changes of a readout's digits per second
    title: TitleOptions = Field(default_factory=TitleOptions)  # [overlay.title]
    clock: ClockOptions = Field(default_factory=ClockOptions)  # [overlay.clock]
    tempo: TempoOptions = Field(default_factory=TempoOptions)  # [overlay.tempo]
    label: LabelOptions = Field(default_factory=LabelOptions)  # [overlay.label]
    line_of_sight: LineOfSightOptions = Field(
        default_factory=LineOfSightOptions,
        description="[overlay.line_of_sight]",
    )
    designator: DesignatorOptions = Field(default_factory=DesignatorOptions)  # [overlay.designator]
    trail: TrailOptions = Field(default_factory=TrailOptions)  # [overlay.trail]
    strip: StripOptions = Field(default_factory=StripOptions)  # [overlay.strip]
    scoring: ScoringOptions = Field(default_factory=ScoringOptions)  # deprecated: [scoring]
    placement: PlacementOptions = Field(default_factory=PlacementOptions)  # [overlay.placement]

    @field_validator("pair", mode="before")
    @classmethod
    def _pair(cls, v):
        if v is None:
            return v
        if not isinstance(v, (list, tuple)):
            raise ValueError('give two different ACMI ids, e.g. ["101", "102"]')
        v = [str(x) if isinstance(x, int) and not isinstance(x, bool) else x for x in v]
        if len(v) != 2 or v[0] == v[1]:
            raise ValueError('give two different ACMI ids, e.g. ["101", "102"]')
        return v


SECTIONS = {
    "overlay": OverlayConfig,
    "overlay.title": TitleOptions,
    "overlay.clock": ClockOptions,
    "overlay.label": LabelOptions,
    "overlay.line_of_sight": LineOfSightOptions,
    "overlay.designator": DesignatorOptions,
    "overlay.trail": TrailOptions,
    "overlay.strip": StripOptions,
    "overlay.scoring": ScoringOptions,
    "overlay.placement": PlacementOptions,
    "overlay.tempo": TempoOptions,
}


def describe_overlay() -> list[dict]:
    """Every [overlay] table with its options, for ``flight-replay scene overlay``."""
    import inspect

    from flight_replay.hud.catalogue import describe_options

    out = []
    for name, cls in SECTIONS.items():
        options = describe_options(cls)
        if cls is OverlayConfig:
            options = [o for o in options if o["name"] not in SECTIONS_KEYS]
        doc = inspect.getdoc(cls) or ""
        out.append({"table": name, "summary": " ".join(doc.split()), "options": options})
    return out


SECTIONS_KEYS = {k.split(".", 1)[1] for k in SECTIONS if "." in k}

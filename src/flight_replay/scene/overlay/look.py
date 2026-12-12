"""The looks of the overlay's elements: one set of sizes and colours per variant.

Sizes are reference pixels (a frame 1080 lines high) and text sizes are cap
heights. Three directions were studied as still frames:

- **B, "ATC data block"** (the chosen one): small flat plates, near-black at
  50 %, square corners, no border; B612; the identity colour as a bar on the
  leader side; history dots for the trail.
- **A, "HUD family"**: no plates, the HUD's dark outline on every mark,
  B612 Bold in capitals; an identity tick before the callsign; a fading
  outlined trail.
- **C, "broadcast telemetry"**: mixed case Barlow on a soft dark shadow, no
  plate; callsign chips at the aircraft and a head-to-head strip; a
  tapering ribbon for the trail. Its title (and the clock made to match it)
  was chosen over B's plate title.

Each element's ``style`` option picks one of these by name.
"""

from __future__ import annotations

from dataclasses import dataclass

from flight_replay.hud.draw import Shadow

RGBA = tuple[int, int, int, int]

PLATE: RGBA = (11, 15, 20, 128)  # #0B0F14 at 50 %: white text over it keeps >= 5.9:1
DIM: RGBA = (205, 212, 220, 255)  # units and secondary text on a plate: white at about 85 %
SUBTITLE: RGBA = (225, 230, 236, 255)
OUTLINE: RGBA = (0, 0, 0, 200)
SHADOW = Shadow((0, 0, 0, 150), 2.5)  # 60 % black: 35 % (the first guess) fails over haze
SAFE_GAP = 16.0  # between the title or clock and a label, ref px


@dataclass(frozen=True)
class BlockLook:
    """A data block: head row (callsign, role), rows of readouts, a state row."""

    plate: RGBA | None
    value_font: str
    small_font: str
    head_font: str
    role_font: str
    value_cap: float
    small_cap: float
    head_cap: float
    role_cap: float
    value_outline: float  # 0: none (on a plate)
    small_outline: float
    edge: RGBA
    bar: float  # identity bar on the leader side, width (0: none)
    tick: tuple[float, float] | None  # identity tick before the callsign (w, h)
    pad_x: float
    pad_y: float
    row_pitch: float  # baseline to baseline
    head_pitch: float  # head baseline to the first row's baseline
    unit_gap: float
    col_gap: float
    dim: RGBA
    leader: float
    leader_outline: float
    caps: bool  # role in capitals
    rule: float = 4.0  # height of the AIM progress rule
    hit_rule: float = 2.0  # height of the HIT progress rule (secondary)
    rule_gap: float = 14.0  # baseline of the state row to its rules


BLOCK = BlockLook(
    plate=PLATE, value_font="B612-Regular.ttf", small_font="B612-Regular.ttf",
    head_font="B612-Bold.ttf", role_font="B612-Regular.ttf", value_cap=34.0, small_cap=24.0,
    head_cap=24.0, role_cap=20.0, value_outline=0.0, small_outline=0.0, edge=OUTLINE, bar=6.0,
    tick=None, pad_x=16.0, pad_y=14.0, row_pitch=51.0, head_pitch=51.0, unit_gap=8.0,
    col_gap=26.0, dim=DIM, leader=1.5, leader_outline=1.4, caps=True,
)  # fmt: skip

OUTLINED = BlockLook(
    plate=None, value_font="B612-Bold.ttf", small_font="B612-Bold.ttf",
    head_font="B612-Bold.ttf", role_font="B612-Bold.ttf", value_cap=36.0, small_cap=24.0,
    head_cap=24.0, role_cap=20.0, value_outline=3.2, small_outline=2.4, edge=(0, 0, 0, 215),
    bar=0.0, tick=(5.0, 24.0), pad_x=10.0, pad_y=10.0, row_pitch=54.0, head_pitch=54.0,
    unit_gap=9.0, col_gap=30.0, dim=(255, 255, 255, 255), leader=2.0, leader_outline=1.6,
    caps=True,
)  # fmt: skip

BLOCK_LOOKS = {"block": BLOCK, "outline": OUTLINED}


@dataclass(frozen=True)
class ChipLook:
    """C: the callsign in a square of the identity colour, on a soft shadow."""

    font: str = "BarlowSemiCondensed-Medium.ttf"
    chip: float = 30.0
    cap: float = 20.0
    leader: float = 1.5
    frame: float = 2.5  # state frame around the chip
    lengths: tuple[float, ...] = (50.0,)


CHIP = ChipLook()


@dataclass(frozen=True)
class ReadoutLook:
    plate: RGBA | None
    value_font: str
    small_font: str
    value_cap: float
    small_cap: float
    outline: float
    small_outline: float
    pad_x: float
    pad_y: float
    gap: float  # between a value and its unit or name
    group_gap: float  # between range and closure
    stacked: bool  # range above closure (outline look) or side by side
    line: float
    line_outline: float
    dash: tuple[float, float] | None


READOUT_LOOKS = {
    "plate": ReadoutLook(
        plate=PLATE, value_font="B612-Regular.ttf", small_font="B612-Regular.ttf",
        value_cap=34.0, small_cap=24.0, outline=0.0, small_outline=0.0, pad_x=16.0, pad_y=14.0,
        gap=8.0, group_gap=24.0, stacked=False, line=1.5, line_outline=1.4, dash=None,
    ),
    "outline": ReadoutLook(
        plate=None, value_font="B612-Bold.ttf", small_font="B612-Bold.ttf", value_cap=36.0,
        small_cap=24.0, outline=3.2, small_outline=2.4, pad_x=6.0, pad_y=6.0, gap=9.0,
        group_gap=18.0, stacked=True, line=1.6, line_outline=1.6, dash=(12.0, 9.0),
    ),
}  # fmt: skip


@dataclass(frozen=True)
class TextLook:
    """Title or clock: face, case and how it stands out from the picture."""

    font: str
    sub_font: str
    caps: bool
    plate: RGBA | None
    shadow: Shadow | None
    outline: float
    sub_outline: float
    sub_color: RGBA
    pad_x: float = 16.0
    pad_y: float = 14.0
    line_gap: float = 18.0  # first line's baseline to the cap top of the second
    tabular: bool = False


def title_look(style: str, font: str) -> TextLook:
    if style == "plate":
        return TextLook("B612-Regular.ttf", "B612-Regular.ttf", True, PLATE, None, 0.0, 0.0, DIM,
                        line_gap=16.0)  # fmt: skip
    if style == "outline":
        return TextLook("B612-Bold.ttf", "B612-Bold.ttf", True, None, None, 3.2, 2.4,
                        (255, 255, 255, 255), line_gap=20.0)  # fmt: skip
    return TextLook(font, font, False, None, SHADOW, 0.0, 0.0, SUBTITLE)


def clock_look(style: str, font: str) -> TextLook:
    look = title_look(style, font)
    return TextLook(look.font, look.sub_font, look.caps, look.plate, look.shadow, look.outline,
                    look.sub_outline, look.sub_color, look.pad_x, look.pad_y, look.line_gap,
                    tabular=True)  # fmt: skip


@dataclass(frozen=True)
class TrailLook:
    dot_radius: tuple[float, float] = (6.0, 2.5)  # newest, oldest
    dot_edge: float = 1.5
    line: float = 1.2  # the faint line under the dots
    line_alpha: int = 110
    line_edge: float = 0.9
    line_edge_alpha: int = 70
    outlined_line: float = 2.5  # A: fading outlined line
    outlined_edge: float = 1.0
    ribbon: float = 3.5  # C: tapering band, width now


TRAIL = TrailLook()
DESIGNATOR_LINE = 1.6
DESIGNATOR_OUTLINE = 1.4

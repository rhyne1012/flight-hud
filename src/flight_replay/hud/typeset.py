"""Type sized by cap height, with tabular digits and a fallback for missing characters.

The 3D scene's overlay gives text sizes as cap heights in pixels (the height
of a capital H), the unit its legibility rules are written in, so that faces
of different proportions can be set to one size. A ``Face`` lays out one line
of text as glyph runs; ``Pen.write`` (hud/draw.py) draws it.

- **Fallback.** A character the face lacks is taken from the first fallback
  face that has it (by default the bundled Traditional Chinese subset), set
  to the same cap height, then from the system's fonts.
- **Tabular digits.** With ``tabular`` every digit sits centred in a cell of
  the widest digit's advance, so a changing number keeps its width (B612's
  digits are tabular already; Barlow's are not).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import skia

from flight_replay.hud import fontmgr

FONT_DIR = Path(__file__).parent / "fonts"
CJK_FALLBACK = "NotoSansTC-Medium-Big5.ttf"
DIGITS = "0123456789"


@cache
def typeface(font: str) -> skia.Typeface:
    """A bundled font by file name, or a font file by path."""
    fontmgr.ready()
    for candidate in (FONT_DIR / font, Path(font)):
        if candidate.suffix.lower() in (".ttf", ".otf") and candidate.is_file():
            tf = skia.Typeface.MakeFromFile(str(candidate))
            if tf is not None:
                return tf
    bundled = ", ".join(sorted(p.name for p in FONT_DIR.glob("*.ttf")))
    raise ValueError(f"font {font!r} not found: give a .ttf/.otf path or one of {bundled}")


_KEEP: dict[int, skia.Typeface] = {}  # typefaces by id, kept alive for the caches below
_RATIOS: dict[int, float] = {}
_FONTS: dict[tuple[int, float], skia.Font] = {}


def cap_ratio(tf: skia.Typeface) -> float:
    """Cap height per unit of font size (from the outline of "H")."""
    key = id(tf)
    if key not in _RATIOS:
        _KEEP[key] = tf
        _RATIOS[key] = _cap_ratio(tf)
    return _RATIOS[key]


def _cap_ratio(tf: skia.Typeface) -> float:
    f = skia.Font(tf, 1000.0)
    glyph = f.unicharToGlyph(ord("H"))
    if glyph:
        top = -f.getBounds([glyph])[0].top()
        if top > 0:
            return top / 1000.0
    cap = f.getMetrics().fCapHeight
    return cap / 1000.0 if cap > 0 else 0.7


def _font(tf: skia.Typeface, size: float) -> skia.Font:
    key = (id(tf), size)
    f = _FONTS.get(key)
    if f is None:
        _KEEP[id(tf)] = tf
        f = skia.Font(tf, size)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        f.setSubpixel(True)
        f.setHinting(skia.FontHinting.kNone)
        _FONTS[key] = f
    return f


@cache
def _system_face(char: str) -> skia.Typeface | None:
    fontmgr.ready()
    style = skia.FontStyle(500, skia.FontStyle.kNormal_Width, skia.FontStyle.kUpright_Slant)
    try:
        return skia.FontMgr().matchFamilyStyleCharacter("", style, ["zh-Hant", "zh"], ord(char))
    except Exception:
        return None


@dataclass(frozen=True)
class Run:
    font: skia.Font
    glyphs: list[int]
    xs: list[float]


@dataclass(frozen=True)
class Face:
    """A font at a size given by its cap height, ``cap`` pixels.

    ``tracking`` is extra space between letters, pixels; ``fallbacks`` are
    font files tried, in order, for characters this face lacks.
    """

    font: str
    cap: float
    tracking: float = 0.0
    tabular: bool = False
    fallbacks: tuple[str, ...] = (CJK_FALLBACK,)

    @property
    def typeface(self) -> skia.Typeface:
        return typeface(self.font)

    @property
    def size(self) -> float:
        """Font size (em) in pixels."""
        return self.cap / cap_ratio(self.typeface)

    def with_cap(self, cap: float) -> Face:
        return Face(self.font, cap, self.tracking, self.tabular, self.fallbacks)

    def _sized(self, tf: skia.Typeface) -> skia.Font:
        return _font(tf, round(self.cap / cap_ratio(tf), 4))

    def runs(self, text: str) -> tuple[list[Run], float]:
        """Glyph runs of one line from x = 0, and its advance width."""
        return _layout(self, text)

    def width(self, text: str) -> float:
        return self.runs(text)[1] if text else 0.0

    def blob(self, text: str) -> skia.TextBlob | None:
        runs, _ = self.runs(text)
        if not runs:
            return None
        b = skia.TextBlobBuilder()
        for r in runs:
            b.allocRunPosH(r.font, r.glyphs, r.xs, 0.0)
        return b.make()


@cache
def _digit_cell(face: Face) -> float:
    f = face._sized(face.typeface)
    return max(f.getWidths(f.textToGlyphs(DIGITS)))


@lru_cache(maxsize=8192)
def _layout(face: Face, text: str) -> tuple[list[Run], float]:
    primary = face._sized(face.typeface)
    fallbacks = [face._sized(typeface(name)) for name in face.fallbacks]
    cell = _digit_cell(face) if face.tabular else 0.0
    runs: list[Run] = []
    x = 0.0
    for i, ch in enumerate(text):
        font = primary
        glyph = primary.unicharToGlyph(ord(ch))
        if glyph == 0 and not ch.isspace():
            for fb in fallbacks:
                glyph = fb.unicharToGlyph(ord(ch))
                if glyph:
                    font = fb
                    break
            else:
                tf = _system_face(ch)
                if tf is not None:
                    font = face._sized(tf)
                    glyph = font.unicharToGlyph(ord(ch))
                if not glyph:
                    font, glyph = primary, 0
        advance = font.getWidths([glyph])[0]
        gx = x
        if cell and ch in DIGITS:
            gx = x + (cell - advance) / 2
            advance = cell
        if runs and runs[-1].font is font:
            runs[-1].glyphs.append(glyph)
            runs[-1].xs.append(gx)
        else:
            runs.append(Run(font, [glyph], [gx]))
        x += advance + (face.tracking if i < len(text) - 1 else 0.0)
    return runs, x

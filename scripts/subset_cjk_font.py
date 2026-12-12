"""Make the bundled Traditional Chinese fallback font from Noto Sans TC.

The overlay's titles may be written in Traditional Chinese; B612 and Barlow
have no CJK glyphs, so text falls back to this face for the characters they
lack. The full variable Noto Sans TC is about 12 MB; this keeps one weight
(Medium, wght 500) and the characters a title needs:

- the 5401 frequently used hanzi of Big5 level 1 (bytes A440-C67E), which
  cover everyday Traditional Chinese text;
- CJK symbols and punctuation, full-width forms, bopomofo, general
  punctuation and printable ASCII.

Characters outside the subset are looked up in the system's fonts at run time.

    uv run python scripts/subset_cjk_font.py NotoSansTC[wght].ttf \
        src/flight_replay/hud/fonts/NotoSansTC-Medium-Big5.ttf

The source is google/fonts, ofl/notosanstc (SIL Open Font License 1.1). The
subsetter is HarfBuzz's (uharfbuzz, installed with the scene extra).
"""

from __future__ import annotations

import sys
from pathlib import Path


def big5_level1() -> list[int]:
    out = []
    for lead in range(0xA4, 0xC7):
        for trail in list(range(0x40, 0x7F)) + list(range(0xA1, 0xFF)):
            if (lead, trail) > (0xC6, 0x7E):
                break
            try:
                ch = bytes([lead, trail]).decode("big5")
            except UnicodeDecodeError:
                continue
            out.append(ord(ch))
    return out


def codepoints() -> set[int]:
    cps = set(big5_level1())
    for lo, hi in ((0x20, 0x7E), (0xA0, 0xFF), (0x2000, 0x206F), (0x3000, 0x303F), (0x3100, 0x312F),
                   (0xFF00, 0xFFEF)):  # fmt: skip
        cps.update(range(lo, hi + 1))
    return cps


def main(src: str, dst: str) -> None:
    import uharfbuzz as hb

    face = hb.Face(hb.Blob.from_file_path(src))
    inp = hb.SubsetInput()
    for cp in sorted(codepoints()):
        inp.unicode_set.add(cp)
    inp.pin_axis_location(face, "wght", 500.0)
    out = hb.subset(face, inp)
    Path(dst).write_bytes(out.blob.data)
    print(f"wrote {dst}: {Path(dst).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])

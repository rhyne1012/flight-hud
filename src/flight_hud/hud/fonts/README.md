# Bundled fonts

All three are under the SIL Open Font License 1.1.

**B612** Regular and Bold, designed for aircraft cockpit displays: the HUD's
face and the overlay's data blocks.

- Source: https://github.com/polarsys/b612, commit
  48ac6ba67ecab8123e8e36d6aa05367db0c7b638 (`fonts/ttf/`)
- Copyright 2012 The B612 Project Authors
- Licence: [OFL.txt](OFL.txt). The files are unmodified.

**Barlow Semi Condensed Medium**: the 3D scene overlay's title and clock.

- Source: https://github.com/google/fonts, `ofl/barlowsemicondensed/`
- Copyright 2017 The Barlow Project Authors
- Licence: [OFL-Barlow.txt](OFL-Barlow.txt). The file is unmodified.

**Noto Sans TC**, Medium, subset (`NotoSansTC-Medium-Big5.ttf`, 1.9 MB): the
fallback for Traditional Chinese text in overlay titles. Made from the
variable font by `scripts/subset_cjk_font.py`: weight fixed at 500, and only
the 5401 frequent hanzi of Big5 level 1, CJK and full-width punctuation,
bopomofo, Latin-1 and general punctuation kept. Characters outside it are
taken from the system's fonts.

- Source: https://github.com/google/fonts, `ofl/notosanstc/`
  (`NotoSansTC[wght].ttf`)
- Copyright 2014-2021 Adobe, with Reserved Font Name "Source" (not used here)
- Licence: [OFL-NotoSansTC.txt](OFL-NotoSansTC.txt). This is a modified
  version (a subset) under section 3 of the licence.

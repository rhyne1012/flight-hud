# Working rules for this repository

- Read `docs/DESIGN.md`, `docs/ARCHITECTURE.md` and `docs/ROADMAP.md` before
  changing anything. Work one roadmap stage at a time.
- All documentation, code comments and commit messages are in English. The
  only translation is `README.zh-TW.md`; update it when `README.md` changes.
- Never commit flight logs, footage, map tiles or anything derived from them
  that shows real positions. Tests use synthetic data. Images in the
  repository (README, docs) are illustrations from the simulated flight:
  maps in them are track only. The one exception, approved by the user on
  2026-12-11, is the README demo from the development flight's log 210–240 s
  (no map, no coordinates): one still of the HUD over the onboard video
  (`docs/images/real-flight.jpg`) and a GIF of the log over the synthetic
  background (`docs/images/real-flight-data.gif`). No video of the real
  footage anywhere on GitHub, nothing else from it, never the whole flight.
  A second exception, approved by the user on 2026-12-12: screenshots and
  short GIF excerpts of the simulated duel and fleet runs may appear in the
  README (`docs/images/duel*`, `fleet*`, `compare.jpg`), including the
  aircraft model's appearance and the titles as rendered. The data files
  and model files themselves never enter the repository, and no picture
  shows a map, latitude or longitude.
  A third, approved by the user on 2026-12-12: an animation of the HUD drawn
  from the anchor log `tests/anchors/stab-30s` over the synthetic sky and
  ground (`docs/images/hud.webp`) is shown in the README. It replaces the
  GIF of the first exception in the README; the still of the first
  exception stays.
  The four GIFs of release 0.4.0 stay in `docs/images/` although the README
  no longer shows them: the 0.4.0 page on PyPI links to them on `main`.
  Remove them once a later release's page has replaced it.
  The description PyPI shows is fixed at each release and links to pictures
  on `main`: do not rename or remove a picture a released README shows
  without releasing again.
  Anchor logs (`tests/anchors/`, approved by the user on 2026-12-11) are the
  only flight logs in the repository: a few tens of seconds cut with
  `scripts/make_anchor.py`, which keeps no latitude, longitude, GPS or home
  position. See `tests/anchors/README.md`.
- Use this project's own environment (`uv sync`, `uv run ...`). Do not borrow
  another project's environment.
- Regenerable working files (inputs copied for development, caches, renders)
  live outside the repository, in the directory named by `FLIGHT_REPLAY_DATA`.
- HUD elements draw only through `hud/draw.py` helpers so that every stroke
  and glyph has an outline.
- Every instrument must stay selectable and extendable (the user's rule):
  each element is optional in the layout; variants of an instrument are
  options of one element, and unchosen variants are kept; every option has a
  help comment so `flight-replay hud elements` lists it; new element types
  can be added as extensions. See ARCHITECTURE "Adding an element".
- Do not copy code from other overlay tools.

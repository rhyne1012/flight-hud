# Working rules for this repository

- Read `docs/DESIGN.md`, `docs/ARCHITECTURE.md` and `docs/ROADMAP.md` before
  changing anything. Work one roadmap stage at a time.
- All documentation, code comments and commit messages are in English. The
  only translation is `README.zh-TW.md`; update it when `README.md` changes.
- Never commit flight logs, footage, map tiles or anything derived from them
  that shows real positions. Tests use synthetic data.
- Use this project's own environment (`uv sync`, `uv run ...`). Do not borrow
  another project's environment.
- Regenerable working files (inputs copied for development, caches, renders)
  live outside the repository, in the directory named by `FLIGHT_HUD_DATA`.
- HUD elements draw only through `hud/draw.py` helpers so that every stroke
  and glyph has an outline.
- Do not copy code from other overlay tools.

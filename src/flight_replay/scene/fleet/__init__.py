"""Fleet scenes: many flights of one aircraft from a track file in local metres
(docs/SCENE.md, "Fleet"; the input contract is docs/TRACKS.md).

- ``config.py``: the scene file's fleet tables ([tracks], [fleet],
  [annotations], [[panel]], [[reference]]) and ``FleetScene``;
- ``style.py``: colour and opacity of every flight at a time (no GPU);
- ``renderer.py``: instanced aircraft, batched trails and ribbons, shadows;
- ``annotate.py``: title, clock, legend, counters and labels in 2D;
- ``compose.py``: panels side by side with captions and one clock.
"""

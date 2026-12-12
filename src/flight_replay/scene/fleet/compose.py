"""A fleet scene's frame: one picture, or panels side by side, with the 2D layer.

Panels share the scene's time: each is rendered at its own size by its own
``FleetRenderer`` (its own flights, colours and camera) and copied into one
frame with a gap between them; the annotations (one title and clock for
the frame; a caption, counters and labels per panel; one legend, or one
per panel when the panels' colours mean different things) are drawn over
the whole frame. ``FleetComposer`` offers what the frame loop needs
of a renderer (``render``, ``size``, ``director``), so ``scene/clip.py``
renders fleet clips unchanged.
"""

from __future__ import annotations

import numpy as np

from flight_replay.scene.fleet.annotate import Annotator, PanelState
from flight_replay.scene.fleet.renderer import FleetRenderer
from flight_replay.scene.fleet.style import hex_rgb


class FleetComposer:
    """``models`` holds each panel's model (a panel may set its own
    ``[fleet] model`` and ``triangles``)."""

    def __init__(self, scene, models: list, supersample: float = 2.0) -> None:
        self.scene = scene
        cfg = scene.config
        self.size = scene.size
        comp = cfg.comparison
        self.rects = scene.panel_rects()
        self.renderers = [
            FleetRenderer(p, m, p.config.model_config_for(p.config.fleet.model).scale,
                          (r[2] - r[0], r[3] - r[1]), cfg.environment, supersample)
            for p, m, r in zip(scene.panels, models, self.rects, strict=True)
        ]  # fmt: skip
        self.director = self.renderers[0].director
        self.gap_rgb = np.array([*(np.round(hex_rgb(comp.gap_color) * 255)), 255], np.uint8)
        ann = cfg.annotations
        self.annotator = Annotator(ann, self.size, scene.legends()) if ann.show else None

    def view(self, t: float):
        return self.renderers[0].view(t)

    def render(self, t: float) -> np.ndarray:
        """The frame at scene time ``t``, (H, W, 4) uint8 RGBA."""
        w, h = self.size
        if len(self.renderers) == 1:
            frame = np.array(self.renderers[0].render(t))
        else:
            frame = np.empty((h, w, 4), np.uint8)
            frame[:] = self.gap_rgb
            for r, (x0, y0, x1, y1) in zip(self.renderers, self.rects, strict=True):
                frame[y0:y1, x0:x1] = r.render(t)
        if self.annotator is None:
            return frame
        states = [
            PanelState(rect, p.caption, p, r.last_view, r.last_opacity, r.last_positions)
            for rect, p, r in zip(self.rects, self.scene.panels, self.renderers, strict=True)
        ]
        shown = t + self.scene.t0 if self.scene.config.annotations.clock.time == "file" else t
        return self.annotator.draw(
            frame, t, shown, states, self.scene.config.comparison.caption_cap
        )

    def submit(self, t: float, coverage: bool = False) -> None:
        """The clip's two-step frame (``SceneRenderer.submit``/``collect``):
        a fleet frame is composed in one go, so this only notes the time."""
        self._submitted = t

    def collect(self, out: np.ndarray | None = None) -> np.ndarray:
        """The frame noted by ``submit``, written into ``out`` when given."""
        frame = self.render(self._submitted)
        if out is None:
            return frame
        out[...] = frame
        return out

    @property
    def draw_calls(self) -> int:
        return sum(r.draw_calls for r in self.renderers)

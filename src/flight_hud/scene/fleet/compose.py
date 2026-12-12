"""A fleet scene's frame: one picture, or panels side by side, with the 2D layer.

Panels share the scene's time: each is rendered at its own size by its own
``FleetRenderer`` (its own flights, colours and camera) and copied into one
frame with a gap between them; the annotations (one title and clock for
the frame; a caption, counters and labels per panel; one legend) are drawn
over the whole frame. ``FleetComposer`` offers what the frame loop needs
of a renderer (``render``, ``size``, ``director``), so ``scene/clip.py``
renders fleet clips unchanged.
"""

from __future__ import annotations

import numpy as np

from flight_hud.scene.fleet.annotate import Annotator, PanelState
from flight_hud.scene.fleet.renderer import FleetRenderer
from flight_hud.scene.fleet.style import hex_rgb

REFERENCE_HEIGHT = 1080.0


def panel_rects(width: int, height: int, count: int, gap: float) -> list[tuple[int, int, int, int]]:
    """Pixel rectangles (x0, y0, x1, y1) of ``count`` panels in a row."""
    g = round(gap)
    inner = width - g * (count - 1)
    edges = [round(inner * k / count) for k in range(count + 1)]
    return [(edges[k] + g * k, 0, edges[k + 1] + g * k, height) for k in range(count)]


class FleetComposer:
    def __init__(self, scene, model, supersample: float = 2.0) -> None:
        self.scene = scene
        cfg = scene.config
        self.size = scene.size
        w, h = self.size
        u = h / REFERENCE_HEIGHT
        comp = cfg.comparison
        self.rects = panel_rects(w, h, len(scene.panels), comp.gap * u)
        scale = cfg.model_config_for(cfg.fleet.model).scale
        self.renderers = [
            FleetRenderer(p, model, scale, (r[2] - r[0], r[3] - r[1]), cfg.environment, supersample)
            for p, r in zip(scene.panels, self.rects, strict=True)
        ]
        self.director = self.renderers[0].director
        self.gap_rgb = np.array([*(np.round(hex_rgb(comp.gap_color) * 255)), 255], np.uint8)
        ann = cfg.annotations
        legend = None
        if ann.show:
            legend = scene.panels[0].style.legend(ann.legend.title)
        self.annotator = Annotator(ann, self.size, legend) if ann.show else None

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

    @property
    def draw_calls(self) -> int:
        return sum(r.draw_calls for r in self.renderers)

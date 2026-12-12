"""The 2D information layer of the 3D scene (docs/SCENE.md, "Overlay").

- the duel's scoring rule and timeline are in ``scene/scoring.py``, shared with the cones;
- ``measure.py``: every quantity shown, measured once over the file;
- ``hold.py``: digits rounded, held against flicker, at most 4 changes a second;
- ``state.py``: readouts and scoring states as shown;
- ``placement.py``: where labels and the readout go, planned over the file;
- ``look.py`` and ``elements.py``: the variants and how each element is drawn;
- ``config.py``: the scene file's [overlay] table;
- ``layer.py``: ``Overlay``, all of it over one rendered frame.
"""

from flight_replay.scene.overlay.config import OverlayConfig
from flight_replay.scene.overlay.layer import Member, Overlay

__all__ = ["Member", "Overlay", "OverlayConfig"]

"""The scoring cone of a one-on-one dogfight, as a translucent volume.

The rule (the duel referee): an aircraft scores while its opponent is

- within ``half_angle_deg`` (strictly less) of its nose, the body x axis,
  which depends on pitch and heading only, not on roll; and
- at a straight-line distance from ``near_m`` to ``far_m`` (both included).

So the zone is a cone with its apex at the aircraft, cut by two spheres
round the apex: its ends are spherical caps, not flat discs. Nearer than
``near_m`` does not score and is not drawn. Scoring time adds up while the
condition holds; one second of it wins. The rule and who scores when are
not decided here: both come from the scene's one scoring timeline
(``scene/scoring.py``), which the overlay and `scene events` read too; a
cone only smooths how a change of state looks (``ramp_s``).

The volume is drawn by a small shader of its own: for every pixel it
follows the view ray through the zone and adds up a density along it, so
the picture depends on how much of the zone the eye looks through. Each
*look* (``LOOKS``) is a set of densities, colours and thin lines; they are
candidates of a look study and are chosen by name. How the scoring state
shows on top of a look is a *state* treatment (``STATES``), also chosen by
name: green while scoring, or the owner's colour deepening, optionally with
the time on target filling the zone or a ring at the target's range.

Every ray is split into a front half, drawn by the near side of the
enclosing shape, and a back half, drawn by its far side. Both are depth
tested, so an aircraft inside the zone hides the back half and is covered by
the front half only. The camera may be inside the zone. The ground clips the
zone where the two meet.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import ClassVar

import numpy as np

from flight_replay.scene.frames import NED_TO_WORLD, ned_to_world, srgb_to_linear
from flight_replay.scene.scoring import ScoringRule, ScoringTimeline, resolve_pair
from flight_replay.scene.scoring import in_zone as rule_in_zone

SEGMENTS = 96  # sides of the enclosing shape
RING_POINTS = 129
GREEN = "#3fbf6a"  # scoring now: the flight-deck colour for an engaged mode
WIN_WHITE = "#ffffff"


@dataclass(frozen=True)
class ConeGeometry:
    """The zone, in metres and degrees (the referee's ``ang_max``, ``d_min``,
    ``d_max``). ``caps`` is ``"sphere"`` (the rule) or ``"flat"`` (end discs
    at those distances along the axis, as the old replay add-on drew them)."""

    half_angle_deg: float = 10.0
    near_m: float = 20.0
    far_m: float = 40.0
    caps: str = "sphere"

    def __post_init__(self) -> None:
        if not 0 < self.half_angle_deg < 60:
            raise ValueError("half_angle_deg must be between 0 and 60")
        if not 0 < self.near_m < self.far_m:
            raise ValueError("need 0 < near_m < far_m")
        if self.caps not in ("sphere", "flat"):
            raise ValueError("caps must be 'sphere' or 'flat'")

    @classmethod
    def from_rule(cls, rule: ScoringRule) -> ConeGeometry:
        """The zone of a scoring rule, as drawn."""
        return cls(rule.half_angle_deg, rule.min_range_m, rule.max_range_m, rule.caps)

    def rule(self, win_s: float = 1.0) -> ScoringRule:
        return ScoringRule(self.half_angle_deg, self.near_m, self.far_m, win_s, self.caps)

    @property
    def half_angle(self) -> float:
        return float(np.radians(self.half_angle_deg))

    def rim(self, distance: float) -> tuple[float, float]:
        """Axial position and radius of the zone's edge circle at a distance."""
        a = self.half_angle
        if self.caps == "flat":
            return distance, distance * np.tan(a)
        return distance * np.cos(a), distance * np.sin(a)


# --- the rule ---------------------------------------------------------------


def nose_axis(r_body_earth: np.ndarray) -> np.ndarray:
    """Unit nose direction(s), NED, from body-to-earth rotation(s) (..., 3, 3)."""
    return np.asarray(r_body_earth, dtype=np.float64)[..., :, 0]


def off_angle(apex: np.ndarray, axis: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Angle (rad) between the axis and the line from the apex to the point."""
    los = np.asarray(point, dtype=np.float64) - np.asarray(apex, dtype=np.float64)
    d = np.linalg.norm(los, axis=-1)
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax, axis=-1, keepdims=True)
    c = np.sum(los * ax, axis=-1) / np.maximum(d, 1e-6)
    return np.arccos(np.clip(c, -1.0, 1.0))


def in_zone(
    apex: np.ndarray, axis: np.ndarray, point: np.ndarray, geometry: ConeGeometry | None = None
) -> np.ndarray:
    """Whether the point is in the zone, by the scoring rule
    (``scene/scoring.py``; any one frame of axes, the same for all three
    arguments)."""
    g = geometry or ConeGeometry()
    los = np.asarray(point, dtype=np.float64) - np.asarray(apex, dtype=np.float64)
    off = np.degrees(off_angle(apex, axis, point))
    return rule_in_zone(off, np.linalg.norm(los, axis=-1), g.rule())


def scoring_level(scoring: ScoringTimeline, i: int, t: float, ramp_s: float = 0.15) -> float:
    """How far aircraft ``i``'s scoring state has changed at time ``t``, 0 to
    1: the share of the last ``ramp_s`` seconds in which it scored, so a
    change takes that long and needs no memory of earlier frames. Only the
    look is smoothed; whether it scores is the timeline's."""
    times = np.linspace(t - ramp_s, t, 16) if ramp_s > 0 else np.array([t])
    flags = scoring.scoring_at(i, times) & (times >= scoring.t[0] - 1e-9)
    return float(np.mean(flags))


# --- looks -------------------------------------------------------------------


@dataclass(frozen=True)
class ConeLook:
    """How the zone is drawn. Densities are per metre of view ray (an optical
    depth of 1 lets 37 % of the light behind through).

    - ``body``: density inside the zone; seen through, the opacity grows with
      the length of the ray inside it (thickest through the middle, nothing
      at the silhouette). ``core`` > 0 thins it towards the wall as
      (1 - u^2)^core, u = angle off the axis / half angle.
    - ``shell``: density in a layer ``shell_width`` (fraction of the half
      angle) inside the wall; seen edge-on it is thick, so it draws a rim.
    - ``far_fade``: density at the far end relative to the near end.
    - ``soft``: edge softness: radial (fraction of the half angle), near and
      far (metres).
    - ``cap``: density in a layer ``cap_width`` metres thick just inside each
      end cap (the far one times ``cap_far``), so the two ends read as
      surfaces.
    - ``band``: opacity of a soft outline where the view ray only grazes
      the side wall (closest to the axis beyond 1 - ``band_width`` of the
      half angle), in the edge colour; it depends on the view, so it marks
      the silhouette without clouding the inside as a shell does face-on.
    - ``tint``: 0 neutral white, 1 the owner's colour; ``scoring_gain``
      multiplies the densities while scoring, when the colour turns green.
    - ``edge``: colour of the shell and the cap layers ("" = the fill
      colour); a grey-blue darker than the fill dims a bright sky or haze
      behind the outline instead of whitening it. ``edge_tint`` mixes the
      owner's colour into it.
    - lines (screen pixels wide; alpha 0 = none): rings round the zone at
      ``rings`` (metres), the two silhouette lines along its side, and a
      faint axis from the nose to the near end.
    """

    body: float = 0.0
    core: float = 0.0
    shell: float = 0.0
    shell_width: float = 0.15
    far_fade: float = 0.5
    cap: float = 0.0
    cap_width: float = 0.8
    cap_far: float = 0.7
    band: float = 0.0
    band_width: float = 0.12
    soft: tuple[float, float, float] = (0.04, 0.3, 1.5)
    tint: float = 0.0
    neutral: str = "#f4f6f8"
    edge: str = ""
    edge_tint: float = 0.0
    scoring_gain: float = 1.5
    green_mix: float = 0.75
    rings: tuple[float, ...] = (20.0, 40.0)
    ring_alpha: float = 0.0
    ring_width: float = 1.2
    ring_back: float = 0.35  # alpha of the far side of a ring relative to the near side
    silhouette_alpha: float = 0.0
    axis_alpha: float = 0.0
    steps: int = 48
    note: str = ""


LOOKS: dict[str, ConeLook] = {
    "veil": ConeLook(
        body=0.026,
        far_fade=0.5,
        soft=(0.03, 0.25, 1.0),
        tint=0.15,
        neutral="#e4e8ec",
        rings=(20.0, 40.0),
        ring_alpha=0.6,
        ring_width=1.1,
        steps=24,
        note="quiet neutral veil, opacity from the path length; thin rings at 20 and 40 m",
    ),
    "mist": ConeLook(
        body=0.06,
        core=0.8,
        far_fade=0.35,
        soft=(0.06, 1.0, 5.0),
        tint=0.2,
        neutral="#eceeed",
        scoring_gain=1.3,
        rings=(20.0, 40.0),
        ring_alpha=0.28,
        ring_width=1.0,
        ring_back=0.2,
        steps=32,
        note="soft core thinning to nothing at the wall and the far end; faint end rings",
    ),
    "tinted": ConeLook(
        body=0.03,
        far_fade=0.45,
        soft=(0.03, 0.25, 1.5),
        tint=0.55,
        rings=(20.0, 30.0, 40.0),
        ring_alpha=0.5,
        ring_width=1.0,
        axis_alpha=0.5,
        steps=24,
        note="owner colour at low saturation, path-length opacity; rings at 20/30/40 m "
        "and a faint axis from the nose",
    ),
    "outline": ConeLook(
        body=0.01,
        far_fade=0.6,
        soft=(0.02, 0.2, 0.8),
        tint=0.35,
        rings=(20.0, 40.0),
        ring_alpha=0.75,
        ring_width=1.2,
        silhouette_alpha=0.6,
        steps=16,
        note="technical outline: silhouette lines and end rings over a faint fill",
    ),
    "rim": ConeLook(
        body=0.003,
        shell=0.35,
        shell_width=0.06,
        far_fade=0.5,
        soft=(0.03, 0.3, 1.5),
        tint=0.5,
        rings=(20.0, 40.0),
        ring_alpha=0.35,
        ring_width=1.0,
        note="Fresnel-like shell, clear centre and dense silhouette (for comparison)",
    ),
    # Round two: misty like veil, but the shape reads in one still.
    "haze": ConeLook(
        body=0.028,
        far_fade=0.9,
        cap=0.035,
        cap_width=1.0,
        band=0.16,
        band_width=0.16,
        soft=(0.03, 0.25, 1.0),
        tint=0.3,
        neutral="#d4dbe2",
        edge="#8e9aa8",
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.6,
        ring_width=1.2,
        steps=32,
        note="veil made clearer: even mist along the length, a faint grey-blue outline and caps",
    ),
    "capped": ConeLook(
        body=0.024,
        far_fade=0.9,
        cap=0.12,
        cap_width=1.0,
        band=0.2,
        band_width=0.14,
        soft=(0.03, 0.25, 1.0),
        tint=0.35,
        neutral="#d4dbe2",
        edge="#7d8a99",
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.75,
        ring_width=1.5,
        ring_back=0.3,
        steps=40,
        note="even mist with denser layers at the 20 and 40 m caps and firmer end rings",
    ),
    "contour": ConeLook(
        body=0.022,
        far_fade=0.9,
        cap=0.07,
        cap_width=1.0,
        band=0.3,
        band_width=0.1,
        soft=(0.03, 0.25, 1.0),
        tint=0.35,
        neutral="#d4dbe2",
        edge="#718091",
        edge_tint=0.15,
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.7,
        ring_width=1.3,
        silhouette_alpha=0.3,
        steps=40,
        note="mist with a soft grey-blue outline, cap layers, rings and faint silhouette lines",
    ),
    "sheath": ConeLook(
        body=0.01,
        far_fade=0.85,
        cap=0.05,
        cap_width=1.0,
        band=0.42,
        band_width=0.22,
        soft=(0.03, 0.3, 1.0),
        tint=0.3,
        neutral="#dde2e7",
        edge="#8d99a6",
        edge_tint=0.12,
        scoring_gain=1.25,
        rings=(20.0, 40.0),
        ring_alpha=0.55,
        ring_width=1.2,
        steps=40,
        note="rim made soft: a broad grey outline instead of a bright shell, a clear inside",
    ),
}


def _linear(color: str) -> np.ndarray:
    c = color.lstrip("#")
    srgb = np.array([int(c[i : i + 2], 16) for i in (0, 2, 4)]) / 255.0
    return srgb_to_linear(srgb)


def edge_color(look: ConeLook, owner: str, level: float) -> np.ndarray:
    """Colour (linear RGB) of the shell and the cap layers."""
    if not look.edge:
        return look_colors(look, owner, level)[0]
    base = _linear(look.edge)
    idle = np.clip(base + (_linear(owner) - base) * look.edge_tint, 0.0, 1.0)
    green = base + (_linear(GREEN) - base) * look.green_mix
    return idle + (green - idle) * level


def look_colors(look: ConeLook, owner: str, level: float, won: bool = False):
    """Fill colour and line colour (linear RGB) and the density gain."""
    neutral = _linear(look.neutral)
    # Low saturation: the owner's colour mixed into a light neutral.
    idle = neutral + (_linear(owner) * 1.6 - neutral) * look.tint * 0.6
    idle = np.clip(idle, 0.0, 1.0)
    green = neutral + (_linear(GREEN) - neutral) * look.green_mix
    fill = idle + (green - idle) * level
    line_idle = neutral + (_linear(owner) - neutral) * min(1.0, look.tint * 1.2)
    line = line_idle + (_linear(GREEN) - line_idle) * level
    gain = 1.0 + (look.scoring_gain - 1.0) * level
    return fill, line, gain


# --- state treatments ------------------------------------------------------------


@dataclass(frozen=True)
class ConeState:
    """How the scoring state shows on a look.

    - ``owner``: False keeps the look's own treatment (its colour turns green
      while scoring, ``look_colors``); True draws the zone in its owner's
      colour: ``deep`` is that colour with its lightness raised until its
      luminance is at least ``deep_luma`` (a dark blue reads on dark fields
      that way), keeping hue and saturation.
    - idle: the deep colour mixed into ``neutral`` (a plain light grey, so a
      pale tint keeps the hue) by ``idle_tint``,
      densities times ``idle_weight`` (below 1: quieter than the look).
    - scoring: the deep colour mixed into the neutral by ``scoring_tint``,
      densities times ``scoring_weight``; the change takes ``ramp_s``.
    - ``fill``: the summed time on target, as a share of the winning time,
      fills the zone from the near end towards the far end in the scoring
      colour, behind a thin ring in the deep colour (the front). The rest of
      the zone stays idle but wakes by ``fill_wake`` while scoring; the
      filled part keeps its colour while not scoring, at ``fill_rest``
      times the idle weight.
    - ``lock``: while scoring, a thin ring in the deep colour at the
      target's current range inside the zone.
    - ``ring_idle``: the look's ring opacity when idle, relative to scoring.
    - ``near_side``: density of the near half of the zone (the part between
      the eye and the middle of every view ray) relative to the far half. A
      target inside is seen through the near half only, so below 1 it keeps
      more of its own colour, while the far wall still shows the zone.
    """

    owner: bool = True
    deep_luma: float = 0.24
    neutral: str = "#f2f2f2"
    idle_tint: float = 0.45
    idle_weight: float = 1.0
    scoring_tint: float = 1.0
    scoring_weight: float = 2.2
    ramp_s: float = 0.1
    ring_idle: float = 0.6
    near_side: float = 0.45
    fill: bool = False
    fill_wake: float = 0.3
    fill_rest: float = 1.0
    lock: bool = False
    marker_alpha: float = 0.95
    marker_width: float = 1.6
    note: str = ""


STATES: dict[str, ConeState] = {
    "green": ConeState(
        owner=False,
        ramp_s=0.15,
        near_side=1.0,
        note="the look's colour turns green while scoring (the first treatment)",
    ),
    "deepen": ConeState(
        note="owner's colour, pale and thin when idle; deeper and denser while scoring",
    ),
    "fill": ConeState(
        fill=True,
        note="as deepen, and the time on target fills the zone from the near to the far "
        "end behind a thin ring: the cone is the gauge, full at the win",
    ),
    "lock": ConeState(
        lock=True,
        note="as deepen, and a thin ring at the target's range while scoring",
    ),
}


def _state(state: str | ConeState) -> ConeState:
    if isinstance(state, ConeState):
        return state
    if state not in STATES:
        raise ValueError(f"unknown cone state {state!r}; choose from {', '.join(STATES)}")
    return STATES[state]


def deep_color(owner: str, luma: float = 0.24) -> np.ndarray:
    """The owner's colour (linear RGB) with its lightness raised, hue and
    saturation kept, until its luminance reaches ``luma`` (unchanged if it
    already does)."""
    import colorsys

    c = owner.lstrip("#")
    h, lig, s = colorsys.rgb_to_hls(*(int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4)))
    weights = np.array([0.2126, 0.7152, 0.0722])

    def lin(lv: float) -> np.ndarray:
        return srgb_to_linear(np.array(colorsys.hls_to_rgb(h, lv, s)))

    if lin(lig) @ weights >= luma:
        return lin(lig)
    lo, hi = lig, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if lin(mid) @ weights >= luma else (mid, hi)
    return lin(hi)


@dataclass(frozen=True)
class StateColors:
    """What a state treatment gives the volume and the lines (linear RGB)."""

    body: np.ndarray  # fill colour of the zone (the unfilled part with ``fill``)
    edge: np.ndarray  # shell and cap layers
    gain: float  # density factor
    line: np.ndarray  # rings
    ring_alpha: float  # factor on the look's ring opacity
    filled: np.ndarray  # colour of the filled part (``fill``)
    filled_gain: float  # its density factor
    marker: np.ndarray  # the front ring or the range ring


def state_colors(look: ConeLook, state: str | ConeState, owner: str, level: float) -> StateColors:
    """Colours and density factors of a look under a state treatment at a
    scoring level (0 idle, 1 scoring)."""
    st = _state(state)
    if not st.owner:
        fill, line, gain = look_colors(look, owner, level)
        edge = edge_color(look, owner, level)
        return StateColors(fill, edge, gain, line, 1.0, fill, gain, line)
    neutral = _linear(st.neutral)
    deep = deep_color(owner, st.deep_luma)
    idle = neutral + (deep - neutral) * st.idle_tint
    hot = neutral + (deep - neutral) * st.scoring_tint
    line_idle = neutral + (deep - neutral) * min(1.0, st.idle_tint * 1.6)
    ring_alpha = st.ring_idle + (1.0 - st.ring_idle) * level
    if st.fill:
        wake = level * st.fill_wake
        body = idle + (hot - idle) * wake
        gain = st.idle_weight + (st.scoring_weight - st.idle_weight) * wake
        rest = st.idle_weight * st.fill_rest
        filled_gain = rest + (st.scoring_weight - rest) * level
        line = line_idle + (deep - line_idle) * level
        return StateColors(body, body, gain, line, ring_alpha, hot, filled_gain, deep)
    body = idle + (hot - idle) * level
    gain = st.idle_weight + (st.scoring_weight - st.idle_weight) * level
    line = line_idle + (deep - line_idle) * level
    return StateColors(body, body, gain, line, ring_alpha, body, gain, deep)


# --- the scene object ----------------------------------------------------------


def _basis(axis_world: np.ndarray) -> np.ndarray:
    """Rotation whose third column is the axis (local z -> axis)."""
    z = np.asarray(axis_world, dtype=np.float64)
    z = z / np.linalg.norm(z)
    helper = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class ScoringCone:
    """One aircraft's zone: the volume plus its thin lines, in one group.

    Add ``cone.group`` to a scene, then per frame call ``set_pose`` (apex and
    axis in world axes), ``set_state`` and ``set_camera``.
    """

    def __init__(
        self,
        owner_color: str,
        look: str | ConeLook = "veil",
        geometry: ConeGeometry | None = None,
        ground_y: float = 0.0,
        state: str | ConeState = "green",
    ) -> None:
        import pygfx as gfx

        if isinstance(look, str):
            if look not in LOOKS:
                raise ValueError(f"unknown cone look {look!r}; choose from {', '.join(LOOKS)}")
            look = LOOKS[look]
        self.look = look
        self.state = _state(state)
        self.geometry = geometry or ConeGeometry()
        self.owner_color = owner_color
        self.ground_y = ground_y
        self._rot = np.eye(3)
        self._apex = np.zeros(3)
        self._level = 0.0
        self._won = False
        self._fraction = 0.0
        self._target_range: float | None = None
        self._colors = state_colors(look, self.state, owner_color, 0.0)
        Volume, Material = _gfx_classes()
        self.material = Material()
        self.volume = Volume(self.material)
        # Drawn after the other see-through objects (the trails), which do
        # not write depth: a trail inside or behind the zone is seen through it.
        self.group = gfx.Group()
        self.group.render_order = 1
        self.group.add(self.volume)
        line = {"aa": True, "alpha_mode": "blend", "depth_write": False}
        g = self.geometry

        self._rings = []
        if look.ring_alpha > 0:
            phi = np.linspace(0, 2 * np.pi, RING_POINTS)
            self._ring_phi = phi
            for dist in look.rings:
                z, r = g.rim(dist)
                pos = np.stack([r * np.cos(phi), r * np.sin(phi), np.full_like(phi, z)], -1)
                obj = gfx.Line(
                    gfx.Geometry(
                        positions=pos.astype(np.float32),
                        colors=np.ones((len(phi), 4), np.float32),
                    ),
                    gfx.LineMaterial(thickness=look.ring_width, color_mode="vertex", **line),
                )
                self._rings.append((dist, obj))
                self.group.add(obj)
        self._silhouette = None
        if look.silhouette_alpha > 0:
            self._silhouette = gfx.Line(
                gfx.Geometry(
                    positions=np.zeros((4, 3), np.float32),
                    colors=np.ones((4, 4), np.float32),
                ),
                gfx.LineSegmentMaterial(thickness=look.ring_width, color_mode="vertex", **line),
            )
            self.group.add(self._silhouette)
        self._axis = None
        if look.axis_alpha > 0:
            n = 24
            pos = np.zeros((n, 3), np.float32)
            pos[:, 2] = np.linspace(0.0, g.rim(g.near_m)[0], n)
            self._axis = gfx.Line(
                gfx.Geometry(positions=pos, colors=np.ones((n, 4), np.float32)),
                gfx.LineMaterial(thickness=1.0, color_mode="vertex", **line),
            )
            self.group.add(self._axis)
        # The moving ring (the fill front or the target's range): a unit
        # circle at z = 1, scaled to its place.
        self._marker = None
        if self.state.fill or self.state.lock:
            phi = np.linspace(0, 2 * np.pi, RING_POINTS)
            self._marker_phi = phi
            pos = np.stack([np.cos(phi), np.sin(phi), np.ones_like(phi)], -1)
            self._marker = gfx.Line(
                gfx.Geometry(
                    positions=pos.astype(np.float32),
                    colors=np.zeros((len(phi), 4), np.float32),
                ),
                gfx.LineMaterial(thickness=self.state.marker_width, color_mode="vertex", **line),
            )
            self._marker.visible = False
            self.group.add(self._marker)
        self._apply()

    # -- per frame

    def set_pose(self, apex_world: np.ndarray, axis_world: np.ndarray) -> None:
        self._apex = np.asarray(apex_world, dtype=np.float64)
        self._rot = _basis(axis_world)
        m = np.eye(4)
        m[:3, :3] = self._rot
        m[:3, 3] = self._apex
        self.group.local.matrix = m

    def set_state(
        self,
        level: float,
        won: bool = False,
        fraction: float = 0.0,
        target_range: float | None = None,
    ) -> None:
        """``level`` 0 = not scoring, 1 = scoring (in between while it
        changes); ``fraction`` the time on target as a share of the winning
        time (the ``fill`` state); ``target_range`` the opponent's distance
        from the apex, metres (the ``lock`` state; None: no opponent)."""
        level = float(np.clip(level, 0.0, 1.0))
        fraction = float(np.clip(fraction, 0.0, 1.0))
        if (level, won, fraction) != (self._level, self._won, self._fraction):
            self._level, self._won, self._fraction = level, won, fraction
            self._colors = state_colors(self.look, self.state, self.owner_color, level)
            self._apply()
        self._target_range = target_range

    def fill_front(self) -> float | None:
        """Distance (m) of the fill front from the apex, or None: nothing
        filled, or not the ``fill`` state."""
        g = self.geometry
        if not self.state.fill or self._fraction <= 0.0:
            return None
        return g.near_m + self._fraction * (g.far_m - g.near_m)

    def _ring_front(self, local: np.ndarray, r: float, phi: np.ndarray) -> np.ndarray:
        """0 for the far side of a ring of radius ``r`` seen from the eye
        (cone axes), 1 for its near side."""
        phi_c = np.arctan2(local[1], local[0])
        rho_c = np.hypot(local[0], local[1])
        # The near side of the ring faces the camera: the ring point's
        # outward normal has a positive component towards the eye.
        facing = rho_c * np.cos(phi - phi_c) - r
        front = np.clip(0.5 + facing / max(abs(rho_c), r, 1e-3) * 4.0, 0.0, 1.0)
        if rho_c < r * 0.999 and local[2] > 0:
            front[:] = 1.0  # looking from inside the cone: all of it is near
        return front

    def set_camera(self, eye_world: np.ndarray) -> None:
        """Shade the far side of the rings and place the silhouette lines."""
        local = self._rot.T @ (np.asarray(eye_world, dtype=np.float64) - self._apex)
        sc = self._colors
        line = sc.line
        lk = self.look
        for dist, obj in self._rings:
            front = self._ring_front(local, self.geometry.rim(dist)[1], self._ring_phi)
            alpha = lk.ring_alpha * sc.ring_alpha * (lk.ring_back + (1 - lk.ring_back) * front)
            col = line
            if self._won and dist == max(lk.rings):
                col, alpha = _linear(WIN_WHITE), np.maximum(alpha, 0.9)
            buf = obj.geometry.colors
            buf.data[:, :3] = col
            buf.data[:, 3] = alpha
            buf.update_full()
        if self._marker is not None:
            self._place_marker(local)
        if self._silhouette is not None:
            self._place_silhouette(local, line)
        if self._axis is not None:
            buf = self._axis.geometry.colors
            n = len(buf.data)
            buf.data[:, :3] = line
            buf.data[:, 3] = lk.axis_alpha * np.linspace(0.15, 1.0, n) ** 1.5
            buf.update_full()

    def _place_marker(self, eye_local: np.ndarray) -> None:
        """The fill front, or the ring at the target's range while scoring."""
        g, st, obj = self.geometry, self.state, self._marker
        dist, weight = None, 0.0
        if st.fill:
            front = self.fill_front()
            if front is not None and not self._won and self._fraction < 1.0:
                dist, weight = front, 0.35 + 0.65 * self._level
        elif self._target_range is not None and self._level > 0.0:
            dist = float(np.clip(self._target_range, g.near_m, g.far_m))
            weight = self._level
        if dist is None or weight <= 0.0:
            obj.visible = False
            return
        z, r = g.rim(dist)
        obj.local.scale = (r, r, z)
        obj.visible = True
        front = self._ring_front(eye_local, r, self._marker_phi)
        back = self.look.ring_back
        buf = obj.geometry.colors
        buf.data[:, :3] = self._colors.marker
        buf.data[:, 3] = st.marker_alpha * weight * (back + (1 - back) * front)
        buf.update_full()

    def _place_silhouette(self, eye_local: np.ndarray, color: np.ndarray) -> None:
        g, lk = self.geometry, self.look
        rho = np.hypot(eye_local[0], eye_local[1])
        c = np.tan(g.half_angle) * eye_local[2] / max(rho, 1e-6)
        pos = self._silhouette.geometry.positions
        cols = self._silhouette.geometry.colors
        if abs(c) >= 1.0:  # seen along the axis: no side outline
            cols.data[:, 3] = 0.0
            cols.update_full()
            return
        phi_c = np.arctan2(eye_local[1], eye_local[0])
        zn, rn = g.rim(g.near_m)
        zf, rf = g.rim(g.far_m)
        for k, sign in enumerate((1.0, -1.0)):
            phi = phi_c + sign * np.arccos(c)
            u = np.array([np.cos(phi), np.sin(phi), 0.0])
            pos.data[2 * k] = u * rn + np.array([0, 0, zn])
            pos.data[2 * k + 1] = u * rf + np.array([0, 0, zf])
        pos.update_full()
        cols.data[:, :3] = color
        cols.data[:, 3] = lk.silhouette_alpha * np.array([1.0, 0.55, 1.0, 0.55])
        cols.update_full()

    def _apply(self) -> None:
        lk, g, sc = self.look, self.geometry, self._colors
        gain = sc.gain
        front = self.fill_front()
        m = self.material
        m.set(
            geo=(np.tan(g.half_angle), g.near_m, g.far_m, 1.0 if g.caps == "flat" else 0.0),
            soft=(*lk.soft, self.ground_y),
            dens=(lk.body * gain, lk.shell * gain, lk.shell_width, lk.far_fade),
            prof=(lk.core, float(lk.steps), lk.band_width, 0.0),
            caps=(lk.cap * gain, lk.cap_width, lk.cap_far, lk.band),
            color=(*sc.body, 1.0),
            edge=(*sc.edge, 1.0),
            filled=(*sc.filled, 1.0),
            # Front distance (negative: nothing filled), density relative to
            # the rest, softness of the front (m); the near half's density.
            fill=(
                -1.0 if front is None else front,
                sc.filled_gain / max(gain, 1e-6),
                0.25,
                self.state.near_side,
            ),
        )


def attach_cones(
    renderer,
    look: str | ConeLook = "veil",
    geometry: ConeGeometry | None = None,
    colors: list[str] | None = None,
    ramp_s: float | None = None,
    state: str | ConeState = "green",
    win_s: float = 1.0,
    scoring: ScoringTimeline | None = None,
) -> list[ScoringCone]:
    """A cone for every aircraft of a ``SceneRenderer``, kept up to date at
    every frame (the renderer's ``updaters``). The state comes from
    ``scoring``, the scene's scoring timeline (who scores, the summed time,
    the win, the pair); without one, one is made for the renderer's first
    two aircraft from ``geometry`` and ``win_s`` (the file's scoring channels
    when both have them). ``ramp_s`` is the time a change of state takes on
    the look (default: the state treatment's). The target of each aircraft
    of the pair is the other one; the others' cones stay idle. The ground is
    the renderer's world height zero."""
    st = _state(state)
    ramp = st.ramp_s if ramp_s is None else ramp_s
    if scoring is None:
        acs = renderer.aircraft
        keys = [ac.key or str(i) for i, ac in enumerate(acs)]
        scoring = ScoringTimeline(
            keys, [ac.flight for ac in acs],
            [lambda times, ac=ac: ac.poses(times, renderer.origin) for ac in acs],
            max(ac.flight.duration for ac in acs), resolve_pair(keys, None),
            (geometry or ConeGeometry()).rule(win_s),
        )  # fmt: skip
    win = scoring.rule.win_s
    cones = []
    for i, ac in enumerate(renderer.aircraft):
        cone = ScoringCone(colors[i] if colors else ac.color, look, geometry, 0.0, st)
        renderer.scene.add(cone.group)
        cones.append(cone)

    def update(t: float) -> None:
        eye = np.asarray(renderer.camera.local.position, dtype=np.float64)
        poses = [ac.poses(np.array([t]), renderer.origin) for ac in renderer.aircraft]
        for i, cone in enumerate(cones):
            ned, rot = poses[i]
            ok = bool(np.isfinite(ned).all())
            cone.group.visible = ok
            if not ok:
                continue
            o = scoring.opponent(i)
            target = None
            if o is not None and np.isfinite(poses[o][0]).all():
                target = float(np.linalg.norm(poses[o][0][0] - ned[0]))
            won = scoring.won(i, t)
            cone.set_pose(ned_to_world(ned[0]), NED_TO_WORLD @ nose_axis(rot[0]))
            cone.set_state(
                scoring_level(scoring, i, t, ramp),
                won,
                1.0 if won else float(np.clip(scoring.score_at(i, t) / win, 0.0, 1.0)),
                target,
            )
            cone.set_camera(eye)

    renderer.updaters.append(update)
    return cones


def with_look(name: str, **changes) -> ConeLook:
    """A named look with some fields changed (for trying variants)."""
    return replace(LOOKS[name], **changes)


def with_state(name: str, **changes) -> ConeState:
    """A named state treatment with some fields changed (for trying variants)."""
    return replace(STATES[name], **changes)


# --- the GPU side ----------------------------------------------------------------


@lru_cache(maxsize=1)
def _gfx_classes():
    """The world object, material and shader of the volume. Made on first
    use so that this module can be imported without the graphics library."""
    import pygfx as gfx
    import wgpu
    from pygfx.renderers.wgpu import BaseShader, Binding, register_wgpu_render_function

    class ConeVolumeMaterial(gfx.Material):
        """Uniforms of the volume; blended with premultiplied colour."""

        uniform_type: ClassVar[dict[str, str]] = dict(
            gfx.Material.uniform_type,
            geo="4xf4",  # tan(half angle), near, far, flat caps
            soft="4xf4",  # radial, near (m), far (m), ground height (world y)
            dens="4xf4",  # body, shell, shell width, far fade
            prof="4xf4",  # core, steps, outline band width
            caps="4xf4",  # cap layer density, width (m), far cap share, band alpha
            color="4xf4",  # linear RGB of the body
            edge="4xf4",  # linear RGB of the shell and the cap layers
            filled="4xf4",  # linear RGB of the filled part (the fill state)
            # fill front (m, < 0: none), its relative density and softness (m);
            # density of the near half of every ray relative to the far half
            fill="4xf4",
        )

        def __init__(self) -> None:
            super().__init__(
                alpha_config={
                    "method": "blended",
                    "color_src": "one",
                    "color_dst": "one-minus-src-alpha",
                    "alpha_src": "one",
                    "alpha_dst": "one-minus-src-alpha",
                },
                depth_test=True,
                depth_write=False,
                render_queue=3000,
            )

        def set(self, **values) -> None:
            for k, v in values.items():
                self.uniform_buffer.data[k] = v
            self.uniform_buffer.update_full()

    class ConeVolume(gfx.WorldObject):
        """The enclosing shape is made in the vertex shader; no geometry."""

        def __init__(self, material) -> None:
            super().__init__(None, material)

    @register_wgpu_render_function(ConeVolume, ConeVolumeMaterial)
    class ConeVolumeShader(BaseShader):
        type = "render"

        def get_bindings(self, wobject, shared, scene):
            bindings = {
                0: Binding("u_stdinfo", "buffer/uniform", shared.uniform_buffer),
                1: Binding("u_wobject", "buffer/uniform", wobject.uniform_buffer),
                2: Binding("u_material", "buffer/uniform", wobject.material.uniform_buffer),
            }
            self.define_bindings(0, bindings)
            return {0: bindings}

        def get_pipeline_info(self, wobject, shared):
            return {
                "primitive_topology": wgpu.PrimitiveTopology.triangle_list,
                "cull_mode": wgpu.CullMode.none,
            }

        def get_render_info(self, wobject, shared):
            return {"indices": (SEGMENTS * 12, 1)}

        def get_code(self):
            return _WGSL.replace("SEGMENTS_U", f"{SEGMENTS}u")

    return ConeVolume, ConeVolumeMaterial


_WGSL = """
{$ include 'pygfx.std.wgsl' $}

struct VertexInput {
    @builtin(vertex_index) index : u32,
};

// The enclosing shape in cone axes (apex at 0, axis +z): a truncated cone
// a little larger than the zone, its sides circumscribing the round shape.
fn shape() -> vec4<f32> {
    let tan_a = u_material.geo.x * (1.0 + 2.0 * u_material.soft.x);
    let near = max(u_material.geo.y - 2.0 * u_material.soft.y, 0.05);
    let far = u_material.geo.z + 2.0 * u_material.soft.z;
    let cos_a = inverseSqrt(1.0 + tan_a * tan_a);
    let zn = near * cos_a;
    let grow = 1.0 / cos(PI / f32(SEGMENTS_U));
    return vec4<f32>(zn, zn * tan_a * grow, far, far * tan_a * grow);
}

@vertex
fn vs_main(in: VertexInput) -> Varyings {
    // Per side: a near cap triangle, two side triangles, a far cap triangle.
    var ring = array<u32, 12>(0u, 1u, 1u, 1u, 1u, 2u, 1u, 2u, 2u, 3u, 2u, 2u);
    var next = array<u32, 12>(0u, 1u, 0u, 0u, 1u, 1u, 0u, 1u, 0u, 0u, 0u, 1u);
    let seg = in.index / 12u;
    let k = in.index % 12u;
    let s = shape();
    let a = 2.0 * PI * f32(seg + next[k]) / f32(SEGMENTS_U);
    var p = vec3<f32>(0.0, 0.0, s.x);
    let r = ring[k];
    if (r == 1u) {
        p = vec3<f32>(s.y * cos(a), s.y * sin(a), s.x);
    } else if (r == 2u) {
        p = vec3<f32>(s.w * cos(a), s.w * sin(a), s.z);
    } else if (r == 3u) {
        p = vec3<f32>(0.0, 0.0, s.z);
    }
    let world = u_wobject.world_transform * vec4<f32>(p, 1.0);
    let ndc = u_stdinfo.projection_transform * u_stdinfo.cam_transform * world;
    var varyings: Varyings;
    varyings.position = vec4<f32>(ndc);
    varyings.world_pos = vec3<f32>(world.xyz / world.w);
    return varyings;
}

fn inside_shape(p: vec3<f32>, k: f32) -> bool {
    return p.z > 0.0 && dot(p.xy, p.xy) <= k * p.z * p.z;
}

// Density per metre at a point (cone axes): x = body, y = shell and caps.
fn density(p: vec3<f32>) -> vec2<f32> {
    let tan_a = u_material.geo.x;
    let near = u_material.geo.y;
    let far = u_material.geo.z;
    let rho = length(p.xy);
    let u = atan2(rho, p.z) / atan(tan_a);
    var dist = length(p);
    if (u_material.geo.w > 0.5) {
        dist = p.z;
    }
    let sn = max(u_material.soft.y, 1e-3);
    let sf = max(u_material.soft.z, 1e-3);
    let su = max(u_material.soft.x, 1e-3);
    let window = smoothstep(near - sn, near + sn, dist)
        * (1.0 - smoothstep(far - sf, far + sf, dist));
    let along = mix(1.0, u_material.dens.w, clamp((dist - near) / (far - near), 0.0, 1.0));
    let inside = 1.0 - smoothstep(1.0 - su, 1.0 + su, u);
    var body = inside;
    if (u_material.prof.x > 0.0) {
        body = pow(max(1.0 - u * u, 0.0), u_material.prof.x);
    }
    let w = u_material.dens.z;
    let x = (u - (1.0 - w)) / w;
    let shell = exp(-x * x) * (1.0 - smoothstep(1.0, 1.0 + su, u));
    // Thin layers just inside the two end caps.
    let cw = max(u_material.caps.y, 1e-3);
    let xn = (dist - near - 0.5 * cw) / (0.5 * cw);
    let xf = (dist - far + 0.5 * cw) / (0.5 * cw);
    let layers = u_material.caps.x * (exp(-xn * xn) + u_material.caps.z * exp(-xf * xf)) * inside;
    return vec2<f32>(
        u_material.dens.x * body * window * along,
        u_material.dens.y * shell * window * along + layers,
    );
}

@fragment
fn fs_main(varyings: Varyings) -> FragmentOutput {
    let cam_w = u_stdinfo.cam_transform_inv[3].xyz;
    let to_frag = varyings.world_pos - cam_w;
    let t_frag = length(to_frag);
    let dir_w = to_frag / t_frag;
    let inv = u_wobject.world_transform_inv;
    let o = (inv * vec4<f32>(cam_w, 1.0)).xyz;
    let d = normalize((inv * vec4<f32>(dir_w, 0.0)).xyz);

    // The ray inside the enclosing shape (exact, not the polygon): the slab
    // between the end planes, then the part of it inside the cone.
    let s = shape();
    let tan_b = s.y / s.x / (1.0 / cos(PI / f32(SEGMENTS_U)));
    let k = tan_b * tan_b;
    var lo = -1e9;
    var hi = 1e9;
    if (abs(d.z) > 1e-7) {
        let ta = (s.x - o.z) / d.z;
        let tb = (s.z - o.z) / d.z;
        lo = min(ta, tb);
        hi = max(ta, tb);
    } else if (o.z < s.x || o.z > s.z) {
        discard;
    }
    let qa = dot(d.xy, d.xy) - k * d.z * d.z;
    let qb = 2.0 * (dot(o.xy, d.xy) - k * o.z * d.z);
    let qc = dot(o.xy, o.xy) - k * o.z * o.z;
    var r1 = lo;
    var r2 = lo;
    if (abs(qa) > 1e-9) {
        let disc = qb * qb - 4.0 * qa * qc;
        if (disc >= 0.0) {
            let sq = sqrt(disc);
            r1 = (-qb - sq) / (2.0 * qa);
            r2 = (-qb + sq) / (2.0 * qa);
            if (r1 > r2) { let tmp = r1; r1 = r2; r2 = tmp; }
        }
    } else if (abs(qb) > 1e-9) {
        r1 = -qc / qb;
        r2 = r1;
    }
    var pts = array<f32, 4>(lo, clamp(r1, lo, hi), clamp(r2, lo, hi), hi);
    var a = 1e9;
    var b = -1e9;
    for (var i = 0; i < 3; i = i + 1) {
        if (pts[i + 1] > pts[i]) {
            let mid = 0.5 * (pts[i] + pts[i + 1]);
            if (inside_shape(o + mid * d, k)) {
                a = min(a, pts[i]);
                b = max(b, pts[i + 1]);
            }
        }
    }
    a = max(a, 0.0);
    // The ground hides what is below it.
    if (dir_w.y < 0.0) {
        b = min(b, (u_material.soft.w - cam_w.y) / dir_w.y);
    }
    if (b <= a) {
        discard;
    }
    // This fragment's half of the ray: the near side of the shape draws the
    // first half, the far side the second (all of it when the camera is
    // inside the shape and there is no near side).
    let m = 0.5 * (a + b);
    var t0 = m;
    var t1 = b;
    var near_k = 1.0;
    if (t_frag < m) {
        t0 = a;
        t1 = m;
        near_k = u_material.fill.w;
    } else if (a <= 0.5) {
        t0 = a;
    }
    let n = max(i32(u_material.prof.y), 4);
    let dt = (t1 - t0) / f32(n);
    var tau = vec2<f32>(0.0, 0.0);
    var lit = vec3<f32>(0.0, 0.0, 0.0);
    var u_min = 9.0;
    let tan_a = u_material.geo.x;
    let front = u_material.fill.x;
    let fs = max(u_material.fill.z, 1e-3);
    for (var i = 0; i < n; i = i + 1) {
        let t = t0 + (f32(i) + 0.5) * dt;
        let p = o + t * d;
        var dist = length(p);
        if (u_material.geo.w > 0.5) {
            dist = p.z;
        }
        // The filled part (nearer than the front) has its own colour and density.
        var f = 0.0;
        if (front >= 0.0) {
            f = 1.0 - smoothstep(front - fs, front + fs, dist);
        }
        let dd = density(p) * mix(1.0, u_material.fill.y, f) * near_k * dt;
        tau = tau + dd;
        lit = lit + mix(u_material.color.rgb, u_material.filled.rgb, f) * dd.x
            + mix(u_material.edge.rgb, u_material.filled.rgb, f) * dd.y;
        if (dist >= u_material.geo.y && dist <= u_material.geo.z) {
            u_min = min(u_min, atan2(length(p.xy), p.z) / atan(tan_a));
        }
    }
    // The outline band: rays that pass the zone only near its wall (closest
    // to the axis at more than 1 - width of the half angle) are the
    // silhouette; drawn once, by the half that starts the ray.
    var band = 0.0;
    let bw = max(u_material.prof.z, 1e-3);
    if (t0 == a && u_min <= 1.0) {
        let xb = (u_min - (1.0 - 0.5 * bw)) / (0.5 * bw);
        band = u_material.caps.w * exp(-xb * xb);
    }
    let total = tau.x + tau.y;
    let vol = 1.0 - exp(-total);
    let alpha = 1.0 - (1.0 - vol) * (1.0 - band);
    if (alpha < 1.0 / 1024.0) {
        discard;
    }
    let rgb = lit / max(total, 1e-9);
    var out: FragmentOutput;
    out.color = vec4<f32>(rgb * vol * (1.0 - band) + u_material.edge.rgb * band, alpha);
    return out;
}
"""

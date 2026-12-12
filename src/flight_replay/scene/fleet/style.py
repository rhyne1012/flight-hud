"""Colour and opacity of every flight of a fleet at a time (no GPU).

Colour comes from the flight's group (a palette), from a channel through a
colour map over a stated range (at each time, or one colour per flight from
the channel's peak, final or mean value), from a numeric metadata field, or
is one colour for all. Opacity combines the group's opacity, a highlight
that dims the other flights, fading out after a flight's data ends or after
it is lost, hiding below the ground and an optional visibility channel.
Colours are sRGB, 0 to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flight_replay.source.tracks import TrackSet

PALETTES = {
    # Okabe-Ito, told apart by most readers (blue first, black left out)
    "okabe-ito": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442"],
    # brighter, for dark grounds
    "bright": ["#4ea3ff", "#ffb000", "#3fd08a", "#ff6f91", "#9fd8ff", "#ff7a3d", "#f6e05e"],
}
COLORMAPS = {
    # green near trim, yellow, red far from it (the owner's fleet animations)
    "trim": ["#22d65a", "#ffd21a", "#ff3b2f"],
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "cividis": ["#00224e", "#3e4a6b", "#7c7b78", "#bcaf6f", "#fee838"],
    "coolwarm": ["#3b4cc0", "#8db0fe", "#dddddd", "#f4987a", "#b40426"],
    "grey": ["#4a4f57", "#f2f4f7"],
}
OVER = ("time", "peak", "final", "mean")


def hex_rgb(code: str) -> np.ndarray:
    h = code.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[k : k + 2], 16) / 255.0 for k in (0, 2, 4)])


def rgb_hex(rgb) -> str:
    r, g, b = (round(float(np.clip(c, 0, 1)) * 255) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def colormap(name_or_stops: str | list[str], values: np.ndarray) -> np.ndarray:
    """Colours (..., 3) for ``values`` 0 to 1 (clipped) along a colour map
    (a name of ``COLORMAPS`` or a list of colours), linear between stops."""
    stops = COLORMAPS[name_or_stops] if isinstance(name_or_stops, str) else name_or_stops
    rgb = np.array([hex_rgb(c) for c in stops])
    x = np.clip(np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0), 0.0, 1.0)
    pos = x * (len(rgb) - 1)
    k = np.clip(np.floor(pos).astype(np.int64), 0, len(rgb) - 2)
    w = (pos - k)[..., None]
    return rgb[k] * (1 - w) + rgb[k + 1] * w


def group_values(tracks: TrackSet, field: str) -> np.ndarray:
    """The group of each flight as text (N,); "" when the field is missing."""
    if field not in tracks.meta:
        return np.array([""] * tracks.count, dtype=object)
    v = tracks.meta[field]
    if v.dtype == object:
        return v.astype(str).astype(object)
    return np.array([f"{x:g}" for x in v], dtype=object)


def ordered(values) -> list[str]:
    """Distinct values in the order they first appear."""
    return list(dict.fromkeys(str(v) for v in values))


@dataclass
class Legend:
    """What the colours mean, for the 2D layer."""

    kind: str  # groups, scale or none
    items: list[tuple[str, str]]  # groups: (name, colour)
    title: str = ""
    stops: list[str] | None = None  # scale: the colour map
    low: float = 0.0
    high: float = 1.0


class FleetStyle:
    """Colour and opacity of the flights of ``tracks`` at any time.

    ``color`` and ``show`` are the scene file's ``[fleet.color]`` and
    ``[fleet.show]`` tables (``scene.fleet.config``).
    """

    def __init__(self, tracks: TrackSet, color, show, below_ground: float = 0.0) -> None:
        self.tracks = tracks
        self.c = color
        self.s = show
        n = tracks.count
        self.groups = group_values(tracks, color.group)
        self.group_names = ordered(self.groups)
        self.below_ground = below_ground
        spans = tracks.spans()
        self.first = spans[:, 0]
        self.last = spans[:, 1]
        self._static: np.ndarray | None = None
        self._norm_channel: str | None = None
        self._per: np.ndarray | None = None  # per-flight values mapped once (field, peak, ...)
        self.range_data: np.ndarray | None = None  # what an automatic range is taken from
        self.low = self.high = 0.0
        by = color.by
        if by == "group":
            pal = _palette(color.palette)
            colors = {}
            for i, g in enumerate(self.group_names):
                colors[g] = color.colors.get(g) or pal[i % len(pal)]
            self.group_colors = colors
            self._static = np.array([hex_rgb(colors[g]) for g in self.groups]).reshape(n, 3)
        elif by == "flight":
            pal = _palette(color.palette)
            self.group_colors = {}
            self._static = np.array([hex_rgb(pal[i % len(pal)]) for i in range(n)]).reshape(n, 3)
        elif by == "fixed":
            self.group_colors = {}
            self._static = np.tile(hex_rgb(color.fixed), (n, 1))
        else:
            self.group_colors = {}
            name = color.channel
            if by == "field":
                if name not in tracks.meta or tracks.meta[name].dtype == object:
                    raise ValueError(
                        f"fleet.color.channel: {name!r} is not a numeric metadata field "
                        f"({', '.join(k for k, v in tracks.meta.items() if v.dtype != object)})"
                    )
                per = tracks.meta[name].astype(np.float64)
                self._per = per
                self._set_range(per)
                self._static = self._map(per)
            else:
                if name not in tracks.channels:
                    raise ValueError(
                        f"fleet.color.channel: no channel {name!r} "
                        f"({', '.join(tracks.channels) or 'none'})"
                    )
                data = tracks.channels[name]
                if color.over == "time":
                    self._set_range(data)
                    self._norm_channel = name
                else:
                    with np.errstate(all="ignore"):
                        per = {
                            "peak": lambda d: np.nanmax(np.abs(d), axis=1),
                            "mean": lambda d: np.nanmean(d, axis=1),
                            "final": _final,
                        }[color.over](data)
                    self._per = per
                    self._set_range(per)
                    self._static = self._map(per)
        self.lost_at = np.full(n, np.inf)
        if show.lost is not None:
            if show.lost not in tracks.channels:
                raise ValueError(
                    f"fleet.show.lost: no channel {show.lost!r} "
                    f"({', '.join(tracks.channels) or 'none'})"
                )
            lost = np.nan_to_num(tracks.channels[show.lost], nan=0.0) > 0.5
            hit = lost.any(axis=1)
            self.lost_at[hit] = tracks.t[np.argmax(lost[hit], axis=1)]
        if show.visible is not None and show.visible not in tracks.channels:
            raise ValueError(
                f"fleet.show.visible: no channel {show.visible!r} "
                f"({', '.join(tracks.channels) or 'none'})"
            )
        self.highlight = np.zeros(n, dtype=bool)
        for key in show.highlight:
            self.highlight[tracks.index(key)] = True
        base = np.ones(n)
        for g, a in show.opacity.items():
            base[self.groups == g] = a
        if self.highlight.any():
            base = np.where(self.highlight, base, base * show.dim)
        self.base = base

    # --- colour -------------------------------------------------------------------

    def _set_range(self, data: np.ndarray) -> None:
        if self.c.range is not None:
            self.low, self.high = self.c.range
            return
        finite = np.asarray(data, dtype=np.float64)
        self.range_data = finite[np.isfinite(finite)]
        self.low, self.high = auto_range(self.range_data)

    def set_range(self, low: float, high: float) -> None:
        """Map through ``low`` to ``high`` instead (a range shared by panels)."""
        self.low, self.high = float(low), float(high)
        if self._per is not None:
            self._static = self._map(self._per)

    def _map(self, values: np.ndarray) -> np.ndarray:
        x = (np.asarray(values, dtype=np.float64) - self.low) / (self.high - self.low)
        return colormap(self.c.colormap, x)

    def colors(self, t: float | np.ndarray) -> np.ndarray:
        """Colours (N, 3) at time ``t``, or (N, K, 3) at times (K,)."""
        scalar = np.ndim(t) == 0
        times = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if self._static is not None:
            out = np.repeat(self._static[:, None], len(times), axis=1)
        else:
            v = self.tracks.channel(self._norm_channel, times)
            # hold the last value after the data ends, the first before it starts
            v = _held(v, self.tracks.channels[self._norm_channel])
            out = self._map(v)
        return out[:, 0] if scalar else out

    def legend(self, title: str = "") -> Legend:
        by = self.c.by
        if by == "group":
            return Legend("groups", list(self.group_colors.items()), title)
        if by in ("channel", "field"):
            stops = COLORMAPS[self.c.colormap] if isinstance(self.c.colormap, str) else None
            name = title or (self.c.channel or "")
            if by == "channel" and self.c.over != "time":
                name = title or f"{self.c.over} {self.c.channel}"
            return Legend("scale", [], name, stops or list(self.c.colormap), self.low, self.high)
        return Legend("none", [], title)

    # --- opacity ------------------------------------------------------------------

    def opacity(self, t: float | np.ndarray) -> np.ndarray:
        """Opacity (N,) at time ``t``, or (N, K) at times (K,); 0 = not drawn."""
        scalar = np.ndim(t) == 0
        times = np.atleast_1d(np.asarray(t, dtype=np.float64))
        s = self.s
        a = np.repeat(self.base[:, None], len(times), axis=1)
        if s.groups is not None:
            a[~np.isin(self.groups, list(s.groups))] = 0.0
        tt = times[None, :]
        before = tt < self.first[:, None] - 1e-9
        a[before | ~np.isfinite(self.first)[:, None]] = 0.0
        after = tt - self.last[:, None]
        a *= _ending(after, s.after_end, s.fade)
        lost = tt - self.lost_at[:, None]
        a *= _ending(lost, s.after_lost, s.fade)
        if s.below_ground == "hide":
            p, _ = self.tracks.sample(times)
            held = _held_positions(p, self.tracks, times)
            under = held[..., 2] > 0.0  # NED down > 0: below the ground plane
            a[under] = 0.0
        if s.visible is not None:
            v = self.tracks.channel(s.visible, times)
            a[np.nan_to_num(v, nan=0.0) <= 0.5] = 0.0
        return a[:, 0] if scalar else a


def auto_range(values: np.ndarray) -> tuple[float, float]:
    """The automatic colour range: 2nd to 98th percentile of the finite values."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = (float(x) for x in np.percentile(finite, [2, 98]))
    return low, (high if high > low else low + 1.0)


def share_scales(styles: list[FleetStyle]) -> None:
    """Panels that colour the same channel or field the same way through an
    automatic range get one range, taken from all of them, so one colour
    means one value in every such panel (and one legend can serve them).
    Each group of matching panels shares on its own; a panel with its own
    range or another colouring does not stop the others from sharing."""
    groups: dict[tuple, list[FleetStyle]] = {}
    for st in styles:
        if st.range_data is None:
            continue
        c = st.c
        cmap = c.colormap if isinstance(c.colormap, str) else tuple(c.colormap)
        groups.setdefault((c.by, c.channel, c.over, cmap), []).append(st)
    for group in groups.values():
        if len(group) < 2:
            continue
        low, high = auto_range(np.concatenate([st.range_data for st in group]))
        for st in group:
            st.set_range(low, high)


def agree(a: Legend, b: Legend) -> bool:
    """Whether two legends say the same (their titles aside)."""
    if a.kind != b.kind:
        return False
    if a.kind == "groups":
        return a.items == b.items
    if a.kind == "scale":
        return a.stops == b.stops and np.isclose(a.low, b.low) and np.isclose(a.high, b.high)
    return True


def _palette(p) -> list[str]:
    return PALETTES[p] if isinstance(p, str) else list(p)


def _final(data: np.ndarray) -> np.ndarray:
    out = np.full(len(data), np.nan)
    for i, row in enumerate(data):
        k = np.flatnonzero(np.isfinite(row))
        if len(k):
            out[i] = row[k[-1]]
    return out


def _ending(since: np.ndarray, how: str, fade: float) -> np.ndarray:
    """Opacity factor ``since`` seconds after an end (negative: before it)."""
    if how in ("keep", "hold"):
        return np.ones_like(since)
    if how == "hide" or fade <= 0:
        return np.where(since > 0, 0.0, 1.0)
    x = np.clip(since / fade, 0.0, 1.0)
    return 1.0 - x * x * (3 - 2 * x)


def _held(v: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Where ``v`` is NaN, the flight's last finite value (after its data) or
    first (before)."""
    if not np.isnan(v).any():
        return v
    out = v.copy()
    for i in np.flatnonzero(np.isnan(v).any(axis=1)):
        k = np.flatnonzero(np.isfinite(data[i]))
        if len(k):
            out[i, np.isnan(out[i])] = data[i, k[-1]]
    return out


def _held_positions(p: np.ndarray, tracks: TrackSet, times: np.ndarray) -> np.ndarray:
    """Positions with the last known one held after the data ends."""
    if not np.isnan(p).any():
        return p
    out = p.copy()
    ok = np.isfinite(tracks.position).all(axis=-1)
    for i in np.flatnonzero(np.isnan(p).any(axis=(1, 2))):
        k = np.flatnonzero(ok[i])
        if len(k):
            late = times > tracks.t[k[-1]]
            out[i, late] = tracks.position[i, k[-1]]
    return out

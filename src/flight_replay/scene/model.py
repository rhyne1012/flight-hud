"""Aircraft models: a mesh file, or the built-in placeholder.

A model is a list of parts, each a triangle mesh in the model's own axes and
in metres, with an optional colour of its own. Loading needs ``trimesh``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flight_replay.scene.frames import model_to_body


@dataclass(frozen=True)
class Part:
    name: str
    positions: np.ndarray  # (N, 3) float32
    indices: np.ndarray  # (M, 3) uint32
    normals: np.ndarray  # (N, 3) float32
    color: tuple[float, float, float] | None = None  # the file's own colour, 0 to 1


@dataclass(frozen=True)
class Model:
    """Parts plus the rotation from the model's axes to body FRD.

    ``origin`` is the point of the model (model axes, metres) that sits at the
    aircraft's position; ``span`` is the wing span in metres; ``radius`` is
    the distance from the origin to the farthest vertex, metres.
    """

    parts: tuple[Part, ...]
    to_body: np.ndarray
    origin: np.ndarray
    span: float
    radius: float = 0.0

    @property
    def triangles(self) -> int:
        return sum(len(p.indices) for p in self.parts)


def vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Smooth normals: the area-weighted mean of the faces around each vertex."""
    p = positions.astype(np.float64)
    face = np.cross(p[indices[:, 1]] - p[indices[:, 0]], p[indices[:, 2]] - p[indices[:, 0]])
    normals = np.zeros_like(p)
    for k in range(3):
        np.add.at(normals, indices[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.where(length > 0, length, 1.0)).astype(np.float32)


def _part(name: str, mesh, color=None, flat: bool = False) -> Part:
    """``flat`` gives every triangle its own corners, so edges stay sharp."""
    positions = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    indices = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    if flat:
        positions = positions[indices.ravel()]
        indices = np.arange(len(positions), dtype=np.uint32).reshape(-1, 3)
    stored = None if flat else mesh._cache.cache.get("vertex_normals")
    if stored is not None and len(stored) == len(positions):
        normals = np.ascontiguousarray(stored, dtype=np.float32)
    else:
        normals = vertex_normals(positions, indices)
    return Part(name, positions, indices, normals, color)


def _finish(parts: list[Part], nose: str, up: str, origin) -> Model:
    to_body = model_to_body(nose, up)
    pts = np.concatenate([p.positions for p in parts])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if origin is None:
        origin = (lo + hi) / 2
    origin = np.asarray(origin, dtype=np.float64)
    right = to_body[1]
    span = float(np.abs(right) @ (hi - lo))
    radius = float(np.linalg.norm(pts - origin, axis=1).max())
    return Model(tuple(parts), to_body, origin, span, radius)


def model_files(path: str | Path) -> list[Path]:
    """The files loading the mesh file ``path`` reads: the file itself and
    what it names, for the output guard: a glTF file's buffers and images
    (not embedded ones), an OBJ file's material libraries and their texture
    maps. A file that cannot be read names nothing more."""
    import json
    from urllib.parse import unquote

    path = Path(path)
    out = [path]
    base = path.parent
    try:
        if path.suffix.lower() == ".gltf":
            doc = json.loads(path.read_text(encoding="utf-8"))
            for item in [*doc.get("buffers", []), *doc.get("images", [])]:
                uri = item.get("uri") if isinstance(item, dict) else None
                if isinstance(uri, str) and uri and not uri.startswith("data:"):
                    out.append(base / unquote(uri))
        elif path.suffix.lower() == ".obj":
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                words = line.split()
                if words[:1] == ["mtllib"]:
                    for name in words[1:]:
                        mtl = base / name
                        out.append(mtl)
                        out += _mtl_maps(mtl)
    except (OSError, ValueError, AttributeError):
        pass
    return out


def _mtl_maps(mtl: Path) -> list[Path]:
    """The texture files a material library names (the last word of each
    ``map_*``, ``bump``, ``disp`` or ``decal`` line, after its options)."""
    try:
        text = mtl.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    keys = ("bump", "disp", "decal", "refl")
    return [
        mtl.parent / words[-1]
        for line in text.splitlines()
        if len(words := line.split()) > 1 and (words[0].startswith("map_") or words[0] in keys)
    ]


def load_model(
    path: str | Path,
    nose: str = "+x",
    up: str = "+z",
    unit_m: float = 1.0,
    origin: tuple[float, float, float] | None = None,
) -> Model:
    """Load a mesh file (glTF/GLB, OBJ, STL, PLY). ``unit_m`` is the length of
    one file unit in metres. ``origin`` defaults to the centre of the bounding box."""
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for node in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node]
            mesh = loaded.geometry[geom_name].copy(include_cache=True)  # keeps stored normals
            mesh.apply_transform(transform)
            meshes.append((node, mesh))
    else:
        meshes = [(Path(path).stem, loaded)]
    parts = []
    for name, mesh in meshes:
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            continue
        if unit_m != 1.0:
            mesh.apply_scale(unit_m)
        color = None
        material = getattr(mesh.visual, "material", None)
        base = getattr(material, "baseColorFactor", None)
        if base is None:
            base = getattr(material, "main_color", None)
        if base is not None:
            base = np.asarray(base, dtype=np.float64)
            color = tuple((base[:3] / (255.0 if base.max() > 1.0 else 1.0)).tolist())
        parts.append(_part(str(name), mesh, color))
    if not parts:
        raise ValueError(f"{path}: no triangle mesh in the file")
    return _finish(parts, nose, up, origin)


def placeholder_model(span: float = 2.0, origin: tuple[float, float, float] | None = None) -> Model:
    """A plain aircraft shape (nose +x, up +z) for scenes without a model file.
    ``origin`` (model axes, metres) defaults to the middle of the wing root."""
    import trimesh
    from trimesh.creation import box, capsule

    s = span / 2.0
    length = 1.25 * s
    fuselage = capsule(height=length, radius=0.07 * s, count=[16, 16])  # along z, from 0
    fuselage.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    fuselage.apply_translation((0.45 * s - fuselage.bounds[1][0], 0, 0))  # nose at 0.45 s
    wing = box((0.3 * s, 2 * s, 0.03 * s))
    wing.apply_translation((0.0, 0, 0.06 * s))
    tail = box((0.18 * s, 0.7 * s, 0.02 * s))
    tail.apply_translation((-0.78 * s, 0, 0.03 * s))
    fin = box((0.2 * s, 0.02 * s, 0.28 * s))
    fin.apply_translation((-0.78 * s, 0, 0.16 * s))
    parts = [
        _part("fuselage", fuselage),
        _part("wing", wing, flat=True),
        _part("tail", tail, flat=True),
        _part("fin", fin, flat=True),
    ]
    return _finish(parts, "+x", "+z", (0.0, 0.0, 0.0) if origin is None else origin)


def merged(model: Model) -> Part:
    """All parts of a model as one part (positions in model axes, metres)."""
    if len(model.parts) == 1:
        return model.parts[0]
    positions, indices, normals, start = [], [], [], 0
    for p in model.parts:
        positions.append(p.positions)
        normals.append(p.normals)
        indices.append(p.indices + start)
        start += len(p.positions)
    return Part(
        "merged",
        np.concatenate(positions).astype(np.float32),
        np.concatenate(indices).astype(np.uint32),
        np.concatenate(normals).astype(np.float32),
    )


def cluster_vertices(
    positions: np.ndarray, indices: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: vertices in one cube of side ``cell`` become their
    mean; triangles that collapse, and repeated triangles, are dropped."""
    p = np.asarray(positions, dtype=np.float64)
    key = np.floor((p - p.min(axis=0)) / cell).astype(np.int64)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    count = int(inverse.max()) + 1
    sums = np.zeros((count, 3))
    np.add.at(sums, inverse, p)
    new = sums / np.bincount(inverse, minlength=count)[:, None]
    f = inverse[np.asarray(indices, dtype=np.int64)]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[keep]
    if len(f):
        _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
        f = f[np.sort(first)]
    used = np.unique(f)
    remap = np.full(count, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return new[used].astype(np.float32), remap[f].astype(np.uint32)


def simplified(model: Model, max_triangles: int) -> Model:
    """The model as one part with at most ``max_triangles`` triangles, for
    drawing many copies: unchanged (parts merged) when it is small enough,
    else simplified by vertex clustering with the largest cell size that
    keeps the most triangles within the budget (search over the size).
    Origin, axes, span and radius stay those of the full model."""
    part = merged(model)
    if len(part.indices) <= max_triangles:
        return Model((part,), model.to_body, model.origin, model.span, model.radius)
    size = float(np.ptp(part.positions, axis=0).max())
    lo, hi = size * 1e-5, size * 0.25  # cell sizes: too fine, surely coarse enough
    best = None
    for _ in range(24):
        mid = math.sqrt(lo * hi)
        v, f = cluster_vertices(part.positions, part.indices, mid)
        if len(f) <= max_triangles:
            best, hi = (v, f), mid
        else:
            lo = mid
    if best is None:
        best = cluster_vertices(part.positions, part.indices, hi)
    v, f = best
    simple = Part("simplified", v, f, vertex_normals(v, f))
    return Model((simple,), model.to_body, model.origin, model.span, model.radius)

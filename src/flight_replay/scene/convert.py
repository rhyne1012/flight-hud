"""STEP (CAD) to a light triangle mesh, made once and reused.

A CAD model is turned into a GLB file in metres that ``scene.model.load_model``
reads. The CAD axes are kept: the scene names the model's nose and up axes
separately. Steps:

1. read the STEP file; one part per solid (per shell for surface models);
2. tessellate the chosen parts with a linear and an angular deflection;
3. weld each part's corners into one closed surface;
4. decimate each part to its share of the triangle budget, the share being in
   proportion to its tessellated size;
5. vertex normals with a crease angle: smooth across gentle edges, split at
   sharp ones (trailing edges, cut lines of control surfaces);
6. write the GLB and, next to it, a JSON report.

``ensure_mesh`` keeps the result in a folder given by the caller and converts
again only when the STEP file or the options change.

Needs the optional extra ``flight-replay[cad]``. This module imports without it;
its functions then raise ``CadDependencyError``.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CONVERTER_VERSION = "1"
INSTALL_HINT = "install the extra: pip install 'flight-replay[cad]' (or uv sync --extra cad)"

DEFAULT_DEFLECTION_REL = 1e-4  # automatic linear deflection: this times the parts' box diagonal
MIN_PART_TRIANGLES = 200  # a part never drops below this (or its own size) when decimated
NAME_ENCODINGS = ("utf-8", "big5", "gbk", "shift_jis", "cp1252")

# Length units as the STEP reader names them, in millimetres.
_UNIT_MM = {
    "millimetre": 1.0, "millimeter": 1.0, "mm": 1.0,
    "centimetre": 10.0, "centimeter": 10.0, "cm": 10.0,
    "metre": 1000.0, "meter": 1000.0, "m": 1000.0,
    "micrometre": 1e-3, "micrometer": 1e-3,
    "kilometre": 1e6, "kilometer": 1e6,
    "inch": 25.4, "in": 25.4, "foot": 304.8, "ft": 304.8,
    "mil": 0.0254, "yard": 914.4, "mile": 1_609_344.0,
}  # fmt: skip


class CadDependencyError(ImportError):
    """The optional CAD packages are not installed."""


class PartSelectionError(ValueError):
    """An index or name in ``include``/``exclude`` names no part of the file."""


def _require() -> None:
    try:
        import fast_simplification  # noqa: F401
        import OCP  # noqa: F401
        import trimesh  # noqa: F401
    except ImportError as e:
        missing = getattr(e, "name", None) or str(e)
        raise CadDependencyError(
            f"STEP conversion needs the optional CAD packages (missing: {missing}); " + INSTALL_HINT
        ) from e


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class PartInfo:
    """One solid of a STEP file. Box and volume come from a coarse
    tessellation (within about 1%); ``color_srgb`` is the file's own colour.

    ``overlaps`` lists other parts whose bounding box holds at least half of
    this part's bounding box, as (index, fraction): a hint for leftover bodies
    that sit on top of others, not a proof.
    """

    index: int
    name: str
    kind: str  # "solid", or "shell" for surface models
    faces: int
    bounds_m: list[list[float]]
    volume_m3: float | None
    color_srgb: list[float] | None
    overlaps: list[tuple[int, float]] = field(default_factory=list)


@dataclass
class ConversionReport:
    """What a conversion did; written as JSON next to the GLB. Lengths in
    metres, volumes in cubic metres, part colours as sRGB 0 to 1."""

    source: str
    source_sha256: str
    source_bytes: int
    output: str
    glb_bytes: int
    converter_version: str
    options: dict  # as asked (the cache compares these)
    resolved: dict  # what the options came to: deflection, chosen parts, scale
    units: dict
    names_from: str
    triangles_tessellated: int
    triangles: int
    bounds_m: list[list[float]]
    extents_m: list[float]
    parts: list[dict]
    excluded: list[dict]
    axis_guess: dict | None
    timings_s: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> ConversionReport:
        return cls(**json.loads(text))


# --------------------------------------------------------------------------- reading


def _decode_step_string(raw: bytes, encodings: Sequence[str] = NAME_ENCODINGS) -> str:
    """A STEP string literal (without quotes): ISO 10303-21 escapes, then raw
    bytes in the first encoding that fits (CAD programs often write their
    locale's code page, e.g. Big5 from a Chinese SolidWorks)."""
    raw = raw.replace(b"''", b"'")

    def x2(m: re.Match) -> bytes:
        width = 4 if m.group(1) == b"2" else 8
        hexs = m.group(2).decode("ascii")
        chars = [chr(int(hexs[i : i + width], 16)) for i in range(0, len(hexs), width)]
        return "".join(chars).encode("utf-8")

    raw = re.sub(rb"\\X([24])\\((?:[0-9A-Fa-f]{4})+?)\\X0\\", x2, raw)
    raw = re.sub(rb"\\X\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)).encode(), raw)
    raw = re.sub(rb"\\S\\(.)", lambda m: chr(m.group(1)[0] + 128).encode(), raw)
    raw = raw.replace(b"\\\\", b"\\")
    for enc in encodings:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            pass
    return raw.decode("latin-1")


_STR = rb"'(?:[^']|'')*'"


def _refs(data: bytes, entity: bytes, strings: int) -> dict[int, int]:
    """``#id = ENTITY('..', ..., #ref`` for each simple entity of a type: id -> ref."""
    pattern = rb"#(\d+)\s*=\s*" + entity + rb"\s*\(" + (rb"\s*" + _STR + rb"\s*,") * strings
    return {int(a): int(b) for a, b in re.findall(pattern + rb"\s*#(\d+)", data)}


def _product_names(data: bytes) -> dict[int, bytes]:
    """Representation id -> name of the product it shapes, following
    shape definition -> product definition -> formation -> product."""
    rep_pds = {
        int(rep): int(pds)
        for pds, rep in re.findall(
            rb"SHAPE_DEFINITION_REPRESENTATION\s*\(\s*#(\d+)\s*,\s*#(\d+)", data
        )
    }
    for a, b in re.findall(
        rb"=\s*SHAPE_REPRESENTATION_RELATIONSHIP\s*\(\s*" + _STR + rb"\s*,\s*" + _STR
        + rb"\s*,\s*#(\d+)\s*,\s*#(\d+)",
        data,
    ):  # fmt: skip
        a, b = int(a), int(b)
        if a in rep_pds and b not in rep_pds:
            rep_pds[b] = rep_pds[a]
        elif b in rep_pds and a not in rep_pds:
            rep_pds[a] = rep_pds[b]
    pds_pd = _refs(data, rb"PRODUCT_DEFINITION_SHAPE", 2)
    pd_pdf = _refs(data, rb"PRODUCT_DEFINITION", 2)
    pdf_product = _refs(data, rb"PRODUCT_DEFINITION_FORMATION(?:_WITH_SPECIFIED_SOURCE)?", 2)
    product = {
        int(i): (name if name.strip() else ident)
        for i, ident, name in re.findall(
            rb"#(\d+)\s*=\s*PRODUCT\s*\(\s*'((?:[^']|'')*)'\s*,\s*'((?:[^']|'')*)'", data
        )
    }
    out = {}
    for rep, pds in rep_pds.items():
        name = product.get(pdf_product.get(pd_pdf.get(pds_pd.get(pds, -1), -1), -1))
        if name is not None:
            out[rep] = name
    return out


def _raw_solid_names(data: bytes) -> list[tuple[bytes, bytes | None]] | None:
    """Solid names, undecoded, in the order of the B-rep representation items,
    read from the file bytes (the STEP reader mangles names that are not
    ASCII), each with the name of its product for solids that have none."""
    names: dict[int, bytes] = {}
    for m in re.finditer(
        rb"#(\d+)\s*=\s*(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS)\s*\(\s*'((?:[^']|'')*)'", data
    ):
        names[int(m.group(1))] = m.group(2)
    products = _product_names(data)
    order: list[tuple[int, int]] = []
    for rep, items in re.findall(
        rb"#(\d+)\s*=\s*ADVANCED_BREP_SHAPE_REPRESENTATION\s*\(\s*" + _STR + rb"\s*,\s*\(([^)]*)\)",
        data,
    ):
        order += [(int(x), int(rep)) for x in re.findall(rb"#(\d+)", items) if int(x) in names]
    out = []
    for solid, rep in order:
        unnamed = [s for s, r in order if r == rep and not names[s].strip()]
        product = products.get(rep)
        if product is not None and len(unnamed) > 1:
            product += b"[%d]" % unnamed.index(solid) if solid in unnamed else b""
        out.append((names[solid], product))
    return out or None


def _names_agree(raw: list[bytes], ocp: list[str]) -> bool:
    """The file-order names fit the reader's names, which keep ASCII as it is
    and may swallow ASCII bytes after a non-ASCII byte: the reader's trailing
    ASCII run must end the raw name. An empty reader name tells nothing."""
    for r, o in zip(raw, ocp, strict=True):
        r = r.replace(b"''", b"'")
        if not o:
            continue
        tail = re.search(r"[\x20-\x7e]*$", o).group(0)
        if o.isascii():
            if r != o.encode() and _decode_step_string(r) != o:
                return False
        elif not r.endswith(tail.encode()):
            return False
    return True


@dataclass
class _Cad:
    shapes: list  # TopoDS_Solid or TopoDS_Shell, millimetres
    kind: str
    names: list[str]
    names_from: str
    colors: list[tuple[float, float, float] | None]  # linear RGB
    file_units: list[str]
    read_s: float


def _file_unit_mm(units: list[str]) -> float | None:
    if len(units) != 1:
        return None
    return _UNIT_MM.get(units[0].strip().lower())


def _read_step(path: Path, data: bytes) -> _Cad:
    from OCP.collections import Sequence_TCollection_AsciiString
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    t0 = time.perf_counter()
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"{path}: not a readable STEP file")
    reader.SetSystemLengthUnit(1.0)  # shapes in millimetres, whatever the file's unit
    lengths, angles, solid_angles = (Sequence_TCollection_AsciiString() for _ in range(3))
    reader.FileUnits(lengths, angles, solid_angles)
    file_units = [lengths.Value(i).ToCString() for i in range(1, lengths.Length() + 1)]
    reader.TransferRoots()
    shape = reader.OneShape()
    transfer = reader.WS().TransferReader()

    shapes, ocp_names, kind = [], [], "solid"
    for kind_name, topo in (("solid", TopAbs_SOLID), ("shell", TopAbs_SHELL)):
        explorer = TopExp_Explorer(shape, topo)
        while explorer.More():
            s = explorer.Current()
            entity = transfer.EntityFromShapeResult(s, 1)
            name = ""
            if entity is not None and hasattr(entity, "Name"):
                try:
                    name = entity.Name().ToCString()
                except Exception:
                    name = ""
            shapes.append(s)
            ocp_names.append(name)
            explorer.Next()
        if shapes:
            kind = kind_name
            break
    if not shapes:
        raise ValueError(f"{path}: no solid or shell in the file")

    raw = _raw_solid_names(data) if kind == "solid" else None
    if raw is not None and len(raw) == len(shapes) and _names_agree([r for r, _ in raw], ocp_names):
        names = [
            _decode_step_string(solid)
            if solid.strip() or product is None
            else _decode_step_string(product)
            for solid, product in raw
        ]
        names_from = "step-bytes"
    else:
        names, names_from = ocp_names, "step-reader"
    names = [n.strip() or f"part_{i}" for i, n in enumerate(names)]
    colors = _colors(path, data, shapes)
    return _Cad(shapes, kind, names, names_from, colors, file_units, time.perf_counter() - t0)


def _box(shape) -> np.ndarray:
    """A quick bounding box from the CAD shape; it may be a little too large."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    return np.array([[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]])


def _colors(path: Path, data: bytes, shapes: list) -> list[tuple[float, float, float] | None]:
    """Each part's surface colour (linear RGB) where the file has one: the
    solid's own colour, else the first coloured face's."""
    none: list[tuple[float, float, float] | None] = [None] * len(shapes)
    if b"COLOUR_RGB" not in data and b"DRAUGHTING_PRE_DEFINED_COLOUR" not in data:
        return none
    from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("flight-replay"))
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, 0.001)
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(False)
    reader.SetLayerMode(False)
    reader.SetPropsMode(False)
    reader.SetGDTMode(False)
    reader.SetMatMode(False)
    reader.SetViewMode(False)
    reader.ReadFile(str(path))
    reader.Transfer(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    whole = shape_tool.GetOneShape()
    topo = TopAbs_SOLID if shapes[0].ShapeType() == TopAbs_SOLID else TopAbs_SHELL
    found = []
    explorer = TopExp_Explorer(whole, topo)
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    if len(found) != len(shapes):
        return none

    def color_of(s) -> tuple[float, float, float] | None:
        c = Quantity_Color()
        for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if color_tool.GetColor(s, kind, c):
                return c.Values(Quantity_TOC_RGB)
        faces = TopExp_Explorer(s, TopAbs_FACE)
        while faces.More():
            for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
                if color_tool.GetColor(faces.Current(), kind, c):
                    return c.Values(Quantity_TOC_RGB)
            faces.Next()
        return None

    out = []
    for mine, theirs in zip(shapes, found, strict=True):
        a, b = _box(mine), _box(theirs)
        same = np.allclose(a, b, atol=1e-3 * max(1.0, float(np.ptp(a, axis=0).max())))
        rgb = color_of(theirs) if same else None
        out.append(None if rgb is None else tuple(float(v) for v in rgb))
    return out


def _linear_to_srgb(c) -> list[float]:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return [round(float(v), 4) for v in s]


def _count_faces(shape) -> int:
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    n, explorer = 0, TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        n += 1
        explorer.Next()
    return n


def _scale_to_m(cad: _Cad, unit_m: float | None) -> float:
    """Factor from the reader's millimetres to metres. ``unit_m`` says how
    long one unit of the file is, overriding what the file declares."""
    if unit_m is None:
        return 1e-3
    file_mm = _file_unit_mm(cad.file_units)
    if file_mm is None:
        raise ValueError(
            f"cannot apply unit_m: the file's length unit {cad.file_units} is not one known unit"
        )
    return float(unit_m) / file_mm


def _round_box(box: np.ndarray, digits: int = 5) -> list[list[float]]:
    return [[round(float(v), digits) for v in row] for row in box]


def _box_overlaps(boxes: list[np.ndarray], least: float = 0.5) -> list[list[tuple[int, float]]]:
    out = []
    for i, a in enumerate(boxes):
        size = np.maximum(a[1] - a[0], 1e-9)
        hits = []
        for j, b in enumerate(boxes):
            if i == j:
                continue
            common = np.clip(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]), 0.0, None)
            inside = float(np.prod(np.minimum(common, size)) / np.prod(size))
            if inside >= least:
                hits.append((j, round(inside, 3)))
        out.append(hits)
    return out


def list_parts(src: str | Path, *, unit_m: float | None = None) -> list[PartInfo]:
    """The parts of a STEP file with index, name, box and volume, so that they
    can be chosen before converting.

    Boxes and volumes come from a coarse tessellation (a deflection of 0.2% of
    the model's size, a fraction of a second; exact CAD volumes would take
    longer than the conversion). Reading a large file takes some seconds."""
    _require()
    path = Path(src)
    cad = _read_step(path, path.read_bytes())
    scale = _scale_to_m(cad, unit_m)
    loose = np.array([_box(s) for s in cad.shapes])
    diagonal = float(np.linalg.norm(loose[:, 1].max(axis=0) - loose[:, 0].min(axis=0)))
    coarse = _tessellate(cad.shapes, max(2e-3 * diagonal, 1e-6), 0.5)
    boxes, volumes = [], []
    for loose_box, (v, f) in zip(loose, coarse, strict=True):
        if len(f):
            boxes.append(np.array([v.min(axis=0), v.max(axis=0)]) * scale)
            volumes.append(abs(_signed_volume(v, f)) * scale**3 if cad.kind == "solid" else None)
        else:
            boxes.append(loose_box * scale)
            volumes.append(None)
    overlaps = _box_overlaps(boxes)
    return [
        PartInfo(
            index=i,
            name=cad.names[i],
            kind=cad.kind,
            faces=_count_faces(s),
            bounds_m=_round_box(boxes[i]),
            volume_m3=None if volumes[i] is None else float(f"{volumes[i]:.4g}"),
            color_srgb=None if cad.colors[i] is None else _linear_to_srgb(cad.colors[i]),
            overlaps=overlaps[i],
        )
        for i, s in enumerate(cad.shapes)
    ]


# --------------------------------------------------------------------------- choosing parts


def _resolve(names: list[str], wanted: Sequence[int | str], what: str) -> list[int]:
    """Indices for a list of indices and names; an unknown one is an error
    that lists every part."""
    out: list[int] = []
    bad: list[str] = []
    for w in wanted:
        if isinstance(w, bool):
            bad.append(repr(w))
        elif isinstance(w, (int, np.integer)):
            if 0 <= int(w) < len(names):
                out.append(int(w))
            else:
                bad.append(f"index {int(w)}")
        else:
            hits = [i for i, n in enumerate(names) if n == str(w)]
            if not hits and str(w).strip().isdigit() and int(w) < len(names):
                hits = [int(w)]  # an index given as text, e.g. from a command line
            if len(hits) == 1:
                out.append(hits[0])
            elif len(hits) > 1:
                bad.append(f"name {w!r} (used by parts {hits}; give the index)")
            else:
                bad.append(f"name {w!r}")
    if bad:
        listing = "\n".join(f"  {i:3d}  {n}" for i, n in enumerate(names))
        raise PartSelectionError(
            f"{what}: no such part: {', '.join(bad)}. The file has these parts:\n{listing}"
        )
    return sorted(set(out))


def _select(
    names: list[str], include: Sequence[int | str] | None, exclude: Sequence[int | str]
) -> list[int]:
    chosen = list(range(len(names))) if include is None else _resolve(names, include, "include")
    dropped = set(_resolve(names, exclude, "exclude"))
    chosen = [i for i in chosen if i not in dropped]
    if not chosen:
        raise PartSelectionError("include/exclude leave no part to convert")
    return chosen


# --------------------------------------------------------------------------- mesh steps


def _tessellate(shapes: list, linear_mm: float, angular: float, fresh: bool = False) -> list[tuple]:
    """Triangles of each shape: (vertices mm, faces), wound outwards.
    ``fresh`` drops an earlier tessellation first."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for s in shapes:
        if fresh:
            BRepTools.Clean_s(s)
        builder.Add(compound, s)
    BRepMesh_IncrementalMesh(compound, linear_mm, False, angular, True)

    out = []
    for s in shapes:
        vs, fs, offset = [], [], 0
        explorer = TopExp_Explorer(s, TopAbs_FACE)
        while explorer.More():
            face = TopoDS.Face(explorer.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None and tri.NbTriangles() > 0:
                trsf = loc.Transformation()
                n = tri.NbNodes()
                v = np.empty((n, 3))
                for i in range(1, n + 1):
                    p = tri.Node(i).Transformed(trsf)
                    v[i - 1] = (p.X(), p.Y(), p.Z())
                m = tri.NbTriangles()
                f = np.empty((m, 3), dtype=np.int64)
                for i in range(1, m + 1):
                    f[i - 1] = tri.Triangle(i).Get()
                f -= 1
                if face.Orientation() == TopAbs_REVERSED:
                    f = f[:, ::-1]
                vs.append(v)
                fs.append(f + offset)
                offset += n
            explorer.Next()
        if vs:
            out.append((np.vstack(vs), np.vstack(fs)))
        else:
            out.append((np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)))
    return out


def _clean(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop faces with a repeated corner or no area, and unused vertices."""
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f):
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        f = f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0]
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3)


def _weld(v: np.ndarray, f: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Join corners closer than ``tol``: the faces of a solid share their
    edges, so the part becomes one closed surface."""
    if len(f) == 0:
        return v, f
    q = np.round(v / tol).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return _clean(v[first], inverse.reshape(-1)[f])


def _edges(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Half-edges sorted by undirected edge: (order, run starts, run lengths)."""
    nv = int(f.max()) + 1
    start, end = f.ravel(), np.roll(f, -1, axis=1).ravel()
    key = np.minimum(start, end).astype(np.int64) * nv + np.maximum(start, end)
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    lengths = np.diff(np.r_[starts, len(k)])
    return order, starts, lengths


def _surface_check(f: np.ndarray) -> dict:
    """Edges used by one face (holes) and by more than two (non-manifold)."""
    if len(f) == 0:
        return {"open_edges": 0, "nonmanifold_edges": 0}
    _, _, lengths = _edges(f)
    return {"open_edges": int((lengths == 1).sum()), "nonmanifold_edges": int((lengths > 2).sum())}


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _allocate(counts: list[int], budget: int) -> list[int]:
    """Triangles per part: in proportion to its tessellated size, at least
    ``MIN_PART_TRIANGLES`` (or all it has), the total within the budget."""
    if sum(counts) <= budget:
        return list(counts)
    floor = max(4, min(MIN_PART_TRIANGLES, budget // (2 * len(counts))))
    targets = [0] * len(counts)
    free = set(range(len(counts)))
    left = budget
    while True:
        total = sum(counts[i] for i in free)
        low = [i for i in free if left * counts[i] / total < min(counts[i], floor)]
        if not low:
            break
        for i in low:
            targets[i] = min(counts[i], floor)
            left -= targets[i]
            free.discard(i)
        if not free:
            break
    if free:
        total = sum(counts[i] for i in free)
        for i in free:
            targets[i] = int(left * counts[i] / total)
    return targets


def _decimate(v: np.ndarray, f: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    import fast_simplification

    centre = (v.min(axis=0) + v.max(axis=0)) / 2  # single precision inside: stay near zero
    for _ in range(4):
        if len(f) <= target:
            break
        out_v, out_f = fast_simplification.simplify(
            (v - centre).astype(np.float32),
            f.astype(np.int32),
            target_reduction=1.0 - target / len(f),
            agg=7,
        )
        v, f = _clean(out_v.astype(np.float64) + centre, out_f.astype(np.int64))
    return v, f


def crease_normals(
    v: np.ndarray, f: np.ndarray, crease_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex normals that are smooth across edges whose faces meet at less
    than ``crease_deg`` and split at sharper ones.

    Works per corner, not per region: the faces around a vertex are joined
    into fans across their smooth edges, and each fan gets its own vertex.
    A crease that fades out (a cut line ending in a rounded tip) therefore
    stays sharp along its length. Face normals are weighted by the corner
    angle, so long thin triangles do not tilt the result.
    Returns (vertices, faces, normals) with vertices repeated where split.
    """
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    if len(f) == 0:
        return v, f, np.zeros_like(v)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    length = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.where(length > 0, length, 1.0)

    def angle(p, q, r):
        e1, e2 = q - p, r - p
        cos = np.einsum("ij,ij->i", e1, e2) / np.maximum(
            np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300
        )
        return np.arccos(np.clip(cos, -1.0, 1.0))

    weight = np.stack([angle(a, b, c), angle(b, c, a), angle(c, a, b)], axis=1).ravel()

    # Pairs of faces that share an edge (exactly two faces) and meet smoothly.
    order, starts, lengths = _edges(f)
    pair = starts[lengths == 2]
    h1, h2 = order[pair], order[pair + 1]  # half-edge h = face * 3 + corner it starts at
    f1, f2 = h1 // 3, h2 // 3
    smooth = np.einsum("ij,ij->i", fn[f1], fn[f2]) >= np.cos(np.radians(crease_deg))
    h1, h2 = h1[smooth], h2[smooth]
    nxt = lambda h: (h // 3) * 3 + (h % 3 + 1) % 3  # noqa: E731  corner at the half-edge's end
    s1, s2 = f.ravel()[h1], f.ravel()[h2]
    same_way = s1 == s2  # neighbours wound the same way: they disagree on inside and out
    corner_i = np.concatenate([h1, nxt(h1)])
    corner_j = np.concatenate([np.where(same_way, h2, nxt(h2)), np.where(same_way, nxt(h2), h2)])

    # Union-find over corners, by hooking roots and halving paths.
    label = np.arange(3 * len(f))
    while True:
        li, lj = label[corner_i], label[corner_j]
        low = np.minimum(li, lj)
        new = label.copy()
        np.minimum.at(new, li, low)
        np.minimum.at(new, lj, low)
        while True:
            jumped = new[new]
            if np.array_equal(jumped, new):
                break
            new = jumped
        if np.array_equal(new, label):
            break
        label = new

    groups, inverse = np.unique(label, return_inverse=True)
    corner_face = np.repeat(np.arange(len(f)), 3)
    normals = np.zeros((len(groups), 3))
    np.add.at(normals, inverse, weight[:, None] * fn[corner_face])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    fallback = np.zeros_like(normals)
    fallback[inverse] = fn[corner_face]
    normals = np.where(length > 1e-12, normals / np.where(length > 0, length, 1.0), fallback)
    positions = np.empty((len(groups), 3))
    positions[inverse] = v[f.ravel()]
    return positions, inverse.reshape(-1, 3), normals


# --------------------------------------------------------------------------- axis guess


def _axis_guess(meshes: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Which model axis is the span, from mirror symmetry; which lines carry
    the nose and the top, from length against height. Signs are not guessed."""
    rng = np.random.default_rng(0)
    pts = []
    areas = []
    for v, f in meshes:
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        pts.append((a, b, c))
        areas.append(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2)
    a, b, c = (np.concatenate([p[k] for p in pts]) for k in range(3))
    area = np.concatenate(areas)
    pick = rng.choice(len(area), size=40_000, p=area / area.sum())
    r1, r2 = rng.random((2, len(pick), 1))
    flip = r1 + r2 > 1
    r1, r2 = np.where(flip, 1 - r1, r1), np.where(flip, 1 - r2, r2)
    sample = a[pick] + r1 * (b[pick] - a[pick]) + r2 * (c[pick] - a[pick])

    lo, hi = sample.min(axis=0), sample.max(axis=0)
    extent = hi - lo
    cell = extent.max() / 100
    dims = np.ceil(extent / cell).astype(int) + 3
    grid = np.zeros(dims, dtype=bool)
    idx = np.floor((sample - lo) / cell).astype(int) + 1
    grid[tuple(idx.T)] = True
    near = grid.copy()  # occupied cells grown by one cell
    for axis in range(3):
        near = near | np.roll(near, 1, axis) | np.roll(near, -1, axis)
    scores = {}
    for axis, name in enumerate("xyz"):
        mirrored = sample.copy()
        mirrored[:, axis] = lo[axis] + hi[axis] - sample[:, axis]
        mi = np.clip(np.floor((mirrored - lo) / cell).astype(int) + 1, 0, dims - 1)
        scores[name] = round(float(near[tuple(mi.T)].mean()), 3)

    ranked = sorted(scores, key=scores.get, reverse=True)
    best, second = scores[ranked[0]], scores[ranked[1]]
    guess: dict = {
        "is_guess": True,
        "mirror_scores": scores,
        "extents_m": {n: round(float(e), 4) for n, e in zip("xyz", extent, strict=True)},
        "span_axis": None,
        "nose_line": None,
        "up_line": None,
        "signs": "not guessed",
    }
    reasons = [
        "An aircraft is mirror-symmetric across the plane of its nose and top: the "
        "span axis is the one whose mirror image of the surface (about the box "
        "centre) lands on the surface itself (score = share of mirrored surface "
        "samples within one cell, cell = 1% of the largest extent)."
    ]
    span_is_thinnest = extent["xyz".index(ranked[0])] <= extent.min()
    if best >= 0.9 and best - second >= 0.15 and not span_is_thinnest:
        span = ranked[0]
        guess["span_axis"] = span
        others = [n for n in "xyz" if n != span]
        ext = {n: float(extent["xyz".index(n)]) for n in others}
        long_, short = sorted(others, key=ext.get, reverse=True)
        if ext[long_] >= 1.5 * ext[short]:
            guess["nose_line"], guess["up_line"] = long_, short
            reasons.append(
                f"Of the other two axes, {long_} is the longer by {ext[long_] / ext[short]:.1f}x: "
                "an aircraft is longer than it is tall, so the nose lies along it and the top "
                f"along {short}."
            )
        else:
            reasons.append("The other two extents are too close to tell length from height.")
    elif span_is_thinnest and best >= 0.9:
        reasons.append(
            f"The most symmetric axis, {ranked[0]}, is the model's thinnest extent; an "
            "aircraft's span is never its smallest size, so no axis is guessed."
        )
    else:
        reasons.append(
            "No axis is clearly the mirror axis (a half model, leftover bodies, or an "
            "unsymmetric shape), so no axis is guessed."
        )
    reasons.append(
        "Which end is the nose and which side is up is not guessed: fins, gear, "
        "canopies and inverted tails point either way, so no shape rule is safe. "
        "Render one frame and choose the signs."
    )
    guess["reasoning"] = " ".join(reasons)
    return guess


# --------------------------------------------------------------------------- convert


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_parts(parts: Sequence[int | str] | None) -> list | None:
    if parts is None:
        return None
    if isinstance(parts, (str, int)):
        parts = [parts]
    items = [int(p) if isinstance(p, (int, np.integer)) else str(p) for p in parts]
    return sorted(set(items), key=lambda p: (isinstance(p, str), p))


def _options(
    max_triangles: int = 150_000,
    deflection_mm: float | None = None,
    angular_deflection: float = 0.3,
    crease_angle: float = 35.0,
    exclude: Sequence[int | str] = (),
    include: Sequence[int | str] | None = None,
    unit_m: float | None = None,
) -> dict:
    """The options in one canonical form: the cache compares these."""
    if int(max_triangles) < 4:
        raise ValueError("max_triangles must be at least 4")
    return {
        "max_triangles": int(max_triangles),
        "deflection_mm": None if deflection_mm is None else float(deflection_mm),
        "angular_deflection": float(angular_deflection),
        "crease_angle": float(crease_angle),
        "exclude": _canonical_parts(exclude),
        "include": _canonical_parts(include),
        "unit_m": None if unit_m is None else float(unit_m),
    }


def _write_atomic(path: Path, data: bytes) -> None:
    from flight_replay.outputs import write_atomic

    write_atomic(path, data)  # beside it, moved into place; no partial file left on failure


def report_path(glb: str | Path) -> Path:
    """Where the JSON report of a converted GLB is."""
    return Path(glb).with_suffix(".json")


def convert_step(
    src: str | Path,
    out: str | Path,
    *,
    max_triangles: int = 150_000,
    deflection_mm: float | None = None,
    angular_deflection: float = 0.3,
    crease_angle: float = 35.0,
    exclude: Sequence[int | str] = (),
    include: Sequence[int | str] | None = None,
    unit_m: float | None = None,
) -> ConversionReport:
    """Convert a STEP file to a GLB mesh in metres, axes as in the CAD file.

    ``max_triangles`` is the budget for the whole model. ``deflection_mm`` is
    the largest distance between the CAD surface and the tessellation before
    decimation; ``None`` takes 1e-4 of the chosen parts' box diagonal.
    ``angular_deflection`` (radians) limits the turn between neighbouring
    facets. Edges sharper than ``crease_angle`` (degrees) stay sharp.
    ``include``/``exclude`` choose parts by index or name (see ``list_parts``).
    ``unit_m`` is the length of one file unit in metres; ``None`` takes the
    unit the file declares. The report is also written next to the GLB.
    """
    _require()
    import trimesh

    options = _options(
        max_triangles, deflection_mm, angular_deflection, crease_angle, exclude, include, unit_m
    )
    src, out = Path(src), Path(out)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    data = src.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    cad = _read_step(src, data)
    timings["read"] = cad.read_s
    chosen = _select(cad.names, options["include"], options["exclude"] or ())
    scale = _scale_to_m(cad, options["unit_m"])  # reader millimetres -> metres
    to_true_mm = scale * 1000.0

    t = time.perf_counter()
    boxes = {i: _box(cad.shapes[i]) for i in chosen}
    lo = np.min([b[0] for b in boxes.values()], axis=0)
    hi = np.max([b[1] for b in boxes.values()], axis=0)
    diagonal_mm = float(np.linalg.norm(hi - lo)) * to_true_mm
    linear_mm = options["deflection_mm"] or DEFAULT_DEFLECTION_REL * diagonal_mm
    timings["measure"] = time.perf_counter() - t

    t = time.perf_counter()
    tessellated = _tessellate(
        [cad.shapes[i] for i in chosen], linear_mm / to_true_mm, options["angular_deflection"]
    )
    timings["tessellate"] = time.perf_counter() - t

    t = time.perf_counter()
    weld_tol = max(1e-6, 1e-3 * linear_mm) / to_true_mm  # reader units
    welded = {}
    for i, (v, f) in zip(chosen, tessellated, strict=True):
        if len(f):
            welded[i] = _weld(v, f, weld_tol)
    if not welded:
        raise ValueError(f"{src}: the chosen parts gave no triangles")
    timings["weld"] = time.perf_counter() - t

    t = time.perf_counter()
    keys = list(welded)
    counts = [len(welded[i][1]) for i in keys]
    targets = dict(zip(keys, _allocate(counts, options["max_triangles"]), strict=True))
    decimated = {i: _decimate(*welded[i], targets[i]) for i in keys}
    coarser: dict[int, float] = {}
    for i in keys:  # the decimator refuses to collapse slivers: tessellate coarser instead
        factor = 1.0
        while len(decimated[i][1]) > targets[i] and factor < 1e4:
            factor *= 2.0
            ((v, f),) = _tessellate(
                [cad.shapes[i]],
                factor * linear_mm / to_true_mm,
                min(1.0, factor * options["angular_deflection"]),
                fresh=True,
            )
            if len(f):
                decimated[i] = _decimate(*_weld(v, f, weld_tol), targets[i])
                coarser[i] = round(factor * linear_mm, 6)
        if len(decimated[i][1]) > targets[i]:
            raise ValueError(
                f"max_triangles={options['max_triangles']} is too small: part {i} "
                f"({cad.names[i]}) cannot be made smaller than {len(decimated[i][1])} triangles"
            )
    timings["decimate"] = time.perf_counter() - t

    t = time.perf_counter()

    def volume(v, f) -> float | None:  # v in reader units
        if cad.kind != "solid":
            return None
        return float(f"{abs(_signed_volume(v, f)) * scale**3:.6g}")

    scene = trimesh.Scene()
    width = len(str(len(cad.shapes) - 1))
    parts, metre_meshes = [], []
    for i in keys:
        v, f = decimated[i]
        v = v * scale
        flipped = False
        if cad.kind == "solid" and _signed_volume(v, f) < 0:
            f, flipped = f[:, ::-1].copy(), True
        check = _surface_check(f)
        metre_meshes.append((v, f))
        pos, faces, normals = crease_normals(v, f, options["crease_angle"])
        mesh = trimesh.Trimesh(pos, faces, vertex_normals=normals, process=False)
        color = cad.colors[i]
        if color is not None:
            mesh.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(
                    name=f"color_{i}",
                    baseColorFactor=[*color, 1.0],
                    metallicFactor=0.0,
                    roughnessFactor=0.6,
                )
            )
        node = f"{i:0{width}d}_{cad.names[i]}"
        scene.add_geometry(mesh, node_name=node, geom_name=node)
        parts.append(
            {
                "index": i,
                "name": cad.names[i],
                "node": node,
                "triangles_tessellated": len(welded[i][1]),
                "triangles": len(faces),
                "vertices": len(pos),
                "bounds_m": _round_box(np.array([v.min(axis=0), v.max(axis=0)])),
                "volume_m3": volume(*welded[i]),
                "mesh_volume_m3": volume(v / scale, f),
                "color_srgb": None if color is None else _linear_to_srgb(color),
                "turned_inside_out": flipped,
                "coarser_deflection_mm": coarser.get(i),
                **check,
            }
        )
    timings["normals"] = time.perf_counter() - t

    t = time.perf_counter()
    glb = scene.export(file_type="glb", include_normals=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(out, glb)
    timings["write"] = time.perf_counter() - t
    guess = _axis_guess(metre_meshes)

    all_v = np.concatenate([m[0] for m in metre_meshes])
    bounds = np.array([all_v.min(axis=0), all_v.max(axis=0)])
    file_mm = _file_unit_mm(cad.file_units)
    timings["total"] = time.perf_counter() - t0
    report = ConversionReport(
        source=str(src.resolve()),
        source_sha256=sha,
        source_bytes=len(data),
        output=str(out.resolve()),
        glb_bytes=len(glb),
        converter_version=CONVERTER_VERSION,
        options=options,
        resolved={
            "deflection_mm": round(linear_mm, 6),
            "parts": [p["index"] for p in parts],
            "scale_reader_mm_to_m": scale,
        },
        units={
            "file_length_units": cad.file_units,
            "file_unit_m": None if file_mm is None else file_mm / 1000.0,
            "unit_m_used": options["unit_m"] or (None if file_mm is None else file_mm / 1000.0),
            "from": "option unit_m" if options["unit_m"] else "STEP file",
            "output": "metre",
        },
        names_from=cad.names_from,
        triangles_tessellated=sum(p["triangles_tessellated"] for p in parts),
        triangles=sum(p["triangles"] for p in parts),
        bounds_m=_round_box(bounds),
        extents_m=[round(float(e), 5) for e in bounds[1] - bounds[0]],
        parts=parts,
        excluded=[
            {"index": i, "name": cad.names[i]} for i in range(len(cad.shapes)) if i not in chosen
        ],
        axis_guess=guess,
        timings_s={k: round(v, 3) for k, v in timings.items()},
    )
    _write_atomic(report_path(out), report.to_json().encode("utf-8"))
    return report


# --------------------------------------------------------------------------- cache


def cache_name(src: str | Path, options: dict, sha256: str | None = None) -> str:
    """File name of a cached mesh: the STEP file's name, its content hash and
    a hash of the options, so that several option sets of one file coexist."""
    src = Path(src)
    sha = sha256 or _sha256(src)
    key = json.dumps({"options": options, "converter": CONVERTER_VERSION}, sort_keys=True)
    opt = hashlib.sha256(key.encode()).hexdigest()[:10]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", src.stem).strip("._") or "model"
    return f"{stem}-{sha[:12]}-{opt}.glb"


def ensure_mesh(src: str | Path, cache_dir: str | Path, **options) -> Path:
    """The GLB for ``src`` converted with ``options`` (those of
    ``convert_step``), from ``cache_dir`` when it is there already.

    A cached file is used when its report names the same source content
    (SHA-256), the same options and the same converter version; otherwise the
    STEP file is converted and the result stored. The report sits next to the
    GLB (``report_path``)."""
    _require()
    canonical = _options(**options)
    src = Path(src)
    sha = _sha256(src)
    out = Path(cache_dir) / cache_name(src, canonical, sha)
    rp = report_path(out)
    if out.is_file() and rp.is_file():
        try:
            old = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if (
            old is not None
            and old.get("source_sha256") == sha
            and old.get("options") == canonical
            and old.get("converter_version") == CONVERTER_VERSION
            and old.get("glb_bytes") == out.stat().st_size
        ):
            return out
    convert_step(src, out, **options)
    return out

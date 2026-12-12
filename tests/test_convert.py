"""STEP to mesh: parts, units, budget, normals, report and cache.

The STEP files are built here with OpenCascade; no CAD file of a real
aircraft is needed. Skipped when the optional CAD packages are missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from flight_replay.scene import convert  # must import without the CAD packages

pytest.importorskip("OCP")
pytest.importorskip("fast_simplification")
trimesh = pytest.importorskip("trimesh")

from OCP.BRep import BRep_Builder  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt  # noqa: E402
from OCP.Interface import Interface_Static  # noqa: E402
from OCP.STEPControl import (  # noqa: E402
    STEPControl_AsIs,
    STEPControl_Controller,
    STEPControl_Writer,
)
from OCP.TopoDS import TopoDS_Compound  # noqa: E402

BIG5_NAME = "圓柱"  # written as raw Big5 bytes, as a Chinese-locale CAD program does
ESCAPED = (b"\\X2\\7FFC\\X0\\_b", "翼_b")  # ISO 10303-21 escape and its text


def box(x0, y0, z0, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), dx, dy, dz).Shape()


def cylinder(x, y, z, radius, height):
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), radius, height
    ).Shape()


def write_step(path, solids, names=None, unit="MM"):
    """Solids (shapes in millimetres) to a STEP file in ``unit``; ``names``
    (bytes) are written into the solids in order, as SolidWorks does."""
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for s in solids:
        builder.Add(compound, s)
    # The STEP settings exist only once the STEP controller is set up; before
    # that (the first file of a process) SetCVal_s fails quietly and the file
    # would be written in millimetres.
    STEPControl_Controller.Init_s()
    if not Interface_Static.SetCVal_s("write.step.unit", unit):
        raise ValueError(f"write.step.unit: {unit!r} not accepted")
    try:
        writer = STEPControl_Writer()
        writer.Transfer(compound, STEPControl_AsIs)
        writer.Write(str(path))
    finally:
        Interface_Static.SetCVal_s("write.step.unit", "MM")
    if names:
        data = path.read_bytes()
        parts = data.split(b"MANIFOLD_SOLID_BREP('',")
        assert len(parts) == len(names) + 1
        out = parts[0]
        for name, rest in zip(names, parts[1:], strict=True):
            out += b"MANIFOLD_SOLID_BREP('" + name + b"'," + rest
        path.write_bytes(out)
    return path


def three_parts():
    """box_a 100x20x10 mm, a 30 mm cube, a cylinder r 20 h 60."""
    return [
        box(0, 0, 0, 100, 20, 10),
        box(0, 50, 0, 30, 30, 30),
        cylinder(200, 0, 0, 20, 60),
    ]


@pytest.fixture(scope="module")
def step_mm(tmp_path_factory):
    path = tmp_path_factory.mktemp("step") / "three.step"
    return write_step(path, three_parts(), [b"box_a", ESCAPED[0], BIG5_NAME.encode("big5")])


def glb_meshes(path):
    """name -> (vertices, faces, normals stored in the file)."""
    scene = trimesh.load(str(path), process=False)
    out = {}
    for node in scene.graph.nodes_geometry:
        _, geom = scene.graph[node]
        g = scene.geometry[geom]
        out[node] = (np.asarray(g.vertices), np.asarray(g.faces), g._cache.cache["vertex_normals"])
    return out


# --------------------------------------------------------------------------- parts and units


def test_list_parts(step_mm):
    parts = convert.list_parts(step_mm)
    assert [p.index for p in parts] == [0, 1, 2]
    assert [p.name for p in parts] == ["box_a", ESCAPED[1], BIG5_NAME]
    assert all(p.kind == "solid" and p.color_srgb is None for p in parts)
    assert np.allclose(parts[0].bounds_m, [[0, 0, 0], [0.1, 0.02, 0.01]], atol=1e-6)
    assert np.allclose(parts[1].bounds_m, [[0, 0.05, 0], [0.03, 0.08, 0.03]], atol=1e-6)
    assert np.allclose(parts[2].bounds_m, [[0.18, -0.02, 0], [0.22, 0.02, 0.06]], atol=5e-4)
    assert parts[0].volume_m3 == pytest.approx(2e-5, rel=1e-3)
    assert parts[2].volume_m3 == pytest.approx(np.pi * 0.02**2 * 0.06, rel=0.05)
    assert parts[0].faces == 6 and parts[2].faces == 3
    assert parts[0].overlaps == []


def test_overlapping_parts_are_flagged(tmp_path):
    path = write_step(tmp_path / "dup.step", [box(0, 0, 0, 10, 10, 10), box(2, 2, 2, 6, 6, 6)])
    parts = convert.list_parts(path)
    assert parts[1].overlaps == [(0, 1.0)]  # the small box lies inside the big one's box
    assert parts[0].overlaps == []


@pytest.mark.parametrize(
    ("unit", "names", "unit_m", "size_m"),
    [
        ("MM", ["millimetre"], 0.001, 1.0),
        ("M", ["metre"], 1.0, 1.0),
        ("INCH", ["INCH"], 0.0254, 1.0),
    ],
)
def test_units_to_metres(tmp_path, unit, names, unit_m, size_m):
    path = write_step(tmp_path / f"b_{unit}.step", [box(0, 0, 0, 1000, 500, 100)], unit=unit)
    report = convert.convert_step(path, tmp_path / "b.glb")
    assert report.units["file_length_units"] == names
    assert report.units["file_unit_m"] == pytest.approx(unit_m)
    assert report.units["from"] == "STEP file"
    assert np.allclose(report.bounds_m, [[0, 0, 0], [size_m, 0.5 * size_m, 0.1 * size_m]])
    v, _, _ = next(iter(glb_meshes(tmp_path / "b.glb").values()))
    assert np.allclose(v.max(axis=0), [size_m, 0.5 * size_m, 0.1 * size_m])


UNITS = {"MM": (["millimetre"], 0.001), "M": (["metre"], 1.0), "INCH": (["INCH"], 0.0254)}


def _in_fresh_process(code: str) -> str:
    """What ``code``, run in a new interpreter, prints after ``RESULT `` (the
    STEP library writes its own messages to stdout too)."""
    root = Path(__file__).parents[1]
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(root)},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return next(line[7:] for line in done.stdout.splitlines() if line.startswith("RESULT "))


@pytest.mark.parametrize("unit", ["INCH", "M"])
def test_write_step_writes_the_unit_asked_for_as_the_first_file_of_a_process(tmp_path, unit):
    """The helper's unit must hold even before anything else in the process
    has touched OpenCascade's STEP settings (the order pytest -n gives)."""
    out = _in_fresh_process(
        f"""
        import json
        from pathlib import Path
        from tests.test_convert import box, write_step
        path = write_step(Path({str(tmp_path)!r}) / "b.step", [box(0, 0, 0, 1000, 500, 100)],
                          unit={unit!r})
        print("RESULT", json.dumps(path.read_text()))
        """
    )
    text = json.loads(out)
    if unit == "INCH":
        assert "CONVERSION_BASED_UNIT('INCH'" in text
    else:
        assert "SI_UNIT($,.METRE.)" in text and "CARTESIAN_POINT('',(1.,0.5,0.1))" in text


@pytest.mark.parametrize("order", [("MM", "INCH"), ("INCH", "MM"), ("M", "INCH", "MM")])
def test_units_of_files_converted_one_after_another(tmp_path, order):
    """Files in different units converted in one process, in this order: each
    keeps its own unit in the report, the bounds and the GLB's vertices."""
    for unit in set(order):
        write_step(tmp_path / f"b_{unit}.step", [box(0, 0, 0, 1000, 500, 100)], unit=unit)
    out = _in_fresh_process(
        f"""
        import json
        from pathlib import Path
        import numpy as np
        import trimesh
        from flight_replay.scene import convert
        d, seen = Path({str(tmp_path)!r}), []
        for unit in {list(order)!r}:
            r = convert.convert_step(d / f"b_{{unit}}.step", d / f"b_{{unit}}.glb")
            scene = trimesh.load(str(d / f"b_{{unit}}.glb"), process=False)
            v = np.concatenate([g.vertices for g in scene.geometry.values()])
            seen.append([unit, r.units["file_length_units"], r.units["file_unit_m"],
                         r.bounds_m, [v.min(axis=0).tolist(), v.max(axis=0).tolist()]])
        print("RESULT", json.dumps(seen))
        """
    )
    seen = json.loads(out)
    assert [s[0] for s in seen] == list(order)
    for unit, names, unit_m, bounds, vertices in seen:
        assert names == UNITS[unit][0], unit
        assert unit_m == pytest.approx(UNITS[unit][1]), unit
        assert np.allclose(bounds, [[0, 0, 0], [1.0, 0.5, 0.1]]), unit
        assert np.allclose(vertices, [[0, 0, 0], [1.0, 0.5, 0.1]]), unit


def test_unit_override(step_mm, tmp_path):
    """``unit_m`` says what one file unit is, whatever the file declares."""
    report = convert.convert_step(step_mm, tmp_path / "cm.glb", unit_m=0.01, include=[0])
    assert np.allclose(report.bounds_m, [[0, 0, 0], [1.0, 0.2, 0.1]])
    assert report.units["unit_m_used"] == 0.01
    assert report.units["from"] == "option unit_m"
    assert convert.list_parts(step_mm, unit_m=0.01)[0].bounds_m[1][0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- choosing parts


def test_exclude_by_index_and_name(step_mm, tmp_path):
    by_index = convert.convert_step(step_mm, tmp_path / "i.glb", exclude=[2])
    by_name = convert.convert_step(step_mm, tmp_path / "n.glb", exclude=[BIG5_NAME])
    for report, glb in ((by_index, "i.glb"), (by_name, "n.glb")):
        assert [p["index"] for p in report.parts] == [0, 1]
        assert report.excluded == [{"index": 2, "name": BIG5_NAME}]
        assert sorted(glb_meshes(tmp_path / glb)) == ["0_box_a", f"1_{ESCAPED[1]}"]
    only = convert.convert_step(step_mm, tmp_path / "o.glb", include=["box_a", 2], exclude=["2"])
    assert [p["index"] for p in only.parts] == [0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"exclude": [3]}, "index 3"),
        ({"exclude": ["wing"]}, "name 'wing'"),
        ({"include": [-1]}, "index -1"),
    ],
)
def test_wrong_part_is_a_clear_error(step_mm, tmp_path, kwargs, message):
    with pytest.raises(convert.PartSelectionError) as err:
        convert.convert_step(step_mm, tmp_path / "x.glb", **kwargs)
    text = str(err.value)
    assert message in text
    for name in ("box_a", ESCAPED[1], BIG5_NAME):  # the error lists what exists
        assert name in text
    assert not (tmp_path / "x.glb").exists()


def test_nothing_left_is_an_error(step_mm, tmp_path):
    with pytest.raises(convert.PartSelectionError, match="no part"):
        convert.convert_step(step_mm, tmp_path / "x.glb", exclude=[0, 1, 2])


# --------------------------------------------------------------------------- mesh


def test_triangle_budget(step_mm, tmp_path):
    report = convert.convert_step(
        step_mm, tmp_path / "b.glb", max_triangles=200, deflection_mm=0.005, angular_deflection=0.05
    )
    assert report.triangles_tessellated > 500  # a fine tessellation, then decimated
    assert report.triangles <= 200
    meshes = glb_meshes(tmp_path / "b.glb")
    assert sum(len(f) for _, f, _ in meshes.values()) == report.triangles
    cyl = next(p for p in report.parts if p["index"] == 2)
    assert cyl["triangles"] < cyl["triangles_tessellated"]
    assert all(p["open_edges"] == 0 and not p["turned_inside_out"] for p in report.parts)
    assert cyl["mesh_volume_m3"] == pytest.approx(cyl["volume_m3"], rel=0.05)


def test_normals_box_sharp_cylinder_smooth(step_mm, tmp_path):
    convert.convert_step(step_mm, tmp_path / "n.glb", deflection_mm=0.05)
    meshes = glb_meshes(tmp_path / "n.glb")
    for v, f, n in meshes.values():
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fn /= np.linalg.norm(fn, axis=1, keepdims=True)
        centre = v.mean(axis=0)
        assert (np.einsum("ij,ij->i", (v[f].mean(axis=1) - centre), fn) > 0).all()  # outwards

    v, f, n = meshes["0_box_a"]  # every corner of a box face carries the face's normal
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    for k in range(3):
        assert np.allclose(n[f[:, k]], fn, atol=1e-6)

    v, f, n = meshes[f"2_{BIG5_NAME}"]
    side = np.abs(n[:, 2]) < 0.5
    radial = v[side, :2] - [0.2, 0.0]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    assert np.allclose(n[side, :2], radial, atol=1e-3)  # smooth: the true surface normal
    assert np.allclose(n[side, 2], 0.0, atol=1e-6)
    assert np.allclose(np.abs(n[~side, 2]), 1.0)  # the rims stay sharp


def test_crease_normals_keep_a_fading_crease():
    """A crease that dies out inside a smooth surface stays sharp where it runs.

    The surface z = 0.8 |y| max(x, 0) is flat for x < 0 and folds along y = 0
    for x > 0. Its faces are all connected through the flat part, so smoothing
    by connected regions would lose the fold; smoothing per corner keeps it."""
    xs = np.arange(5) - 2.0
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    v = np.stack([gx.ravel(), gy.ravel(), 0.8 * np.abs(gy.ravel()) * np.maximum(gx.ravel(), 0)], 1)
    f = []
    for i in range(4):
        for j in range(4):
            a, b, c, d = i * 5 + j, (i + 1) * 5 + j, (i + 1) * 5 + j + 1, i * 5 + j + 1
            f += [[a, b, c], [a, c, d]]
    pos, faces, normals = convert.crease_normals(v, np.array(f), crease_deg=40.0)

    def copies(p):
        return int(np.all(np.isclose(pos, p), axis=1).sum())

    assert copies([1, 0, 0]) == 2  # on the fold: one vertex per side
    assert copies([-1, 0, 0]) == 1  # flat part: smooth
    assert np.allclose(pos[faces], v[np.array(f)])  # same triangles
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


# --------------------------------------------------------------------------- report


def test_report(step_mm, tmp_path):
    out = tmp_path / "r.glb"
    report = convert.convert_step(step_mm, out, max_triangles=1000, crease_angle=30.0)
    on_disk = json.loads(convert.report_path(out).read_text(encoding="utf-8"))
    assert on_disk == json.loads(report.to_json())
    assert convert.ConversionReport.from_json(report.to_json()) == report
    assert report.source_sha256 == hashlib.sha256(step_mm.read_bytes()).hexdigest()
    assert report.source == str(step_mm.resolve())
    assert report.converter_version == convert.CONVERTER_VERSION
    assert report.options == {
        "max_triangles": 1000,
        "deflection_mm": None,
        "angular_deflection": 0.3,
        "crease_angle": 30.0,
        "exclude": [],
        "include": None,
        "unit_m": None,
    }
    assert report.resolved["deflection_mm"] > 0
    assert report.glb_bytes == out.stat().st_size
    assert report.names_from == "step-bytes"
    first = report.parts[0]
    assert first["name"] == "box_a" and first["index"] == 0 and first["node"] == "0_box_a"
    assert first["triangles_tessellated"] == first["triangles"] == 12
    assert first["volume_m3"] == pytest.approx(2e-5)
    assert np.allclose(first["bounds_m"], [[0, 0, 0], [0.1, 0.02, 0.01]])
    assert np.allclose(report.bounds_m, [[0, -0.02, 0], [0.22, 0.08, 0.06]], atol=1e-4)
    assert set(report.timings_s) >= {"read", "tessellate", "decimate", "normals", "total"}
    assert report.axis_guess["is_guess"] is True


def test_axis_guess_on_a_symmetric_shape(tmp_path):
    """Span from mirror symmetry; nose and top lines from length and height."""
    shapes = [
        box(-200, -15, -15, 400, 30, 30),  # fuselage along x
        box(-60, -350, 10, 80, 700, 6),  # wing along y
        box(150, -2, 15, 40, 4, 90),  # fin up +z, at the back
        box(150, -100, 0, 40, 200, 4),  # tailplane
    ]
    path = write_step(tmp_path / "plane.step", shapes)
    guess = convert.convert_step(path, tmp_path / "plane.glb").axis_guess
    assert (guess["span_axis"], guess["nose_line"], guess["up_line"]) == ("y", "x", "z")
    assert guess["signs"] == "not guessed" and guess["reasoning"]


def test_axis_guess_declines_without_symmetry(tmp_path):
    shapes = [box(0, 0, 0, 100, 100, 40), box(100, 0, 0, 30, 50, 20), box(0, 100, 0, 10, 30, 30)]
    path = write_step(tmp_path / "lump.step", shapes)
    guess = convert.convert_step(path, tmp_path / "lump.glb").axis_guess
    assert guess["span_axis"] is None and guess["nose_line"] is None


def test_colors_kept_and_none_added(tmp_path):
    from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

    from flight_replay.scene.model import load_model

    doc = TDocStd_Document(TCollection_ExtendedString("test"))
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    for name, shape, rgb in [
        ("blue box", box(0, 0, 0, 10, 10, 10), (0.1, 0.2, 0.8)),
        ("plain box", box(20, 0, 0, 10, 10, 10), None),
    ]:
        label = shapes.AddShape(shape, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))  # a product name
        if rgb:
            colors.SetColor(label, Quantity_Color(*rgb, Quantity_TOC_RGB), XCAFDoc_ColorSurf)
    writer = STEPCAFControl_Writer()
    writer.Transfer(doc, STEPControl_AsIs)
    writer.Write(str(tmp_path / "color.step"))

    parts = convert.list_parts(tmp_path / "color.step")
    assert [p.name for p in parts] == ["blue box", "plain box"]  # products name unnamed solids
    assert parts[1].color_srgb is None
    convert.convert_step(tmp_path / "color.step", tmp_path / "color.glb")
    loaded = {p.name: p.color for p in load_model(tmp_path / "color.glb").parts}
    assert np.allclose(loaded["0_blue box"], (0.1, 0.2, 0.8), atol=0.01)  # linear, as glTF
    assert loaded["1_plain box"] is None  # no colour of our own


# --------------------------------------------------------------------------- cache


@pytest.fixture
def counted(monkeypatch):
    calls = []
    real = convert.convert_step

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(convert, "convert_step", counting)
    return calls


def test_cache_hit_and_miss(tmp_path, counted):
    src = write_step(tmp_path / "model.step", three_parts(), [b"a", b"b", b"c"])
    cache = tmp_path / "cache"
    first = convert.ensure_mesh(src, cache, max_triangles=500, exclude=[1])
    assert len(counted) == 1 and first.is_file() and convert.report_path(first).is_file()
    stamp = first.stat().st_mtime_ns

    again = convert.ensure_mesh(src, cache, exclude=(1,), max_triangles=500)
    assert again == first and len(counted) == 1  # same file, same options: no conversion
    assert first.stat().st_mtime_ns == stamp

    other = convert.ensure_mesh(src, cache, max_triangles=500, exclude=[1], crease_angle=20)
    assert len(counted) == 2 and other != first  # changed option: a second file
    assert first.is_file()  # both option sets are kept

    write_step(src, [box(0, 0, 0, 50, 50, 50)], [b"a"])  # changed content, same path
    changed = convert.ensure_mesh(src, cache, max_triangles=500)
    assert len(counted) == 3 and changed != first
    assert convert.ensure_mesh(src, cache, max_triangles=500) == changed
    assert len(counted) == 3


def test_cache_checks_the_report(tmp_path, counted):
    src = write_step(tmp_path / "model.step", [box(0, 0, 0, 10, 10, 10)])
    cache = tmp_path / "cache"
    out = convert.ensure_mesh(src, cache)
    report = convert.report_path(out)
    data = json.loads(report.read_text(encoding="utf-8"))
    data["options"]["crease_angle"] = 1.0
    report.write_text(json.dumps(data), encoding="utf-8")
    assert convert.ensure_mesh(src, cache) == out and len(counted) == 2  # mismatch: redone
    report.unlink()
    assert convert.ensure_mesh(src, cache) == out and len(counted) == 3  # no report: redone
    assert convert.ensure_mesh(src, cache) == out and len(counted) == 3


def test_cache_names(tmp_path):
    src = write_step(tmp_path / "My Plane v2.step", [box(0, 0, 0, 10, 10, 10)])
    a = convert.cache_name(src, convert._options())
    b = convert.cache_name(src, convert._options(max_triangles=1000))
    assert a.startswith("My_Plane_v2-") and a.endswith(".glb") and a != b


# --------------------------------------------------------------------------- without the packages


def test_missing_packages_give_one_clear_error(tmp_path):
    code = textwrap.dedent(
        """
        import sys
        sys.modules["OCP"] = None  # import OCP now fails
        from flight_replay.scene import convert
        for call in (
            lambda: convert.list_parts("x.step"),
            lambda: convert.convert_step("x.step", "x.glb"),
            lambda: convert.ensure_mesh("x.step", "cache"),
        ):
            try:
                call()
            except convert.CadDependencyError as e:
                assert "flight-replay[cad]" in str(e) and "OCP" in str(e), e
            else:
                raise AssertionError("no error")
        print("ok")
        """
    )
    (tmp_path / "x.step").write_text("ISO-10303-21;")
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_cli_model_parts_and_convert(step_mm, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from flight_replay.cli import app
    from flight_replay.scene.model import load_model

    monkeypatch.setenv("FLIGHT_REPLAY_DATA", str(tmp_path / "data"))
    runner = CliRunner()
    r = runner.invoke(app, ["model", "parts", str(step_mm)])
    assert r.exit_code == 0, r.output
    assert len(r.output.strip().splitlines()) == 1 + len(convert.list_parts(step_mm))

    r = runner.invoke(app, ["model", "convert", str(step_mm), "-x", "0"])
    assert r.exit_code == 0, r.output
    glb = Path(r.output.strip().splitlines()[0])
    assert glb.is_file() and tmp_path / "data" / "models" in glb.parents
    assert load_model(glb).triangles > 0
    made = glb.stat().st_mtime_ns
    again = runner.invoke(app, ["model", "convert", str(step_mm), "-x", "0"])
    assert Path(again.output.strip().splitlines()[0]) == glb
    assert glb.stat().st_mtime_ns == made  # reused, not converted again

    out = tmp_path / "named.glb"
    r = runner.invoke(app, ["model", "convert", str(step_mm), "-o", str(out)])
    assert r.exit_code == 0 and out.is_file()
    r = runner.invoke(app, ["model", "convert", str(step_mm), "-x", "99"])
    assert r.exit_code == 2 and "error:" in r.output

"""The scene file: parsing, errors, command-line precedence, ``scene check``.

None of this needs a GPU. Inputs are a synthetic ACMI file and the built-in
placeholder model (written to an OBJ file where a model file is needed).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from flight_replay.cli import app
from flight_replay.scene.camera import Chase, Fit, Orbit, Top
from flight_replay.scene.config import (
    COMMAND_LINE_MODEL,
    Overrides,
    SceneError,
    apply_overrides,
    load_scene,
    parse_scene,
    read_scene_data,
)

runner = CliRunner()


def write_acmi(path: Path, seconds: int = 10) -> Path:
    """Three objects on straight legs at 10 Hz: 101 (A, Blue), 102 (B, Red)
    and 103 (C, Green), which appears at 2 s."""
    lines = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        "0,ReferenceTime=2026-01-01T00:00:00Z",
        "0,ReferenceLongitude=20.0",
        "0,ReferenceLatitude=10.0",
    ]
    for i in range(seconds * 10 + 1):
        t = i / 10
        lines.append(f"#{t:.1f}")
        first = i == 0
        lines.append(
            f"101,T={t * 2e-4:.7f}|0.0000000|80.0|0.0|0.0|90.0" + (",Name=A,Color=Blue" * first)
        )
        lines.append(
            f"102,T={t * 2e-4:.7f}|0.0003000|90.0|20.0|0.0|90.0" + (",Name=B,Color=Red" * first)
        )
        if i >= 20:
            extra = ",Name=C,Color=Green" if i == 20 else ""
            lines.append(f"103,T=0.0001000|{t * 1e-4:.7f}|70.0|0.0|0.0|0.0{extra}")
    path.write_text("\n".join(lines) + "\n")
    return path


GOOD = """
input = "duel.acmi"

[output]
size = "640x360"
fps = 25
speed = 2.0
from = 1.0
to = 9.0

[environment]
palette = "dusk"
ground = 5.0

[models.fighter]
file = "models/plane.obj"
nose = "-x"
up = "+z"
scale = 6.0
origin = [0.0, 0.0, 0.1]

[models.small]
span = 1.0
scale = 3.0

[aircraft_defaults]
model = "fighter"
trail = 4.0

[[aircraft]]
object = 101
name = "Alpha"
color = "#123456"

[[aircraft]]
object = "102"
model = "small"
color = "orange"
trail = 0

[[aircraft]]
object = "103"
show = false

[[shot]]
from = 0.0
camera = "fit"
aircraft = ["101", "102"]
bearing = 200
elevation = 30
margin = 0.25

[[shot]]
from = 4.0
camera = "chase"
target = "101"
range = 60
blend = 1.0

[[shot]]
from = 7.0
camera = "top"
blend = 2.0
"""


@pytest.fixture
def scene_dir(tmp_path) -> Path:
    pytest.importorskip("trimesh")
    from flight_replay.scene.model import placeholder_model

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "models").mkdir()
    _write_obj(placeholder_model(2.0), tmp_path / "models" / "plane.obj")
    (tmp_path / "duel.toml").write_text(GOOD)
    return tmp_path


def _write_obj(model, path: Path) -> None:
    import numpy as np
    import trimesh

    meshes = [trimesh.Trimesh(p.positions, p.indices, process=False) for p in model.parts]
    mesh = trimesh.util.concatenate(meshes)
    mesh.vertices = np.asarray(mesh.vertices) * [-1, 1, 1]  # nose to -x
    mesh.export(path)


def _scene(tmp_path: Path, text: str, overrides: Overrides | None = None):
    write_acmi(tmp_path / "duel.acmi")
    path = tmp_path / "s.toml"
    path.write_text(text)
    return load_scene(path, overrides)


def _error(tmp_path: Path, text: str, overrides: Overrides | None = None) -> str:
    with pytest.raises(SceneError) as e:
        _scene(tmp_path, text, overrides)
    return str(e.value)


# --- a good file ---------------------------------------------------------------------


def test_good_scene(scene_dir):
    s = load_scene(scene_dir / "duel.toml")
    assert s.size == (640, 360) and s.fps == 25 and s.speed == 2.0
    assert (s.start, s.end) == (1.0, 9.0) and s.frames == 100
    assert s.palette == "dusk" and s.origin[2] == 5.0
    a, b = s.aircraft
    assert (a.key, a.name, a.color, a.model, a.trail) == ("101", "Alpha", "#123456", "fighter", 4.0)
    assert (b.key, b.name, b.color, b.model, b.trail) == ("102", "B", "#ee8a2b", "small", 0.0)
    assert [o.id_text for o in s.hidden] == ["103"]
    assert [type(x.camera) for x in s.shots] == [Fit, Chase, Top]
    assert [x.blend for x in s.shots] == [0.0, 1.0, 2.0]
    assert s.shots[1].camera.range_m == 60 and s.shots[0].camera.aircraft == ["101", "102"]
    models = s.load_models()
    assert models["small"].span == pytest.approx(1.0)
    assert models["fighter"].span == pytest.approx(2.0)
    assert models["fighter"].origin == pytest.approx([0.0, 0.0, 0.1])
    planes = s.build_aircraft(models)
    assert [p.scale for p in planes] == [6.0, 3.0]
    assert [p.key for p in planes] == ["101", "102"]
    text = s.summary()
    for part in ("640x360", "100 frames", "Alpha", "hidden: 103 (C)", "fit", "blend 2 s"):
        assert part in text


def test_defaults_without_a_file(tmp_path):
    """No scene file: what the command-line options alone gave before."""
    s = load_scene(None, Overrides(input=write_acmi(tmp_path / "d.acmi")))
    assert s.size == (1920, 1080) and s.fps == 30 and s.speed == 1.0
    assert (s.start, s.end) == (0.0, 10.0)
    assert [a.key for a in s.aircraft] == ["101", "102", "103"]
    assert [a.color for a in s.aircraft] == ["#2f7bd6", "#e0483a", "#3fa557"]  # ACMI colours
    assert {a.model for a in s.aircraft} == {"placeholder"}
    assert len(s.shots) == 1 and s.shots[0].camera == Orbit()


def test_relative_paths_follow_the_scene_file(scene_dir, monkeypatch):
    monkeypatch.chdir(scene_dir.parent)  # not the scene file's folder
    data = read_scene_data(scene_dir / "duel.toml")
    assert data["input"] == str(scene_dir / "duel.acmi")
    assert data["models"]["fighter"]["file"] == str(scene_dir / "models" / "plane.obj")


# --- errors -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("input = ", "not valid TOML"),
        ('inptu = "x"', "inptu: unknown key (did you mean 'input'?)"),
        ("[output]\nfsp = 5", "output.fsp: unknown key (did you mean 'fps'?); allowed here: size"),
        ('[output]\nsize = "big"', "output.size: size must look like 1920x1080"),
        ("[output]\nfps = 0", "output.fps: Input should be greater than or equal to 1 (got 0)"),
        ("[output]\nfrom = 5\nto = 3", "output: to (3) must be later than from (5)"),
        ('[environment]\npalette = "night"', "unknown palette 'night'; choose from clear"),
        ('[models.f]\nfile = "a.glb"\nspan = 3', "models.f: span sets the size of the built-in"),
        ("[models.f]\nnose = '-x'", "models.f: nose describe a model file; this model has no file"),
        ("[models.f]\nfile = 'a.glb'\nnose = '+x'\nup = '-x'", "must be different axes"),
        ("[models.f]\nfile = 'a.glb'\nup = 'z'", "models.f.up: Input should be '+x'"),
        ("[aircraft_defaults]\nmodel = 'figter'", "aircraft_defaults.model: no [models.figter]"),
        ("[[aircraft]]\nname = 'A'", "aircraft[0].object: required, but missing"),
        ("[[aircraft]]\nobject = '101'\ncolor = 'pink'", 'colour must be "#rrggbb"'),
        (
            "[[aircraft]]\nobject = '101'\n[[aircraft]]\nobject = 101",
            "aircraft[1].object: '101' is already aircraft[0]",
        ),
        ("[[shot]]\ncamera = 'fitt'", "unknown camera 'fitt' (did you mean 'fit'?); choose from"),
        (
            "[[shot]]\ncamera = 'orbit'\nrnage = 3",
            "shot 1 (shot[0]): camera 'orbit': rnage: unknown key (did you mean 'range'?); "
            "allowed here: from, camera, blend, blend_keep, blend_clock, target, range",
        ),
        (
            "[[shot]]\ncamera = 'fit'\nmargin = 1.5",
            "shot 1 (shot[0]): camera 'fit': margin: Input should",
        ),
        (
            "[[shot]]\ncamera = 'fit'\nmin_range = 50\nmax_range = 10",
            "min_range must not be larger than max_range",
        ),
        (
            "[[shot]]\nfrom = 3\n[[shot]]\nfrom = 2",
            "shot 2 (shot[1].from): 2.0 must be later than shot 1's from",
        ),
        ("[[shot]]\nblend = 1", "shot 1 (shot[0].blend): the first shot has nothing to blend from"),
        ('[cone]\nstate = "flash"', "cone.state: unknown cone state 'flash'; choose from green"),
        ("[cone]\nwin_time = 0", "cone.win_time: Input should be greater than 0"),
    ],
)
def test_file_errors_name_the_key(tmp_path, text, expected):
    assert expected in _error(tmp_path, text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[[aircraft]]\nobject = '7'", "aircraft[0].object: no object '7'"),
        ("[models.f]\nfile = 'nothere.glb'\n[aircraft_defaults]\nmodel = 'f'", "file not found"),
        ("[output]\nto = 20", "output.to: 20 s is after the end of the file (10.00 s)"),
        ("[output]\nfrom = 12", "output.from: 12 s is not before the end of the file"),
        ("[[shot]]\nfrom = 11", "shot 1 (shot[0].from): 11 s is not before the end of the file"),
        (
            "[[shot]]\n[[shot]]\nfrom = 5\nblend = 6",
            "shot 2 (shot[1].blend): 6 s is longer than the shot (5.00 s)",
        ),
        (
            "[[aircraft]]\nobject = '102'\nshow = false\n[[shot]]\ncamera = 'chase'\ntarget = 102",
            "shot 1 (chase; shot[0]): aircraft '102' has show = false",
        ),
        (
            "[[shot]]\ncamera = 'fit'\naircraft = ['101', '1O2']",
            "shot 1 (fit; shot[0]): no aircraft '1O2' (did you mean '102'?); "
            "aircraft: 101, 102, 103",
        ),
        (
            "[[aircraft]]\nobject = '101'\nshow = false\n[[aircraft]]\nobject = '102'\nshow = "
            "false\n[[aircraft]]\nobject = '103'\nshow = false",
            "every object has show = false",
        ),
    ],
)
def test_errors_against_the_acmi_file(tmp_path, text, expected):
    assert expected in _error(tmp_path, 'input = "duel.acmi"\n' + text)


def test_all_problems_at_once(tmp_path):
    msg = _error(tmp_path, 'input = "duel.acmi"\n[output]\nto = 20\n[[shot]]\nfrom = 11')
    assert "output.to" in msg and "shot 1 (shot[0].from)" in msg


def test_no_input(tmp_path):
    assert "no ACMI file: give it on the command line" in _error(tmp_path, "")


# --- command-line precedence ----------------------------------------------------------


def test_command_line_overrides_the_file(scene_dir):
    o = Overrides(size="320x180", fps=50, speed=1.0, start=0.5, end=None, palette="clear",
                  ground=0.0, trail=7.0)  # fmt: skip
    s = load_scene(scene_dir / "duel.toml", o)
    assert s.size == (320, 180) and s.fps == 50 and s.speed == 1.0
    assert (s.start, s.end) == (0.5, 9.0)  # --to not given: the file's
    assert s.palette == "clear" and s.origin[2] == 0.0
    assert [a.trail for a in s.aircraft] == [7.0, 7.0]  # also over the entry's trail = 0
    assert [a.color for a in s.aircraft] == ["#123456", "#ee8a2b"]  # not on the command line


def test_command_line_input_wins(scene_dir, tmp_path_factory):
    other = write_acmi(tmp_path_factory.mktemp("other") / "x.acmi", seconds=9)
    s = load_scene(scene_dir / "duel.toml", Overrides(input=other))
    assert s.file.path == other.resolve() and s.file.duration == pytest.approx(9.0)


def test_camera_options_go_into_every_shot_that_has_them(scene_dir):
    o = Overrides(shot={"fov": 30.0, "target": "102", "range": 25.0})
    s = load_scene(scene_dir / "duel.toml", o)
    assert [x.camera.fov for x in s.shots] == [30.0, 30.0, 30.0]
    assert s.shots[1].camera.target == "102" and s.shots[1].camera.range_m == 25.0
    assert s.shots[2].camera.target == "102"  # top: whose heading is up
    with pytest.raises(SceneError, match="--turn-rate: no shot's camera has the option turn_rate"):
        load_scene(scene_dir / "duel.toml", Overrides(shot={"turn_rate": 5.0}))


def test_camera_option_checked_like_the_file(tmp_path):
    msg = _error(tmp_path, 'input = "duel.acmi"', Overrides(shot={"elevation": 95.0}))
    want = "shot 1 (shot[0]): camera 'orbit': elevation: Input should be less than or equal to 89.9"
    assert want in msg


def test_command_line_camera_replaces_the_shots(scene_dir):
    s = load_scene(scene_dir / "duel.toml", Overrides(camera="top", shot={"margin": 0.1}))
    assert len(s.shots) == 1 and s.shots[0].camera == Top(margin=0.1)
    s = load_scene(None, Overrides(input=scene_dir / "duel.acmi", shot={"range": 60.0}))
    assert s.shots[0].camera == Orbit(range_m=60.0)


def test_command_line_model(scene_dir):
    obj = scene_dir / "models" / "plane.obj"
    s = load_scene(scene_dir / "duel.toml", Overrides(model=obj, nose="-x", scale=2.0))
    assert {a.model for a in s.aircraft} == {COMMAND_LINE_MODEL}
    m = s.config.models[COMMAND_LINE_MODEL]
    assert (m.file, m.nose, m.up, m.scale) == (str(obj), "-x", "+z", 2.0)
    s = load_scene(scene_dir / "duel.toml", Overrides(scale=2.0, span=4.0))
    assert {k: (m.scale, m.span) for k, m in s.config.models.items()} == {
        "fighter": (2.0, None), "small": (2.0, 4.0), "placeholder": (2.0, 4.0),
    }  # fmt: skip
    with pytest.raises(SceneError, match="give --model too"):
        apply_overrides({}, Overrides(nose="-x"))


def test_cone_state_and_win_time():
    config = parse_scene({"cone": {"state": "fill", "win_time": 2.5}})
    assert (config.cone.state, config.cone.win_time) == ("fill", 2.5)
    assert parse_scene({"cone": {}}).cone.state == "deepen"  # the first treatment


def test_parse_scene_alone():
    config = parse_scene({"shot": [{"camera": "orbit", "range": 12}]})
    assert config.shot[0].mode == Orbit(range_m=12.0)


# --- commands --------------------------------------------------------------------------


def test_cli_scene_check(scene_dir):
    r = runner.invoke(app, ["scene", "check", str(scene_dir / "duel.toml")])
    assert r.exit_code == 0, r.output
    for part in ("640x360, 25 fps", "Alpha", "hidden: 103", "1    0.00 -   4.00 s  fit",
                 "model     fighter:", "model     small:"):  # fmt: skip
        assert part in r.output, part
    bad = scene_dir / "bad.toml"
    bad.write_text(GOOD.replace('camera = "chase"', 'camera = "chaze"'))
    r = runner.invoke(app, ["scene", "check", str(bad)])
    assert r.exit_code == 2 and "unknown camera 'chaze' (did you mean 'chase'?)" in r.output


def test_cli_scene_check_other_input(scene_dir, tmp_path_factory):
    other = write_acmi(tmp_path_factory.mktemp("o") / "short.acmi", seconds=5)
    r = runner.invoke(app, ["scene", "check", str(scene_dir / "duel.toml"), "--input", str(other)])
    assert r.exit_code == 2
    assert "output.to: 9 s is after the end of the file (5.00 s)" in r.output


def test_cli_scene_cameras():
    r = runner.invoke(app, ["scene", "cameras"])
    assert r.exit_code == 0
    for name in ("orbit", "fit", "chase", "fixed", "top", "turn_rate = 0.0", "margin = 0.25"):
        assert name in r.output
    r = runner.invoke(app, ["scene", "cameras", "--json"])
    assert r.exit_code == 0 and '"camera": "fit"' in r.output


def test_cli_scene_frame_errors_before_rendering(scene_dir):
    out = str(scene_dir / "f.png")
    r = runner.invoke(app, ["scene", "frame", "--at", "1", "-o", out])
    assert r.exit_code == 2 and "no ACMI file" in r.output
    toml = str(scene_dir / "duel.toml")
    r = runner.invoke(
        app, ["scene", "frame", "--scene", toml, "--at", "1", "-o", out, "--nose", "-x"]
    )
    assert r.exit_code == 2 and "give --model too" in r.output
    r = runner.invoke(
        app, ["scene", "frame", "--scene", toml, "--at", "1", "-o", out, "--turn-rate", "3"]
    )
    assert r.exit_code == 2 and "--turn-rate: no shot's camera" in r.output


def test_documented_example_is_valid():
    """The annotated example in docs/SCENE.md parses as it stands."""
    import tomllib

    doc = (Path(__file__).parents[1] / "docs" / "SCENE.md").read_text()
    block = doc.split("## Scene file", 1)[1].split("```toml", 1)[1].split("```", 1)[0]
    config = parse_scene(tomllib.loads(block))
    assert [s.camera for s in config.shot] == ["fit", "orbit"]
    assert config.models["fighter"].scale == 6.0


def test_every_scene_file_key_has_help():
    from flight_replay.hud.catalogue import describe_options
    from flight_replay.scene import config as c

    for cls in (c.SceneConfig, c.OutputConfig, c.EnvironmentConfig, c.ModelConfig,
                c.AircraftDefaults, c.AircraftEntry, c.ShotConfig, c.ConeConfig):  # fmt: skip
        for o in describe_options(cls):
            assert o["help"], f"{cls.__name__}.{o['name']} has no help comment"


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"overlay": {"pair": 1}}, "overlay.pair: give two different ACMI ids"),
        (
            {"shot": [{"camera": "orbit", "bearing": float("nan")}]},
            "bearing: Input should be a finite",
        ),
        ({"shot": [{"camera": "fixed", "north": float("inf")}]}, "north: Input should be a finite"),
        ({"shot": [{"camera": "fit", "aircraft": []}]}, "aircraft: give one or more ACMI ids"),
        ({"shot": [{"camera": "follow", "aircraft": []}]}, "aircraft: give one or more ACMI ids"),
        ({"shot": [{"from": float("nan")}]}, r"from\): Input should be a finite"),
        ({"overlay": {"label": {"leaders": [float("nan")]}}}, "leaders"),
    ],
)
def test_bad_values_are_scene_errors(data, expected):
    with pytest.raises(SceneError, match=expected):
        parse_scene(data)


def test_messages_name_the_flag_and_skip_follow_ups(tmp_path):
    """A value from a command-line option is named by the option; a shot whose
    start is wrong gets no second message about its blend."""
    from flight_replay.scene.config import Overrides

    write_acmi(tmp_path / "duel.acmi")
    (tmp_path / "s.toml").write_text(
        'input = "duel.acmi"\n[[shot]]\ncamera = "fit"\n[[shot]]\nfrom = 35\ncamera = "orbit"\n'
    )
    with pytest.raises(SceneError) as e:
        load_scene(tmp_path / "s.toml")
    assert "shot 2 (shot[1].from): 35 s is not before the end" in str(e.value)
    assert "blend" not in str(e.value)
    (tmp_path / "s.toml").write_text('input = "duel.acmi"\n')
    with pytest.raises(SceneError) as e:
        load_scene(tmp_path / "s.toml", Overrides(start=30.0))
    assert "--from: 30 s is not before the end of the file" in str(e.value)
    assert "output.from" not in str(e.value)
    (tmp_path / "s.toml").write_text('input = "duel.acmi"\n[output]\nfrom = 30\n')
    with pytest.raises(SceneError, match=r"output\.from: 30 s"):
        load_scene(tmp_path / "s.toml")

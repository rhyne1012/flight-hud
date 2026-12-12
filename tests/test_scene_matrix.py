"""Every scene kind through every `scene` subcommand.

This project has twice shipped a feature that silently skipped one kind of
scene. Here each kind (a duel, a duel with slow motion and a hold, a fleet
in one picture, a fleet in three panels) meets each row (a subcommand, or
a way of calling one), and every cell either checks what the command made
(the file, its size and frame count, that it is not blank, and for a clip
that its frames are bit for bit the frames `scene frame --video` makes at
the same address) or checks a plain one-sentence refusal. The rows are
matched against the subcommands the command line has, so a new subcommand
without a row fails here. Tiny frames and few of them: the software
adapter is enough.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from flight_replay.cli import app, scene_app
from tests.reference_images import read_png
from tests.test_fleet import tiny_fleet
from tests.test_scene_config import write_acmi

runner = CliRunner()
W, H = 96, 54
FPS = 5

DUEL = f"""
input = "duel.acmi"
[output]
size = "{W}x{H}"
fps = {FPS}
to = 3.0
[scoring]
pair = ["101", "102"]
[overlay.title]
text = "Duel"
[[shot]]
camera = "fit"
aircraft = ["101", "102"]
[[shot]]
start = 2.4
blend = 0.4
camera = "chase"
target = "101"
"""

# slow motion from 1.0 to 1.6 s at half speed (1.2 s of video for 0.6 s of
# flight), then 1.0 s frozen at 2.0 s (video 2.6 to 3.6 s): 3.0 + 0.6 + 1.0 = 4.6 s
# of video
TEMPO = """
[[tempo]]
from = 1.0
to = 1.6
rate = 0.5
ease = 0.0
caption = "slow"
[[hold]]
at = 2.0
hold = 1.0
orbit = 30
caption = "held"
"""

FLEET = f"""
[tracks]
file = "f.npz"
[output]
size = "{W}x{H}"
fps = {FPS}
[fleet.color]
by = "channel"
channel = "score"
[annotations.title]
text = "Fleet"
"""

PANELS = """
[[panel]]
caption = "all"
[[panel]]
caption = "group B"
fleet = { show = { groups = ["B"] } }
[[panel]]
caption = "own shot"
[[panel.shot]]
camera = "top"
"""

# kind -> (scene file text, flight seconds, video seconds, panels)
KINDS = {
    "duel": (DUEL, 3.0, 3.0, 1),
    "duel-tempo": (DUEL + TEMPO, 3.0, 4.6, 1),
    "fleet-1": (FLEET, 2.0, 2.0, 1),
    "fleet-3": (FLEET + PANELS, 2.0, 2.0, 3),
}


@pytest.fixture(scope="module")
def scenes(tmp_path_factory) -> dict[str, Path]:
    out = {}
    for kind, (text, *_) in KINDS.items():
        d = tmp_path_factory.mktemp(kind)
        if kind.startswith("duel"):
            write_acmi(d / "duel.acmi")
        else:
            tiny_fleet(d / "f.npz")
        (d / "s.toml").write_text(text)
        out[kind] = d / "s.toml"
    return out


def run(args: list[str], code: int = 0) -> str:
    r = runner.invoke(app, [str(a) for a in args])
    assert r.exit_code == code, f"{args}: exit {r.exit_code}\n{r.output}"
    return r.output


def picture(path: Path, w: int = W, h: int = H) -> np.ndarray:
    assert path.is_file(), path
    img = read_png(path)
    assert img.shape[:2] == (h, w), (path, img.shape)
    assert img[..., :3].std() > 5, f"{path}: blank"
    return img


def panels_show_something(img: np.ndarray, n: int) -> None:
    """Each of ``n`` side-by-side panels has content of its own."""
    w = img.shape[1] // n
    for k in range(n):
        part = img[:, k * w : (k + 1) * w, :3]
        assert part.std() > 5, f"panel {k + 1} of {n} is blank"


def refused(output: str, *words: str) -> None:
    """A plain refusal: one sentence on one line, no traceback."""
    text = output.strip()
    assert "Traceback" not in output and "\n" not in text, output
    for w in words:
        assert w in text, (w, text)


_frames: dict[tuple, np.ndarray] = {}


def frame(scene: Path, how: str, t: float) -> np.ndarray:
    """`scene frame --at/--video t`, made once per address."""
    key = (scene, how, round(t, 9))
    if key not in _frames:
        out = scene.parent / f"frame-{how}-{t:.3f}.png"
        run(["scene", "frame", "--scene", scene, f"--{how}", f"{t:.9g}", "-o", out])
        _frames[key] = picture(out)
    return _frames[key]


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return json.loads(out)["streams"][0]


def decoded(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


# --- the cells --------------------------------------------------------------------------


def cell_frame_at(kind: str, scene: Path) -> None:
    _, flight, _, panels = KINDS[kind]
    for t in (0.0, flight):
        panels_show_something(frame(scene, "at", t), panels)


def cell_frame_video(kind: str, scene: Path) -> None:
    _, _flight, video, panels = KINDS[kind]
    for v in (0.0, video):
        panels_show_something(frame(scene, "video", v), panels)
    # before any slow motion, video time is flight time: the same frame
    assert np.array_equal(frame(scene, "video", 0.6), frame(scene, "at", 0.6))
    if kind == "duel-tempo":
        # in the slow range and in the hold, video time is not flight time
        assert not np.array_equal(frame(scene, "video", 1.4), frame(scene, "at", 1.4))
        held = [frame(scene, "video", v) for v in (2.8, 3.4)]  # the hold: 2.6 to 3.6 s
        assert not np.array_equal(*held)  # the camera moves through the hold
    run(["scene", "frame", "--scene", scene, "--video", video + 1, "-o", scene.parent / "x.png"],
        code=2)  # fmt: skip


def _clip(kind: str, scene: Path, jobs: int, monkeypatch) -> None:
    from flight_replay.video.encode import Encoder

    _, _, video, panels = KINDS[kind]
    got: list[np.ndarray] = []
    write = Encoder.write

    def keep(self, f):
        got.append(np.array(f))
        return write(self, f)

    monkeypatch.setattr(Encoder, "write", keep)
    out = scene.parent / f"clip-{jobs}.mp4"
    run(["scene", "clip", "--scene", scene, "--encoder", "x264", "--jobs", jobs, "-o", out])
    n = round(video * FPS)
    info = probe(out)
    assert (info["width"], info["height"], int(info["nb_read_frames"])) == (W, H, n)
    assert len(got) == n
    pictures = decoded(out)
    for i in range(n):
        # what was encoded is in the file (x264 is lossy: close, not equal)
        assert np.abs(pictures[i].astype(int) - got[i][..., :3]).mean() < 12, i
    # every frame of the clip is the frame `scene frame --video` makes there
    # 3: plain; 7: slow motion (tempo kind); 14, 17: the hold; and the last
    for i in sorted({3, 7, 14, 17, n - 1}):
        if i < n:
            assert np.array_equal(got[i], frame(scene, "video", i / FPS)), f"frame {i}"
    for i in (0, n - 1):
        panels_show_something(got[i], panels)
    assert len({g.tobytes() for g in got}) > n // 2  # it moves


def cell_clip_1(kind: str, scene: Path, monkeypatch) -> None:
    _clip(kind, scene, 1, monkeypatch)


def cell_clip_2(kind: str, scene: Path, monkeypatch) -> None:
    _clip(kind, scene, 2, monkeypatch)


def _sheet_calls(monkeypatch) -> list[tuple]:
    """The (times, title) every contact sheet is drawn with."""
    from flight_replay.scene import sheet

    calls: list[tuple] = []
    draw = sheet.render_sheet

    def keep(s, times, *args, **kw):
        calls.append((list(times), args[4] if len(args) > 4 else kw.get("title")))
        return draw(s, times, *args, **kw)

    monkeypatch.setattr(sheet, "render_sheet", keep)
    return calls


def _sheet_panels(img: np.ndarray, count: int, columns: int) -> None:
    """The sheet's panels (below the header) all show something."""
    w = 64
    rows = -(-count // columns)
    h = round(w * H / W)
    body = img[-rows * h - 40 :]
    assert img.shape[1] >= columns * w and img.shape[0] >= rows * h, img.shape
    for c in range(columns):
        assert body[:, c * img.shape[1] // columns : (c + 1) * img.shape[1] // columns,
                    :3].std() > 5  # fmt: skip


def cell_preview(kind: str, scene: Path, monkeypatch) -> None:
    _, _flight, video, _ = KINDS[kind]
    calls = _sheet_calls(monkeypatch)
    out = scene.parent / "preview.png"
    small = ["--panel-width", 64, "--columns", 2, "--supersample", 1]
    run(["scene", "preview", "--scene", scene, "--count", 4, *small, "-o", out])
    _sheet_panels(read_png(out), 4, 2)
    ((times, title),) = calls
    # evenly spread over the clip's video (pace), its ends included
    assert times == pytest.approx(np.linspace(0.0, video, 4)), times
    if kind == "duel-tempo":
        assert f"({video:.2f} s of video)" in title, title
    else:
        assert "of video" not in title, title


def cell_preview_strip(kind: str, scene: Path, monkeypatch) -> None:
    _, flight, _, _ = KINDS[kind]
    calls = _sheet_calls(monkeypatch)
    out = scene.parent / "strip.png"
    small = ["--panel-width", 64, "--columns", 3, "--supersample", 1]
    around = 1.4 if kind == "duel-tempo" else flight / 2  # in the slow range
    run(["scene", "preview", "--scene", scene, "--strip", around, "--video", "--count", 3,
         *small, "-o", out])  # fmt: skip
    img = read_png(out)
    _sheet_panels(img, 3, 3)
    ((times, _title),) = calls
    # consecutive frames of the clip: one frame of video apart, around that video time
    assert np.diff(times) == pytest.approx([1 / FPS] * 2), times
    assert times[1] == pytest.approx(around), times
    thirds = np.array_split(img[-40:, :, :3], 3, axis=1)
    assert not np.array_equal(thirds[0], thirds[2])  # not one frame repeated


def cell_check(kind: str, scene: Path) -> None:
    text = run(["scene", "check", scene])
    assert "ok" in text.splitlines()[-1]
    if kind == "duel-tempo":
        assert "hold" in text and "tempo" in text, text
    if kind == "fleet-3":
        for k in (1, 2, 3):
            assert f"panel {k}" in text, text
    # a shot after the end is refused, in every kind
    bad = scene.parent / "bad.toml"
    base = scene.read_text()
    extra = '[[shot]]\nstart = 999\ncamera = "top"\n'
    if kind == "fleet-3":  # the third panel's own shots
        bad.write_text(base + '[[panel.shot]]\nstart = 999\ncamera = "top"\n')
    elif kind.startswith("fleet"):
        bad.write_text(base + '[[shot]]\ncamera = "follow"\n' + extra)
    else:
        bad.write_text(base + extra)
    r = runner.invoke(app, ["scene", "check", str(bad)])
    assert r.exit_code == 2 and "999 s is not before the end" in r.output, r.output


def cell_events(kind: str, scene: Path) -> None:
    if kind.startswith("fleet"):
        r = runner.invoke(app, ["scene", "events", str(scene)])
        assert r.exit_code == 2
        refused(r.output, "fleet scene", "does not apply")
        return
    facts = json.loads(run(["scene", "events", scene, "--json"]))
    assert facts, "no facts"
    assert "101" in json.dumps(facts) and "102" in json.dumps(facts)


def _listed_tables(command: str) -> set[str]:
    return {
        line.strip().strip("[]") for line in run(["scene", command]).splitlines()
        if line.startswith("[")
    }  # fmt: skip


def _file_tables(scene: Path) -> set[str]:
    import tomllib

    def walk(d, prefix=""):
        for k, v in d.items():
            name = f"{prefix}{k}"
            if isinstance(v, dict):
                yield name
                yield from walk(v, name + ".")

    return set(walk(tomllib.loads(scene.read_text())))


def cell_cameras(kind: str, scene: Path) -> None:
    import tomllib

    listing = json.loads(run(["scene", "cameras", "--json"]))
    names = {c["camera"] for c in listing}
    data = tomllib.loads(scene.read_text())
    used = {s["camera"] for s in data.get("shot", [])}
    used |= {s["camera"] for p in data.get("panel", []) for s in p.get("shot", [])}
    if kind.startswith("fleet"):
        used.add("follow")  # the fleet's default shot
    assert used and used <= names, (used, names)


def cell_overlay(kind: str, scene: Path) -> None:
    tables = _listed_tables("overlay")
    if kind.startswith("duel"):
        used = {t for t in _file_tables(scene) if t.startswith("overlay")}
        assert used and used <= tables, (used, tables)
        return
    # a fleet draws its own 2D layer ([annotations]); [overlay] is refused plainly
    bad = scene.parent / "overlay.toml"
    bad.write_text(scene.read_text() + '[overlay.title]\ntext = "x"\n')
    r = runner.invoke(app, ["scene", "check", str(bad)])
    assert r.exit_code == 2 and "overlay" in r.output, r.output
    assert "Traceback" not in r.output


def cell_fleet(kind: str, scene: Path) -> None:
    tables = _listed_tables("fleet")
    if kind.startswith("fleet"):
        used = {t for t in _file_tables(scene) if t.split(".")[0] in
                ("tracks", "fleet", "annotations", "comparison")}  # fmt: skip
        assert used and used <= tables, (used - tables, tables)
        assert "panel" in tables
        return
    # a duel file has no [fleet] table: refused plainly, not ignored
    bad = scene.parent / "fleet.toml"
    bad.write_text(scene.read_text() + '[fleet.color]\nby = "fixed"\n')
    r = runner.invoke(app, ["scene", "check", str(bad)])
    assert r.exit_code == 2 and "fleet" in r.output, r.output
    assert "Traceback" not in r.output


# row -> (subcommand, cell)
ROWS = {
    "frame --at": ("frame", cell_frame_at),
    "frame --video": ("frame", cell_frame_video),
    "clip jobs 1": ("clip", cell_clip_1),
    "clip jobs 2": ("clip", cell_clip_2),
    "preview": ("preview", cell_preview),
    "preview --strip": ("preview", cell_preview_strip),
    "check": ("check", cell_check),
    "events": ("events", cell_events),
    "cameras": ("cameras", cell_cameras),
    "overlay": ("overlay", cell_overlay),
    "fleet": ("fleet", cell_fleet),
}

# (kind, row) -> the defect that makes the cell fail today (strict: it must fail)
KNOWN: dict[tuple[str, str], str] = {}

NEEDS_GPU = {"frame", "clip", "preview"}
NEEDS_FFMPEG = {"clip"}


def test_every_scene_subcommand_has_a_row():
    commands = {c.name or c.callback.__name__ for c in scene_app.registered_commands}
    groups = {g.name for g in scene_app.registered_groups}
    assert not groups, f"scene subgroups need rows too: {groups}"
    covered = {sub for sub, _ in ROWS.values()}
    assert commands == covered, (
        f"subcommands without a row: {sorted(commands - covered)}; "
        f"rows of no subcommand: {sorted(covered - commands)}"
    )


def _cells():
    for kind in KINDS:
        for row in ROWS:
            marks = []
            if (kind, row) in KNOWN:
                marks.append(pytest.mark.xfail(reason=KNOWN[kind, row], strict=True))
            yield pytest.param(kind, row, id=f"{kind}|{row}", marks=marks)


@pytest.mark.parametrize(("kind", "row"), list(_cells()))
def test_cell(kind, row, scenes, request, monkeypatch):
    sub, cell = ROWS[row]
    if sub in NEEDS_GPU:
        request.getfixturevalue("gpu")
    if sub in NEEDS_FFMPEG and shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    if "monkeypatch" in cell.__code__.co_varnames[: cell.__code__.co_argcount]:
        cell(kind, scenes[kind], monkeypatch)
    else:
        cell(kind, scenes[kind])

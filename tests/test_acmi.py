"""Tacview ACMI 2.2 reader: synthetic files written by the tests themselves."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from flight_replay.channels.registry import Kind
from flight_replay.source.acmi import (
    AcmiError,
    load_acmi,
    local_ned,
    metres_per_degree,
    parse_acmi,
)

HEADER = ["FileType=text/acmi/tacview", "FileVersion=2.2"]
LAT0, LON0 = 45.0, 7.0  # synthetic reference point
REFERENCE = [f"0,ReferenceLongitude={LON0}", f"0,ReferenceLatitude={LAT0}"]


def write(tmp_path, lines, header=True, name="test.acmi"):
    path = tmp_path / name
    path.write_text("\n".join([*HEADER, *lines] if header else lines) + "\n", encoding="utf-8")
    return path


def read(tmp_path, lines, header=True):
    return load_acmi(write(tmp_path, lines, header))


def frames(t, objects):
    """Frame lines; ``objects`` maps an id to one property string per frame
    (None: the object is not written in that frame)."""
    out = []
    for k, tk in enumerate(t):
        out.append(f"#{tk:.3f}")
        for oid, rows in objects.items():
            if rows[k] is not None:
                out.append(f"{oid},{rows[k]}")
    return out


def transforms(north, east, alt, roll=None, pitch=None, yaw=None):
    """T= values for positions in metres from the reference point."""
    per_n, per_e = metres_per_degree(LAT0, float(np.mean(alt)))
    out = []
    for k in range(len(north)):
        text = f"T={east[k] / per_e:.10f}|{north[k] / per_n:.10f}|{alt[k]:.4f}"
        if roll is not None:
            text += f"|{roll[k]:.4f}|{pitch[k]:.4f}|{yaw[k]:.4f}"
        out.append(text)
    return out


def rotate(q, v):
    """Body vector ``v`` in earth axes for body-to-earth quaternion ``q``."""
    w, x, y, z = q
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return r @ np.asarray(v, dtype=float)


def angle_diff_deg(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def test_header_reference_and_text_properties(tmp_path):
    a = read(
        tmp_path,
        [
            "0,ReferenceTime=2025-03-01T12:00:00Z",
            *REFERENCE,
            "0,Title=Synthetic duel\\, two aircraft",
            "0,Author=tests",
            "0,DataSource=test writer",
            "#10.0",
            "101,T=0.001|0.002|500,Name=Glider,CallSign=Alpha,Pilot=P1,Color=Blue,"
            "Type=Air+FixedWing,Squawk=7000",
            "#10.5",
            "101,T=0.0011|0.002|501",
        ],
    )
    assert a.version == "2.2"
    assert a.reference_time == datetime(2025, 3, 1, 12, tzinfo=UTC)
    assert a.reference_lat == LAT0 and a.reference_lon == LON0
    assert a.title == "Synthetic duel, two aircraft"
    assert a.author == "tests"
    assert a.properties == {"DataSource": "test writer"}
    assert a.t0 == 10.0 and a.duration == pytest.approx(0.5)
    assert a.start_utc == datetime(2025, 3, 1, 12, 0, 10, tzinfo=UTC)

    o = a.object("101")
    assert (o.id, o.id_text) == (0x101, "101")
    assert (o.name, o.callsign, o.pilot, o.color, o.type) == (
        "Glider",
        "Alpha",
        "P1",
        "Blue",
        "Air+FixedWing",
    )
    assert o.label == "Alpha"
    assert o.properties == {"Squawk": "7000"}  # a text property, though it looks like a number
    s = o.flight.sample(0.0)
    assert s["lat"] == pytest.approx(LAT0 + 0.002, abs=1e-12)
    assert s["lon"] == pytest.approx(LON0 + 0.001, abs=1e-12)
    assert s["alt.amsl"] == 500.0
    assert "attitude.q" not in s and "roll" not in s  # the object has no attitude
    end = o.flight.sample(0.5)
    assert end["lon"] == pytest.approx(LON0 + 0.0011, abs=1e-12)
    assert end["utc"] == pytest.approx(datetime(2025, 3, 1, 12, tzinfo=UTC).timestamp() + 10.5)

    f = o.flight
    assert f.profile == "acmi"
    assert f.info.duration_s == pytest.approx(0.5) and f.info.start_us == 0
    assert f.resolutions["lat"].status == "mapped"
    assert f.resolutions["lat"].source.startswith("acmi T")
    assert f.resolutions["airspeed.ias"].status == "unmapped"


def test_without_reference_positions_are_absolute(tmp_path):
    a = read(tmp_path, ["#0", "101,T=7.5|45.25|100", "#1", "102,T=7.7|45.35|100"])
    assert a.reference_lat is None and a.reference_time is None and a.start_utc is None
    assert a.object(0x101).flight.sample(0.0)["lat"] == 45.25
    assert a.origin() == pytest.approx((45.3, 7.6, 0.0))
    assert "utc" not in a.object("101").flight.channels()


@pytest.mark.parametrize(
    ("value", "attitude", "flat"),
    [
        ("0.001|0.002|300", False, False),
        ("0.001|0.002|300|1500.5|-2500.25", False, True),
        ("0.001|0.002|300|10|5|270", True, False),
        ("0.001|0.002|300|10|5|270|1500.5|-2500.25|268", True, True),
    ],
)
def test_transform_forms(tmp_path, value, attitude, flat):
    a = read(tmp_path, [*REFERENCE, "#0", f"101,T={value}", "#1", f"101,T={value}"])
    s = a.object("101").flight.sample(0.5)
    assert s["lat"] == pytest.approx(LAT0 + 0.002)
    assert s["lon"] == pytest.approx(LON0 + 0.001)
    assert s["alt.amsl"] == pytest.approx(300.0)
    assert ("attitude.q" in s) is attitude
    if attitude:
        assert np.degrees(s["roll"]) == pytest.approx(10.0)
        assert np.degrees(s["pitch"]) == pytest.approx(5.0)
        assert np.degrees(s["heading"]) == pytest.approx(270.0)
    assert ("user.T.U" in s) is flat
    if flat:
        assert s["user.T.U"] == pytest.approx(1500.5)
        assert s["user.T.V"] == pytest.approx(-2500.25)
    assert ("user.T.Heading" in s) is (flat and attitude)
    if flat and attitude:
        assert np.degrees(s["user.T.Heading"]) == pytest.approx(268.0)


def test_empty_fields_keep_previous_values(tmp_path):
    a = read(
        tmp_path,
        [
            *REFERENCE,
            "#0",
            "101,T=0.001|0.002|300|10|5|90",
            "#1",
            "101,T=|0.0025|||6|",
            "#2",
            "101,T=0.0015||310",  # the short form keeps the attitude too
            "#3",
            "101,T=|||||45",
        ],
    )
    f = a.object("101").flight
    expected = [
        (0.001, 0.002, 300, 10, 5, 90),
        (0.001, 0.0025, 300, 10, 6, 90),
        (0.0015, 0.0025, 310, 10, 6, 90),
        (0.0015, 0.0025, 310, 10, 6, 45),
    ]
    for t, (lon, lat, alt, roll, pitch, yaw) in enumerate(expected):
        s = f.sample(float(t))
        assert s["lon"] == pytest.approx(LON0 + lon, abs=1e-12)
        assert s["lat"] == pytest.approx(LAT0 + lat, abs=1e-12)
        assert s["alt.amsl"] == pytest.approx(alt)
        assert np.degrees([s["roll"], s["pitch"], s["heading"]]) == pytest.approx(
            [roll, pitch, yaw], abs=1e-9
        )


def test_lines_of_different_layouts_keep_file_order(tmp_path):
    a = read(
        tmp_path,
        [
            "#0",
            "101,T=1|2|3|10|0|0,A=1,Name=x=y",
            "#1",
            "101,T=|||20||,B=2,Name=x=y",  # as many fields as above, other keys
            "#2",
            "101,T=5||,A=3,B=4",
            "#3",
            "101,T=|||30||,A=5,Name=x=y",
        ],
    )
    o = a.object("101")
    f = o.flight
    assert o.name == "x=y"
    assert f["lon"].v.tolist() == [1, 1, 5, 5] and f["alt.amsl"].v.tolist() == [3, 3, 3, 3]
    assert np.degrees(f["roll"].v) == pytest.approx([10, 20, 20, 30])
    assert f["user.A"].t.tolist() == [0, 2, 3] and f["user.A"].v.tolist() == [1, 3, 5]
    assert f["user.B"].t.tolist() == [1, 2, 3] and f["user.B"].v.tolist() == [2, 4, 4]


def test_attitude_appears_when_first_written(tmp_path):
    a = read(tmp_path, ["#0", "101,T=0|0|10", "#1", "101,T=0|0|10|5|0|0", "#2", "101,T=0|0|10"])
    f = a.object("101").flight
    assert f["attitude.q"].t.tolist() == [1.0, 2.0]
    assert "roll" not in f.sample(0.5)
    assert np.degrees(f.sample(2.0)["roll"]) == pytest.approx(5.0)


def test_escaped_commas_and_continued_lines(tmp_path):
    a = read(
        tmp_path,
        [
            "0,Comments=first line\\",
            "second line\\, with a comma",
            "0,Event=Message|101|hello\\, world",
            "#0",
            "101,T=0|0|0,Name=A\\, B,Label=x",
            "#1",
            "101,T=0|0|1,Label=y\\, z",
            "#2",
            "101,T=0|0|2,Label=y\\, z",
        ],
    )
    assert a.comments == "first line\nsecond line, with a comma"
    assert a.events[0].message == "hello, world"
    o = a.object("101")
    assert o.name == "A, B"
    assert o.properties == {"Label": "x"}
    assert o.text_changes == {"Label": ((0.0, "x"), (1.0, "y, z"))}
    assert o.flight.sample(2.0)["alt.amsl"] == 2.0


def test_hex_ids(tmp_path):
    a = read(
        tmp_path,
        ["#0", "101,T=0|0|1", "a2,T=0|0|2", "#1", "A2,T=0|0|3", "0101,T=0|0|4", "ff0,T=0|0|5"],
    )
    assert list(a.objects) == [0x101, 0xA2, 0xFF0]  # in order of first appearance
    assert a.object("101") is a.object(257)
    assert a.object("A2").id_text == "a2"  # as first written
    assert a.object("a2").flight.sample(1.0)["alt.amsl"] == 3.0
    assert a.object("101").flight.sample(1.0)["alt.amsl"] == 4.0
    with pytest.raises(KeyError, match="101"):
        a.object("999")
    with pytest.raises(KeyError):
        a.object("not hex")


def test_removal_and_holding_the_last_record(tmp_path):
    t = np.arange(0, 9)
    per_n, _ = metres_per_degree(LAT0, 100.0)
    north = {0: 0.0, 1: 10.0, 5: 50.0}

    def a_row(k):
        return f"T=0|{north[k] / per_n:.10f}|100" if k in north else None

    lines = frames(
        t,
        {
            "101": [a_row(k) for k in t],
            "102": [f"T=0|0|{200 + k}" for k in t],
            "103": ["T=0|0|300" if k < 3 else None for k in t],
        },
    )
    lines.insert(lines.index("#6.000") + 1, "-103")
    a = read(tmp_path, [*REFERENCE, *lines])
    assert a.duration == 8.0

    lone = a.object("101")
    assert lone.removed_at is None
    n, _, _ = local_ned(lone, LAT0, LON0, times=np.array([0.5, 3.0, 7.0, 8.0, 8.5]))
    # Records are keyframes: interpolated across the 4 s gap, held to the end.
    assert n[:4] == pytest.approx([5.0, 30.0, 50.0, 50.0], abs=1e-4)
    assert np.isnan(n[4])

    gone = a.object("103")
    assert gone.removed_at == 6.0 and gone.first_seen == 0.0
    alt = gone.flight.sample_many(np.array([2.0, 5.9, 6.0, 6.1, 8.0]), ["alt.amsl"])["alt.amsl"]
    assert alt[:3].tolist() == [300.0, 300.0, 300.0]
    assert np.isnan(alt[3:]).all()


def test_events(tmp_path):
    a = read(
        tmp_path,
        [
            "0,Event=Bookmark|before the first frame",
            "#100.0",
            "101,T=0|0|0",
            "#101.5",
            "0,Event=Bookmark|101|turn in",
            "0,Event=Destroyed|101|a2|",
        ],
    )
    assert [(e.t, e.text) for e in a.events] == [
        (0.0, "Bookmark|before the first frame"),
        (1.5, "Bookmark|101|turn in"),
        (1.5, "Destroyed|101|a2|"),
    ]
    t, text = a.events[1]
    assert (t, text) == (1.5, "Bookmark|101|turn in")
    first, second, third = a.events
    assert first.kind == "Bookmark" and first.object_ids == () and first.message.startswith("bef")
    assert second.object_ids == (0x101,) and second.message == "turn in"
    assert third.kind == "Destroyed" and third.object_ids == (0x101, 0xA2) and third.message == ""


def test_time_is_rebased_to_the_first_time_stamp(tmp_path):
    a = read(
        tmp_path,
        [
            "0,ReferenceTime=2025-03-01T12:00:00Z",
            "101,T=0|0|1,Name=Early",  # before the first frame: belongs to it
            "#250.0",
            "101,T=0|0|2",
            "#250.5",
            "101,T=0|0|3",
            "#252",
            "102,T=0|0|4",
        ],
    )
    assert a.t0 == 250.0 and a.duration == 2.0
    f = a.object("101").flight
    assert f["alt.amsl"].t[0] == 0.0
    assert f.sample(0.0)["alt.amsl"] == 2.0  # the frame's own record wins
    assert f.sample(0.5)["alt.amsl"] == 3.0
    assert a.object("102").first_seen == 2.0
    assert f.duration == 2.0
    utc0 = datetime(2025, 3, 1, 12, tzinfo=UTC).timestamp()
    assert f.sample(0.0)["utc"] == pytest.approx(utc0 + 250)


def test_quaternion_round_trip_and_heading_wrap(tmp_path):
    t = np.round(np.arange(0, 4.0001, 0.1), 3)
    roll = 25.0 + 5 * np.sin(t)
    pitch = -8.0 + 3 * np.cos(t)
    # Both cross a wrap between t = 1.9 and 2.0: A through north, written in
    # [0, 360); B through south, written in (-180, 180].
    yaw_a = 340.5 + 10.0 * t
    yaw_b = 160.5 + 10.0 * t

    def rows(yaw):
        return [
            f"T=0|0|100|{r:.4f}|{p:.4f}|{y:.4f}" for r, p, y in zip(roll, pitch, yaw, strict=True)
        ]

    a = read(
        tmp_path,
        frames(t, {"101": rows(yaw_a % 360.0), "102": rows((yaw_b + 180.0) % 360.0 - 180.0)}),
    )
    for oid, yaw, crossing in (("101", yaw_a, 0.0), ("102", yaw_b, 180.0)):
        f = a.object(oid).flight
        assert f["heading"].t == pytest.approx(t)
        assert np.degrees(f["roll"].v) == pytest.approx(np.round(roll, 4), abs=1e-9)
        assert np.degrees(f["pitch"].v) == pytest.approx(np.round(pitch, 4), abs=1e-9)
        heading = np.degrees(f["heading"].v)
        assert ((heading >= 0) & (heading <= 360)).all()
        assert angle_diff_deg(heading, np.round(yaw, 4)) == pytest.approx(0.0, abs=1e-9)
        # Between the two samples the attitude turns the short way round.
        h = np.degrees(f.sample(1.95)["heading"])
        assert angle_diff_deg(h, crossing) == pytest.approx(0.0, abs=1e-6)


def test_angle_conventions(tmp_path):
    a = read(
        tmp_path,
        frames([0, 1], {"101": ["T=0|0|100|0|10|90"] * 2, "102": ["T=0|0|100|30|0|0"] * 2}),
    )
    nose = rotate(a.object("101").flight.sample(0.5)["attitude.q"], [1, 0, 0])
    assert nose == pytest.approx([0.0, np.cos(np.radians(10)), -np.sin(np.radians(10))])
    wing = rotate(a.object("102").flight.sample(0.5)["attitude.q"], [0, 1, 0])
    assert wing == pytest.approx([0.0, np.cos(np.radians(30)), np.sin(np.radians(30))])


def test_numeric_properties(tmp_path):
    t = np.round(np.arange(30) * 0.1, 3)

    def props(oid, k):
        score_time = 0.0 if oid == "101" else 0.1 * k
        return (
            f"T=0|0|100,Scoring={int(k >= 10)},ScoreTime={score_time:.1f},Count={k % 4},"
            f"AglFt={300 + k},Dist={42.5 + 0.1 * k:.1f},IAS=20,TAS=22.5,AOA=5,AOS=-2,"
            "Throttle=0.7,VerticalGForce=1.5,AGL=91.4,CallSign=101,Status=ok,CAS=21,"
            f"Flaps=0.25,AileronLeft={0.01 * k:.2f},AileronRight={-0.01 * k:.2f},Elevator=-0.2,"
            "Rudder=0.05,Afterburner=0,G=2.5"
        )

    rows = {oid: [props(oid, k) for k in range(30)] for oid in ("101", "102")}
    a = read(tmp_path, frames(t, rows))
    for oid in ("101", "102"):
        o = a.object(oid)
        f = o.flight
        kinds = {n: f[n].spec.kind for n in f.channels() if n.startswith("user.")}
        assert kinds == {
            "user.Scoring": Kind.STEP,
            "user.ScoreTime": Kind.LINEAR,  # fractional on 102, so on both
            "user.Count": Kind.STEP,
            "user.AglFt": Kind.LINEAR,  # whole numbers, but 30 levels
            "user.Dist": Kind.LINEAR,
            "user.Afterburner": Kind.STEP,
            "user.G": Kind.LINEAR,  # 2.5 is not a whole number
        }
        assert f["user.Afterburner"].spec.unit == "1" and f["user.Dist"].spec.unit == "-"
        res = f.resolutions["user.Scoring"]
        assert (res.status, res.source) == ("mapped", "acmi Scoring")
        assert "step" in res.note
        s = f.sample(0.95)
        assert s["user.Scoring"] == 0.0 and f.sample(1.0)["user.Scoring"] == 1.0
        assert s["user.Dist"] == pytest.approx(42.5 + 0.95)
        assert s["airspeed.ias"] == 20.0 and s["airspeed.tas"] == 22.5
        assert s["aoa"] == pytest.approx(np.radians(5))
        assert s["aos"] == pytest.approx(np.radians(-2))
        assert s["throttle"] == pytest.approx(0.7)
        assert s["nz"] == 1.5 and f.resolutions["nz"].status == "mapped"
        # Standard properties that now have registry channels.
        assert s["alt.agl"] == pytest.approx(91.4)
        assert f.resolutions["alt.agl"].source == "acmi AGL"
        assert s["airspeed.cas"] == 21.0 and s["flaps"] == 0.25
        assert s["aileron.left"] == pytest.approx(0.095)
        assert s["aileron.right"] == pytest.approx(-0.095)
        assert s["elevator"] == pytest.approx(-0.2) and s["rudder"] == pytest.approx(0.05)
        assert s["user.G"] == 2.5
        assert o.callsign == "101" and o.properties == {"Status": "ok"}


def test_velocity_on_a_straight_leg(tmp_path):
    t = np.round(np.arange(0, 10.0001, 0.05), 3)
    track = np.radians(60.0)
    north, east = 25.0 * t * np.cos(track) - 100, 25.0 * t * np.sin(track) + 40
    alt = 500.0 + 2.0 * t
    a = read(tmp_path, [*REFERENCE, *frames(t, {"101": transforms(north, east, alt)})])
    f = a.object("101").flight
    assert f.resolutions["vel.n"].status == "derived"
    assert "central differences" in f.resolutions["vel.n"].note
    assert f["groundspeed"].v == pytest.approx(25.0, abs=1e-3)
    assert angle_diff_deg(np.degrees(f["track"].v), 60.0) == pytest.approx(0.0, abs=0.005)
    assert f["vs"].v == pytest.approx(2.0, abs=1e-3)
    assert np.degrees(f["fpa"].v) == pytest.approx(np.degrees(np.arctan2(2.0, 25.0)), abs=0.005)


def test_velocity_on_a_circle(tmp_path):
    t = np.round(np.arange(0, 40.0001, 0.05), 3)
    radius, speed = 150.0, 30.0
    w = speed / radius  # turning right, starting north: track = w t
    north, east = radius * np.sin(w * t), radius * (1 - np.cos(w * t))
    alt = np.full_like(t, 800.0)
    a = read(tmp_path, [*REFERENCE, *frames(t, {"101": transforms(north, east, alt)})])
    f = a.object("101").flight
    inner = slice(1, -1)  # the ends are one-sided differences
    assert f["groundspeed"].v[inner] == pytest.approx(speed, abs=2e-3)
    track = np.degrees(f["track"].v[inner])
    assert ((track >= 0) & (track < 360)).all() and track.min() < 1 and track.max() > 359
    assert angle_diff_deg(track, np.degrees(w * t[inner])) == pytest.approx(0.0, abs=0.01)
    assert f["vs"].v == pytest.approx(0.0, abs=1e-3)


def test_metres_per_degree_wgs84():
    # Against the usual series for the length of one degree on WGS 84.
    for lat in (0.0, 22.5, 45.0, 60.0):
        phi = np.radians(lat)
        north, east = metres_per_degree(lat)
        assert north == pytest.approx(
            111132.954 - 559.822 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi), abs=0.05
        )
        assert east == pytest.approx(
            111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi) + 0.118 * np.cos(5 * phi), abs=1.0
        )
    north, east = metres_per_degree(45.0, 1000.0)
    assert north == pytest.approx(metres_per_degree(45.0)[0] * (1 + 1000 / 6367381.8))


def test_local_ned(tmp_path):
    a = read(
        tmp_path,
        [
            *REFERENCE,
            "#0",
            "101,T=0|0.01|120",
            "102,T=0.01|0|80",
            "103,Name=No position",
            "#1",
            "101,T=0|0.01|120",
            "102,T=0.01|0|80",
        ],
    )
    origin = a.origin()
    assert origin == (LAT0, LON0, 0.0)
    # 0.01 degree at 45 degrees: 1111.3178 m north, 788.4684 m east at sea level,
    # scaled by (R + height) / R at the point's height.
    m_n, m_e = 6367381.8, 6388838.3  # WGS 84 radii of curvature at 45 degrees
    n, e, d = local_ned(a.object("101"), *origin)  # at the lat samples, t = 0 and 1
    assert n == pytest.approx(1111.3178 * (1 + 120 / m_n), abs=1e-3)
    assert e == pytest.approx(0.0, abs=1e-9) and d == pytest.approx(-120.0)
    n2, e2, d2 = local_ned(a.object("102").flight, *origin, times=np.array([0.5, 2.0]))
    assert n2[0] == pytest.approx(0.0, abs=1e-9)
    assert e2[0] == pytest.approx(788.4684 * (1 + 80 / m_e), abs=1e-3)
    assert d2[0] == pytest.approx(-80.0)
    assert np.isnan([n2[1], e2[1], d2[1]]).all()  # after the end of the file
    n3, _, d3 = local_ned(a.object("101"), LAT0, LON0, origin_alt=1000.0)
    assert d3 == pytest.approx(880.0) and n3 == pytest.approx(n)

    # The distance between the two (1.4 km) depends on the origin by centimetres.
    def gap(*origin):
        at = np.array([0.5])
        p1 = np.array(local_ned(a.object("101"), *origin, times=at))
        p2 = np.array(local_ned(a.object("102"), *origin, times=at))
        return float(np.linalg.norm(p1 - p2))

    assert gap(LAT0 + 0.003, LON0 - 0.002, 50.0) == pytest.approx(gap(*origin), abs=0.05)
    with pytest.raises(ValueError, match="no position"):
        local_ned(a.object("103"), *origin)


def test_bom_crlf_and_comments(tmp_path):
    text = "\r\n".join(
        [*HEADER, "// a comment", "", "#0", "101,T=0|0|7", "  // indented comment", "#1"]
    )
    path = tmp_path / "bom.acmi"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode())
    a = load_acmi(path)
    assert a.object("101").flight.sample(0.5)["alt.amsl"] == 7.0
    assert parse_acmi(text).duration == 1.0


def test_unknown_properties_do_not_fail(tmp_path):
    a = read(tmp_path, ["#0", "101,T=0|0|0,FooBar=hello\\, there,Baz=1.5,,Qux="])
    o = a.object("101")
    assert o.properties == {"FooBar": "hello, there"}
    assert o.flight.sample(0.0)["user.Baz"] == 1.5
    assert "user.Qux" not in o.flight.channels()  # no value at all


@pytest.mark.parametrize(
    ("lines", "line", "match"),
    [
        (["FileVersion=2.2", "#0"], 1, "FileType"),
        (["FileType=text/acmi/other", "FileVersion=2.2"], 1, "FileType"),
        (["FileType=text/acmi/tacview", "#0"], 2, "FileVersion"),
        (["FileType=text/acmi/tacview", "FileVersion=3.0"], 2, "not supported"),
        ([*HEADER, "#0", "#abc"], 4, "time stamp"),
        ([*HEADER, "#0", "zz,T=0|0|0"], 4, "hex id"),
        ([*HEADER, "#0", "101,T=0|0|0", "101,T=0|0|0,Bogus"], 5, "Name=value"),
        ([*HEADER, "#0", "101,T=0|0|0", "#1", "101,T=0|0"], 6, "3, 5, 6 or 9"),
        ([*HEADER, "#0", "101,T=0|0|0|1|2|3|4"], 4, "3, 5, 6 or 9"),
        ([*HEADER, "#0", "101,T=0|0|0", "#1", "101,T=0|x|0"], 6, "not a number"),
        ([*HEADER, "#0", "101,T=0|0|0,IAS=20", "#1", "101,IAS=fast"], 6, "IAS='fast'"),
        ([*HEADER, "0,ReferenceTime=yesterday"], 3, "ReferenceTime"),
        ([*HEADER, "0,ReferenceLatitude=north"], 3, "ReferenceLatitude"),
        ([*HEADER, "#0", "-zz"], 4, "removal"),
        ([*HEADER, "0,Comments=a\\", "b", "#0", "101,T=1|2"], 6, "3, 5, 6 or 9"),
    ],
)
def test_errors_name_the_line(tmp_path, lines, line, match):
    path = write(tmp_path, lines, header=False)
    with pytest.raises(AcmiError, match=match) as err:
        load_acmi(path)
    assert f"{path}:{line}:" in str(err.value)


def test_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_acmi(tmp_path / "missing.acmi")
    (tmp_path / "zipped.zip.acmi").write_bytes(b"PK\x03\x04" + bytes(40))
    with pytest.raises(AcmiError, match="zip"):
        load_acmi(tmp_path / "zipped.zip.acmi")
    (tmp_path / "empty.acmi").write_text("\n")
    with pytest.raises(AcmiError, match="empty"):
        load_acmi(tmp_path / "empty.acmi")
    (tmp_path / "latin.acmi").write_bytes("\n".join([*HEADER, "0,Title="]).encode() + b"\xff\n")
    with pytest.raises(AcmiError, match=r"latin.acmi:3: not UTF-8"):
        load_acmi(tmp_path / "latin.acmi")


ACMI_HEAD = ["FileType=text/acmi/tacview", "FileVersion=2.2"]


def test_a_removed_object_ends_there():
    """Removed at 1 s in a file that runs to 3 s: no position and no
    Scoring after the removal, and its summed ScoreTime stays where it was."""
    a = parse_acmi("\n".join([
        *ACMI_HEAD,
        "#0", "101,T=0|0|100,Scoring=1,ScoreTime=0", "102,T=0|0|50",
        "#1", "101,T=0|0|100,ScoreTime=0.5", "-101",
        "#3", "102,T=0|0|50",
    ]))  # fmt: skip
    fl = a.object("101").flight
    assert a.duration == 3.0 and fl.duration == 1.0
    s = fl.sample_many(np.array([0.5, 1.0, 2.0]), ["user.Scoring", "alt.amsl"])
    assert s["user.Scoring"][:2].tolist() == [1.0, 1.0] and np.isnan(s["user.Scoring"][2])
    assert np.isnan(s["alt.amsl"][2])
    assert a.object("102").flight.duration == 3.0


def test_a_removed_id_is_not_used_again():
    """An id written again after its removal would join two lifetimes into
    one track across the gap: refused, naming both lines."""
    text = "\n".join([*ACMI_HEAD, "#0", "101,T=0|0|100", "#1", "-101", "#3", "101,T=0|0|110"])
    with pytest.raises(AcmiError, match=r":8: object 101 is written again .* removed at 1 s "
                                        r"\(line 6\)"):  # fmt: skip
        parse_acmi(text)

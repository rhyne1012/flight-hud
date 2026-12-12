import numpy as np
import pytest

from flight_replay.channels.mapping import (
    Profile,
    ProfileError,
    apply_profile,
    load_profile,
    merge,
    stock_profile,
)
from flight_replay.source.ulog import load_ulog


def write(tmp_path, text, name="user.toml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_stock_profile_loads():
    p = stock_profile()
    assert p.name == "px4"
    assert p.labels["nav_state"]["15"] == "STAB"
    assert "vehicle_attitude" in p.topics()


def test_fallback_order_and_missing(flight_log):
    raw = load_ulog(flight_log)
    series, res = apply_profile(raw, stock_profile())
    # fixed_wing_longitudinal_setpoint is absent, so tecs_status is used.
    assert res["cmd.airspeed"].source == "tecs_status.equivalent_airspeed_sp"
    assert res["cmd.airspeed"].tried == (
        "fixed_wing_longitudinal_setpoint.equivalent_airspeed",
        "tecs_status.equivalent_airspeed_sp",
    )
    assert res["battery.v"].status == "missing"
    assert "battery.v" not in series


def test_valid_field_and_scale(flight_log):
    series, _ = apply_profile(load_ulog(flight_log), stock_profile())
    alt = series["alt.rel"]
    assert alt.t[0] >= 1.0  # z_valid is false for the first second
    assert alt.v[0] == pytest.approx(50.0 + alt.t[0], abs=1e-3)  # z is down, scaled by -1


def test_zero_is_invalid(flight_log):
    series, _ = apply_profile(load_ulog(flight_log), stock_profile())
    utc = series["utc"]
    assert len(utc) == len(np.arange(0.1, 20.0, 0.2)) - 2


def test_user_profile_overrides_and_user_channels(tmp_path, flight_log):
    user = load_profile(
        write(
            tmp_path,
            """
name = "test-airframe"

[channel.aoa]
source = "my_custom_topic.alpha_deg"
scale = 0.017453292519943295

[channel."user.alpha_raw"]
source = "my_custom_topic.alpha_deg"
unit = "deg"
kind = "linear"
description = "Raw vane angle"

[channel."airspeed.ias"]
source = "airspeed_validated.true_airspeed_m_s"
""",
        )
    )
    profile = merge(stock_profile(), user)
    assert profile.name == "px4 + test-airframe"
    series, res = apply_profile(load_ulog(flight_log), profile)
    assert np.degrees(series["aoa"].v[0]) == pytest.approx(4.0)
    assert series["user.alpha_raw"].spec.unit == "deg"
    assert res["airspeed.ias"].source == "airspeed_validated.true_airspeed_m_s"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('name = "x"\n[channel.nope]\nsource = "a.b"', "unknown channel 'nope'"),
        ('name = "x"\n[channel."user.a"]\nsource = "a.b"', "need 'unit' and 'kind'"),
        ('name = "x"\n[channel.roll]\nsource = "a.b"\nunit = "deg"', "fixed by the registry"),
        ('name = "x"\n[channel.roll]\nsource = "nodot"', "must look like 'topic.field'"),
        ('name = "x"\n[channel.roll]\nsource = "a.b"\nsclae = 2', "sclae"),
        ('name = "x"\n[labels.t]\nabc = "A"', "must be an integer"),
        ("name = ", "not valid TOML"),
    ],
)
def test_profile_errors_name_the_problem(tmp_path, text, message):
    with pytest.raises(ProfileError, match=message):
        load_profile(write(tmp_path, text))


def test_missing_label_table(flight_log):
    profile = Profile(
        name="x", channel={"mode": {"source": "vehicle_status.nav_state", "labels": "nope"}}
    )
    with pytest.raises(ProfileError, match=r"labels\.nope"):
        apply_profile(load_ulog(flight_log), profile)

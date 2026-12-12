import numpy as np
import pytest

from flight_replay.source.ulog import decode_release, load_ulog, stock_topics
from tests.conftest import DURATION_S


def test_decode_release():
    assert decode_release(0x010F0400) == "1.15.4 (dev)"
    assert decode_release(0x011200FF) == "1.18.0"
    assert decode_release(0x011100C0) == "1.17.0 (rc)"
    assert decode_release(0) is None


def test_load_reads_info_topics_and_messages(flight_log):
    raw = load_ulog(flight_log)
    info = raw.info
    assert info.sys_name == "PX4"
    assert info.hardware == "TEST_BOARD"
    assert info.software_version == "1.15.4 (dev)"
    assert info.duration_s == pytest.approx(DURATION_S, abs=0.1)
    assert info.parameters["SYS_AUTOSTART"] == 2100
    assert [(m.level, m.text) for m in info.messages] == [("INFO", "[commander] Armed by RC")]
    assert "vehicle_attitude" in raw.names()
    assert raw.instances("vehicle_attitude") == [0]


def test_times_are_seconds_from_log_start_and_prefer_timestamp_sample(flight_log):
    att = load_ulog(flight_log).get("vehicle_attitude")
    # timestamp is 1 ms after timestamp_sample; the sample time is used.
    assert att.t[0] == pytest.approx(0.1, abs=1e-9)
    assert np.allclose(np.diff(att.t), 0.05)


def test_topic_filter(flight_log):
    raw = load_ulog(flight_log, topics=["vehicle_status"])
    assert raw.names() == ["vehicle_status"]


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ulog(tmp_path / "nope.ulg")


def test_stock_topics_list():
    topics = stock_topics()
    assert {"vehicle_attitude", "tecs_status", "debug_vect"} <= topics
    assert "my_custom_topic" not in topics

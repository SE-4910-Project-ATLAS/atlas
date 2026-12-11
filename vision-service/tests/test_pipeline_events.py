import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.pipeline.events import (
    check_camera_id,
    emergency_vehicle_event,
    run_id_now,
    utc_text,
)
from app.pipeline.sink import encode
from tests.pipeline_helpers import I2_VALIDATOR, START


def make(**changes):
    values = {
        "camera_id": "izum-001",
        "run_id": "20261205T100000Z",
        "tracker_id": 42,
        "ts": START,
        "confidence": 0.8123456,
    }
    return emergency_vehicle_event(**(values | changes))


# Tests: FR-08 rev 1
def test_the_event_is_valid_against_the_i2_schema():
    I2_VALIDATOR.validate(make())


def test_the_event_fields():
    event = make()
    assert event["schema_version"] == 2
    assert event["msg"] == "event"
    assert event["type"] == "emergency_vehicle"
    assert event["vehicle_type"] == "ambulance"
    assert event["track_id"] == "20261205T100000Z-42"
    assert event["ts"] == "2026-12-05T10:00:00.000Z"
    assert event["confidence"] == 0.8123
    # Not available yet: beacon detection (FR-07), speed and direction (FR-05), snapshot.
    assert event["beacon_confidence"] is None
    assert event["snapshot_id"] is None
    assert event["speed"] is None
    assert event["direction"] is None
    assert event["lanes"] == []


def test_every_event_gets_its_own_id():
    assert make()["event_id"] != make()["event_id"]
    assert make(event_id="3f2b8c1e-6a4d-4f0e-9b7a-1c2d3e4f5a6b")["event_id"].startswith("3f2b")


def test_the_encoded_event_is_the_same_json():
    event = make()
    assert json.loads(encode(event)) == event
    assert " " not in encode(event)


def test_time_is_utc_with_milliseconds():
    assert utc_text(START + timedelta(microseconds=123_456)) == "2026-12-05T10:00:00.123Z"
    istanbul = timezone(timedelta(hours=3))
    assert utc_text(datetime(2026, 12, 5, 13, 0, 0, tzinfo=istanbul)) == "2026-12-05T10:00:00.000Z"


def test_the_run_id_fits_in_a_track_id():
    run_id = run_id_now()
    assert len(run_id) == 16 and run_id.endswith("Z")
    I2_VALIDATOR.validate(make(run_id=run_id, tracker_id=99999))
    assert datetime.strptime(run_id, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


@pytest.mark.parametrize("camera_id", ["izum-001", "ibb-003", "recorded-example", "a"])
def test_camera_ids_that_are_allowed(camera_id):
    check_camera_id(camera_id)
    I2_VALIDATOR.validate(make(camera_id=camera_id))


@pytest.mark.parametrize(
    "camera_id", ["Izum-001", "izum_001", "izum.001", "-izum", "izum--1", "", "a" * 65]
)
def test_camera_ids_that_are_not_allowed(camera_id):
    with pytest.raises(ValueError, match="not allowed in events"):
        check_camera_id(camera_id)


def test_the_schema_rejects_a_wrong_event():
    event = make()
    event["schema_version"] = 1
    assert not I2_VALIDATOR.is_valid(event)
    event = make()
    del event["confidence"]
    assert not I2_VALIDATOR.is_valid(event)


def test_the_beacon_confidence_is_written_and_checked():
    event = make(beacon_confidence=0.6400001)
    I2_VALIDATOR.validate(event)
    assert event["beacon_confidence"] == 0.64
    with pytest.raises(ValueError, match="beacon_confidence"):
        make(beacon_confidence=1.2)

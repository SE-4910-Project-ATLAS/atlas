"""Validation and the late rule of app/events.py (S4PT-62); no database or Redis needed."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app import events

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"


def example(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def entry(message: dict) -> dict[str, str]:
    """A stream entry as the vision service writes it: one field 'data' with the JSON."""
    return {"data": json.dumps(message)}


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("i2-event.*.json")))
def test_i2_examples_are_accepted(name: str) -> None:
    assert events.parse(events.EVENTS_STREAM, entry(example(name))) == example(name)


# Tests: FR-02 rev 1
@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("i3-camera-status.*.json")))
def test_i3_examples_are_accepted(name: str) -> None:
    assert events.parse(events.CAMERA_STATUS_STREAM, entry(example(name))) == example(name)


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({}, "expected one field 'data'"),
        ({"data": "{}", "extra": "1"}, "expected one field 'data'"),
        ({"payload": "{}"}, "expected one field 'data'"),
        ({"data": "{not json"}, "data is not JSON"),
    ],
)
def test_entries_that_are_not_messages_are_rejected(fields: dict, reason: str) -> None:
    with pytest.raises(events.InvalidMessage, match=reason):
        events.parse(events.EVENTS_STREAM, fields)


def invalid_messages() -> list[tuple[str, dict]]:
    v1_event = example("i2-event.emergency_vehicle.json")
    v1_event["schema_version"] = 1
    del v1_event["msg"]
    no_ts = example("i2-event.accident.json")
    del no_ts["ts"]
    local_time = example("i3-camera-status.offline.json")
    local_time["ts"] = "2026-11-26T13:12:00+03:00"
    return [
        (events.EVENTS_STREAM, v1_event),  # version 1 event without msg (before S4PT-59)
        (events.EVENTS_STREAM, no_ts),
        (events.EVENTS_STREAM, example("i3-camera-status.offline.json")),  # wrong stream
        (events.CAMERA_STATUS_STREAM, local_time),
        (events.CAMERA_STATUS_STREAM, example("i2-event.emergency_vehicle.json")),
    ]


@pytest.mark.parametrize(("stream", "message"), invalid_messages())
def test_invalid_messages_are_rejected(stream: str, message: dict) -> None:
    with pytest.raises(events.InvalidMessage):
        events.parse(stream, entry(message))


def test_parse_ts_gives_utc() -> None:
    assert events.parse_ts("2026-11-26T10:15:30.120Z") == datetime(
        2026, 11, 26, 10, 15, 30, 120000, tzinfo=UTC
    )
    assert events.parse_ts("2026-11-26T10:15:30Z").utcoffset() == timedelta(0)


@pytest.mark.parametrize(("age_s", "late"), [(0, False), (9.9, False), (10, False), (10.1, True)])
def test_late_after_10_seconds(age_s: float, late: bool) -> None:
    ts = datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)
    assert events.is_late(ts, ts + timedelta(seconds=age_s)) is late


def test_missing_schemas_are_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SCHEMA_DIR", str(tmp_path))
    events.validators.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="not found"):
            events.validators()
    finally:
        events.validators.cache_clear()

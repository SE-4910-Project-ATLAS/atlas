"""Storage of events, snapshots and camera status (S4PT-62); needs DATABASE_URL."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app import events

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"
NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC)


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def event(**changes) -> dict:
    message = json.loads((EXAMPLES / "i2-event.emergency_vehicle.json").read_text("utf-8"))
    message["ts"] = iso(NOW)
    message.update(changes)
    return message


def incident(db, event_id: str) -> dict:
    cursor = db.execute(
        "SELECT ts, speed_kmh, snapshot_id::text, late, message FROM incidents WHERE event_id = %s",
        (event_id,),
    )
    names = [column.name for column in cursor.description]
    return dict(zip(names, cursor.fetchone(), strict=True))


def test_new_event_is_stored(db) -> None:
    message = event()
    assert events.store(db, events.EVENTS_STREAM, message, NOW + timedelta(seconds=1)) == (
        "event stored"
    )
    row = incident(db, message["event_id"])
    assert row["ts"] == NOW
    assert row["late"] is False
    assert row["speed_kmh"] == message["speed"]
    assert row["message"] == message


def test_repeated_event_updates_the_incident(db) -> None:
    first = event()
    events.store(db, events.EVENTS_STREAM, first, NOW + timedelta(seconds=1))
    later = event(ts=iso(NOW + timedelta(seconds=4)), speed=61.0, snapshot_id=None)
    outcome = events.store(db, events.EVENTS_STREAM, later, NOW + timedelta(seconds=30))

    assert outcome == "event updated"
    row = incident(db, first["event_id"])
    assert row["speed_kmh"] == 61.0
    assert row["ts"] == NOW  # time it was confirmed, from the first message
    assert row["late"] is False  # not late, although the update arrived 30 s later
    assert row["snapshot_id"] == first["snapshot_id"]  # a null does not remove the snapshot
    assert db.execute("SELECT count(*) FROM incidents").fetchone()[0] == 1


def test_event_older_than_10_s_is_stored_as_late(db) -> None:
    message = event()
    outcome = events.store(db, events.EVENTS_STREAM, message, NOW + timedelta(seconds=15))
    assert outcome == "event stored (late)"
    assert incident(db, message["event_id"])["late"] is True


def test_snapshot_stored_later_is_linked(db) -> None:
    message = event(snapshot_id=None)
    events.store(db, events.EVENTS_STREAM, message, NOW)
    snapshot = json.loads((EXAMPLES / "i2-event.snapshot_stored.json").read_text("utf-8"))
    snapshot["event_id"] = message["event_id"]

    assert events.store(db, events.EVENTS_STREAM, snapshot, NOW) == "snapshot linked"
    assert incident(db, message["event_id"])["snapshot_id"] == snapshot["snapshot_id"]


def test_snapshot_of_unknown_event_is_ignored(db) -> None:
    snapshot = json.loads((EXAMPLES / "i2-event.snapshot_stored.json").read_text("utf-8"))
    outcome = events.store(db, events.EVENTS_STREAM, snapshot, NOW)
    assert outcome == "snapshot ignored (unknown event)"


def camera_status(status: str, moment: datetime) -> dict:
    return {"schema_version": 1, "camera_id": "izum-001", "status": status, "ts": iso(moment)}


# Tests: FR-02 rev 1
@pytest.mark.parametrize(
    ("second", "expected", "final"),
    [
        (NOW + timedelta(seconds=5), "camera status stored", "online"),  # newer: replaces
        (NOW - timedelta(seconds=5), "camera status ignored (older)", "offline"),  # delayed
        (NOW, "camera status ignored (older)", "offline"),  # same time: kept
    ],
)
def test_camera_status_keeps_the_latest(db, second, expected, final) -> None:
    stream = events.CAMERA_STATUS_STREAM
    assert events.store(db, stream, camera_status("offline", NOW), NOW) == "camera status stored"
    assert events.store(db, stream, camera_status("online", second), NOW) == expected
    row = db.execute("SELECT status FROM camera_status WHERE camera_id = 'izum-001'").fetchone()
    assert row[0] == final

"""Messages from the vision service: validation, the late rule and storage (S4PT-62).

The vision service writes I2 messages (event, snapshot_stored) to the Redis stream
`atlas:events` and I3 messages (camera status) to `atlas:camera-status`. Each stream entry
has one field `data` with the JSON message (contracts/README.md, "On the wire"). This
module has no Redis code, so it can be tested on its own; app/consumer.py reads the
streams and calls `parse` and `store`.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path

import psycopg
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from psycopg.types.json import Jsonb
from referencing import Registry, Resource

log = logging.getLogger("atlas.events")

EVENTS_STREAM = "atlas:events"
CAMERA_STATUS_STREAM = "atlas:camera-status"
STREAM_SCHEMAS = {EVENTS_STREAM: "i2-event", CAMERA_STATUS_STREAM: "i3-camera-status"}

# An event older than this when it is first received does not alert drivers; it is stored
# and shown on the dashboard as late (D1).
LATE_AFTER = timedelta(seconds=10)


class InvalidMessage(ValueError):
    """A stream entry that is not a valid message; it is logged and not processed."""


def schema_dir() -> Path:
    """contracts/schemas: SCHEMA_DIR in Docker, else the folder in the repository."""
    configured = os.environ.get("SCHEMA_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "contracts" / "schemas"


@cache
def validators() -> dict[str, Draft202012Validator]:
    """One validator per message schema; "$ref"s resolve to the local files by their $id."""
    folder = schema_dir()
    schemas = {
        path.name.removesuffix(".schema.json"): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("*.schema.json"))
    }
    missing = set(STREAM_SCHEMAS.values()) - set(schemas)
    if missing:
        raise RuntimeError(f"Schemas {sorted(missing)} not found in {folder}")
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()
    )
    return {
        name: Draft202012Validator(schema, registry=registry) for name, schema in schemas.items()
    }


def parse(stream: str, fields: dict[str, str]) -> dict:
    """Decode one stream entry and validate it against the schema of its stream."""
    if set(fields) != {"data"}:
        raise InvalidMessage(f"expected one field 'data', got {sorted(fields)}")
    try:
        message = json.loads(fields["data"])
    except json.JSONDecodeError as error:
        raise InvalidMessage(f"data is not JSON: {error}") from None
    error = best_match(validators()[STREAM_SCHEMAS[stream]].iter_errors(message))
    if error is not None:
        raise InvalidMessage(f"{error.json_path}: {error.message}")
    return message


def parse_ts(value: str) -> datetime:
    """A schema timestamp such as 2026-11-26T10:15:30.120Z as an aware UTC datetime."""
    return datetime.fromisoformat(value)


def is_late(ts: datetime, received_at: datetime) -> bool:
    """D1: the event is older than 10 s when the backend receives it."""
    return received_at - ts > LATE_AFTER


def store(conn: psycopg.Connection, stream: str, message: dict, received_at: datetime) -> str:
    """Store a valid message; return what happened, for the log and the tests."""
    if stream == CAMERA_STATUS_STREAM:
        return store_camera_status(conn, message, received_at)
    if message["msg"] == "snapshot_stored":
        return store_snapshot(conn, message)
    return store_event(conn, message, received_at)


def store_event(conn: psycopg.Connection, message: dict, received_at: datetime) -> str:
    """Insert a new incident, or update the incident of a repeated event_id.

    A repeated message updates the latest values (speed, direction, scores, lanes, the
    snapshot once it is known) but keeps the first ts and the late flag, so the incident
    keeps the time it was confirmed (NFR-09) and does not become late later (D1).
    """
    ts = parse_ts(message["ts"])
    late = is_late(ts, received_at)
    row = conn.execute(
        """
        INSERT INTO incidents (
            event_id, track_id, type, vehicle_type, camera_id, ts, speed_kmh, direction,
            confidence, beacon_confidence, lanes, snapshot_id, late, first_received_at,
            last_received_at, message)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (event_id) DO UPDATE SET
            track_id = EXCLUDED.track_id,
            speed_kmh = EXCLUDED.speed_kmh,
            direction = EXCLUDED.direction,
            confidence = EXCLUDED.confidence,
            beacon_confidence = EXCLUDED.beacon_confidence,
            lanes = EXCLUDED.lanes,
            snapshot_id = COALESCE(EXCLUDED.snapshot_id, incidents.snapshot_id),
            last_received_at = EXCLUDED.last_received_at,
            message = EXCLUDED.message
        RETURNING (xmax = 0) AS inserted, late
        """,
        (
            message["event_id"],
            message["track_id"],
            message["type"],
            message["vehicle_type"],
            message["camera_id"],
            ts,
            message["speed"],
            message["direction"],
            message["confidence"],
            message["beacon_confidence"],
            message["lanes"],
            message["snapshot_id"],
            late,
            received_at,
            received_at,
            Jsonb(message),
        ),
    ).fetchone()
    inserted, stored_late = row
    if not inserted:
        return "event updated"
    return "event stored (late)" if stored_late else "event stored"


def store_snapshot(conn: psycopg.Connection, message: dict) -> str:
    """Link a snapshot stored later to its incident (FR-37). Unknown events are ignored."""
    cursor = conn.execute(
        "UPDATE incidents SET snapshot_id = %s WHERE event_id = %s",
        (message["snapshot_id"], message["event_id"]),
    )
    if cursor.rowcount == 0:
        # contracts/README.md: e.g. an event trimmed from the stream before it was read.
        log.warning("snapshot_stored for unknown event %s ignored", message["event_id"])
        return "snapshot ignored (unknown event)"
    return "snapshot linked"


# Implements: FR-02 rev 1
def store_camera_status(conn: psycopg.Connection, message: dict, received_at: datetime) -> str:
    """Keep the latest status of each camera; an older message does not overwrite it.

    The "alert" state of FR-02 is not stored here: it follows from the open incidents of
    the camera (I3 schema).
    """
    cursor = conn.execute(
        """
        INSERT INTO camera_status (camera_id, status, ts, received_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (camera_id) DO UPDATE SET
            status = EXCLUDED.status, ts = EXCLUDED.ts, received_at = EXCLUDED.received_at
        WHERE camera_status.ts < EXCLUDED.ts
        """,
        (message["camera_id"], message["status"], parse_ts(message["ts"]), received_at),
    )
    return "camera status stored" if cursor.rowcount == 1 else "camera status ignored (older)"

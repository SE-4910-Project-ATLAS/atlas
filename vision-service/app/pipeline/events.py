"""I2 event messages (contracts/schemas/i2-event.schema.json, schema_version 2)."""

import re
import uuid
from datetime import UTC, datetime
from typing import Any

SCHEMA_VERSION = 2
# Same pattern as camera_id in contracts/schemas/common.schema.json.
CAMERA_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_CAMERA_ID_LENGTH = 64


def check_camera_id(camera_id: str) -> None:
    """Raise ValueError if the id cannot be used in an I2 event."""
    if len(camera_id) > MAX_CAMERA_ID_LENGTH or not CAMERA_ID_PATTERN.fullmatch(camera_id):
        raise ValueError(
            f"Camera id '{camera_id}' is not allowed in events: use lower-case letters, "
            "digits and single hyphens, at most 64 characters (for example izum-001)"
        )


def run_id_now() -> str:
    """UTC start time of the run, for track ids (<run>-<tracker id>), e.g. 20261126T090000Z."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def utc_text(moment: datetime) -> str:
    """UTC time as in the schema: 2026-11-26T10:15:30.120Z (milliseconds)."""
    moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


# Implements: FR-08 rev 1 (partly: the event has no beacon check yet, `beacon_confidence`,
# `speed`, `direction` and `snapshot_id` are `null` until the later stages)
def emergency_vehicle_event(
    *,
    camera_id: str,
    run_id: str,
    tracker_id: int,
    ts: datetime,
    confidence: float,
    event_id: str | None = None,
) -> dict[str, Any]:
    """The event of an ambulance track.

    `ts` is the time of the confirming frame and `confidence` the mean classifier score of
    the track. Speed, direction and beacon_confidence are null until FR-05 and FR-07 are
    implemented; the snapshot is not stored yet (snapshot_id null).
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "msg": "event",
        "event_id": event_id or str(uuid.uuid4()),
        "track_id": f"{run_id}-{tracker_id}",
        "type": "emergency_vehicle",
        "vehicle_type": "ambulance",
        "camera_id": camera_id,
        "ts": utc_text(ts),
        "speed": None,
        "direction": None,
        "confidence": round(confidence, 4),
        "beacon_confidence": None,
        "lanes": [],
        "snapshot_id": None,
    }

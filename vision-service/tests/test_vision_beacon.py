import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from app.vision.beacon import (
    SIZE,
    BeaconVote,
    crops_for,
    emergency_vehicle_event,
    square_crop,
    utc_iso,
)

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"


def test_no_decision_before_min_frames():
    vote = BeaconVote()
    assert vote.update("t1", 0.99) is None
    assert vote.update("t1", 0.99) is None
    assert vote.update("t1", 0.99) == 1.0
    assert vote.active("t1")


def test_flashing_beacon_with_dark_frames_is_active():
    # A beacon is dark in some frames; the vote still decides "active".
    vote = BeaconVote()
    for p in [0.9, 0.1, 0.1, 0.8, 0.1, 0.1]:
        c = vote.update("t1", p)
    assert c == pytest.approx(2 / 6)
    assert vote.active("t1")


def test_steady_dark_track_is_not_active():
    vote = BeaconVote()
    for _ in range(10):
        vote.update("t1", 0.2)
    assert vote.confidence("t1") == 0.0
    assert not vote.active("t1")


def test_vote_uses_only_the_last_frames():
    vote = BeaconVote(last=5)
    for _ in range(10):
        vote.update("t1", 0.9)
    for _ in range(5):
        vote.update("t1", 0.0)
    assert vote.confidence("t1") == 0.0


def test_tracks_are_separate_and_forgotten():
    vote = BeaconVote()
    for _ in range(3):
        vote.update("a", 0.9)
        vote.update("b", 0.0)
    assert vote.active("a") and not vote.active("b")
    vote.forget("a")
    assert vote.confidence("a") is None


def test_square_crop_pads_at_the_edge():
    image = np.zeros((100, 200, 3), np.uint8)
    crop = square_crop(image, [0, 0, 50, 40], pad=0.2)
    assert crop.shape[0] == crop.shape[1] == 70
    assert [c.shape for c in crops_for(image, [[10, 10, 60, 50]])] == [(SIZE, SIZE, 3)]


def test_utc_iso_has_z_and_milliseconds():
    ts = datetime(2026, 12, 1, 13, 5, 7, 123456, tzinfo=timezone(timedelta(hours=3)))
    assert utc_iso(ts) == "2026-12-01T10:05:07.123Z"


def test_event_matches_the_i2_contract():
    schema = json.loads(
        (CONTRACTS / "schemas" / "i2-event.schema.json").read_text(encoding="utf-8")
    )
    example = json.loads(
        (CONTRACTS / "examples" / "i2-event.emergency_vehicle.json").read_text(encoding="utf-8")
    )
    event = emergency_vehicle_event(
        track_id="20261201T090000Z-7",
        camera_id="izum-002",
        ts=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
        vehicle_type="ambulance",
        confidence=0.91,
        beacon_confidence=0.4,
    )
    assert set(event) == set(schema["required"]) == set(example)
    assert set(event) <= set(schema["properties"])
    assert event["type"] == "emergency_vehicle"
    assert event["beacon_confidence"] == 0.4
    assert event["lanes"] == []
    assert len(event["event_id"]) == 36 and event["event_id"] == event["event_id"].lower()


def test_event_rejects_bad_beacon_confidence():
    with pytest.raises(ValueError):
        emergency_vehicle_event(
            track_id="t",
            camera_id="izum-002",
            ts=datetime.now(UTC),
            vehicle_type="ambulance",
            confidence=0.9,
            beacon_confidence=1.5,
        )

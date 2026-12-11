"""Stage S5: beacon vote per track (FR-07) and the beacon check of the events (FR-08)."""

import pytest

from app.pipeline.beacon import BeaconVote, beacon_of
from app.pipeline.camera import CameraPipeline
from app.pipeline.settings import PipelineSettings
from tests.pipeline_helpers import (
    I2_VALIDATOR,
    ScriptedBeacon,
    ScriptedClassifier,
    ScriptedTracker,
    frame_at,
    vehicle,
)

RUN = "20261205T100000Z"


# Tests: FR-07 rev 1
def test_no_decision_before_min_frames():
    vote = BeaconVote()
    assert vote.update(1, 0.99) is None
    assert vote.update(1, 0.99) is None
    assert vote.update(1, 0.99) == 1.0
    assert vote.active(1)


def test_a_flashing_beacon_with_dark_frames_is_on():
    # A flashing beacon is dark in some frames; the vote still says "on".
    vote = BeaconVote()
    for p in [0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1]:
        c = vote.update(1, p)
    assert c == pytest.approx(1 / 3)  # best window: frames 1-3
    assert vote.active(1)


def test_a_steady_dark_track_is_off():
    vote = BeaconVote()
    for _ in range(10):
        vote.update(1, 0.2)
    assert vote.confidence(1) == 0.0
    assert not vote.active(1)


def test_the_share_must_be_above_the_limit():
    vote = BeaconVote(min_frames=5)
    for p in [0.9, 0.0, 0.0, 0.0, 0.0]:
        vote.update(1, p)
    assert vote.confidence(1) == pytest.approx(0.2)
    assert not vote.active(1)  # exactly 20 % is not more than 20 %


def test_only_the_last_frames_vote():
    # One lit frame in every 6: no window of 5 frames has more than 20 % lit.
    vote = BeaconVote(last=5)
    for i in range(30):
        vote.update(1, 0.9 if i % 6 == 5 else 0.0)
    assert vote.confidence(1) == pytest.approx(0.2)
    assert not vote.active(1)


def test_a_beacon_seen_once_stays_decided():
    # As the measured rule: active at any point of the track, e.g. before the ambulance
    # is confirmed, even if the later frames are dark.
    vote = BeaconVote(last=5)
    for _ in range(5):
        vote.update(1, 0.9)
    for _ in range(10):
        vote.update(1, 0.0)
    assert vote.confidence(1) == 1.0
    assert vote.active(1)


def test_tracks_are_kept_apart_and_can_be_forgotten():
    vote = BeaconVote()
    for _ in range(3):
        vote.update(1, 0.9)
        vote.update(2, 0.1)
    assert vote.active(1) and not vote.active(2)
    vote.forget(1)
    assert not vote.knows(1) and vote.confidence(1) is None


def test_a_model_set_without_beacon_warns(caplog):
    assert beacon_of(object()) is None
    assert "FR-08 not applied" in caplog.text


def run_clip(pipeline: CameraPipeline, seconds: float, fps: float = 10.0) -> list[dict]:
    events = []
    for i in range(int(seconds * fps)):
        events += pipeline.process(frame_at(i / fps))
    return events


def pipeline_with(script, score, beacon) -> CameraPipeline:
    return CameraPipeline(
        "izum-001",
        ScriptedTracker(script),
        ScriptedClassifier(score),
        PipelineSettings(),
        run_id=RUN,
        beacon=beacon,
    )


# Tests: FR-08 rev 1
def test_an_ambulance_with_its_beacon_on_gives_a_valid_event():
    beacon = ScriptedBeacon(lambda n, box: 0.9 if n % 2 == 0 else 0.1)
    events = run_clip(pipeline_with(lambda n: [vehicle(7)], lambda box: 0.92, beacon), 10)
    assert len(events) == 1
    I2_VALIDATOR.validate(events[0])
    assert 0.2 < events[0]["beacon_confidence"] <= 1.0


def test_an_ambulance_with_its_beacon_off_gives_no_event():
    beacon = ScriptedBeacon(lambda n, box: 0.05)
    events = run_clip(pipeline_with(lambda n: [vehicle(7)], lambda box: 0.92, beacon), 20)
    assert events == []


def test_a_waiting_ambulance_gives_its_event_when_the_beacon_comes_on():
    # Beacon off for the first 40 scored frames, then flashing.
    beacon = ScriptedBeacon(lambda n, box: 0.0 if n < 40 else 0.9)
    pipeline = pipeline_with(lambda n: [vehicle(7)], lambda box: 0.92, beacon)
    events = run_clip(pipeline, 30)
    assert len(events) == 1
    assert events[0]["track_id"] == f"{RUN}-7"
    assert events[0]["beacon_confidence"] > 0.2


def test_the_beacon_is_not_scored_for_other_traffic():
    beacon = ScriptedBeacon(lambda n, box: 0.9)
    pipeline = pipeline_with(lambda n: [vehicle(1), vehicle(2, x=300)], lambda box: 0.05, beacon)
    assert run_clip(pipeline, 5) == []
    assert beacon.boxes == 0


def test_a_police_car_with_a_beacon_but_no_ambulance_livery_gives_no_event():
    # FR-07 alone is not enough: the ambulance decision (FR-06) must also hold.
    beacon = ScriptedBeacon(lambda n, box: 0.95)
    events = run_clip(pipeline_with(lambda n: [vehicle(3)], lambda box: 0.4, beacon), 10)
    assert events == []


def test_without_a_beacon_classifier_the_event_has_a_null_beacon_confidence():
    events = run_clip(pipeline_with(lambda n: [vehicle(7)], lambda box: 0.92, None), 10)
    assert len(events) == 1
    assert events[0]["beacon_confidence"] is None

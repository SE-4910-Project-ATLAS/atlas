import pytest

from app.pipeline.camera import CameraPipeline
from app.pipeline.events import emergency_vehicle_event
from app.pipeline.settings import PipelineSettings
from tests.pipeline_helpers import (
    I2_VALIDATOR,
    START,
    ScriptedClassifier,
    ScriptedTracker,
    frame_at,
    vehicle,
)

RUN = "20261205T100000Z"


def run_clip(pipeline: CameraPipeline, seconds: float, fps: float = 10.0) -> list[dict]:
    events = []
    for i in range(int(seconds * fps)):
        events += pipeline.process(frame_at(i / fps, pipeline._camera_id))
    return events


def pipeline_for(script, score, camera_id="izum-001") -> CameraPipeline:
    return CameraPipeline(
        camera_id,
        ScriptedTracker(script),
        ScriptedClassifier(score),
        PipelineSettings(),
        run_id=RUN,
    )


# Tests: FR-06 rev 1
def test_an_ambulance_track_gives_one_valid_event():
    pipeline = pipeline_for(lambda n: [vehicle(7)], lambda box: 0.92)
    events = run_clip(pipeline, 10)
    assert len(events) == 1
    I2_VALIDATOR.validate(events[0])
    assert events[0]["camera_id"] == "izum-001"
    assert events[0]["track_id"] == f"{RUN}-7"
    assert events[0]["confidence"] == 0.92


def test_the_event_time_is_the_time_of_the_confirming_frame():
    pipeline = pipeline_for(lambda n: [vehicle(7)], lambda box: 0.92)
    events = []
    confirmed_at = None
    for i in range(100):
        frame = frame_at(i / 10)
        new = pipeline.process(frame)
        if new and confirmed_at is None:
            confirmed_at = frame.timestamp
        events += new
    assert (
        events[0]["ts"]
        == emergency_vehicle_event(
            camera_id="izum-001", run_id=RUN, tracker_id=7, ts=confirmed_at, confidence=0.9
        )["ts"]
    )
    # 5 frames at 5 per second (12.5 once the first score is a candidate): well under 1 s.
    assert (confirmed_at - START).total_seconds() < 1.0


def test_other_vehicles_give_no_event():
    pipeline = pipeline_for(lambda n: [vehicle(1), vehicle(2, x=300)], lambda box: 0.1)
    assert run_clip(pipeline, 30) == []


def test_a_mixed_scene_reports_only_the_ambulance():
    def score(box):
        return 0.95 if box[0] == 300.0 else 0.05

    pipeline = pipeline_for(lambda n: [vehicle(1), vehicle(2, x=300)], score)
    events = run_clip(pipeline, 10)
    assert [e["track_id"] for e in events] == [f"{RUN}-2"]


def test_two_ambulances_at_different_times_give_two_events():
    def script(n):
        # processed frames at about 5 per second: ambulance 1 for 4 s, a gap, ambulance 2.
        return [vehicle(1, x=100)] if n < 20 else [vehicle(2, x=500)] if n >= 40 else []

    pipeline = pipeline_for(script, lambda box: 0.9)
    events = run_clip(pipeline, 20)
    assert [e["track_id"] for e in events] == [f"{RUN}-1", f"{RUN}-2"]
    assert events[0]["event_id"] != events[1]["event_id"]
    for event in events:
        I2_VALIDATOR.validate(event)


def test_frames_are_skipped_to_the_processing_rate():
    tracker = ScriptedTracker(lambda n: [vehicle(1)])
    pipeline = CameraPipeline("izum-001", tracker, ScriptedClassifier(lambda box: 0.1), run_id=RUN)
    run_clip(pipeline, 10, fps=25)
    assert pipeline.frames_seen == 250
    assert 49 <= pipeline.frames_processed <= 51
    assert tracker.calls == pipeline.frames_processed


def test_a_candidate_is_processed_faster():
    tracker = ScriptedTracker(lambda n: [vehicle(1)])
    pipeline = CameraPipeline("izum-001", tracker, ScriptedClassifier(lambda box: 0.5), run_id=RUN)
    run_clip(pipeline, 10, fps=25)  # p = 0.5 is a candidate all the time: 12.5 per second
    assert 120 <= pipeline.frames_processed <= 126


def test_a_camera_id_that_cannot_be_used_in_events_is_refused():
    with pytest.raises(ValueError, match="not allowed in events"):
        pipeline_for(lambda n: [], lambda box: 0.0, camera_id="Izum_001")


def test_no_vehicles_is_fine():
    pipeline = pipeline_for(lambda n: [], lambda box: 0.0)
    assert run_clip(pipeline, 5) == []

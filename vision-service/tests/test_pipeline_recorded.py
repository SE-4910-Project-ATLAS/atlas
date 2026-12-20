"""Recorded clips through the camera pipeline in recording time (S4PT-89)."""

import argparse
import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.pipeline.camera import CameraPipeline
from app.pipeline.recorded import (
    RememberingTracker,
    collect,
    count_line_arg,
    livery_gate,
    run_camera,
    run_record,
)
from app.pipeline.settings import PipelineSettings
from tests.pipeline_helpers import (
    I3B_VALIDATOR,
    ScriptedBeacon,
    ScriptedClassifier,
    ScriptedTracker,
    vehicle,
)

cv2 = pytest.importorskip("cv2")

START = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)


def write_clip(folder, name, seconds, fps=10, start=None):
    path = folder / f"{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(int(seconds * fps)):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    if start is not None:
        sidecar = {
            "camera_id": name.split("_")[0],
            "start": start.isoformat().replace("+00:00", "Z"),
        }
        path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return path


def test_clips_are_grouped_per_camera_and_ordered_by_their_start(tmp_path):
    late = write_clip(tmp_path, "ibb-s1_b", 1, start=START + timedelta(minutes=5))
    early = write_clip(tmp_path, "ibb-s1_a", 1, start=START)
    other = write_clip(tmp_path, "izum-002_x", 1)  # no sidecar
    clips = collect([late, other, early])
    assert [c.path for c in clips["ibb-s1"]] == [early, late]
    assert clips["izum-002"][0].start is None
    assert set(collect([late], camera="cam-1")) == {"cam-1"}


def pipeline(tracker, classifier, beacon=None):
    return CameraPipeline("ibb-s1", tracker, classifier, run_id="recorded", beacon=beacon)


# Tests: FR-06 rev 1
def test_an_ambulance_track_is_one_alarm_with_its_clip_second_and_image(tmp_path):
    clip = write_clip(tmp_path, "ibb-s1_a", 4, start=START)
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(7)]))
    run = pipeline(tracker, ScriptedClassifier(lambda b: 0.9))
    result = run_camera(collect([clip])["ibb-s1"], run, tracker, tmp_path / "out", [0])

    assert result.clips == 1 and result.seconds == pytest.approx(3.9, abs=0.01)
    assert len(result.alarms) == 1
    alarm = result.alarms[0]
    assert alarm["clip"] == "ibb-s1_a.mp4" and alarm["track"] == 7
    assert alarm["kind"] == "event" and alarm["beacon_confidence"] is None  # no beacon model
    # A candidate raises the rate to 12.5/s, so every frame of this 10 fps clip is read:
    # the 5th frame, at 0.4 s of recording time, confirms the track.
    assert alarm["second"] == pytest.approx(0.4, abs=0.01)
    assert (tmp_path / "out" / "alarms" / "0001.jpg").is_file()
    assert result.frames_seen == 40


# Tests: FR-06 rev 1
def test_a_skipped_frame_does_not_repeat_the_last_confirmation(tmp_path):
    # At 30 fps the pipeline reads at most 12.5 frames a second; the frames it skips right
    # after a confirmation must not count that confirmation again.
    clip = write_clip(tmp_path, "ibb-s1_a", 4, fps=30, start=START)
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(7)]))
    run = pipeline(tracker, ScriptedClassifier(lambda b: 0.9), ScriptedBeacon(lambda n, b: 0.1))
    result = run_camera(collect([clip])["ibb-s1"], run, tracker, None, [0])
    assert result.frames_processed < result.frames_seen
    assert len(result.alarms) == 1


# Tests: FR-08 rev 1
def test_without_a_lit_beacon_the_alarm_is_counted_but_not_sent(tmp_path):
    clip = write_clip(tmp_path, "ibb-s1_a", 4, start=START)
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(7)]))
    run = pipeline(tracker, ScriptedClassifier(lambda b: 0.9), ScriptedBeacon(lambda n, b: 0.1))
    result = run_camera(collect([clip])["ibb-s1"], run, tracker, None, [0])
    assert [a["kind"] for a in result.alarms] == ["no_beacon"]
    assert result.summary()["alarms_with_beacon_check"] == 0
    assert result.summary()["alarms_without_beacon_check"] == 1


# Tests: FR-08 rev 1
def test_a_track_whose_beacon_comes_on_later_becomes_an_event(tmp_path):
    clip = write_clip(tmp_path, "ibb-s1_a", 6, start=START)
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(7)]))
    beacon = ScriptedBeacon(lambda n, b: 0.9 if n >= 20 else 0.1)
    run = pipeline(tracker, ScriptedClassifier(lambda b: 0.9), beacon)
    result = run_camera(collect([clip])["ibb-s1"], run, tracker, None, [0])
    assert len(result.alarms) == 1
    alarm = result.alarms[0]
    assert alarm["kind"] == "event" and alarm["beacon_confidence"] > 0.2
    assert alarm["sent_second"] > alarm["second"]


# Tests: FR-06 rev 1
def test_the_place_memory_carries_over_to_the_next_clip_of_the_camera(tmp_path):
    a = write_clip(tmp_path, "ibb-s1_a", 3, start=START)
    b = write_clip(tmp_path, "ibb-s1_b", 3, start=START + timedelta(minutes=5))
    # A parked vehicle at the same place: a new track id in every clip.
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(1 if n < 20 else 2)]))
    run = pipeline(tracker, ScriptedClassifier(lambda b: 0.9))
    result = run_camera(collect([a, b])["ibb-s1"], run, tracker, None, [0])
    assert len(result.alarms) == 1  # the second clip is within 30 min at the same place
    assert result.clips == 2


def test_a_clip_without_sidecar_starts_where_the_previous_one_ended(tmp_path):
    a = write_clip(tmp_path, "cam-1_a", 2, start=START)
    b = write_clip(tmp_path, "cam-1_b", 2)
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(n + 1)] if n >= 12 else []))
    run = CameraPipeline("cam-1", tracker, ScriptedClassifier(lambda b: 0.9), run_id="recorded")
    result = run_camera(collect([a, b])["cam-1"], run, tracker, None, [0])
    assert result.seconds == pytest.approx(3.8, abs=0.01)


# Tests: FR-09 rev 1
def test_the_density_minutes_are_minutes_of_recording_time(tmp_path):
    clip = write_clip(tmp_path, "ibb-s1_a", 70, start=START)
    # A new vehicle every 10 processed frames (about 2 s), each seen long enough to count.
    tracker = RememberingTracker(ScriptedTracker(lambda n: [vehicle(n // 10 + 1)]))
    run = pipeline(tracker, ScriptedClassifier(lambda b: 0.1))
    result = run_camera(collect([clip])["ibb-s1"], run, tracker, None, [0])
    for message in result.density:
        I3B_VALIDATOR.validate(message)
    # The clip starts at 10:00:00 and lasts 70 s: one full minute, then the open one.
    assert [m["ts"] for m in result.density] == [
        "2026-12-05T10:01:00.000Z",
        "2026-12-05T10:02:00.000Z",
    ]
    assert 29 <= result.density[0]["vehicle_count"] <= 31
    assert result.summary()["density_messages"] == 2


def test_the_count_line_option_takes_two_points_between_0_and_1():
    assert count_line_arg("0,0.7,0.5,0.75") == ((0.0, 0.7), (0.5, 0.75))
    for wrong in ["0,0.7,0.5", "0,0.7,1.5,0.7", "a,b,c,d"]:
        with pytest.raises(argparse.ArgumentTypeError):
            count_line_arg(wrong)


def test_the_livery_gate_option_takes_a_share_or_off():
    import argparse

    assert livery_gate("0.2") == 0.2 and livery_gate("OFF") is None
    for wrong in ["1.5", "yellow"]:
        with pytest.raises(argparse.ArgumentTypeError):
            livery_gate(wrong)


def test_the_summary_records_the_weights_and_settings_of_the_run():
    record = run_record({"ambulance-classifier.pt": "abc123def456"}, PipelineSettings())
    assert record["models"] == {"ambulance-classifier.pt": "abc123def456"}
    assert record["settings"]["livery_gate"] == 0.10
    assert record["settings"]["threshold"] == 0.7
    json.dumps(record)  # it goes into summary.json

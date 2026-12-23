import time
from datetime import timedelta

import cv2
import numpy as np

from app.ingest.models import CameraConfig, SourceType
from app.ingest.reader import CameraReader
from app.pipeline.camera import CameraPipeline
from app.pipeline.runner import PipelineRunner
from app.pipeline.settings import PipelineSettings
from app.pipeline.sink import MemorySink
from tests.pipeline_helpers import (
    I2_VALIDATOR,
    I3B_VALIDATOR,
    ScriptedClassifier,
    ScriptedTracker,
    frame_at,
    vehicle,
)

RUN = "20261205T100000Z"


class FakeReader:
    """Gives the frames of a list at once (the frames carry their own times)."""

    def __init__(self, config, on_status=None, frames=()):
        self._frames = frames

    def frames(self):
        yield from self._frames

    def stop(self):
        pass


def make_runner(cameras, frames, score=lambda box: 0.9, sink=None, script=lambda n: [vehicle(1)]):
    sink = sink or MemorySink()

    def make_pipeline(camera_id):
        return CameraPipeline(
            camera_id, ScriptedTracker(script), ScriptedClassifier(score), run_id=RUN
        )

    def make_reader(config, on_status=None):
        return FakeReader(config, on_status, frames[config.camera_id])

    return PipelineRunner(cameras, make_pipeline, sink, make_reader=make_reader), sink


# Tests: FR-09 rev 1, NFR-07 rev 1
def test_density_of_each_camera_reaches_the_density_sink():
    """S4PT-81: one I3b message per camera and minute, the last one when the file ends."""
    ids = ["izum-001", "ibb-002"]
    frames = {c: [frame_at(i / 10, c) for i in range(900)] for c in ids}  # 90 s each
    density = MemorySink()

    def make_pipeline(camera_id):
        return CameraPipeline(
            camera_id,
            ScriptedTracker(lambda n: [vehicle(1)]),
            ScriptedClassifier(lambda box: 0.1),
            run_id=RUN,
        )

    def make_reader(config, on_status=None):
        return FakeReader(config, on_status, frames[config.camera_id])

    runner = PipelineRunner(
        [camera(c) for c in ids],
        make_pipeline,
        MemorySink(),
        make_reader=make_reader,
        density_sink=density,
    )
    runner.start()
    assert runner.wait(10)
    for camera_id in ids:
        messages = [m for m in density.events if m["camera_id"] == camera_id]
        assert [m["ts"] for m in messages] == [
            "2026-12-05T10:01:00.000Z",
            "2026-12-05T10:02:00.000Z",  # the open minute, sent when the file ended
        ]
        assert [m["vehicle_count"] for m in messages] == [1, 0]
        for message in messages:
            I3B_VALIDATOR.validate(message)
    assert all(s.density == 2 for s in runner.stats)


def camera(camera_id):
    return CameraConfig(camera_id, SourceType.FILE, "unused.mp4")


# Tests: NFR-02 rev 1
def test_events_of_several_cameras_reach_the_sink():
    ids = ["izum-001", "ibb-002", "izum-003"]
    frames = {c: [frame_at(i / 10, c) for i in range(100)] for c in ids}
    runner, sink = make_runner([camera(c) for c in ids], frames)
    runner.start()
    assert runner.wait(10)
    assert sorted(e["camera_id"] for e in sink.events) == sorted(ids)
    for event in sink.events:
        I2_VALIDATOR.validate(event)
    assert all(s.events == 1 and s.errors == 0 for s in runner.stats)


def test_stats_report_the_processed_rate():
    frames = {"izum-001": [frame_at(i / 25, "izum-001") for i in range(250)]}
    runner, _ = make_runner([camera("izum-001")], frames, score=lambda box: 0.1)
    runner.start()
    runner.wait(10)
    (stats,) = runner.stats
    assert stats.frames_seen == 250
    assert 4.5 <= stats.processed_fps <= 5.5


def test_a_failing_frame_does_not_stop_the_camera():
    def script(n):
        if n == 3:
            raise RuntimeError("CUDA out of memory")
        return [vehicle(1)]

    frames = {"izum-001": [frame_at(i / 10) for i in range(100)]}
    runner, sink = make_runner([camera("izum-001")], frames, script=script)
    runner.start()
    runner.wait(10)
    (stats,) = runner.stats
    assert stats.errors == 1
    assert len(sink.events) == 1


def test_an_unusable_camera_id_stops_the_start():
    runner, _ = make_runner([camera("Izum_1")], {"Izum_1": []})
    try:
        runner.start()
    except ValueError as error:
        assert "not allowed in events" in str(error)
    else:
        raise AssertionError("start() accepted the camera id")


def test_a_recorded_clip_gives_one_event(tmp_path):
    """The whole chain on a video file: reader at real-time speed, rate, decision, sink."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(30):  # 3 s
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    config = CameraConfig("recorded-test", SourceType.FILE, str(path))
    sink = MemorySink()

    def make_pipeline(camera_id):
        return CameraPipeline(
            camera_id,
            ScriptedTracker(lambda n: [vehicle(5)]),
            ScriptedClassifier(lambda box: 0.9),
            PipelineSettings(),
            run_id=RUN,
        )

    runner = PipelineRunner([config], make_pipeline, sink, make_reader=CameraReader)
    started = time.monotonic()
    runner.start()
    assert runner.wait(20)
    assert time.monotonic() - started >= 2.5  # played at real-time speed
    assert len(sink.events) == 1
    I2_VALIDATOR.validate(sink.events[0])
    assert sink.events[0]["camera_id"] == "recorded-test"


def test_frame_helper_times_are_one_frame_apart():
    assert frame_at(0.5).timestamp - frame_at(0.0).timestamp == timedelta(seconds=0.5)

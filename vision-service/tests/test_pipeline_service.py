import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.pipeline.service import start_pipeline
from app.pipeline.sink import MemorySink
from app.pipeline.status import StatusPublisher
from tests.pipeline_helpers import (
    I2_VALIDATOR,
    I3_VALIDATOR,
    ScriptedClassifier,
    ScriptedTracker,
    vehicle,
)
from tests.test_pipeline_status import FakeRedis


class FakeModels:
    def tracker(self):
        return ScriptedTracker(lambda n: [vehicle(1)])

    def classifier(self):
        return ScriptedClassifier(lambda box: 0.9)


def write_clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(30):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()


def write_cameras(tmp_path, camera_id="recorded-test"):
    clip = tmp_path / "clip.mp4"
    write_clip(clip)
    cameras = tmp_path / "cameras.toml"
    cameras.write_text(
        f'[[camera]]\nid = "{camera_id}"\ntype = "file"\nurl = "{clip.as_posix()}"\n',
        encoding="utf-8",
    )
    return cameras


def test_without_a_camera_file_nothing_is_started():
    assert start_pipeline({}) is None


def test_the_cameras_of_the_file_run_and_publish(tmp_path):
    env = {"ATLAS_CAMERAS_FILE": str(write_cameras(tmp_path)), "ATLAS_MODELS_DIR": "m"}
    sink = MemorySink()
    runner = start_pipeline(env, make_models=lambda *args: FakeModels(), sink=sink)
    assert runner.wait(20)
    assert len(sink.events) == 1
    I2_VALIDATOR.validate(sink.events[0])


# Tests: FR-02 rev 1
def test_the_camera_status_is_published_while_the_cameras_run(tmp_path):
    env = {"ATLAS_CAMERAS_FILE": str(write_cameras(tmp_path)), "ATLAS_MODELS_DIR": "m"}
    client = FakeRedis()
    status = StatusPublisher(client)
    runner = start_pipeline(
        env, make_models=lambda *args: FakeModels(), sink=MemorySink(), status=status
    )
    assert runner.wait(20)  # also stops the publisher after sending what waits
    # A recorded file is online from its first frame; its end is not a failure (no offline).
    assert client.statuses() == [("recorded-test", "online")]
    I3_VALIDATOR.validate(client.messages()[0])


def test_the_models_get_the_folder_and_the_device(tmp_path):
    env = {
        "ATLAS_CAMERAS_FILE": str(write_cameras(tmp_path)),
        "ATLAS_MODELS_DIR": "/weights",
        "ATLAS_DEVICE": "cuda:0",
    }
    seen = []

    def make_models(folder, settings, device):
        seen.append((str(folder), device))
        return FakeModels()

    runner = start_pipeline(env, make_models=make_models, sink=MemorySink())
    runner.stop()
    runner.wait(20)
    assert seen[0][1] == "cuda:0" and seen[0][0].replace("\\", "/") == "/weights"


def test_a_configured_pipeline_without_redis_does_not_start(tmp_path):
    env = {"ATLAS_CAMERAS_FILE": str(write_cameras(tmp_path))}
    with pytest.raises(ValueError, match="REDIS_URL"):
        start_pipeline(env, make_models=lambda *args: FakeModels())


def test_a_camera_id_that_events_cannot_carry_stops_the_start(tmp_path):
    env = {"ATLAS_CAMERAS_FILE": str(write_cameras(tmp_path, "Izum_1"))}
    with pytest.raises(ValueError, match="not allowed in events"):
        start_pipeline(env, make_models=lambda *args: FakeModels(), sink=MemorySink())


def test_the_pipeline_endpoint_without_cameras(monkeypatch):
    monkeypatch.setattr(main, "start_pipeline", lambda: None)
    with TestClient(main.app) as client:
        assert client.get("/pipeline").json() == {"enabled": False, "cameras": []}
        assert client.get("/health").json() == {"status": "ok", "service": "vision-service"}


def test_the_pipeline_endpoint_lists_the_cameras(tmp_path, monkeypatch):
    env = {"ATLAS_CAMERAS_FILE": str(write_cameras(tmp_path))}
    runner = start_pipeline(env, make_models=lambda *args: FakeModels(), sink=MemorySink())
    assert runner.wait(20)
    monkeypatch.setattr(main, "start_pipeline", lambda: runner)
    with TestClient(main.app) as client:
        body = client.get("/pipeline").json()
    assert body["enabled"] is True
    (camera,) = body["cameras"]
    assert camera["camera_id"] == "recorded-test"
    assert camera["events"] == 1 and camera["errors"] == 0
    assert camera["frames_processed"] > 0

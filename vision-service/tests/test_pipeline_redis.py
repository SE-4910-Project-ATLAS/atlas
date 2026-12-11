"""The real Redis stream, if a redis-server program is installed (skipped otherwise)."""

import json
import shutil
import socket
import subprocess
import time

import pytest

from app.ingest.models import CameraStatus
from app.pipeline.events import emergency_vehicle_event
from app.pipeline.sink import RedisStreamSink
from app.pipeline.status import StatusPublisher
from tests.pipeline_helpers import I2_VALIDATOR, I3_VALIDATOR, START

redis = pytest.importorskip("redis")
SERVER = shutil.which("redis-server")


@pytest.fixture
def redis_url():
    if SERVER is None:
        pytest.skip("redis-server is not installed")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [SERVER, "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"redis://127.0.0.1:{port}/0"
    client = redis.Redis.from_url(url)
    for _ in range(50):
        try:
            client.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.1)
    yield url
    process.terminate()
    process.wait(10)


def test_the_event_is_in_the_stream_as_the_backend_reads_it(redis_url):
    event = emergency_vehicle_event(
        camera_id="izum-001", run_id="20261205T100000Z", tracker_id=3, ts=START, confidence=0.9
    )
    RedisStreamSink.from_url(redis_url).publish(event)

    client = redis.Redis.from_url(redis_url, decode_responses=True)
    ((_, fields),) = client.xrange("atlas:events")
    assert list(fields) == ["data"]
    assert json.loads(fields["data"]) == event
    I2_VALIDATOR.validate(json.loads(fields["data"]))


# Tests: FR-02 rev 1
def test_the_camera_status_is_in_its_stream_as_the_backend_reads_it(redis_url):
    status = StatusPublisher.from_url(redis_url)
    status.start()
    status.report("izum-001", CameraStatus.OFFLINE)
    status.report("izum-001", CameraStatus.ONLINE)
    status.stop()

    client = redis.Redis.from_url(redis_url, decode_responses=True)
    entries = client.xrange("atlas:camera-status")
    assert [list(fields) for _, fields in entries] == [["data"], ["data"]]
    messages = [json.loads(fields["data"]) for _, fields in entries]
    for message in messages:
        I3_VALIDATOR.validate(message)
    assert [m["status"] for m in messages] == ["offline", "online"]

"""Camera status (I3) from the vision service to atlas:camera-status (S4PT-74)."""

import json
import logging
import threading
import time
from datetime import timedelta

import pytest

from app.ingest.models import CameraConfig, CameraStatus, SourceType
from app.ingest.reader import CameraReader
from app.pipeline.camera import CameraPipeline
from app.pipeline.runner import PipelineRunner
from app.pipeline.sink import MemorySink
from app.pipeline.status import STREAM, StatusPublisher, camera_status_message
from tests.pipeline_helpers import I3_VALIDATOR, START, ScriptedClassifier, ScriptedTracker
from tests.test_ingest_reader import FakeCapture, scripted

ONLINE, OFFLINE = CameraStatus.ONLINE, CameraStatus.OFFLINE


class FakeRedis:
    """Records XADD calls; `down` makes them fail, `gate` makes them wait."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, dict]] = []
        self.down = False
        self.gate: threading.Event | None = None

    def xadd(self, name, fields, **options):
        if self.gate is not None:
            self.gate.wait(5)
        if self.down:
            raise ConnectionError("redis://secret-host:6379 refused")
        self.calls.append((name, fields, options))

    def messages(self) -> list[dict]:
        return [json.loads(fields["data"]) for _, fields, _ in self.calls]

    def statuses(self) -> list[tuple[str, str]]:
        return [(m["camera_id"], m["status"]) for m in self.messages()]


def clock(step_s: float = 1.0):
    """A clock that moves on by `step_s` on every call, starting at START."""
    calls = iter(range(1_000_000))
    return lambda: START + timedelta(seconds=step_s * next(calls))


def wait_until(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def publisher(client: FakeRedis, **options) -> StatusPublisher:
    options.setdefault("retry_initial", 0.01)
    options.setdefault("retry_max", 0.05)
    return StatusPublisher(client, now=clock(), **options)


# Tests: FR-02 rev 1
def test_the_message_is_valid_i3_with_the_time_of_the_change():
    message = camera_status_message("izum-001", OFFLINE, START)
    I3_VALIDATOR.validate(message)
    assert message == {
        "schema_version": 1,
        "camera_id": "izum-001",
        "status": "offline",
        "ts": "2026-12-05T10:00:00.000Z",
    }


# Tests: FR-02 rev 1
def test_every_change_is_one_entry_on_the_stream_as_the_backend_reads_it():
    client = FakeRedis()
    status = publisher(client)
    status.start()
    status.report("izum-001", ONLINE)
    status.report("izum-001", OFFLINE)
    status.report("izum-001", ONLINE)
    assert wait_until(lambda: len(client.calls) == 3)
    status.stop()

    for name, fields, options in client.calls:
        assert name == STREAM == "atlas:camera-status"
        assert list(fields) == ["data"]
        assert options == {"maxlen": 1000, "approximate": True}
    for message in client.messages():
        I3_VALIDATOR.validate(message)
    assert [m["status"] for m in client.messages()] == ["online", "offline", "online"]
    times = [m["ts"] for m in client.messages()]
    assert times == sorted(times) and len(set(times)) == 3


def test_report_returns_at_once_while_redis_is_slow():
    client = FakeRedis()
    client.gate = threading.Event()  # every XADD waits until the gate opens
    status = publisher(client)
    status.start()
    started = time.monotonic()
    for _ in range(5):
        status.report("izum-001", OFFLINE)
        status.report("izum-001", ONLINE)
    assert time.monotonic() - started < 0.5  # the camera thread is never held up
    client.gate.set()
    assert wait_until(lambda: status.waiting == 0)
    status.stop()
    assert len(client.calls) == 10


# Tests: NFR-03 rev 1
def test_the_latest_status_waits_while_redis_is_down_and_is_sent_when_it_is_back(caplog):
    client = FakeRedis()
    client.down = True
    status = publisher(client)
    status.start()
    with caplog.at_level(logging.WARNING):
        status.report("izum-001", ONLINE)
        assert wait_until(lambda: "ConnectionError" in caplog.text)
        status.report("ibb-002", OFFLINE)
        status.report("izum-001", OFFLINE)  # replaces the unsent "online" of izum-001
        time.sleep(0.1)  # several retries fail
    assert status.waiting == 2 and client.calls == []

    client.down = False
    assert wait_until(lambda: status.waiting == 0)
    status.stop()
    assert client.statuses() == [("ibb-002", "offline"), ("izum-001", "offline")]
    # Logged once per outage, with the kind of error but not its text (the Redis address).
    assert caplog.text.count("Could not publish a camera status") == 1
    assert "secret-host" not in caplog.text


def test_stop_sends_what_is_still_waiting():
    client = FakeRedis()
    status = publisher(client, retry_initial=60.0, retry_max=60.0)
    client.down = True
    status.start()
    status.report("izum-001", OFFLINE)
    assert wait_until(lambda: status.waiting == 1 and status._failing)
    client.down = False
    status.stop()  # does not wait for the 60 s retry
    assert client.statuses() == [("izum-001", "offline")]


def test_from_url_sets_timeouts_so_an_unreachable_redis_does_not_block(monkeypatch):
    redis = pytest.importorskip("redis")
    seen = {}

    def from_url(url, **options):
        seen.update(options)
        return FakeRedis()

    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(from_url))
    assert isinstance(StatusPublisher.from_url("redis://localhost:6379/0"), StatusPublisher)
    assert seen == {"socket_connect_timeout": 5.0, "socket_timeout": 5.0}


# Tests: FR-02 rev 1, NFR-03 rev 1
def test_a_stream_that_drops_and_comes_back_is_offline_then_online_on_the_stream():
    """The real reader in the runner: a drop gives offline, the reconnect online again."""
    client = FakeRedis()
    status = publisher(client)
    camera = CameraConfig("izum-001", SourceType.MJPEG, "http://example.invalid/stream")

    def make_reader(config, on_status=None):
        return CameraReader(
            config,
            on_status=on_status,
            retry_initial=0.2,  # the camera stays offline this long
            open_capture=scripted(
                FakeCapture(frame_count=3),  # frames, then the stream stops
                FakeCapture(opened=False),  # the first reconnect fails
                FakeCapture(frame_count=10**9),  # back
            ),
        )

    def make_pipeline(camera_id):
        tracker, classifier = ScriptedTracker(lambda n: []), ScriptedClassifier(lambda b: 0.0)
        return CameraPipeline(camera_id, tracker, classifier, run_id="20261205T100000Z")

    runner = PipelineRunner(
        [camera], make_pipeline, MemorySink(), make_reader=make_reader, status=status
    )
    runner.start()
    assert wait_until(lambda: len(client.calls) == 3)
    assert client.statuses() == [
        ("izum-001", "online"),
        ("izum-001", "offline"),
        ("izum-001", "online"),
    ]
    runner.stop()
    assert runner.wait(10)
    # Stopping the reader ends the stream, which is reported too; the publisher sent it
    # before it stopped.
    assert client.statuses()[-1] == ("izum-001", "offline")
    for message in client.messages():
        I3_VALIDATOR.validate(message)

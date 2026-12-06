import json
import logging

import pytest

from app.pipeline.events import emergency_vehicle_event
from app.pipeline.sink import (
    STREAM,
    FanOutSink,
    JsonLinesSink,
    MemorySink,
    RedisStreamSink,
    RetryingSink,
)
from tests.pipeline_helpers import I2_VALIDATOR, START


def event(n: int = 1) -> dict:
    return emergency_vehicle_event(
        camera_id="izum-001", run_id="20261205T100000Z", tracker_id=n, ts=START, confidence=0.9
    )


class FakeRedis:
    def __init__(self) -> None:
        self.calls = []
        self.down = False

    def xadd(self, name, fields, **options):
        if self.down:
            raise ConnectionError("redis://secret-host:6379 refused")
        self.calls.append((name, fields, options))


def test_redis_gets_one_entry_with_the_json_in_data():
    client = FakeRedis()
    RedisStreamSink(client).publish(event())
    ((name, fields, options),) = client.calls
    assert name == STREAM == "atlas:events"
    assert list(fields) == ["data"]
    I2_VALIDATOR.validate(json.loads(fields["data"]))
    assert options == {"maxlen": 10_000, "approximate": True}


def test_json_lines_file(tmp_path):
    path = tmp_path / "events.jsonl"
    sink = JsonLinesSink(path)
    sink.publish(event(1))
    sink.publish(event(2))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["track_id"][-1] for line in lines] == ["1", "2"]


def test_fan_out():
    a, b = MemorySink(), MemorySink()
    FanOutSink(a, b).publish(event())
    assert len(a.events) == len(b.events) == 1


def test_an_event_waits_while_redis_is_down_and_is_sent_in_order(caplog):
    client = FakeRedis()
    sink = RetryingSink(RedisStreamSink(client))
    client.down = True
    with caplog.at_level(logging.WARNING):
        sink.publish(event(1))
        sink.publish(event(2))
    assert sink.waiting == 2 and client.calls == []
    client.down = False
    sink.publish(event(3))
    assert sink.waiting == 0
    assert [json.loads(c[1]["data"])["track_id"][-1] for c in client.calls] == ["1", "2", "3"]
    # The log tells the kind of error but not its text, which can name the Redis address.
    assert "ConnectionError" in caplog.text and "secret-host" not in caplog.text


def test_only_the_newest_events_are_kept_when_redis_stays_down():
    client = FakeRedis()
    client.down = True
    sink = RetryingSink(RedisStreamSink(client), capacity=3)
    for n in range(1, 6):
        sink.publish(event(n))
    client.down = False
    sink.publish(event(6))
    assert [json.loads(c[1]["data"])["track_id"][-1] for c in client.calls] == ["4", "5", "6"]


def test_from_url_needs_the_redis_package_only_when_used():
    pytest.importorskip("redis")
    sink = RedisStreamSink.from_url("redis://localhost:6379/0")
    assert isinstance(sink, RedisStreamSink)

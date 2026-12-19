"""Where the events go: the Redis stream atlas:events (I2), or a file for tests and clips.

The traffic density (I3b) uses the same sinks with the stream atlas:density (S4PT-81)."""

import json
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

STREAM = "atlas:events"
STREAM_MAXLEN = 10_000  # as in contracts/README.md: XADD atlas:events MAXLEN ~ 10000
DENSITY_STREAM = "atlas:density"  # I3b: one message per camera and minute


def encode(event: dict[str, Any]) -> str:
    return json.dumps(event, separators=(",", ":"), ensure_ascii=False)


class EventSink(Protocol):
    def publish(self, event: dict[str, Any]) -> None: ...


class RedisStreamSink:
    """One stream entry per event, with the JSON text in the single field `data`."""

    def __init__(self, client: Any, stream: str = STREAM, maxlen: int = STREAM_MAXLEN) -> None:
        self._client, self._stream, self._maxlen = client, stream, maxlen

    @classmethod
    def from_url(cls, url: str, stream: str = STREAM) -> RedisStreamSink:
        import redis

        return cls(redis.Redis.from_url(url), stream)

    def publish(self, event: dict[str, Any]) -> None:
        self._client.xadd(
            self._stream, {"data": encode(event)}, maxlen=self._maxlen, approximate=True
        )


class JsonLinesSink:
    """Appends one event per line to a file (a run without Redis, for example on a clip)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock, self._path.open("a", encoding="utf-8") as f:
            f.write(encode(event) + "\n")


class MemorySink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def publish(self, event: dict[str, Any]) -> None:
        self.events.append(event)


class FanOutSink:
    def __init__(self, *sinks: EventSink) -> None:
        self._sinks = sinks

    def publish(self, event: dict[str, Any]) -> None:
        for sink in self._sinks:
            sink.publish(event)


class RetryingSink:
    """Keeps events when the target is down and sends them with the next event.

    A failed publish does not stop the camera: the event waits in memory (the newest
    `capacity` events) and is sent in order as soon as the target answers again. The error
    is logged without its text, which can contain the address of the target.
    """

    def __init__(self, sink: EventSink, capacity: int = 1000) -> None:
        self._sink = sink
        self._waiting: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._waiting.append(event)
            while self._waiting:
                try:
                    self._sink.publish(self._waiting[0])
                except Exception as error:
                    logger.warning(
                        "Could not publish an event (%s); %d waiting",
                        type(error).__name__,
                        len(self._waiting),
                    )
                    return
                self._waiting.popleft()

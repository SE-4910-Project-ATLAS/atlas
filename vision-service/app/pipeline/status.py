"""Camera status (I3): tell the backend when a camera stream stops or comes back.

The camera readers report every change (online / offline). `StatusPublisher` turns it
into an I3 message (contracts/schemas/i3-camera-status.schema.json) and writes it to the
Redis stream `atlas:camera-status` from its own thread, so a slow or unreachable Redis
never holds up the reading of a camera.

Every change is sent, in order. While Redis cannot be reached, only the latest message of
each camera waits and is sent as soon as Redis answers again: an older unsent message of
the same camera is dropped, because the backend keeps only the latest status of a camera
(by `ts`) anyway. So the waiting list never holds more than one message per camera.
"""

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from app.ingest.models import CameraStatus
from app.pipeline.events import utc_text

logger = logging.getLogger(__name__)

STREAM = "atlas:camera-status"
# Status messages are rare (a change of a camera), so a short stream is enough; the
# backend reads them as a consumer group within seconds.
STREAM_MAXLEN = 1000
SCHEMA_VERSION = 1
# A Redis that does not answer must not block the publisher thread for minutes.
REDIS_TIMEOUT_S = 5.0


# Implements: FR-02 rev 1 (online and offline; the "alert" state is derived by the backend)
def camera_status_message(camera_id: str, status: CameraStatus, moment: datetime) -> dict:
    """The I3 message; `moment` is the time of the change."""
    return {
        "schema_version": SCHEMA_VERSION,
        "camera_id": camera_id,
        "status": status.value,
        "ts": utc_text(moment),
    }


# Implements: NFR-03 rev 1 (the vision-service part: report a stopped stream at once and
# keep the report while Redis is down)
class StatusPublisher:
    """Publishes camera status changes to `atlas:camera-status` from a background thread.

    `report(camera_id, status)` has the signature of the reader's status callback and only
    stores the message, so it returns at once. The thread sends the waiting messages in the
    order of their change; when Redis fails it keeps the latest message of each camera and
    retries after `retry_initial` seconds, doubling up to `retry_max`. The error is logged
    once per outage, without its text, which can contain the address of Redis.
    """

    def __init__(
        self,
        client: Any,
        *,
        stream: str = STREAM,
        maxlen: int = STREAM_MAXLEN,
        retry_initial: float = 1.0,
        retry_max: float = 5.0,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client, self._stream, self._maxlen = client, stream, maxlen
        self._retry_initial, self._retry_max = retry_initial, retry_max
        self._now = now
        self._waiting: list[dict] = []  # unsent messages, in the order of the changes
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._failing = False
        self._thread = threading.Thread(target=self._run, name="camera-status", daemon=True)

    @classmethod
    def from_url(cls, url: str, **options: Any) -> StatusPublisher:
        import redis

        client = redis.Redis.from_url(
            url, socket_connect_timeout=REDIS_TIMEOUT_S, socket_timeout=REDIS_TIMEOUT_S
        )
        return cls(client, **options)

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._waiting)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Try once more to send what is waiting, then end the thread."""
        self._stopping.set()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout)

    def report(self, camera_id: str, status: CameraStatus) -> None:
        message = camera_status_message(camera_id, status, self._now())
        with self._lock:
            self._waiting.append(message)
            if self._failing:
                self._waiting = _latest_per_camera(self._waiting)
        self._wake.set()

    def flush(self) -> bool:
        """Send the waiting messages in order; False if Redis failed (they keep waiting)."""
        while True:
            with self._lock:
                if not self._waiting:
                    break
                message = self._waiting[0]
            try:
                self._client.xadd(
                    self._stream,
                    {"data": json.dumps(message, separators=(",", ":"))},
                    maxlen=self._maxlen,
                    approximate=True,
                )
            except Exception as error:
                with self._lock:
                    first_failure = not self._failing
                    self._failing = True
                    self._waiting = _latest_per_camera(self._waiting)
                    count = len(self._waiting)
                if first_failure:
                    logger.warning(
                        "Could not publish a camera status (%s); %d waiting, retrying",
                        type(error).__name__,
                        count,
                    )
                return False
            with self._lock:
                # Dropped meanwhile if a newer change of the camera came during an outage.
                self._waiting = [m for m in self._waiting if m is not message]
        with self._lock:
            recovered, self._failing = self._failing, False
        if recovered:
            logger.info("Camera status published again")
        return True

    def _run(self) -> None:
        delay = self._retry_initial
        while True:
            # Sleep until a change arrives, or until the next retry while messages wait.
            self._wake.wait(delay if self.waiting else None)
            self._wake.clear()
            sent = self.flush()
            if self._stopping.is_set():
                return
            delay = self._retry_initial if sent else min(delay * 2, self._retry_max)


def _latest_per_camera(messages: list[dict]) -> list[dict]:
    """The last message of each camera, in the order of those last messages."""
    latest = {m["camera_id"]: m for m in messages}
    return [m for m in messages if latest[m["camera_id"]] is m]

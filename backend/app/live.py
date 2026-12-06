"""Live messages to the operator dashboards (S4PT-66; I9, D4).

Every authenticated `/ws/operator` connection subscribes to the hub; `hub.publish(...)`
hands a message to all of them. The event consumer publishes a `camera_status` message
each time it stores a newer camera status (app/consumer.py).

`publish` may be called from any thread: each subscription keeps the event loop of its
connection and gets the message through `call_soon_threadsafe`. A connection that cannot
keep up (more than MAX_QUEUED messages waiting) is closed, and the dashboard reconnects and
loads the current state again, instead of slowing down the consumer.
"""

import asyncio
import contextlib
import threading
from datetime import UTC, datetime

MAX_QUEUED = 1000

# Put in a subscription's queue instead of the messages that no longer fit.
OVERFLOW = object()


class Subscription:
    def __init__(self, loop: asyncio.AbstractEventLoop, max_queued: int) -> None:
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue(max_queued)

    def put(self, message: object) -> None:
        """Runs in the subscription's event loop."""
        try:
            self.queue.put_nowait(message)
        except asyncio.QueueFull:
            while not self.queue.empty():
                self.queue.get_nowait()
            self.queue.put_nowait(OVERFLOW)

    async def get(self) -> object:
        return await self.queue.get()


class Hub:
    def __init__(self) -> None:
        self._subscriptions: set[Subscription] = set()
        self._lock = threading.Lock()

    def subscribe(self, max_queued: int = MAX_QUEUED) -> Subscription:
        """Subscribe the calling connection; call it from the connection's event loop."""
        subscription = Subscription(asyncio.get_running_loop(), max_queued)
        with self._lock:
            self._subscriptions.add(subscription)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        with self._lock:
            self._subscriptions.discard(subscription)

    def publish(self, message: dict) -> None:
        """Send a message to every subscribed connection (from any thread)."""
        with self._lock:
            subscriptions = list(self._subscriptions)
        for subscription in subscriptions:
            # The loop of a connection that is just closing may already be closed.
            with contextlib.suppress(RuntimeError):
                subscription.loop.call_soon_threadsafe(subscription.put, message)

    def count(self) -> int:
        with self._lock:
            return len(self._subscriptions)


hub = Hub()


def utc_iso(moment: datetime) -> str:
    """A timestamp in the format of the contracts (UTC, 'Z' suffix), in milliseconds.

    Three fractional digits are the ISO format that JavaScript's Date.parse is guaranteed
    to read in every browser.
    """
    utc = moment.astimezone(UTC)
    return f"{utc:%Y-%m-%dT%H:%M:%S}.{utc.microsecond // 1000:03d}Z"


# Implements: FR-35 rev 1
def camera_status_message(camera_id: str, status: str, ts: str) -> dict:
    """The I9 `camera_status` message (contracts/schemas/i9-dashboard-messages.schema.json)."""
    return {
        "schema_version": 1,
        "msg": "camera_status",
        "camera_id": camera_id,
        "status": status,
        "ts": ts,
    }

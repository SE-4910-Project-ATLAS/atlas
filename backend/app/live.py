"""Live messages to the operator dashboards (S4PT-66; I9, D4).

Every authenticated `/ws/operator` connection subscribes to the hub; `hub.publish(...)`
hands a message to all of them. The event consumer publishes a `camera_status` message
each time it stores a newer camera status, an `alert_card` for each new incident and a
`snapshot_ready` when the snapshot of an incident is stored later (app/consumer.py,
S4PT-77).

`drivers` (DriverHub, S4PT-75) does the same for the driver app: each open `/ws/driver`
socket registers under its driver_id, and `drivers.send(driver_id, ...)` hands an I7
message to that one socket.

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


# Put in a driver's send queue instead of a message: the socket is too slow and is closed.
CLOSE_SLOW = object()


class DriverConnection:
    """The open /ws/driver socket of one driver: its event loop and its send queue.

    At most `max_queued` messages wait for the socket. `offer` counts them in the calling
    thread, so it knows at once whether a message was queued: when the socket is that far
    behind, the message is refused (the caller keeps it as not delivered) and the socket
    is closed, so the app reconnects.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, max_queued: int) -> None:
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.max_queued = max_queued
        self.closing = False
        self._waiting = 0
        self._lock = threading.Lock()

    def offer(self, message: dict) -> bool:
        """Queue a message from any thread; False if it was not queued."""
        with self._lock:
            if self.closing:
                return False
            if self._waiting >= self.max_queued:
                self.closing = True
                item = CLOSE_SLOW
            else:
                self._waiting += 1
                item = message
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, item)
        except RuntimeError:  # the loop of a socket that is just closing is already closed
            return False
        return item is message

    async def get(self) -> dict | object:
        """The next message, or CLOSE_SLOW."""
        item = await self.queue.get()
        if item is not CLOSE_SLOW:
            with self._lock:
                self._waiting -= 1
        return item


class DriverHub:
    """The open /ws/driver sockets by driver_id, to send I7 messages to one driver (S4PT-75).

    A driver has at most one entry: a new socket of the same driver (the app reconnected)
    replaces the old one. `unregister` removes an entry only if it is still the caller's
    own connection, so the closing old socket does not remove the new one.
    """

    def __init__(self) -> None:
        self._connections: dict[str, DriverConnection] = {}
        self._lock = threading.Lock()

    def register(self, driver_id: str, max_queued: int = 100) -> DriverConnection:
        """Register the calling socket; call it from the socket's event loop."""
        connection = DriverConnection(asyncio.get_running_loop(), max_queued)
        with self._lock:
            self._connections[driver_id] = connection
        return connection

    def unregister(self, driver_id: str, connection: DriverConnection) -> None:
        with self._lock:
            if self._connections.get(driver_id) is connection:
                del self._connections[driver_id]

    def send(self, driver_id: str, message: dict) -> bool:
        """Queue a message for the driver's socket (from any thread); False when the driver
        has no open socket or the socket is too far behind (it is then closed)."""
        with self._lock:
            connection = self._connections.get(driver_id)
        if connection is None:
            return False
        return connection.offer(message)

    def connected(self, driver_id: str) -> bool:
        with self._lock:
            return driver_id in self._connections


drivers = DriverHub()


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


# Implements: FR-36 rev 1
def alert_card_message(event: dict, late: bool, snapshot_id: str | None = None) -> dict:
    """The I9 `alert_card` of an incident, from its I2 `event` message.

    `late` is the flag the backend stored with the incident (D1). `snapshot_id` replaces the
    one of the message when the snapshot was linked later (snapshot_stored).
    """
    return {
        "schema_version": 1,
        "msg": "alert_card",
        "event_id": event["event_id"],
        "type": event["type"],
        "vehicle_type": event["vehicle_type"],
        "camera_id": event["camera_id"],
        "ts": event["ts"],
        "late": late,
        "lanes": event["lanes"],
        "snapshot_id": snapshot_id or event["snapshot_id"],
    }


# Implements: FR-36 rev 1
def snapshot_ready_message(stored: dict) -> dict:
    """The I9 `snapshot_ready` for an I2 `snapshot_stored` message whose incident is known."""
    return {
        "schema_version": 1,
        "msg": "snapshot_ready",
        "event_id": stored["event_id"],
        "snapshot_id": stored["snapshot_id"],
        "ts": stored["ts"],
    }

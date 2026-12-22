"""Event consumer: reads the Redis streams of the vision service (S4PT-62; I4, D1).

The backend reads `atlas:events` (I2) and `atlas:camera-status` (I3) as the consumer group
`backend`. An entry is acknowledged (XACK) only after it is stored, so an entry that was
read but not stored (the backend stopped, or the database failed) stays pending in Redis
and is read again when the consumer starts. Invalid entries are logged and acknowledged,
because reading them again would not make them valid.

The consumer runs inside the API process (app/main.py), because it sends the driver alerts
over the WebSockets of the same process (D3): after a new or repeated emergency-vehicle
event is stored, app/alerts.py alerts the drivers in its warning zone (S4PT-75). An error
there is logged and does not stop the consumer; the entry is acknowledged either way.

Settings (environment):
    REDIS_URL         Redis address, e.g. redis://redis:6379/0
    DATABASE_URL      PostgreSQL address
    CONSUMER_ENABLED  "false" turns the consumer off (default: on)
    CONSUMER_NAME     name in the consumer group (default: backend). Pending entries belong
                      to a name, so it must stay the same across restarts.

An entry that could not be stored stays pending and is retried every 5 s, so an event is
stored as soon as the database is back, without a restart. /health reports the state of the
consumer (`state()`).
"""

import asyncio
import logging
import os
import time
from datetime import UTC, datetime

import psycopg
from psycopg.pq import TransactionStatus
from redis import exceptions as redis_errors
from redis.asyncio import Redis

from app import alerts, events, live
from app.db import connect

log = logging.getLogger("atlas.consumer")

GROUP = "backend"
STREAMS = (events.EVENTS_STREAM, events.CAMERA_STATUS_STREAM)
RETRY_PENDING_S = 5.0
# A new or repeated event: alert the drivers in its zone (S4PT-75). Late ones are skipped there.
ALERT_OUTCOMES = ("event stored", "event updated")


class Consumer:
    def __init__(
        self,
        redis: Redis,
        dsn: str | None = None,
        name: str = "backend",
        block_ms: int = 5000,
        count: int = 100,
        retry_pending_s: float = RETRY_PENDING_S,
        alerter: alerts.Alerter | None = None,
    ) -> None:
        self.redis = redis
        self.dsn = dsn
        self.name = name
        self.block_ms = block_ms
        self.count = count
        self.retry_pending_s = retry_pending_s
        self.alerter = alerter
        self.conn: psycopg.Connection | None = None
        self.outcomes: dict[str, int] = {}
        self.state = "starting"  # starting, running, redis_unreachable, stopped
        self.pending_failed = False  # an entry could not be stored and is still pending
        self._last_try = 0.0  # last time a pending entry was tried

    async def setup(self) -> None:
        """Create the streams and the group if they do not exist yet.

        The group starts at the beginning of the stream, so events written before the first
        start of the backend are read too (they are then late, D1).
        """
        for stream in STREAMS:
            try:
                await self.redis.xgroup_create(stream, GROUP, id="0", mkstream=True)
            except redis_errors.ResponseError as error:
                if "BUSYGROUP" not in str(error):
                    raise

    async def process_pending(self) -> int:
        """Process the entries this consumer read before but did not acknowledge."""
        self.pending_failed = False  # set again by handle() if an entry fails again
        self._last_try = time.monotonic()
        handled = 0
        start = dict.fromkeys(STREAMS, "0")
        while start:
            response = await self.redis.xreadgroup(GROUP, self.name, start, count=self.count)
            for stream, entries in response:
                if not entries:
                    start.pop(stream, None)
                    continue
                for entry_id, fields in entries:
                    await self.handle(stream, entry_id, fields)
                    handled += 1
                # An entry that failed stays pending; continue after it, not from it.
                start[stream] = entries[-1][0]
            if not response:
                break
        return handled

    async def read_new(self) -> int:
        """Wait up to block_ms for new entries and process them."""
        response = await self.redis.xreadgroup(
            GROUP, self.name, dict.fromkeys(STREAMS, ">"), count=self.count, block=self.block_ms
        )
        handled = 0
        for stream, entries in response or []:
            for entry_id, fields in entries:
                await self.handle(stream, entry_id, fields)
                handled += 1
        return handled

    async def handle(self, stream: str, entry_id: str, fields: dict[str, str]) -> str:
        """Validate, store and acknowledge one entry; return the outcome."""
        received_at = datetime.now(UTC)
        if not fields:
            outcome = "trimmed"  # deleted from the stream (MAXLEN) before it was read
            log.warning("%s %s was trimmed before it was read", stream, entry_id)
        else:
            try:
                message = events.parse(stream, fields)
            except events.InvalidMessage as error:
                outcome = "invalid"
                log.warning("%s %s is invalid and was skipped: %s", stream, entry_id, error)
            else:
                try:
                    outcome = await asyncio.to_thread(self._store, stream, message, received_at)
                except psycopg.Error:
                    # Not acknowledged: it stays pending and is retried (run(), every 5 s).
                    log.exception("%s %s could not be stored", stream, entry_id)
                    self.close()
                    self.pending_failed = True
                    self._last_try = time.monotonic()  # retry retry_pending_s from now
                    self._count("error")
                    return "error"
                self._publish(outcome, message)
                if self.alerter is not None and outcome.startswith(ALERT_OUTCOMES):
                    await asyncio.to_thread(self._alert, message)
        await self.redis.xack(stream, GROUP, entry_id)
        self._count(outcome)
        log.info("%s %s: %s", stream, entry_id, outcome)
        return outcome

    # Implements: FR-35 rev 1, FR-36 rev 1, NFR-18 rev 1
    @staticmethod
    def _publish(outcome: str, message: dict) -> None:
        """Live updates for the open dashboards, right after the change is stored.

        Only a new incident gets an alert card; a repeated event (same event_id) updates the
        incident but sends nothing, so the dashboard does not play the alert sound again.
        """
        if outcome == "camera status stored":  # only a newer status (S4PT-66)
            live.hub.publish(
                live.camera_status_message(message["camera_id"], message["status"], message["ts"])
            )
        elif outcome in ("event stored", "event stored (late)"):  # S4PT-77
            live.hub.publish(live.alert_card_message(message, late=outcome.endswith("(late)")))
        elif outcome == "snapshot linked":
            live.hub.publish(live.snapshot_ready_message(message))

    def _alert(self, message: dict) -> None:
        """Alert the drivers of a stored event (S4PT-75); never stops the consumer."""
        try:
            if self.conn is None or self.conn.closed:
                self.conn = connect(self.dsn)
            self.alerter.dispatch(self.conn, message)  # commits before it sends (S4PT-75)
        except Exception:  # noqa: BLE001 - a failed alert must not stop the event stream
            log.exception("alerts for event %s failed", message.get("event_id"))
            if self.conn is not None and self.conn.closed:
                self.conn = None
            elif (
                self.conn is not None
                and self.conn.info.transaction_status != TransactionStatus.IDLE
            ):
                self.conn.rollback()  # do not leave a transaction open for the next store

    def _store(self, stream: str, message: dict, received_at: datetime) -> str:
        if self.conn is None or self.conn.closed:
            self.conn = connect(self.dsn)
        with self.conn.transaction():
            return events.store(self.conn, stream, message, received_at)

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def _count(self, outcome: str) -> None:
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1

    async def run(self) -> None:
        """Set up, process pending entries, then read new entries until cancelled."""
        try:
            while True:
                try:
                    await self.setup()
                    pending = await self.process_pending()
                    if pending:
                        log.info("processed %d pending entries", pending)
                    self.state = "running"
                    while True:
                        await self.read_new()
                        await self.retry_pending()
                except (redis_errors.ConnectionError, redis_errors.TimeoutError) as error:
                    self.state = "redis_unreachable"
                    log.warning("Redis not reachable (%s); retrying in 2 s", error)
                    await asyncio.sleep(2)
                except redis_errors.ResponseError as error:
                    # NOGROUP: Redis lost its data; UNBLOCKED: the stream was deleted while
                    # the consumer was waiting on it. In both cases create the group again.
                    if not str(error).startswith(("NOGROUP", "UNBLOCKED")):
                        raise
                    log.warning("stream or consumer group missing (%s); creating it", error)
        finally:
            self.state = "stopped"
            self.close()

    async def retry_pending(self) -> int:
        """Retry the pending entries if one failed, at most every retry_pending_s seconds."""
        if not self.pending_failed:
            return 0
        if time.monotonic() - self._last_try < self.retry_pending_s:
            return 0
        handled = await self.process_pending()
        if not self.pending_failed:
            log.info("pending entries processed after an earlier error")
        return handled


# The consumer started with the API, and whether it stopped with an error (for /health).
_active: Consumer | None = None
_failed = False


def enabled() -> bool:
    return os.environ.get("CONSUMER_ENABLED", "true").lower() not in ("0", "false", "no")


def state() -> str:
    """State of the consumer for /health: disabled, starting, running, redis_unreachable or
    stopped (stopped with an unexpected error; the API then reports 503)."""
    if not enabled():
        return "disabled"
    if _failed:
        return "stopped"
    if _active is None:
        return "starting"
    return _active.state


async def run_from_environment() -> None:
    """Started by app/main.py when the API starts."""
    global _active, _failed
    _active, _failed = None, False
    redis = None
    try:
        events.validators()  # fail at start, not at the first message, if schemas are missing
        consumer_name = os.environ.get("CONSUMER_NAME", "backend")
        # The socket timeout must be longer than the blocking read (5 s), or every quiet read
        # would end in a timeout error (redis-py's default socket_timeout is 5 s).
        redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True, socket_timeout=15)
        _active = Consumer(
            redis, name=consumer_name, block_ms=5000, alerter=alerts.Alerter.from_environment()
        )
        log.info("event consumer started as %s/%s", GROUP, _active.name)
        await _active.run()
    except asyncio.CancelledError:
        raise
    except Exception:
        _failed = True
        log.exception("event consumer stopped")
        raise
    finally:
        if redis is not None:
            await redis.aclose()

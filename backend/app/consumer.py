"""Event consumer: reads the Redis streams of the vision service (S4PT-62; I4, D1).

The backend reads `atlas:events` (I2) and `atlas:camera-status` (I3) as the consumer group
`backend`. An entry is acknowledged (XACK) only after it is stored, so an entry that was
read but not stored (the backend stopped, or the database failed) stays pending in Redis
and is read again when the consumer starts. Invalid entries are logged and acknowledged,
because reading them again would not make them valid.

The consumer runs inside the API process (app/main.py), because the next steps send the
alerts over the WebSockets of the same process (D3).

Settings (environment):
    REDIS_URL         Redis address, e.g. redis://redis:6379/0
    DATABASE_URL      PostgreSQL address
    CONSUMER_ENABLED  "false" turns the consumer off (default: on)
    CONSUMER_NAME     name in the consumer group (default: backend). Pending entries belong
                      to a name, so it must stay the same across restarts.
"""

import asyncio
import logging
import os
from datetime import UTC, datetime

import psycopg
from redis import exceptions as redis_errors
from redis.asyncio import Redis

from app import events
from app.db import connect

log = logging.getLogger("atlas.consumer")

GROUP = "backend"
STREAMS = (events.EVENTS_STREAM, events.CAMERA_STATUS_STREAM)


class Consumer:
    def __init__(
        self,
        redis: Redis,
        dsn: str | None = None,
        name: str = "backend",
        block_ms: int = 5000,
        count: int = 100,
    ) -> None:
        self.redis = redis
        self.dsn = dsn
        self.name = name
        self.block_ms = block_ms
        self.count = count
        self.conn: psycopg.Connection | None = None
        self.outcomes: dict[str, int] = {}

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
                    # Not acknowledged: it stays pending and is read again after a restart.
                    log.exception("%s %s could not be stored", stream, entry_id)
                    self.close()
                    self._count("error")
                    return "error"
        await self.redis.xack(stream, GROUP, entry_id)
        self._count(outcome)
        log.info("%s %s: %s", stream, entry_id, outcome)
        return outcome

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
                    while True:
                        await self.read_new()
                except (redis_errors.ConnectionError, redis_errors.TimeoutError) as error:
                    log.warning("Redis not reachable (%s); retrying in 2 s", error)
                    await asyncio.sleep(2)
                except redis_errors.ResponseError as error:
                    # NOGROUP: Redis lost its data; UNBLOCKED: the stream was deleted while
                    # the consumer was waiting on it. In both cases create the group again.
                    if not str(error).startswith(("NOGROUP", "UNBLOCKED")):
                        raise
                    log.warning("stream or consumer group missing (%s); creating it", error)
        finally:
            self.close()


def enabled() -> bool:
    return os.environ.get("CONSUMER_ENABLED", "true").lower() not in ("0", "false", "no")


async def run_from_environment() -> None:
    """Started by app/main.py when the API starts."""
    events.validators()  # fail at start, not at the first message, if the schemas are missing
    consumer_name = os.environ.get("CONSUMER_NAME", "backend")
    # The socket timeout must be longer than the blocking read (5 s), or every quiet read
    # would end in a timeout error (redis-py's default socket_timeout is 5 s).
    redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True, socket_timeout=15)
    consumer = Consumer(redis, name=consumer_name, block_ms=5000)
    log.info("event consumer started as %s/%s", GROUP, consumer.name)
    try:
        await consumer.run()
    except asyncio.CancelledError:
        raise
    except Exception:
        log.exception("event consumer stopped")
        raise
    finally:
        await redis.aclose()

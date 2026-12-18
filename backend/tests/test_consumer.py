"""The event consumer against a real Redis and PostgreSQL (S4PT-62, Definition of Done).

Needs REDIS_URL and DATABASE_URL. The streams atlas:events and atlas:camera-status of the
test Redis are deleted before and after each test.
"""

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
import redis
from redis.asyncio import Redis

from app import consumer as consumer_module
from app import events, live
from app.consumer import GROUP, STREAMS, Consumer

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def event(age_s: float = 0, **changes) -> dict:
    """The emergency-vehicle example with a new event_id, confirmed age_s seconds ago."""
    message = json.loads((EXAMPLES / "i2-event.emergency_vehicle.json").read_text("utf-8"))
    message["event_id"] = str(uuid.uuid4())
    message["ts"] = iso(datetime.now(UTC) - timedelta(seconds=age_s))
    message.update(changes)
    return message


@pytest.fixture
def streams(redis_url: str):
    """A plain Redis client for writing entries; the streams are removed around the test."""
    client = redis.Redis.from_url(redis_url, decode_responses=True)
    client.delete(*STREAMS)
    yield client
    client.delete(*STREAMS)
    client.close()


def add(client: redis.Redis, stream: str, message: dict | str) -> str:
    data = message if isinstance(message, str) else json.dumps(message)
    return client.xadd(stream, {"data": data})


def run(redis_url: str, steps, dsn: str | None = None) -> Consumer:
    """Run `steps(consumer)` with a fresh consumer (as after a start of the backend)."""

    async def main() -> Consumer:
        client = Redis.from_url(redis_url, decode_responses=True)
        consumer = Consumer(client, dsn=dsn, block_ms=100)
        try:
            await consumer.setup()
            await steps(consumer)
        finally:
            consumer.close()
            await client.aclose()
        return consumer

    return asyncio.run(main())


def pending(client: redis.Redis, stream: str) -> int:
    return client.xpending(stream, GROUP)["pending"]


def test_event_on_the_stream_is_stored_as_incident(redis_url, streams, committed_db) -> None:
    message = event()
    add(streams, events.EVENTS_STREAM, message)

    consumer = run(redis_url, Consumer.read_new)

    assert consumer.outcomes == {"event stored": 1}
    row = committed_db.execute(
        "SELECT type, camera_id, late FROM incidents WHERE event_id = %s", (message["event_id"],)
    ).fetchone()
    assert row == ("emergency_vehicle", "izum-001", False)
    assert pending(streams, events.EVENTS_STREAM) == 0  # acknowledged after it was stored


# Tests: FR-02 rev 1
def test_camera_status_message_updates_the_camera(redis_url, streams, committed_db) -> None:
    now = datetime.now(UTC)
    status = {"schema_version": 1, "camera_id": "izum-002", "ts": iso(now)}
    add(streams, events.CAMERA_STATUS_STREAM, status | {"status": "offline"})
    older = status | {"status": "online", "ts": iso(now - timedelta(seconds=3))}
    add(streams, events.CAMERA_STATUS_STREAM, older)

    consumer = run(redis_url, Consumer.read_new)

    assert consumer.outcomes == {"camera status stored": 1, "camera status ignored (older)": 1}
    row = committed_db.execute(
        "SELECT status FROM camera_status WHERE camera_id = 'izum-002'"
    ).fetchone()
    assert row == ("offline",)


# Tests: FR-35 rev 1
def test_a_newer_camera_status_is_sent_to_the_dashboards(redis_url, streams, committed_db) -> None:
    """S4PT-66: the consumer hands a stored status to the open /ws/operator connections."""
    now = datetime.now(UTC)
    status = {"schema_version": 1, "camera_id": "izum-002", "status": "offline", "ts": iso(now)}
    add(streams, events.CAMERA_STATUS_STREAM, status)
    older = status | {"status": "online", "ts": iso(now - timedelta(seconds=3))}
    add(streams, events.CAMERA_STATUS_STREAM, older)
    received = []

    async def steps(consumer: Consumer) -> None:
        subscription = live.hub.subscribe()
        try:
            await consumer.read_new()
            await asyncio.sleep(0)  # let the hub's call_soon_threadsafe callbacks run
            while not subscription.queue.empty():
                received.append(subscription.queue.get_nowait())
        finally:
            live.hub.unsubscribe(subscription)

    run(redis_url, steps)

    # Only the stored (newer) status; the older one is ignored and not sent.
    assert received == [live.camera_status_message("izum-002", "offline", status["ts"])]


def received_by_dashboard(redis_url: str, read) -> list:
    """Run `read(consumer)` and return what an open /ws/operator connection would get."""
    received = []

    async def steps(consumer: Consumer) -> None:
        subscription = live.hub.subscribe()
        try:
            await read(consumer)
            await asyncio.sleep(0)  # let the hub's call_soon_threadsafe callbacks run
            while not subscription.queue.empty():
                received.append(subscription.queue.get_nowait())
        finally:
            live.hub.unsubscribe(subscription)

    run(redis_url, steps)
    return received


# Tests: FR-36 rev 1, NFR-18 rev 1
def test_a_new_event_is_sent_to_the_dashboards_as_one_alert_card(
    redis_url, streams, committed_db
) -> None:
    """S4PT-77: one alert_card per new incident; a repeated event sends nothing more."""
    message = event()
    late = event(age_s=15)
    add(streams, events.EVENTS_STREAM, message)
    add(streams, events.EVENTS_STREAM, message | {"speed": 60.0})  # the same event again
    add(streams, events.EVENTS_STREAM, late)

    received = received_by_dashboard(redis_url, Consumer.read_new)

    assert received == [
        live.alert_card_message(message, late=False),
        live.alert_card_message(late, late=True),
    ]
    assert received[0]["event_id"] == message["event_id"]
    assert received[1]["late"] is True


# Tests: FR-36 rev 1
def test_a_stored_snapshot_is_sent_to_the_dashboards(redis_url, streams, committed_db) -> None:
    """S4PT-77: snapshot_ready for a linked snapshot; nothing for an unknown event."""
    message = event(snapshot_id=None)
    stored = {
        "schema_version": 1,
        "msg": "snapshot_stored",
        "event_id": message["event_id"],
        "snapshot_id": str(uuid.uuid4()),
        "ts": iso(datetime.now(UTC)),
    }
    unknown = stored | {"event_id": str(uuid.uuid4())}
    add(streams, events.EVENTS_STREAM, message)
    add(streams, events.EVENTS_STREAM, stored)
    add(streams, events.EVENTS_STREAM, unknown)

    received = received_by_dashboard(redis_url, Consumer.read_new)

    assert received == [
        live.alert_card_message(message, late=False),
        live.snapshot_ready_message(stored),
    ]


def test_unacknowledged_event_is_processed_after_a_restart(
    redis_url, streams, committed_db
) -> None:
    message = event()
    run(redis_url, lambda consumer: asyncio.sleep(0))  # first start: creates the group
    add(streams, events.EVENTS_STREAM, message)
    # The backend reads the entry and stops before it is stored and acknowledged.
    streams.xreadgroup(GROUP, "backend", {events.EVENTS_STREAM: ">"})
    assert pending(streams, events.EVENTS_STREAM) == 1

    consumer = run(redis_url, Consumer.process_pending)  # the backend starts again

    assert consumer.outcomes == {"event stored": 1}
    count = committed_db.execute(
        "SELECT count(*) FROM incidents WHERE event_id = %s", (message["event_id"],)
    ).fetchone()[0]
    assert count == 1
    assert pending(streams, events.EVENTS_STREAM) == 0


def test_event_older_than_10_s_is_stored_as_late(redis_url, streams, committed_db) -> None:
    message = event(age_s=15)
    add(streams, events.EVENTS_STREAM, message)

    consumer = run(redis_url, Consumer.read_new)

    assert consumer.outcomes == {"event stored (late)": 1}
    late = committed_db.execute(
        "SELECT late FROM incidents WHERE event_id = %s", (message["event_id"],)
    ).fetchone()[0]
    assert late is True


def test_invalid_entries_are_acknowledged_and_skipped(redis_url, streams, committed_db) -> None:
    add(streams, events.EVENTS_STREAM, "{not json")
    add(streams, events.EVENTS_STREAM, event(schema_version=1))
    streams.xadd(events.EVENTS_STREAM, {"payload": "{}"})

    consumer = run(redis_url, Consumer.read_new)

    assert consumer.outcomes == {"invalid": 3}
    assert pending(streams, events.EVENTS_STREAM) == 0
    assert committed_db.execute("SELECT count(*) FROM incidents").fetchone()[0] == 0


def test_snapshot_stored_after_the_event_is_linked(redis_url, streams, committed_db) -> None:
    message = event(snapshot_id=None)
    snapshot_id = str(uuid.uuid4())
    add(streams, events.EVENTS_STREAM, message)
    stored = {
        "schema_version": 1,
        "msg": "snapshot_stored",
        "event_id": message["event_id"],
        "snapshot_id": snapshot_id,
        "ts": iso(datetime.now(UTC)),
    }
    add(streams, events.EVENTS_STREAM, stored)

    consumer = run(redis_url, Consumer.read_new)

    assert consumer.outcomes == {"event stored": 1, "snapshot linked": 1}
    row = committed_db.execute(
        "SELECT snapshot_id::text FROM incidents WHERE event_id = %s", (message["event_id"],)
    ).fetchone()
    assert row == (snapshot_id,)


def test_database_error_keeps_the_entry_pending(
    redis_url, streams, committed_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = event()
    add(streams, events.EVENTS_STREAM, message)

    def fail(*args) -> str:
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(consumer_module.events, "store", fail)
    consumer = run(redis_url, Consumer.read_new)
    assert consumer.outcomes == {"error": 1}
    assert pending(streams, events.EVENTS_STREAM) == 1  # not acknowledged

    monkeypatch.undo()
    consumer = run(redis_url, Consumer.process_pending)  # next start of the backend
    assert consumer.outcomes == {"event stored": 1}
    assert pending(streams, events.EVENTS_STREAM) == 0


def test_failed_entry_is_retried_without_a_restart(
    redis_url, streams, committed_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a database error the entry is retried every few seconds (review of #17)."""
    message = event()
    add(streams, events.EVENTS_STREAM, message)
    original_store = consumer_module.events.store

    def fail(*args) -> str:
        raise psycopg.OperationalError("database is down")

    async def steps(consumer: Consumer) -> None:
        consumer.retry_pending_s = 0.2
        monkeypatch.setattr(consumer_module.events, "store", fail)
        await consumer.read_new()
        assert consumer.pending_failed
        assert await consumer.retry_pending() == 0  # too early: nothing is retried yet

        monkeypatch.setattr(consumer_module.events, "store", original_store)  # database back
        await asyncio.sleep(0.25)
        assert await consumer.retry_pending() == 1
        assert not consumer.pending_failed

    consumer = run(redis_url, steps)

    assert consumer.outcomes == {"error": 1, "event stored": 1}
    assert pending(streams, events.EVENTS_STREAM) == 0
    count = committed_db.execute(
        "SELECT count(*) FROM incidents WHERE event_id = %s", (message["event_id"],)
    ).fetchone()[0]
    assert count == 1


def test_trimmed_pending_entry_is_acknowledged(redis_url, streams, committed_db) -> None:
    run(redis_url, lambda consumer: asyncio.sleep(0))
    add(streams, events.EVENTS_STREAM, event())
    streams.xreadgroup(GROUP, "backend", {events.EVENTS_STREAM: ">"})
    streams.xtrim(events.EVENTS_STREAM, maxlen=0)  # removed by MAXLEN before it was stored

    consumer = run(redis_url, Consumer.process_pending)

    assert consumer.outcomes == {"trimmed": 1}
    assert pending(streams, events.EVENTS_STREAM) == 0


def test_run_recreates_a_missing_group(redis_url, streams, committed_db) -> None:
    """If Redis loses its data, the group is created again instead of stopping the consumer."""

    async def steps(consumer: Consumer) -> None:
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.3)
        assert consumer.state == "running"
        streams.delete(*STREAMS)  # Redis restarted without its data: no group any more
        await asyncio.sleep(0.3)
        add(streams, events.EVENTS_STREAM, event())
        for _ in range(50):
            if consumer.outcomes:
                break
            await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    consumer = run(redis_url, steps)
    assert consumer.outcomes == {"event stored": 1}
    assert consumer.state == "stopped"  # cancelled when the API stops

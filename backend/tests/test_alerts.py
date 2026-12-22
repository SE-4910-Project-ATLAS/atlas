"""From an emergency-vehicle event to the I7 alert, ack and all_clear (S4PT-75; FR-17 … FR-19).

Same synthetic road network as test_zone.py: a two-way main street along lat 38.400 from
lon 27.100 to 27.130, with a camera at lon 27.1025 looking east. 0.001° of longitude is
about 87 m, so the 1 km zone of a vehicle at the camera ends near lon 27.114.

The database tests use the `db` fixture (rolled back after each test); the socket and
consumer tests use committed data, because the API and the consumer open their own
connections.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
import redis
from fastapi.testclient import TestClient
from redis.asyncio import Redis

from app import alerts, auth, events, live
from app.alerts import Alerter, alert_message, alert_text, all_clear_message, check, store_ack
from app.consumer import STREAMS, Consumer
from app.main import app
from app.roads import edges_from_overpass, store_edges
from app.zone import save_position

EXAMPLES = Path(__file__).resolve().parents[2] / "contracts" / "examples"
CAMERA = ("cam-main", 27.1025, 38.400, 90.0)  # id, lon, lat, view_bearing (east)
SECRET = "test-secret-for-the-driver-tokens-0123456789"


class FakeHub:
    """Records what would be sent to the drivers' sockets."""

    def __init__(self, connected: set[str] | None = None) -> None:
        self.open = set(connected or ())
        self.sent: list[tuple[str, dict]] = []

    def connected(self, driver_id: str) -> bool:
        return driver_id in self.open

    def send(self, driver_id: str, message: dict) -> bool:
        if driver_id not in self.open:
            return False
        self.sent.append((driver_id, message))
        return True

    def messages(self, msg: str) -> list[tuple[str, str]]:
        return [(d, m["event_id"]) for d, m in self.sent if m["msg"] == msg]


def _network() -> dict:
    main = [(1, 27.100), (2, 27.104), (3, 27.108), (4, 27.110), (5, 27.120), (6, 27.130)]
    nodes = [{"type": "node", "id": i, "lon": lon, "lat": 38.400} for i, lon in main]
    ways = [
        {"type": "way", "id": 100, "nodes": [i for i, _ in main], "tags": {"highway": "primary"}}
    ]
    return {"elements": nodes + ways}


def add_roads_and_camera(conn: psycopg.Connection, camera=CAMERA) -> None:
    store_edges(conn, edges_from_overpass(_network()))
    camera_id, lon, lat, bearing = camera
    conn.execute(
        "INSERT INTO cameras (id, name, geom, view_bearing) "
        "VALUES (%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s)",
        (camera_id, camera_id, lon, lat, bearing),
    )


def iso(moment: datetime) -> str:
    return live.utc_iso(moment)


def event(age_s: float = 0, **changes) -> dict:
    """The emergency-vehicle example at our camera, with a new event_id."""
    message = json.loads((EXAMPLES / "i2-event.emergency_vehicle.json").read_text("utf-8"))
    message.update(
        event_id=str(uuid.uuid4()),
        camera_id=CAMERA[0],
        direction=90.0,
        ts=iso(datetime.now(UTC) - timedelta(seconds=age_s)),
    )
    message.update(changes)
    return message


def stored(conn: psycopg.Connection, message: dict, received_at: datetime | None = None) -> dict:
    events.store_event(conn, message, received_at or datetime.now(UTC))
    return message


def driver(conn, name: str, lon: float, heading: float = 90.0, age_s: float = 2) -> None:
    save_position(
        conn, name, lon, 38.400, heading, 40, datetime.now(UTC) - timedelta(seconds=age_s)
    )


def delivery(conn, event_id: str, driver_id: str) -> tuple | None:
    return conn.execute(
        "SELECT delivered, acked_at, cleared_at FROM alert_deliveries "
        "WHERE event_id = %s AND driver_id = %s",
        (event_id, driver_id),
    ).fetchone()


# Alert text and I7 messages


# Tests: FR-46 rev 1
@pytest.mark.parametrize(
    ("vehicle_type", "name"),
    [
        ("ambulance", "ambulans"),
        ("police_car", "polis aracı"),
        ("fire_truck", "itfaiye aracı"),
        (None, "acil durum aracı"),
        ("tractor", "acil durum aracı"),
    ],
)
def test_alert_text_names_the_vehicle_and_never_a_side_or_lane(vehicle_type, name) -> None:
    text = alert_text(vehicle_type)

    assert text == f"Arkanızdan {name} yaklaşıyor, güvenli şekilde yol verin."
    assert not any(word in text.lower() for word in ("sağ", "sol", "şerit"))


# Tests: FR-17 rev 1
def test_alert_and_all_clear_match_the_i7_schema() -> None:
    message = event(vehicle_type=None)

    alert = check(alert_message(message))
    clear = check(all_clear_message(message["event_id"], datetime.now(UTC)))

    assert alert["params"] == {"position": "behind", "lanes": []}
    assert alert["ts"] == message["ts"] and alert["event_id"] == message["event_id"]
    assert clear["msg"] == "all_clear"


def test_a_message_that_does_not_match_the_schema_is_refused() -> None:
    alert = alert_message(event())
    alert["params"]["position"] = "left"

    with pytest.raises(ValueError, match="I7 alert"):
        check(alert)


# dispatch: event -> warning zone -> drivers


# Tests: FR-17 rev 1, FR-16 rev 1
def test_only_drivers_ahead_in_the_zone_with_a_fresh_position_are_alerted(db) -> None:
    add_roads_and_camera(db)
    driver(db, "ahead", 27.106)
    driver(db, "behind", 27.101)
    driver(db, "opposite", 27.106, heading=270)
    driver(db, "beyond-zone", 27.118)
    driver(db, "stale", 27.107, age_s=20)  # K3: older than 15 s
    hub = FakeHub({"ahead", "behind", "opposite", "beyond-zone", "stale"})
    message = stored(db, event())

    alerted = Alerter(hub=hub).dispatch(db, message)

    assert alerted == ["ahead"]
    assert hub.messages("alert") == [("ahead", message["event_id"])]
    sent = hub.sent[0][1]
    assert sent == alert_message(message)
    assert delivery(db, message["event_id"], "ahead") == (True, None, None)


# Tests: FR-16 rev 1
def test_positions_are_selected_up_to_15_s_old(db) -> None:
    add_roads_and_camera(db)
    driver(db, "ten-seconds", 27.106, age_s=10)
    driver(db, "twenty-seconds", 27.107, age_s=20)
    hub = FakeHub({"ten-seconds", "twenty-seconds"})

    assert Alerter(hub=hub).dispatch(db, stored(db, event())) == ["ten-seconds"]


def test_a_late_event_alerts_nobody(db) -> None:
    add_roads_and_camera(db)
    driver(db, "ahead", 27.106)
    hub = FakeHub({"ahead"})

    assert Alerter(hub=hub).dispatch(db, stored(db, event(age_s=15))) == []  # D1
    assert hub.sent == []


# Tests: FR-18 rev 1
def test_a_repeated_event_alerts_new_drivers_in_the_zone_but_nobody_twice(db) -> None:
    add_roads_and_camera(db)
    driver(db, "first", 27.106)
    hub = FakeHub({"first", "second"})
    alerter = Alerter(hub=hub)
    message = stored(db, event())
    alerter.dispatch(db, message)

    driver(db, "second", 27.108)  # entered the zone after the first message
    repeated = stored(db, message | {"speed": 60.0})
    assert alerter.dispatch(db, repeated) == ["second"]
    assert hub.messages("alert") == [
        ("first", message["event_id"]),
        ("second", message["event_id"]),
    ]


# Tests: FR-17 rev 1
def test_an_undelivered_alert_is_logged_and_sent_on_the_next_repeat(db, caplog) -> None:
    add_roads_and_camera(db)
    driver(db, "reconnecting", 27.106)
    hub = FakeHub()
    alerter = Alerter(hub=hub)
    message = stored(db, event())

    with caplog.at_level(logging.INFO, logger="atlas.alerts"):
        assert alerter.dispatch(db, message) == []
    assert delivery(db, message["event_id"], "reconnecting") == (False, None, None)
    assert "has no open socket" in caplog.text
    assert "38.4" not in caplog.text and "27.1" not in caplog.text  # no position (NFR-21)

    hub.open.add("reconnecting")  # the app is back
    assert alerter.dispatch(db, stored(db, message | {"speed": 50.0})) == ["reconnecting"]
    assert delivery(db, message["event_id"], "reconnecting")[0] is True
    assert alerter.dispatch(db, stored(db, message | {"speed": 55.0})) == []  # not twice
    assert hub.messages("alert") == [("reconnecting", message["event_id"])]


def test_an_undelivered_alert_is_not_sent_after_the_incident_was_cleared(db) -> None:
    add_roads_and_camera(db)
    driver(db, "offline", 27.106)
    hub = FakeHub()
    alerter = Alerter(hub=hub, idle_timeout_s=0, clearance_s=0)
    last = datetime.now(UTC)
    message = stored(db, event(), received_at=last)
    alerter.dispatch(db, message)
    alerter.clear_ended(db, now=last + timedelta(seconds=1))

    hub.open.add("offline")
    assert alerter.dispatch(db, message) == []


def test_without_a_direction_the_camera_viewing_direction_is_used(db) -> None:
    add_roads_and_camera(db)
    driver(db, "east", 27.106, heading=90)
    driver(db, "west", 27.101, heading=270)  # the road starts at 27.100
    hub = FakeHub({"east", "west"})

    assert Alerter(hub=hub).dispatch(db, stored(db, event(direction=None))) == ["east"]
    assert Alerter(hub=hub).dispatch(db, stored(db, event(direction=270.0))) == ["west"]


@pytest.mark.parametrize(
    ("changes", "logged"),
    [
        ({"type": "accident", "vehicle_type": None}, "not built yet"),
        ({"camera_id": "no-such-camera"}, "unknown camera"),
    ],
)
def test_events_that_cannot_be_alerted_are_logged_and_skipped(db, caplog, changes, logged) -> None:
    add_roads_and_camera(db)
    driver(db, "ahead", 27.106)
    hub = FakeHub({"ahead"})

    with caplog.at_level(logging.INFO, logger="atlas.alerts"):
        assert Alerter(hub=hub).dispatch(db, stored(db, event(**changes))) == []
    assert logged in caplog.text and hub.sent == []


def test_a_camera_off_the_road_network_alerts_nobody(db, caplog) -> None:
    add_roads_and_camera(db, camera=("cam-field", 27.150, 38.450, 90.0))
    hub = FakeHub({"ahead"})

    with caplog.at_level(logging.WARNING, logger="atlas.alerts"):
        assert Alerter(hub=hub).dispatch(db, stored(db, event(camera_id="cam-field"))) == []
    assert "not on the road network" in caplog.text


# ack


# Tests: FR-17 rev 1
def test_ack_is_stored_once_and_keeps_the_first_time(db) -> None:
    add_roads_and_camera(db)
    driver(db, "ahead", 27.106)
    message = stored(db, event())
    Alerter(hub=FakeHub({"ahead"})).dispatch(db, message)

    assert store_ack(db, message["event_id"], "ahead")
    first = delivery(db, message["event_id"], "ahead")[1]
    assert store_ack(db, message["event_id"], "ahead")  # repeated ack (COALESCE)
    assert delivery(db, message["event_id"], "ahead")[1] == first is not None
    assert not store_ack(db, message["event_id"], "never-alerted")


# all_clear


# Tests: FR-19 rev 1
# Also the "never too early" part of NFR-24. Its "at most 30 s after the vehicle has passed"
# is not met yet (known limit until HLF-9, see app/alerts.py), so there is no NFR-24 note.
def test_all_clear_is_sent_only_after_idle_timeout_and_clearance(db) -> None:
    add_roads_and_camera(db)
    driver(db, "online", 27.106)
    driver(db, "offline", 27.107)
    hub = FakeHub({"online"})
    alerter = Alerter(hub=hub, idle_timeout_s=60, clearance_s=180)
    last = datetime.now(UTC)
    message = stored(db, event(), received_at=last)
    alerter.dispatch(db, message)

    assert alerter.clear_ended(db, now=last + timedelta(seconds=239)) == []  # never early
    assert alerter.clear_ended(db, now=last + timedelta(seconds=240)) == [message["event_id"]]
    assert hub.messages("all_clear") == [("online", message["event_id"])]  # not to "offline"
    assert delivery(db, message["event_id"], "offline")[2] is not None
    assert alerter.clear_ended(db, now=last + timedelta(seconds=999)) == []  # only once
    check(hub.sent[-1][1])


# Tests: FR-19 rev 1
def test_an_update_of_the_incident_starts_the_waits_again(db) -> None:
    add_roads_and_camera(db)
    driver(db, "online", 27.106)
    hub = FakeHub({"online"})
    alerter = Alerter(hub=hub, idle_timeout_s=60, clearance_s=180)
    first = datetime.now(UTC)
    message = stored(db, event(), received_at=first)
    alerter.dispatch(db, message)

    stored(db, message | {"speed": 30.0}, received_at=first + timedelta(seconds=100))

    assert alerter.clear_ended(db, now=first + timedelta(seconds=300)) == []
    assert alerter.clear_ended(db, now=first + timedelta(seconds=340)) == [message["event_id"]]


def test_wait_times_come_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("ALERT_IDLE_TIMEOUT_S", "2")
    monkeypatch.setenv("ALERT_CLEARANCE_S", "3.5")
    alerter = Alerter.from_environment()
    assert (alerter.idle_timeout_s, alerter.clearance_s) == (2.0, 3.5)

    monkeypatch.setenv("ALERT_CLEARANCE_S", "soon")
    assert Alerter.from_environment().clearance_s == alerts.DEFAULT_CLEARANCE_S


# DriverHub


def test_a_closing_old_socket_does_not_remove_the_new_socket_of_the_driver() -> None:
    hub = live.DriverHub()

    async def main() -> list[dict]:
        old = hub.register("d1")
        new = hub.register("d1")  # the app reconnected
        hub.unregister("d1", old)  # the old socket's finally block runs later
        assert hub.connected("d1")
        assert hub.send("d1", {"msg": "alert"})
        await asyncio.sleep(0)
        received = [new.queue.get_nowait()]
        assert old.queue.empty()
        hub.unregister("d1", new)
        assert not hub.connected("d1") and not hub.send("d1", {"msg": "alert"})
        return received

    assert asyncio.run(main()) == [{"msg": "alert"}]


def test_a_socket_too_far_behind_refuses_the_message_and_is_closed() -> None:
    hub = live.DriverHub()

    async def main() -> None:
        connection = hub.register("slow", max_queued=2)
        assert hub.send("slow", {"n": 1}) and hub.send("slow", {"n": 2})
        assert not hub.send("slow", {"n": 3})  # refused: the row stays not delivered
        assert connection.closing and not hub.send("slow", {"n": 4})
        await asyncio.sleep(0)
        received = [await connection.get() for _ in range(3)]
        assert received == [{"n": 1}, {"n": 2}, live.CLOSE_SLOW]

    asyncio.run(main())


# /ws/driver: the alert reaches the app and its ack is stored


@pytest.fixture
def api_db(monkeypatch):
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL is not set")
    monkeypatch.setenv("JWT_SECRET", SECRET)
    auth.secret.cache_clear()
    from app.db import connect, migrate

    with connect() as conn:
        migrate(conn)
    tables = "drivers, driver_positions, alert_deliveries, incidents, road_edges, cameras"
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(f"TRUNCATE {tables}")
        yield conn
        conn.execute(f"TRUNCATE {tables}")
    auth.secret.cache_clear()


def wait_for(condition, timeout_s: float = 3.0) -> None:
    end = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def position(lon: float) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "msg": "position",
            "lat": 38.400,
            "lon": lon,
            "heading": 90.0,
            "speed_kmh": 40.0,
            "accuracy_m": 5.0,
            "ts": iso(datetime.now(UTC)),
        }  # fmt: skip
    )


# Tests: FR-17 rev 1, FR-19 rev 1
def test_alert_and_all_clear_reach_the_app_and_the_ack_is_stored(api_db) -> None:
    add_roads_and_camera(api_db)
    client = TestClient(app)  # without `with`: the event consumer does not start
    registration = client.post("/drivers").json()
    driver_id = registration["driver_id"]
    alerter = Alerter(idle_timeout_s=0, clearance_s=0)  # the real hub (live.drivers)

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_text(
            json.dumps({"schema_version": 1, "msg": "auth", "token": registration["token"]})
        )
        ws.send_text(position(27.106))
        wait_for(lambda: live.drivers.connected(driver_id))
        wait_for(lambda: api_db.execute("SELECT count(*) FROM driver_positions").fetchone()[0])
        message = stored(api_db, event())

        assert alerter.dispatch(api_db, message) == [driver_id]
        alert = json.loads(ws.receive_text())
        assert alert == alert_message(message)

        ws.send_text(json.dumps({"schema_version": 1, "msg": "ack", "event_id": alert["event_id"]}))
        wait_for(lambda: delivery(api_db, message["event_id"], driver_id)[1] is not None)

        assert alerter.clear_ended(api_db, now=datetime.now(UTC) + timedelta(seconds=1))
        clear = json.loads(ws.receive_text())
        assert clear["msg"] == "all_clear" and clear["event_id"] == message["event_id"]
    wait_for(lambda: not live.drivers.connected(driver_id))


def test_a_reconnect_keeps_the_new_socket_registered(api_db) -> None:
    client = TestClient(app)
    registration = client.post("/drivers").json()
    auth_message = json.dumps({"schema_version": 1, "msg": "auth", "token": registration["token"]})
    driver_id = registration["driver_id"]

    with client.websocket_connect("/ws/driver") as new:
        with client.websocket_connect("/ws/driver") as old:
            old.send_text(auth_message)
            wait_for(lambda: live.drivers.connected(driver_id))
            new.send_text(auth_message)  # registers after the old one
            time.sleep(0.2)
        time.sleep(0.2)  # the old socket has closed and run its finally block
        assert live.drivers.connected(driver_id)
        assert live.drivers.send(driver_id, {"msg": "test"})
        assert json.loads(new.receive_text()) == {"msg": "test"}


# The consumer alerts after storing an event and keeps running if alerting fails


def run_consumer(redis_url: str, alerter, entries: int) -> Consumer:
    async def main() -> Consumer:
        client = Redis.from_url(redis_url, decode_responses=True)
        consumer = Consumer(client, block_ms=100, alerter=alerter)
        try:
            await consumer.setup()
            handled = 0
            while handled < entries:
                handled += await consumer.read_new()
        finally:
            consumer.close()
            await client.aclose()
        return consumer

    return asyncio.run(main())


@pytest.fixture
def streams(redis_url: str):
    client = redis.Redis.from_url(redis_url, decode_responses=True)
    client.delete(*STREAMS)
    yield client
    client.delete(*STREAMS)
    client.close()


# Tests: FR-17 rev 1
def test_the_consumer_alerts_the_drivers_of_a_new_event(api_db, redis_url, streams) -> None:
    add_roads_and_camera(api_db)
    driver(api_db, "ahead", 27.106)
    hub = FakeHub({"ahead"})
    message = event()
    streams.xadd(events.EVENTS_STREAM, {"data": json.dumps(message)})

    consumer = run_consumer(redis_url, Alerter(hub=hub), entries=1)

    assert consumer.outcomes == {"event stored": 1}
    assert hub.messages("alert") == [("ahead", message["event_id"])]


# Tests: FR-18 rev 1
def test_alerts_are_sent_only_after_their_rows_are_committed(api_db) -> None:
    add_roads_and_camera(api_db)
    driver(api_db, "ahead", 27.106)
    message = stored(api_db, event())
    seen = []

    class CheckingHub(FakeHub):
        def send(self, driver_id, msg):  # another connection sees only committed rows
            seen.append(delivery(api_db, msg["event_id"], driver_id))
            return super().send(driver_id, msg)

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        assert Alerter(hub=CheckingHub({"ahead"})).dispatch(conn, message) == ["ahead"]
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

    assert seen == [(False, None, None)]
    assert delivery(api_db, message["event_id"], "ahead") == (True, None, None)


def test_a_failed_record_sends_nothing(db) -> None:
    add_roads_and_camera(db)
    driver(db, "ahead", 27.106)
    hub = FakeHub({"ahead"})

    class Broken(Alerter):
        def _record(self, conn, event):
            super()._record(conn, event)
            raise psycopg.errors.SerializationFailure("commit failed")

    message = stored(db, event())
    with pytest.raises(psycopg.errors.SerializationFailure):
        Broken(hub=hub).dispatch(db, message)
    assert hub.sent == []
    assert delivery(db, message["event_id"], "ahead") is None  # rolled back


def test_an_error_while_alerting_does_not_stop_the_consumer(
    api_db, redis_url, streams, caplog
) -> None:
    class Broken(Alerter):
        def dispatch(self, conn, event):
            raise RuntimeError("zone failed")

    first, second = event(), event()
    for message in (first, second):
        streams.xadd(events.EVENTS_STREAM, {"data": json.dumps(message)})

    with caplog.at_level(logging.ERROR, logger="atlas.consumer"):
        consumer = run_consumer(redis_url, Broken(hub=FakeHub()), entries=2)

    assert consumer.outcomes == {"event stored": 2}
    assert streams.xpending(events.EVENTS_STREAM, "backend")["pending"] == 0
    assert "alerts for event" in caplog.text
    stored_ids = {r[0] for r in api_db.execute("SELECT event_id::text FROM incidents")}
    assert stored_ids == {first["event_id"], second["event_id"]}

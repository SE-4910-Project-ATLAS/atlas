"""Driver app API (S4PT-65, I6): registration, /ws/driver and POST /location.

Needs DATABASE_URL. The tables drivers and driver_positions are emptied before and after
each test, because the API opens its own database connections.
"""

import json
import logging
import time
import uuid
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import auth, driver_api, live
from app.main import app

SECRET = "test-secret-for-the-driver-tokens-0123456789"

client = TestClient(app)  # without `with`: the lifespan (event consumer) does not start


@pytest.fixture(autouse=True)
def jwt_secret(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.delenv("DRIVER_TOKEN_TTL_DAYS", raising=False)
    auth.secret.cache_clear()
    yield
    auth.secret.cache_clear()


@pytest.fixture
def api_db():
    """An autocommit connection with empty drivers and driver_positions tables."""
    import os

    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL is not set")
    from app.db import connect, migrate

    with connect() as conn:
        migrate(conn)
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("TRUNCATE drivers, driver_positions")
        yield conn
        conn.execute("TRUNCATE drivers, driver_positions")


def register() -> dict:
    response = client.post("/drivers")
    assert response.status_code == 201
    return response.json()


# Registration


# Tests: NFR-21 rev 1
def test_register_driver_returns_id_and_token(api_db: psycopg.Connection) -> None:
    body = register()

    assert set(body) == {"driver_id", "token", "expires_at"}  # no personal data
    assert str(uuid.UUID(body["driver_id"], version=4)) == body["driver_id"]
    assert auth.verify_driver_token(body["token"])[0] == body["driver_id"]
    assert body["expires_at"].endswith("Z")
    rows = api_db.execute("SELECT driver_id::text FROM drivers").fetchall()
    assert rows == [(body["driver_id"],)]


def test_every_registration_gets_a_new_driver(api_db: psycopg.Connection) -> None:
    assert register()["driver_id"] != register()["driver_id"]


def test_driver_token_of_unknown_driver_is_refused(api_db: psycopg.Connection) -> None:
    body = register()
    api_db.execute("DELETE FROM drivers")

    assert driver_api.known_driver(body["token"]) is None


def test_known_driver_gives_back_the_driver(api_db: psycopg.Connection) -> None:
    body = register()

    assert driver_api.known_driver(body["token"])[0] == body["driver_id"]


def test_operator_token_is_not_a_known_driver(api_db: psycopg.Connection) -> None:
    token, _ = auth.issue_token("operator1")

    assert driver_api.known_driver(token) is None


# Positions

LAT, LON = 38.4231, 27.1428  # must never appear in a log line


def position(lat: float = LAT, lon: float = LON, age_s: float = 0.0, **change) -> dict:
    message = {
        "schema_version": 1,
        "msg": "position",
        "lat": lat,
        "lon": lon,
        "heading": 87.5,
        "speed_kmh": 42.0,
        "accuracy_m": 6.5,
        "ts": live.utc_iso(datetime.now(UTC) - timedelta(seconds=age_s)),
    }
    message.update(change)
    return message


def auth_message(token: str) -> dict:
    return {"schema_version": 1, "msg": "auth", "token": token}


def driving_mode_off() -> dict:
    return {"schema_version": 1, "msg": "driving_mode_off", "ts": live.utc_iso(datetime.now(UTC))}


def stored(conn: psycopg.Connection, driver_id: str) -> tuple | None:
    """(lat, lon, heading, speed_kmh, updated_at) of the driver, or None."""
    return conn.execute(
        """
        SELECT ST_Y(geom), ST_X(geom), heading, speed_kmh, updated_at
        FROM driver_positions WHERE driver_id = %s
        """,
        (driver_id,),
    ).fetchone()


def wait_for(condition, timeout_s: float = 3.0) -> None:
    """The socket sends no answer to a position, so the test waits for the database."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def assert_closed(ws, code: int) -> None:
    with pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_text()
    assert closed.value.code == code


# Tests: FR-14 rev 1
def test_position_is_stored_and_overwritten(api_db: psycopg.Connection) -> None:
    driver = register()

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(driver["token"]))
        ws.send_json(position(lat=38.40, lon=27.10))
        wait_for(lambda: stored(api_db, driver["driver_id"]) is not None)
        ws.send_json(position(lat=38.41, lon=27.11, heading=180.0, speed_kmh=None))
        wait_for(lambda: stored(api_db, driver["driver_id"])[0] == pytest.approx(38.41))

    lat, lon, heading, speed, _ = stored(api_db, driver["driver_id"])
    assert (lat, lon, heading, speed) == (pytest.approx(38.41), pytest.approx(27.11), 180.0, None)
    assert api_db.execute("SELECT count(*) FROM driver_positions").fetchone() == (1,)


def test_position_time_is_the_receive_time_of_the_server(api_db: psycopg.Connection) -> None:
    driver = register()

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(driver["token"]))
        ws.send_json(position(age_s=30))  # the phone's clock may be off
        wait_for(lambda: stored(api_db, driver["driver_id"]) is not None)

    updated_at = stored(api_db, driver["driver_id"])[4]
    assert abs((datetime.now(UTC) - updated_at).total_seconds()) < 5


def test_socket_without_auth_is_closed_with_4001(api_db, monkeypatch) -> None:
    monkeypatch.setattr(driver_api, "AUTH_TIMEOUT_S", 0.3)

    with client.websocket_connect("/ws/driver") as ws:
        assert_closed(ws, driver_api.UNAUTHORIZED)


@pytest.mark.parametrize("first", [position(), "not json", auth_message("a.b.c")])
def test_socket_with_an_invalid_first_message_is_closed_with_4001(api_db, first) -> None:
    with client.websocket_connect("/ws/driver") as ws:
        ws.send_text(first if isinstance(first, str) else json.dumps(first))
        assert_closed(ws, driver_api.UNAUTHORIZED)


def test_operator_token_cannot_open_driver_socket(api_db: psycopg.Connection) -> None:
    token, _ = auth.issue_token("operator1")

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(token))
        assert_closed(ws, driver_api.UNAUTHORIZED)


def test_token_of_a_removed_driver_cannot_open_the_socket(api_db: psycopg.Connection) -> None:
    driver = register()
    api_db.execute("DELETE FROM drivers")

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(driver["token"]))
        assert_closed(ws, driver_api.UNAUTHORIZED)


INVALID_POSITIONS = [
    json.dumps(position(heading=360)),
    json.dumps(position(lat=91)),
    json.dumps(position(driver_id="someone-else")),
    json.dumps(position(age_s=120)),  # older than 60 s
    json.dumps(position()).replace(str(LAT), "NaN"),
    json.dumps(position()).replace(str(LON), "Infinity"),
    json.dumps(auth_message("a.b.c")),  # a second auth
    "not json",
    json.dumps(position(ts="2026-02-30T00:00:00Z")),  # matches the pattern, not a date
    json.dumps(position(ts="2026-11-26T25:61:00Z")),
    "[" * 3000 + "]" * 3000,  # deeper than json.loads can go
]


# Tests: FR-14 rev 1
def test_invalid_positions_are_not_stored(api_db: psycopg.Connection) -> None:
    driver = register()

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(driver["token"]))
        for text in INVALID_POSITIONS:
            ws.send_text(text)
        ws.send_json(position(lat=38.40, lon=27.10))  # processed after all invalid ones
        wait_for(lambda: stored(api_db, driver["driver_id"]) is not None)

    lat, lon, *_ = stored(api_db, driver["driver_id"])
    assert (lat, lon) == (pytest.approx(38.40), pytest.approx(27.10))


def test_too_many_invalid_messages_close_the_socket_with_1008(api_db, monkeypatch) -> None:
    monkeypatch.setattr(driver_api, "MAX_INVALID_MESSAGES", 3)
    driver = register()

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(driver["token"]))
        for _ in range(3):
            ws.send_text("not json")
        assert_closed(ws, driver_api.POLICY_VIOLATION)


# Tests: NFR-21 rev 1
def test_driving_mode_off_deletes_the_position(api_db: psycopg.Connection) -> None:
    driver = register()

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(driver["token"]))
        ws.send_json(position())
        wait_for(lambda: stored(api_db, driver["driver_id"]) is not None)
        ws.send_json(driving_mode_off())
        assert_closed(ws, 1000)

    assert stored(api_db, driver["driver_id"]) is None


def test_socket_is_closed_with_4001_when_the_token_expires(api_db: psycopg.Connection) -> None:
    driver = register()
    almost_expired = datetime.now(UTC) - auth.driver_token_ttl() + timedelta(seconds=2)
    token, _ = auth.issue_driver_token(driver["driver_id"], now=almost_expired)

    with client.websocket_connect("/ws/driver") as ws:
        ws.send_json(auth_message(token))
        assert_closed(ws, driver_api.UNAUTHORIZED)


# POST /location: the same position message when the socket is down


def post_location(body, token: str | None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    content = body if isinstance(body, str) else json.dumps(body)
    headers["Content-Type"] = "application/json"
    return client.post("/location", content=content, headers=headers)


# Tests: FR-14 rev 1
def test_post_location_stores_position(api_db: psycopg.Connection) -> None:
    driver = register()

    response = post_location(position(lat=38.40, lon=27.10), driver["token"])

    assert response.status_code == 204
    lat, lon, *_ = stored(api_db, driver["driver_id"])
    assert (lat, lon) == (pytest.approx(38.40), pytest.approx(27.10))


def test_post_location_without_token_is_401(api_db: psycopg.Connection) -> None:
    assert post_location(position(), None).status_code == 401
    assert api_db.execute("SELECT count(*) FROM driver_positions").fetchone() == (0,)


def test_post_location_with_an_operator_token_is_401(api_db: psycopg.Connection) -> None:
    token, _ = auth.issue_token("operator1")

    assert post_location(position(), token).status_code == 401


@pytest.mark.parametrize("body", INVALID_POSITIONS[:3] + INVALID_POSITIONS[4:], ids=range(10))
def test_post_location_with_an_invalid_body_is_422(api_db, body: str) -> None:
    driver = register()

    response = post_location(body, driver["token"])

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid position"}  # the body is not echoed
    assert stored(api_db, driver["driver_id"]) is None


def test_post_location_with_an_old_position_is_ignored(api_db: psycopg.Connection) -> None:
    driver = register()

    assert post_location(position(age_s=120), driver["token"]).status_code == 204
    assert stored(api_db, driver["driver_id"]) is None


# Tests: NFR-21 rev 1
def test_coordinates_never_appear_in_logs(api_db, caplog: pytest.LogCaptureFixture) -> None:
    driver = register()

    with caplog.at_level(logging.DEBUG):
        with client.websocket_connect("/ws/driver") as ws:
            ws.send_json(auth_message(driver["token"]))
            ws.send_json(position(lat=91, lon=LON))  # invalid
            ws.send_json(position())  # valid
            wait_for(lambda: stored(api_db, driver["driver_id"]) is not None)
            ws.send_json(driving_mode_off())
            assert_closed(ws, 1000)
        invalid = post_location(position(heading=360), driver["token"])
        post_location(position(), driver["token"])

    assert caplog.records  # something was logged at all
    for text in (caplog.text, invalid.text):
        assert str(LAT) not in text
        assert str(LON) not in text


def test_a_database_error_closes_the_socket_cleanly(api_db, monkeypatch, caplog) -> None:
    driver = register()

    def broken(*args, **kwargs):
        raise psycopg.OperationalError("database is down")

    monkeypatch.setattr(driver_api.zone, "save_position", broken)

    with caplog.at_level(logging.DEBUG):
        with client.websocket_connect("/ws/driver") as ws:
            ws.send_json(auth_message(driver["token"]))
            ws.send_json(position())
            assert_closed(ws, driver_api.INTERNAL_ERROR)

    assert str(LAT) not in caplog.text
    assert str(LON) not in caplog.text

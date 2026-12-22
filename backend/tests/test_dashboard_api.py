"""Login, cameras and /ws/operator of the dashboard API (S4PT-66, Definition of Done).

Needs DATABASE_URL. The tables operators, cameras, camera_status and incidents are emptied
before and after each test, because the API opens its own database connections.
"""

import json
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from starlette.websockets import WebSocketDisconnect

from app import auth, dashboard_api, live, operators
from app.main import app

SCHEMAS = Path(__file__).resolve().parents[2] / "contracts" / "schemas"
SECRET = "test-secret-for-the-dashboard-login-0123456789"
PASSWORD = "a-long-test-password"

client = TestClient(app)  # without `with`: the lifespan (event consumer) does not start


def i9_validator() -> Draft202012Validator:
    schemas = [json.loads(p.read_text("utf-8")) for p in SCHEMAS.glob("*.schema.json")]
    registry = Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in schemas)
    i9 = json.loads((SCHEMAS / "i9-dashboard-messages.schema.json").read_text("utf-8"))
    return Draft202012Validator(i9, registry=registry)


@pytest.fixture(autouse=True)
def jwt_secret(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.delenv("JWT_TTL_S", raising=False)
    auth.secret.cache_clear()
    yield
    auth.secret.cache_clear()


@pytest.fixture
def api_db():
    """An autocommit connection with an operator `operator1` and two cameras."""
    import os

    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL is not set")
    from app.db import connect, migrate

    with connect() as conn:
        migrate(conn)
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("TRUNCATE operators, cameras, camera_status, alert_deliveries, incidents")
        operators.create(conn, "operator1", PASSWORD)
        conn.execute(
            """
            INSERT INTO cameras (id, name, geom, view_bearing) VALUES
              ('izum-001', 'Göztepe', ST_SetSRID(ST_MakePoint(27.0950, 38.3990), 4326), 90),
              ('izum-002', 'Mithatpaşa', ST_SetSRID(ST_MakePoint(27.1050, 38.4010), 4326), 270)
            """
        )
        yield conn
        conn.execute("TRUNCATE operators, cameras, camera_status, alert_deliveries, incidents")


def set_status(conn: psycopg.Connection, camera_id: str, status: str, ts: datetime) -> None:
    conn.execute(
        "INSERT INTO camera_status (camera_id, status, ts, received_at) VALUES (%s, %s, %s, %s)",
        (camera_id, status, ts, ts),
    )


def login(username: str = "operator1", password: str = PASSWORD):
    return client.post("/login", json={"username": username, "password": password})


def token() -> str:
    response = login()
    assert response.status_code == 200
    return response.json()["token"]


def auth_message(value: str) -> dict:
    return {"schema_version": 1, "msg": "auth", "token": value}


def test_timestamps_are_written_in_milliseconds() -> None:
    """Three fractional digits: the format JavaScript's Date.parse reads in every browser."""
    moment = datetime(2026, 12, 6, 13, 0, 5, 123456, tzinfo=timezone(timedelta(hours=3)))

    assert live.utc_iso(moment) == "2026-12-06T10:00:05.123Z"
    assert i9_validator().is_valid(
        live.camera_status_message("izum-001", "online", live.utc_iso(moment))
    )


# Login


# Tests: FR-34 rev 1
def test_login_gives_a_token_for_the_operator(api_db) -> None:
    response = login("Operator1")  # usernames are not case-sensitive

    assert response.status_code == 200
    body = response.json()
    username, expires = auth.verify_token(body["token"])
    assert username == "operator1"
    assert body["expires_at"] == live.utc_iso(expires)


# Tests: FR-34 rev 1
@pytest.mark.parametrize(
    ("username", "password"), [("operator1", "a-wrong-password"), ("nobody", PASSWORD)]
)
def test_wrong_login_is_refused_without_telling_why(api_db, username, password) -> None:
    response = login(username, password)

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid username or password"}
    assert "token" not in response.text


def test_login_rejects_an_empty_or_huge_body(api_db) -> None:
    assert client.post("/login", json={"username": "", "password": ""}).status_code == 422
    huge = {"username": "operator1", "password": "x" * 1000}
    assert client.post("/login", json=huge).status_code == 422


# Cameras


# Tests: FR-34 rev 1, NFR-22 rev 1
@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer not-a-token"}, {"Authorization": "Basic b3A6cHc="}],
)
def test_cameras_need_a_valid_token(api_db, headers) -> None:
    response = client.get("/cameras", headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_a_removed_operator_loses_access(api_db) -> None:
    value = token()
    operators.remove(api_db, "operator1")

    response = client.get("/cameras", headers={"Authorization": f"Bearer {value}"})

    assert response.status_code == 401


# Tests: FR-35 rev 1
def test_cameras_come_with_position_and_latest_status(api_db) -> None:
    ts = datetime(2026, 12, 6, 10, 0, 0, tzinfo=UTC)
    set_status(api_db, "izum-002", "offline", ts)

    response = client.get("/cameras", headers={"Authorization": f"Bearer {token()}"})

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": "izum-001",
            "name": "Göztepe",
            "lat": pytest.approx(38.399),
            "lon": pytest.approx(27.095),
            "view_bearing": 90.0,
            "status": None,  # not reported yet
            "status_ts": None,
        },
        {
            "id": "izum-002",
            "name": "Mithatpaşa",
            "lat": pytest.approx(38.401),
            "lon": pytest.approx(27.105),
            "view_bearing": 270.0,
            "status": "offline",
            "status_ts": "2026-12-06T10:00:00.000Z",
        },
    ]


# Tests: FR-35 rev 1
def test_a_camera_with_an_unknown_viewing_direction_has_a_null_bearing(api_db) -> None:
    """S4PT-79: cameras that never delivered a picture have no viewing direction."""
    api_db.execute(
        "INSERT INTO cameras (id, name, geom, delivers_frames) "
        "VALUES ('izum-k16', 'Bahçelerarası Köprü', "
        "ST_SetSRID(ST_MakePoint(27.0515, 38.3956), 4326), false)"
    )

    response = client.get("/cameras", headers={"Authorization": f"Bearer {token()}"})

    assert response.status_code == 200
    by_id = {camera["id"]: camera for camera in response.json()}
    assert by_id["izum-k16"]["view_bearing"] is None
    assert by_id["izum-001"]["view_bearing"] == 90.0


# WebSocket


def assert_closed_unauthorized(ws) -> None:
    with pytest.raises(WebSocketDisconnect) as closed:
        ws.receive_text()
    assert closed.value.code == dashboard_api.UNAUTHORIZED


# Tests: FR-34 rev 1, NFR-22 rev 1
def test_socket_without_auth_is_closed_with_4001(api_db, monkeypatch) -> None:
    """Definition of Done: no valid token within the time limit (5 s; 0.3 s here) -> 4001."""
    monkeypatch.setattr(dashboard_api, "AUTH_TIMEOUT_S", 0.3)

    with client.websocket_connect("/ws/operator") as ws:
        started = time.monotonic()
        assert_closed_unauthorized(ws)
        assert time.monotonic() - started >= 0.25


# Tests: FR-34 rev 1, NFR-22 rev 1
@pytest.mark.parametrize(
    "first",
    [
        "not json",
        json.dumps({"msg": "auth", "token": "a.b.c"}),  # no schema_version
        json.dumps(auth_message("a.b.c")),  # well-formed but not signed by us
        json.dumps({"schema_version": 1, "msg": "camera_status"}),  # not an auth message
    ],
)
def test_socket_with_an_invalid_first_message_is_closed_with_4001(api_db, first) -> None:
    with client.websocket_connect("/ws/operator") as ws:
        ws.send_text(first)
        assert_closed_unauthorized(ws)


def test_socket_of_a_removed_operator_is_closed_with_4001(api_db) -> None:
    value = token()
    operators.remove(api_db, "operator1")

    with client.websocket_connect("/ws/operator") as ws:
        ws.send_json(auth_message(value))
        assert_closed_unauthorized(ws)


# Tests: FR-35 rev 1
def test_socket_sends_the_current_status_and_then_live_changes(api_db) -> None:
    """Definition of Done: a change of camera status reaches the dashboard without reload."""
    validator = i9_validator()
    set_status(api_db, "izum-001", "online", datetime(2026, 12, 6, 10, 0, 0, tzinfo=UTC))

    with client.websocket_connect("/ws/operator") as ws:
        ws.send_json(auth_message(token()))

        current = ws.receive_json()
        assert current == live.camera_status_message(
            "izum-001", "online", "2026-12-06T10:00:00.000Z"
        )
        assert validator.is_valid(current)

        # As the event consumer does after storing a newer status (from another thread).
        change = live.camera_status_message("izum-001", "offline", "2026-12-06T10:00:05.000Z")
        threading.Thread(target=live.hub.publish, args=(change,)).start()

        assert ws.receive_json() == change


EXAMPLES = SCHEMAS.parent / "examples"


def example_event(**changes) -> dict:
    message = json.loads((EXAMPLES / "i2-event.emergency_vehicle.json").read_text("utf-8"))
    return message | changes


def add_incident(conn: psycopg.Connection, message: dict) -> None:
    """Store an incident as the event consumer does; an event this old is stored late (D1)."""
    from app import events

    events.store_event(conn, message, received_at=datetime.now(UTC))


# Tests: FR-36 rev 1
def test_alert_card_messages_match_the_contract() -> None:
    """S4PT-77: the alert_card and snapshot_ready the backend builds are valid I9 messages."""
    validator = i9_validator()
    stalled = example_event(type="stalled_vehicle", vehicle_type=None, lanes=[2])
    for message in (
        live.alert_card_message(example_event(), late=False),
        live.alert_card_message(example_event(snapshot_id=None), late=True),
        live.alert_card_message(stalled, late=False, snapshot_id=None),
        live.snapshot_ready_message(
            json.loads((EXAMPLES / "i2-event.snapshot_stored.json").read_text("utf-8"))
        ),
    ):
        assert validator.is_valid(message), message


# Tests: FR-36 rev 1
def test_socket_sends_the_alert_cards_of_the_last_24_hours(api_db) -> None:
    """S4PT-77: after a page load or a reconnect the recent cards are shown again."""
    now = datetime.now(UTC)
    old = example_event(event_id=str(uuid.uuid4()), ts=live.utc_iso(now - timedelta(hours=25)))
    first = example_event(
        event_id=str(uuid.uuid4()), ts=live.utc_iso(now - timedelta(hours=2)), snapshot_id=None
    )
    second = example_event(event_id=str(uuid.uuid4()), ts=live.utc_iso(now - timedelta(minutes=5)))
    for message in (old, second, first):
        add_incident(api_db, message)
    snapshot_id = str(uuid.uuid4())  # stored later: only in the snapshot_id column
    api_db.execute(
        "UPDATE incidents SET snapshot_id = %s WHERE event_id = %s",
        (snapshot_id, first["event_id"]),
    )

    with client.websocket_connect("/ws/operator") as ws:
        ws.send_json(auth_message(token()))
        cards = [ws.receive_json(), ws.receive_json()]

    assert cards == [
        live.alert_card_message(first, late=True, snapshot_id=snapshot_id),
        live.alert_card_message(second, late=True),
    ]


def test_socket_is_closed_with_4001_when_the_token_expires(api_db, monkeypatch) -> None:
    monkeypatch.setenv("JWT_TTL_S", "2")
    set_status(api_db, "izum-001", "online", datetime.now(UTC))

    with client.websocket_connect("/ws/operator") as ws:
        ws.send_json(auth_message(token()))
        ws.receive_json()  # the current status
        assert_closed_unauthorized(ws)


def test_the_subscription_ends_with_the_socket(api_db) -> None:
    set_status(api_db, "izum-001", "online", datetime.now(UTC) - timedelta(seconds=1))
    before = live.hub.count()

    with client.websocket_connect("/ws/operator") as ws:
        ws.send_json(auth_message(token()))
        ws.receive_json()
        assert live.hub.count() == before + 1

    deadline = time.monotonic() + 2
    while live.hub.count() != before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert live.hub.count() == before

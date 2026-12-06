"""Driver app API (S4PT-65, I6): registration, /ws/driver and POST /location.

Needs DATABASE_URL. The tables drivers and driver_positions are emptied before and after
each test, because the API opens its own database connections.
"""

import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import auth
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
    from app import driver_api

    body = register()
    api_db.execute("DELETE FROM drivers")

    assert driver_api.known_driver(body["token"]) is None


def test_known_driver_gives_back_the_driver(api_db: psycopg.Connection) -> None:
    from app import driver_api

    body = register()

    assert driver_api.known_driver(body["token"])[0] == body["driver_id"]


def test_operator_token_is_not_a_known_driver(api_db: psycopg.Connection) -> None:
    from app import driver_api

    token, _ = auth.issue_token("operator1")

    assert driver_api.known_driver(token) is None

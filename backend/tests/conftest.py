import os

import pytest


@pytest.fixture
def db():
    """A connection to the test database, with everything a test writes rolled back.

    Needs DATABASE_URL (CI starts a PostGIS service; locally `docker compose up db`).
    """
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL is not set")
    from app.db import connect, migrate

    with connect() as conn:
        migrate(conn)
        conn.commit()
        conn.execute("SELECT 1")  # open a transaction, so the test's writes become savepoints
        conn.execute(
            "TRUNCATE road_edges, cameras, driver_positions, alert_deliveries, incidents, "
            "camera_status"
        )
        yield conn
        conn.rollback()


@pytest.fixture
def committed_db():
    """An autocommit connection, with the S4PT-62 tables emptied before and after the test.

    For tests in which other connections (the event consumer) commit their writes.
    """
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL is not set")
    import psycopg

    from app.db import connect, migrate

    with connect() as conn:
        migrate(conn)
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("TRUNCATE alert_deliveries, incidents, camera_status")
        yield conn
        conn.execute("TRUNCATE alert_deliveries, incidents, camera_status")


@pytest.fixture
def redis_url():
    """The test Redis (CI starts a Redis service; locally `docker compose up redis`)."""
    url = os.environ.get("REDIS_URL")
    if not url:
        pytest.skip("REDIS_URL is not set")
    return url

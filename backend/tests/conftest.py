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
        conn.execute("TRUNCATE road_edges, cameras, driver_positions")
        yield conn
        conn.rollback()

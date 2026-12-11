"""Database connection and schema migrations.

    python -m app.db    applies the migrations in app/migrations that are not applied yet

Migrations are plain SQL files named `NNN_<what>.sql`, applied once each in name order
and recorded in `schema_migrations`. A change to the schema is a new file, never an edit
of an applied one.
"""

import os
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def connect(dsn: str | None = None) -> psycopg.Connection:
    """Open a connection to DATABASE_URL (or `dsn`)."""
    dsn = dsn or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg.connect(dsn)


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply the migrations that are not applied yet; return their names."""
    with conn.transaction():
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        # One backend at a time, so two starting containers do not apply a file twice.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('schema_migrations'))")
        done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
        applied = []
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
            applied.append(path.name)
    return applied


if __name__ == "__main__":
    with connect() as connection:
        names = migrate(connection)
    print("Applied: " + ", ".join(names) if names else "Database schema is up to date")

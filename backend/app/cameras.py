"""Load camera positions and viewing directions into the database (S4PT-63).

    python -m app.cameras cameras.toml

The file lists the cameras of the vision service camera list by the same `id`, with
their position and the compass direction they look in. It holds no stream addresses
(those stay in the vision service's `cameras.local.toml`), so it can be committed:

    [[camera]]
    id = "izum-002"
    name = "Mithatpaşa Endüstri Meslek Lisesi"
    lat = 38.0
    lon = 27.0
    view_bearing = 90   # degrees clockwise from north
"""

import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import psycopg


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    lat: float
    lon: float
    view_bearing: float


def read_cameras(path: Path) -> list[Camera]:
    entries = tomllib.loads(path.read_text(encoding="utf-8")).get("camera", [])
    cameras = []
    for entry in entries:
        camera = Camera(
            str(entry["id"]),
            str(entry["name"]),
            float(entry["lat"]),
            float(entry["lon"]),
            float(entry["view_bearing"]),
        )
        if not (-90 <= camera.lat <= 90 and -180 <= camera.lon <= 180):
            raise ValueError(f"camera {camera.id}: lat/lon out of range")
        if not 0 <= camera.view_bearing < 360:
            raise ValueError(f"camera {camera.id}: view_bearing must be in [0, 360)")
        cameras.append(camera)
    if len({c.id for c in cameras}) != len(cameras):
        raise ValueError("a camera id is used twice")
    return cameras


def store_cameras(conn: psycopg.Connection, cameras: list[Camera]) -> None:
    """Insert or update the cameras; cameras not in the list are left as they are."""
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO cameras (id, name, geom, view_bearing)
            VALUES (%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s)
            ON CONFLICT (id) DO UPDATE SET name = excluded.name, geom = excluded.geom,
                view_bearing = excluded.view_bearing
            """,
            [(c.id, c.name, c.lon, c.lat, c.view_bearing) for c in cameras],
        )


if __name__ == "__main__":
    from app.db import connect, migrate

    if len(sys.argv) != 2:
        sys.exit("usage: python -m app.cameras <cameras.toml>")
    loaded = read_cameras(Path(sys.argv[1]))
    with connect() as connection:
        migrate(connection)
        store_cameras(connection, loaded)
    print(f"Stored {len(loaded)} cameras")

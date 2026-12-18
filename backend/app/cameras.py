"""Load camera positions and viewing directions into the database (S4PT-63, S4PT-79).

    python -m app.cameras                the cameras of the pilot corridors
    python -m app.cameras cameras.toml   another file
    python -m app.cameras --replace      also remove the cameras that are not in the file

The pilot cameras are in `app/data/pilot_cameras.toml`.

The file lists the cameras of the vision service camera list by the same `id`, with
their position and the compass direction they look in. It holds no stream addresses
(those stay in the vision service's `cameras.local.toml`), so it can be committed:

    [[camera]]
    id = "izum-k54"
    name = "KONAK PİER"
    lat = 38.42231
    lon = 27.13118
    view_bearing = 45          # degrees clockwise from north; left out when not known
    delivers_frames = true     # frames in the S4PT-73 measurements; left out when not measured

A camera that delivered no frames stays in the table with `delivers_frames = false`.
Cameras that are not in the file are left as they are, unless `--replace` is given (for
example to remove the test cameras izum-001 to izum-003 of S4PT-63).
"""

import argparse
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
    view_bearing: float | None = None  # not known when the camera never delivered a picture
    delivers_frames: bool | None = None  # None: not measured


# The cameras of the pilot corridors I1 + I5 and I8 (S4PT-79).
PILOT_CAMERAS = Path(__file__).parent / "data" / "pilot_cameras.toml"


def read_cameras(path: Path) -> list[Camera]:
    entries = tomllib.loads(path.read_text(encoding="utf-8")).get("camera", [])
    cameras = []
    for entry in entries:
        bearing = entry.get("view_bearing")
        frames = entry.get("delivers_frames")
        camera = Camera(
            str(entry["id"]),
            str(entry["name"]),
            float(entry["lat"]),
            float(entry["lon"]),
            None if bearing is None else float(bearing),
            None if frames is None else bool(frames),
        )
        if not (-90 <= camera.lat <= 90 and -180 <= camera.lon <= 180):
            raise ValueError(f"camera {camera.id}: lat/lon out of range")
        if camera.view_bearing is not None and not 0 <= camera.view_bearing < 360:
            raise ValueError(f"camera {camera.id}: view_bearing must be in [0, 360)")
        if frames is not None and not isinstance(frames, bool):
            raise ValueError(f"camera {camera.id}: delivers_frames must be true or false")
        cameras.append(camera)
    if len({c.id for c in cameras}) != len(cameras):
        raise ValueError("a camera id is used twice")
    return cameras


def store_cameras(conn: psycopg.Connection, cameras: list[Camera], replace: bool = False) -> int:
    """Insert or update the cameras and return how many other cameras were removed.

    Cameras that are not in the list are left as they are, unless `replace` is true: then
    they are removed (their stored camera status stays; it is only shown for known cameras).
    """
    if replace and not cameras:
        raise ValueError("--replace with an empty camera list would remove every camera")
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO cameras (id, name, geom, view_bearing, delivers_frames)
            VALUES (%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s, %s)
            ON CONFLICT (id) DO UPDATE SET name = excluded.name, geom = excluded.geom,
                view_bearing = excluded.view_bearing, delivers_frames = excluded.delivers_frames
            """,
            [(c.id, c.name, c.lon, c.lat, c.view_bearing, c.delivers_frames) for c in cameras],
        )
        if not replace:
            return 0
        cur.execute("DELETE FROM cameras WHERE id <> ALL(%s)", ([c.id for c in cameras],))
        return cur.rowcount


def main() -> None:
    parser = argparse.ArgumentParser(description="Store the cameras of a TOML file.")
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=PILOT_CAMERAS,
        help="camera file (default: the pilot corridors, app/data/pilot_cameras.toml)",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="also remove the cameras that are not in the file (the S4PT-63 test cameras)",
    )
    args = parser.parse_args()

    from app.db import connect, migrate

    loaded = read_cameras(args.file)
    with connect() as connection:
        migrate(connection)
        removed = store_cameras(connection, loaded, args.replace)
    without_frames = sum(1 for c in loaded if c.delivers_frames is False)
    message = f"Stored {len(loaded)} cameras ({without_frames} marked as delivering no frames)"
    if args.replace:
        message += f"; removed {removed} other cameras"
    print(message)


if __name__ == "__main__":
    main()

"""Simulated drivers for testing the driver selection without phones (S4PT-63).

    python -m app.simulate --lat 38.41 --lon 27.12 --heading 90 --drivers 2000

Places `--drivers` simulated drivers on the roads around an example emergency-vehicle
event: about half drive with the road and half against it, and 10 % have a position
older than 15 s (MAX_AGE_S). Then it builds the warning zone, selects the drivers and
reports the selection time (budget 0.2 s, NFR-09). Simulated drivers have ids starting with `sim-`
and are replaced on every run; `--clear` only removes them.
"""

import argparse
import random
import statistics
import time
from datetime import UTC, datetime, timedelta

import psycopg

from app.zone import (
    DEFAULT_LENGTH_M,
    MAIN_ROADS_B_PLUS,
    MAX_AGE_S,
    SIDE_ROAD_M,
    RoadGraph,
    build_zone,
    select_drivers,
)

PREFIX = "sim-"


def place_drivers(
    conn: psycopg.Connection, lon: float, lat: float, count: int, radius_m: float, seed: int
) -> None:
    """Replace the simulated drivers with `count` new ones within `radius_m` of the event."""
    rng = random.Random(seed)
    now = datetime.now(UTC)
    with conn.transaction():
        conn.execute("DELETE FROM driver_positions WHERE driver_id LIKE %s", (PREFIX + "%",))
        edges = conn.execute(
            """
            SELECT id FROM road_edges
            WHERE ST_DWithin(geom::geography,
                             ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography, %s)
            """,
            (lon, lat, radius_m),
        ).fetchall()
        if not edges:
            raise SystemExit("No roads near the event; import the road network first")
        rows = []
        for i in range(count):
            against = rng.random() < 0.5  # drives against the edge: the opposite direction
            age = MAX_AGE_S + 5 if rng.random() < 0.1 else rng.uniform(0, MAX_AGE_S - 5)
            rows.append(
                (
                    f"{PREFIX}{i:05d}",
                    rng.choice(edges)[0],
                    rng.random(),
                    180 if against else 0,
                    rng.uniform(-10, 10),
                    now - timedelta(seconds=age),
                )
            )
        with conn.cursor() as cur:
            # Position at a random point of the edge, heading along (or against) the edge.
            cur.executemany(
                """
                INSERT INTO driver_positions (driver_id, geom, heading, speed_kmh, updated_at)
                SELECT %s, ST_LineInterpolatePoint(geom, f), mod((degrees(ST_Azimuth(
                    ST_LineInterpolatePoint(geom, greatest(f - 0.001, 0))::geography,
                    ST_LineInterpolatePoint(geom, least(f + 0.001, 1))::geography))
                    + %s + %s + 360)::numeric, 360), 40, %s
                FROM road_edges, (SELECT %s::float8 AS f) p WHERE id = %s
                """,
                [(d, turn, noise, at, f, edge) for d, edge, f, turn, noise, at in rows],
            )
    # Fresh statistics, as autovacuum keeps them for the live table; without them the
    # planner may skip the spatial index right after a bulk insert.
    conn.execute("ANALYZE driver_positions")
    conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test the driver selection with simulated drivers."
    )
    parser.add_argument("--lat", type=float, required=True, help="emergency vehicle position")
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--heading", type=float, required=True, help="degrees from north")
    parser.add_argument("--zone", type=float, default=DEFAULT_LENGTH_M, help="zone length (m)")
    parser.add_argument(
        "--main-roads",
        nargs="?",
        const=",".join(MAIN_ROADS_B_PLUS),
        default="",
        help="zone option B+: OSM road classes followed after the first junction, comma "
        "separated; alone: primary, secondary, tertiary and higher (default: option A)",
    )
    parser.add_argument(
        "--side-road", type=float, default=SIDE_ROAD_M, help="B+: metres of side roads (m)"
    )
    parser.add_argument("--drivers", type=int, default=2000)
    parser.add_argument("--radius", type=float, default=2000, help="metres around the event")
    parser.add_argument("--runs", type=int, default=20, help="selections to time")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--clear", action="store_true", help="only remove simulated drivers")
    args = parser.parse_args()

    from app.db import connect, migrate

    with connect() as conn:
        migrate(conn)
        if args.clear:
            conn.execute("DELETE FROM driver_positions WHERE driver_id LIKE %s", (PREFIX + "%",))
            conn.commit()
            return
        place_drivers(conn, args.lon, args.lat, args.drivers, args.radius, args.seed)
        graph = RoadGraph.load(conn)
        main_roads = tuple(c for c in args.main_roads.split(",") if c)
        times, selected, parts = [], [], []
        for _ in range(args.runs):
            started = time.perf_counter()
            parts = build_zone(
                conn, graph, args.lon, args.lat, args.heading, args.zone,
                main_roads, args.side_road,
            )  # fmt: skip
            selected = select_drivers(conn, parts)
            times.append((time.perf_counter() - started) * 1000)
        too_old = len(select_drivers(conn, parts, max_age_s=10 * MAX_AGE_S)) - len(selected)
    if not parts:
        raise SystemExit("The event position is not on a road in its heading; no zone built")
    print(f"Zone: {len(parts)} edge parts, {len(selected)} of {args.drivers} drivers selected")
    print(f"Left out: {too_old} drivers in the zone with a position older than {MAX_AGE_S:g} s")
    print(
        f"Zone + selection time over {args.runs} runs: median {statistics.median(times):.1f} ms, "
        f"max {max(times):.1f} ms (budget 200 ms, NFR-09)"
    )


if __name__ == "__main__":
    main()

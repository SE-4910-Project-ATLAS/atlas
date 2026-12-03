"""Warning zone ahead of an emergency vehicle and driver selection (FR-14, FR-15, FR-16).

The zone is the stretch of road network the vehicle can reach within `length_m` metres
(about 1 km, FR-15), walked forward from its position along directed edges: every branch
at a junction is followed, a U-turn onto the opposite lane is not. A driver is selected
when their latest position (not older than 30 s, D2) lies on the zone and their heading
matches the direction of the edge they are on, so drivers behind the vehicle or in the
opposite lane are not selected (FR-16).
"""

import heapq
from dataclasses import dataclass
from datetime import datetime

import psycopg

DEFAULT_LENGTH_M = 1000.0  # FR-15: about 1 km by default
MAX_AGE_S = 30.0  # D2: positions older than this are not selected
MATCH_DISTANCE_M = 25.0  # how far from the road centre line a position may be (GPS error)
MAX_HEADING_DIFF = 60.0  # degrees between a heading and the road direction

# Direction of an edge at the fraction `f` of its length, in degrees clockwise from north.
_BEARING_AT = """
    degrees(ST_Azimuth(
        ST_LineInterpolatePoint(e.geom, greatest({f} - 0.001, 0))::geography,
        ST_LineInterpolatePoint(e.geom, least({f} + 0.001, 1))::geography))
"""
_HEADING_MATCHES = "abs(mod(({h} - ({b}) + 540)::numeric, 360) - 180) <= {max_diff}"
_VEHICLE_ON_EDGE = _HEADING_MATCHES.format(
    h="%(heading)s", b=_BEARING_AT.format(f="loc.f"), max_diff=MAX_HEADING_DIFF
)
_DRIVER_ON_EDGE = _HEADING_MATCHES.format(
    h="d.heading", b=_BEARING_AT.format(f="loc.f"), max_diff=MAX_HEADING_DIFF
)


@dataclass(frozen=True)
class ZonePart:
    """The part of one directed edge from fraction `start` to `end` of its length."""

    edge_id: int
    start: float
    end: float


@dataclass(frozen=True)
class _Edge:
    id: int
    way: int
    source: int
    target: int
    length_m: float


class RoadGraph:
    """The directed road edges, loaded once, for walking the zone in memory."""

    def __init__(self, edges: list[_Edge]) -> None:
        self.edges = {e.id: e for e in edges}
        self.outgoing: dict[int, list[_Edge]] = {}
        for e in edges:
            self.outgoing.setdefault(e.source, []).append(e)

    @classmethod
    def load(cls, conn: psycopg.Connection) -> RoadGraph:
        rows = conn.execute("SELECT id, osm_way_id, source, target, length_m FROM road_edges")
        return cls([_Edge(*row) for row in rows])

    def walk(self, edge_id: int, fraction: float, length_m: float) -> list[ZonePart]:
        """The zone: `length_m` metres of road ahead of `fraction` of edge `edge_id`."""
        first = self.edges[edge_id]
        ahead = first.length_m * (1 - fraction)
        end = min(1.0, fraction + length_m / first.length_m)
        parts = {first.id: ZonePart(first.id, fraction, end)}
        # Shortest distance along the road to each junction, with the edge it was reached by.
        queue = [(ahead, first.target, first.id)] if ahead < length_m else []
        best: dict[int, float] = {}
        while queue:
            dist, node, via = heapq.heappop(queue)
            if best.get(node, length_m) <= dist:
                continue
            best[node] = dist
            came = self.edges[via]
            for e in self.outgoing.get(node, []):
                if e.way == came.way and e.target == came.source:
                    continue  # a U-turn onto the opposite lane of the same street
                end = min(1.0, (length_m - dist) / e.length_m)
                if e.id not in parts or parts[e.id].end < end:
                    parts[e.id] = ZonePart(e.id, 0.0, end)
                if dist + e.length_m < length_m:
                    heapq.heappush(queue, (dist + e.length_m, e.target, e.id))
        return list(parts.values())


def locate(
    conn: psycopg.Connection, lon: float, lat: float, heading: float
) -> tuple[int, float] | None:
    """The edge (and fraction along it) the vehicle is on, in its direction of travel."""
    row = conn.execute(
        f"""
        SELECT e.id, loc.f
        FROM (SELECT ST_SetSRID(ST_MakePoint(%(lon)s, %(lat)s), 4326) AS geom) p
        JOIN road_edges e ON e.geom && ST_Expand(p.geom, 0.001)
        CROSS JOIN LATERAL (SELECT ST_LineLocatePoint(e.geom, p.geom) AS f) loc
        WHERE ST_DWithin(e.geom::geography, p.geom::geography, %(dist)s)
          AND {_VEHICLE_ON_EDGE}
        ORDER BY ST_Distance(e.geom::geography, p.geom::geography)
        LIMIT 1
        """,
        {"lon": lon, "lat": lat, "heading": heading, "dist": MATCH_DISTANCE_M},
    ).fetchone()
    return (row[0], row[1]) if row else None


def build_zone(
    conn: psycopg.Connection,
    graph: RoadGraph,
    lon: float,
    lat: float,
    heading: float,
    length_m: float = DEFAULT_LENGTH_M,
) -> list[ZonePart]:
    """The warning zone ahead of a vehicle at (lon, lat) driving with `heading` (FR-15)."""
    start = locate(conn, lon, lat, heading)
    return graph.walk(*start, length_m) if start else []


def select_drivers(
    conn: psycopg.Connection,
    zone: list[ZonePart],
    now: datetime | None = None,
    max_age_s: float = MAX_AGE_S,
) -> list[str]:
    """Drivers in the zone who travel in its direction, with a recent position (FR-16)."""
    if not zone:
        return []
    rows = conn.execute(
        f"""
        WITH zone(edge_id, f0, f1) AS (
            SELECT * FROM unnest(%(ids)s::bigint[], %(f0)s::float8[], %(f1)s::float8[])
        )
        SELECT DISTINCT d.driver_id
        FROM zone z
        JOIN road_edges e ON e.id = z.edge_id
        -- Start from the zone's few edges and find nearby drivers through the spatial
        -- index; 0.0003° is at least 26 m, more than MATCH_DISTANCE_M.
        JOIN driver_positions d ON d.geom && ST_Expand(e.geom, 0.0003)
        CROSS JOIN LATERAL (SELECT ST_LineLocatePoint(e.geom, d.geom) AS f) loc
        WHERE d.updated_at > coalesce(%(now)s::timestamptz, now())
                             - make_interval(secs => %(max_age)s)
          AND ST_DWithin(e.geom::geography, d.geom::geography, %(dist)s)
          AND loc.f BETWEEN z.f0 AND z.f1
          AND {_DRIVER_ON_EDGE}
        ORDER BY d.driver_id
        """,
        {
            "ids": [p.edge_id for p in zone],
            "f0": [p.start for p in zone],
            "f1": [p.end for p in zone],
            "now": now,
            "max_age": max_age_s,
            "dist": MATCH_DISTANCE_M,
        },
    )
    return [row[0] for row in rows]


def save_position(
    conn: psycopg.Connection,
    driver_id: str,
    lon: float,
    lat: float,
    heading: float,
    speed_kmh: float | None,
    at: datetime,
) -> None:
    """Store a driver's position, overwriting the previous one (FR-14: no history)."""
    conn.execute(
        """
        INSERT INTO driver_positions (driver_id, geom, heading, speed_kmh, updated_at)
        VALUES (%s, ST_SetSRID(ST_MakePoint(%s, %s), 4326), %s, %s, %s)
        ON CONFLICT (driver_id) DO UPDATE SET geom = excluded.geom, heading = excluded.heading,
            speed_kmh = excluded.speed_kmh, updated_at = excluded.updated_at
        """,
        (driver_id, lon, lat, heading % 360, speed_kmh, at),
    )

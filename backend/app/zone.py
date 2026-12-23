"""Warning zone ahead of an emergency vehicle and driver selection (FR-14, FR-15, FR-16).

The zone is the stretch of road network the vehicle can reach within `length_m` metres
(about 1 km, FR-15), walked forward from its position along directed edges: every branch
at a junction is followed, a U-turn is not (also not across a divided road). A driver is selected
when their latest position (not older than 15 s, D2 with K3) lies on the zone and their heading
matches the direction of the edge they are on, so drivers behind the vehicle or in the
opposite lane are not selected (FR-16).

Option B+ of the Warning Zone Width decision (S4PT-87) is a setting, `main_roads`: after the
first junction the zone only follows roads of these OSM classes and the road the vehicle is
on, plus the last `side_m` metres of the side roads that lead into a junction of the zone.
An empty `main_roads` is option A, the default until the A vs B+ measurements are in.
"""

# The SUMO simulation (S4PT-88) walks the zone with RoadGraph on Python 3.12, without
# psycopg: so annotations stay strings and psycopg is only imported for type checking.
from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime

    import psycopg

DEFAULT_LENGTH_M = 1000.0  # FR-15: about 1 km by default
MAX_AGE_S = 15.0  # D2, K3 (S4PT-75): positions older than this are not selected
MATCH_DISTANCE_M = 25.0  # how far from the road centre line a position may be (GPS error)
MAX_HEADING_DIFF = 60.0  # degrees between a heading and the road direction
MAX_TURN_DEG = 135.0  # a sharper turn at a junction is a U-turn and is not part of the zone
SHORT_EDGE_M = 50.0  # shorter edges (e.g. between two carriageways) keep the direction
DEFAULT_MAIN_ROADS: tuple[str, ...] = ()  # option A: every road is followed
# Option B+: primary, secondary, tertiary and higher, with their link roads.
MAIN_ROADS_B_PLUS = tuple(
    f"{c}{link}"
    for c in ("motorway", "trunk", "primary", "secondary", "tertiary")
    for link in ("", "_link")
)
SIDE_ROAD_M = 100.0  # B+: how much of a side road leading into the zone is in it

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
    source: int
    target: int
    length_m: float
    start_bearing: float | None  # direction where the edge starts, degrees from north
    end_bearing: float | None  # direction where it ends
    start: tuple[float, float]  # (lon, lat) where it starts
    end: tuple[float, float]  # (lon, lat) where it ends
    osm_way_id: int = 0
    highway: str = ""  # OSM road class


def _turn(a: float | None, b: float | None) -> float:
    """Angle between two directions in degrees (0 to 180); 0 when one is unknown."""
    return 0.0 if a is None or b is None else abs((b - a + 540) % 360 - 180)


def _ahead(origin: tuple[float, float], heading: float, point: tuple[float, float]) -> float:
    """How far `point` lies in front of `origin` along `heading` (negative: behind).

    In degrees of latitude, which is enough to compare points a few kilometres apart.
    """
    dx = (point[0] - origin[0]) * math.cos(math.radians(origin[1]))
    dy = point[1] - origin[1]
    h = math.radians(heading)
    return dx * math.sin(h) + dy * math.cos(h)


class RoadGraph:
    """The directed road edges, loaded once, for walking the zone in memory."""

    def __init__(self, edges: list[_Edge]) -> None:
        self.edges = {e.id: e for e in edges}
        self.outgoing: dict[int, list[_Edge]] = {}
        self.incoming: dict[int, list[_Edge]] = {}
        for e in edges:
            self.outgoing.setdefault(e.source, []).append(e)
            self.incoming.setdefault(e.target, []).append(e)

    @classmethod
    def load(cls, conn: psycopg.Connection) -> RoadGraph:
        rows = conn.execute(
            """
            SELECT id, source, target, length_m,
                degrees(ST_Azimuth(ST_StartPoint(geom)::geography, ST_PointN(geom, 2)::geography)),
                degrees(ST_Azimuth(ST_PointN(geom, ST_NPoints(geom) - 1)::geography,
                                   ST_EndPoint(geom)::geography)),
                ST_X(ST_StartPoint(geom)), ST_Y(ST_StartPoint(geom)),
                ST_X(ST_EndPoint(geom)), ST_Y(ST_EndPoint(geom)), osm_way_id, highway
            FROM road_edges
            """
        )
        return cls([_Edge(*r[:6], (r[6], r[7]), (r[8], r[9]), r[10], r[11]) for r in rows])

    # Implements: FR-15 rev 2, FR-16 rev 1
    def walk(
        self,
        edge_id: int,
        fraction: float,
        length_m: float,
        origin: tuple[float, float] | None = None,
        heading: float | None = None,
        main_roads: tuple[str, ...] = DEFAULT_MAIN_ROADS,
        side_m: float = SIDE_ROAD_M,
    ) -> list[ZonePart]:
        """The zone: `length_m` metres of road ahead of `fraction` of edge `edge_id`.

        At a junction every road is followed except a turn sharper than MAX_TURN_DEG
        from the direction of travel: a U-turn. The direction of travel only changes on
        edges of at least SHORT_EDGE_M, so turning back over a divided road (onto the short
        connector between the carriageways, then onto the opposite carriageway, two turns
        of about 90°) counts as one U-turn and is not followed either.

        With the vehicle's `origin` (lon, lat) and `heading`, the zone stays in front of
        the line through the vehicle at right angles to its heading: an edge that crosses
        the line is cut there and not followed further. So the zone cannot go round a block
        and come back behind the vehicle (FR-16: drivers behind it are not warned).

        With `main_roads` (option B+), only edges of these road classes or of the vehicle's
        own OSM way are followed, and the last `side_m` metres of the other roads that lead
        into a junction of the zone are added.
        """
        first = self.edges[edge_id]

        def followed(e: _Edge) -> bool:
            # shortcut: "the road the vehicle is on" is its OSM way; a street split into
            # several ways drops out at the split; match on the `name` tag if that matters.
            return not main_roads or e.highway in main_roads or e.osm_way_id == first.osm_way_id

        ahead = first.length_m * (1 - fraction)
        end = min(1.0, fraction + length_m / first.length_m)
        parts = {first.id: ZonePart(first.id, fraction, end)}
        # (distance at the end of the edge, edge, direction of travel), shortest first.
        queue = [(ahead, first.id, first.end_bearing)] if ahead < length_m else []
        done: set[int] = set()
        while queue:
            dist, via, travel = heapq.heappop(queue)
            if via in done:
                continue
            done.add(via)
            for e in self.outgoing.get(self.edges[via].target, []):
                if not followed(e) or _turn(travel, e.start_bearing) > MAX_TURN_DEG:
                    continue
                end = min(1.0, (length_m - dist) / e.length_m)
                crosses = False
                if origin is not None and heading is not None:
                    s0 = _ahead(origin, heading, e.start)
                    s1 = _ahead(origin, heading, e.end)
                    if s0 <= 0:
                        continue  # the edge starts behind the vehicle
                    if s1 < 0:  # it leads behind: keep the part in front (straight-line estimate)
                        crosses, end = True, min(end, s0 / (s0 - s1))
                if e.id not in parts or parts[e.id].end < end:
                    parts[e.id] = ZonePart(e.id, 0.0, end)
                if dist + e.length_m < length_m and not crosses:
                    direction = e.end_bearing if e.length_m >= SHORT_EDGE_M else travel
                    heapq.heappush(queue, (dist + e.length_m, e.id, direction))
        if main_roads:
            junctions = {self.edges[p.edge_id].target for p in parts.values() if p.end >= 1.0}
            self._add_side_roads(parts, junctions, side_m, followed)
        return list(parts.values())

    def _add_side_roads(
        self,
        parts: dict[int, ZonePart],
        junctions: set[int],
        side_m: float,
        followed: Callable[[_Edge], bool],
    ) -> None:
        """Add the last `side_m` metres of the side roads that lead into `junctions` (B+)."""
        # (node, metres still to add before it, node we came from), walking against traffic.
        stack: list[tuple[int, float, int | None]] = [(n, side_m, None) for n in junctions]
        best: dict[int, float] = {}
        while stack:
            node, left, came_from = stack.pop()
            if best.get(node, 0.0) >= left:
                continue
            best[node] = left
            for e in self.incoming.get(node, []):
                if followed(e) or e.source == came_from:  # a main road, or a U-turn
                    continue
                start = max(0.0, 1 - left / e.length_m)
                if e.id in parts:
                    start = min(start, parts[e.id].start)
                parts[e.id] = ZonePart(e.id, start, 1.0)
                if e.length_m < left:
                    stack.append((e.source, left - e.length_m, node))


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


# Implements: FR-15 rev 2
def build_zone(
    conn: psycopg.Connection,
    graph: RoadGraph,
    lon: float,
    lat: float,
    heading: float,
    length_m: float = DEFAULT_LENGTH_M,
    main_roads: tuple[str, ...] = DEFAULT_MAIN_ROADS,
    side_m: float = SIDE_ROAD_M,
) -> list[ZonePart]:
    """The warning zone ahead of a vehicle at (lon, lat) driving with `heading` (FR-15).

    `main_roads` empty: option A; MAIN_ROADS_B_PLUS: option B+ (see `RoadGraph.walk`).
    """
    start = locate(conn, lon, lat, heading)
    if not start:
        return []
    return graph.walk(
        *start, length_m, origin=(lon, lat), heading=heading, main_roads=main_roads, side_m=side_m
    )


# Implements: FR-16 rev 1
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


# Implements: FR-14 rev 1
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


# Implements: NFR-21 rev 1
def delete_position(conn: psycopg.Connection, driver_id: str) -> None:
    """Forget a driver's position when Driving Mode ends (S4PT-65)."""
    conn.execute("DELETE FROM driver_positions WHERE driver_id = %s", (driver_id,))

"""Import the road network of the pilot area from OpenStreetMap (S4PT-63, FR-15).

    python -m app.roads                      the pilot corridors I1 + I5 and I8 (İzmir)
    python -m app.roads --bbox S,W,N,E       another area

The bounding box is south,west,north,east in degrees. The roads are downloaded from the
Overpass API, split into edges at every junction and stored in `road_edges`, one edge per
direction of travel. An import replaces the roads stored before.
"""

import argparse
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import psycopg

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Pilot area (S4PT-79): the corridors I1 + I5 (DEÜ Hospital, Balçova → Mustafa Kemal Sahil
# Blv → Konak → Tepecik EAH) and the backup I8 (Alsancak Gar → Gazi Blv → Konak) of the Pilot
# Routes decision, one box around both; south,west,north,east. About 1 km to spare in the
# north and east, 2 km or more in the west and south, where I1 starts at the DEÜ Hospital
# (Balçova / İnciraltı), so that the first streets of the route are inside.
# The first pilot area (S4PT-63) was Konak alone, "38.395,27.070,38.425,27.145".
PILOT_BBOX = "38.370,27.000,38.450,27.170"

# Roads that cars drive on. Service roads, tracks and paths are left out.
DRIVABLE = (
    "motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link"
    "|tertiary|tertiary_link|unclassified|residential|living_street"
)

EARTH_RADIUS_M = 6_371_008.8


@dataclass(frozen=True)
class Edge:
    osm_way_id: int
    source: int
    target: int
    coords: tuple[tuple[float, float], ...]  # (lon, lat) from source to target
    length_m: float
    highway: str = ""  # OSM road class, e.g. primary or residential


def overpass_query(south: float, west: float, north: float, east: float) -> str:
    return (
        f'[out:json][timeout:180];way["highway"~"^({DRIVABLE})$"]'
        f"({south},{west},{north},{east});(._;>;);out body;"
    )


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance between two (lon, lat) points."""
    lon1, lat1, lon2, lat2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


def _directions(tags: dict[str, str]) -> tuple[bool, bool]:
    """(forward, backward): the directions in which cars may drive along the way."""
    oneway = tags.get("oneway", "")
    if oneway in ("yes", "true", "1"):
        return True, False
    if oneway == "-1":
        return False, True
    if oneway == "no":
        return True, True
    implied = tags.get("junction") in ("roundabout", "circular") or tags.get("highway") in (
        "motorway",
        "motorway_link",
    )
    return True, not implied


# Implements: FR-15 rev 2
def edges_from_overpass(data: dict) -> list[Edge]:
    """Split the ways of an Overpass answer into directed edges between junctions."""
    nodes = {el["id"]: (el["lon"], el["lat"]) for el in data["elements"] if el["type"] == "node"}
    ways = [el for el in data["elements"] if el["type"] == "way"]
    uses: dict[int, int] = {}
    for way in ways:
        for node_id in way["nodes"]:
            uses[node_id] = uses.get(node_id, 0) + 1

    edges: list[Edge] = []
    for way in ways:
        refs = [n for n in way["nodes"] if n in nodes]
        tags = way.get("tags", {})
        forward, backward = _directions(tags)
        highway = tags.get("highway", "")
        start = 0
        for i in range(1, len(refs)):
            # A way is cut where another way meets it (a junction) and at its end.
            if i < len(refs) - 1 and uses[refs[i]] < 2:
                continue
            part = refs[start : i + 1]
            start = i
            coords = tuple(nodes[n] for n in part)
            length = sum(distance_m(a, b) for a, b in zip(coords, coords[1:], strict=False))
            if length <= 0:
                continue
            if forward:
                edges.append(Edge(way["id"], part[0], part[-1], coords, length, highway))
            if backward:
                edges.append(Edge(way["id"], part[-1], part[0], coords[::-1], length, highway))
    return edges


def store_edges(conn: psycopg.Connection, edges: list[Edge]) -> None:
    """Replace the stored road network with `edges`."""
    with conn.transaction():
        conn.execute("TRUNCATE road_edges RESTART IDENTITY")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO road_edges (osm_way_id, source, target, length_m, highway, geom) "
                "VALUES (%s, %s, %s, %s, %s, ST_GeomFromText(%s, 4326))",
                [
                    (
                        e.osm_way_id,
                        e.source,
                        e.target,
                        e.length_m,
                        e.highway,
                        "LINESTRING(" + ",".join(f"{x} {y}" for x, y in e.coords) + ")",
                    )
                    for e in edges
                ],
            )


def download(
    bbox: tuple[float, float, float, float], url: str = OVERPASS_URL, attempts: int = 5
) -> dict:
    """Download the roads; a busy server (429, 502-504) is asked again after a pause."""
    body = urllib.parse.urlencode({"data": overpass_query(*bbox)}).encode()
    # overpass-api.de refuses requests without an application User-Agent (HTTP 406).
    headers = {"User-Agent": "atlas-road-import/1.0"}
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=200) as response:  # noqa: S310
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 502, 503, 504) or attempt == attempts:
                raise
            print(f"Overpass server busy (HTTP {error.code}), retrying in {30 * attempt} s")
            time.sleep(30 * attempt)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the pilot-area roads from OSM.")
    parser.add_argument(
        "--bbox", default=PILOT_BBOX, help="south,west,north,east in degrees (default: pilot area)"
    )
    parser.add_argument(
        "--overpass-url", default=OVERPASS_URL, help="another Overpass server if this one is busy"
    )
    args = parser.parse_args()
    bbox = tuple(float(v) for v in args.bbox.split(","))
    if len(bbox) != 4 or not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        parser.error("--bbox must be south,west,north,east with south < north, west < east")

    from app.db import connect, migrate

    edges = edges_from_overpass(download(bbox, args.overpass_url))
    with connect() as conn:
        migrate(conn)
        store_edges(conn, edges)
    print(f"Stored {len(edges)} directed road edges")


if __name__ == "__main__":
    main()

"""Driver selection on a small synthetic road network (S4PT-63 DoD; FR-14, FR-15, FR-16).

Main street: two-way, west-east along lat 38.400 from lon 27.100 to 27.130.
0.001° of longitude is about 87 m here, so the default 1 km zone of a vehicle at
lon 27.1025 driving east ends near lon 27.114.

    27.104 one-way south (into main)    27.108 one-way north (out of main)
                 |                                  ^
    main  ----A--+--------x-------------------------+-----C------------ east
          27.100         vehicle (27.1025)                27.110 two-way cross street
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.cameras import read_cameras, store_cameras
from app.roads import edges_from_overpass, store_edges
from app.zone import MAIN_ROADS_B_PLUS, RoadGraph, build_zone, save_position, select_drivers

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
VEHICLE = (27.1025, 38.400, 90.0)  # lon, lat, heading east


def _network() -> dict:
    main = [(1, 27.100), (2, 27.104), (3, 27.108), (4, 27.110), (5, 27.120), (6, 27.130)]
    nodes = [{"type": "node", "id": i, "lon": lon, "lat": 38.400} for i, lon in main]
    nodes += [
        {"type": "node", "id": 10, "lon": 27.104, "lat": 38.403},
        {"type": "node", "id": 11, "lon": 27.108, "lat": 38.403},
        {"type": "node", "id": 12, "lon": 27.110, "lat": 38.405},
        {"type": "node", "id": 13, "lon": 27.110, "lat": 38.395},
    ]
    ways = [
        {"id": 100, "nodes": [i for i, _ in main], "tags": {"highway": "primary"}},
        {"id": 101, "nodes": [10, 2], "tags": {"highway": "residential", "oneway": "yes"}},
        {"id": 102, "nodes": [3, 11], "tags": {"highway": "residential", "oneway": "yes"}},
        {"id": 103, "nodes": [12, 4, 13], "tags": {"highway": "residential"}},
    ]
    return {"elements": nodes + [{"type": "way", **w} for w in ways]}


@pytest.fixture
def roads(db):
    store_edges(db, edges_from_overpass(_network()))
    return RoadGraph.load(db)


def driver(db, name: str, lon: float, lat: float, heading: float, age_s: float = 5) -> None:
    save_position(db, name, lon, lat, heading, 40, NOW - timedelta(seconds=age_s))


def selected(db, roads, length_m: float = 1000) -> list[str]:
    return select_drivers(db, build_zone(db, roads, *VEHICLE, length_m=length_m), now=NOW)


# Tests: FR-16 rev 1
def test_only_drivers_ahead_in_the_same_direction_with_a_fresh_position_are_selected(
    db, roads
) -> None:
    driver(db, "ahead", 27.106, 38.400, 90)
    driver(db, "ahead-gps-offset", 27.107, 38.40012, 85)  # 13 m off the centre line
    driver(db, "behind", 27.101, 38.400, 90)
    driver(db, "opposite", 27.106, 38.400, 270)
    driver(db, "stale", 27.107, 38.400, 90, age_s=31)
    driver(db, "beyond-zone", 27.118, 38.400, 90)
    driver(db, "cross-street-away", 27.110, 38.402, 0)  # turned left at the junction
    driver(db, "cross-street-toward", 27.110, 38.402, 180)  # heading for the junction
    driver(db, "one-way-out", 27.108, 38.4015, 0)  # the vehicle may turn into it
    driver(db, "one-way-in", 27.104, 38.4015, 180)  # the vehicle cannot drive up it

    assert selected(db, roads) == [
        "ahead", "ahead-gps-offset", "cross-street-away", "one-way-out",
    ]  # fmt: skip


# Tests: FR-15 rev 1, FR-16 rev 1
def test_zone_does_not_turn_back_over_a_divided_road(db) -> None:
    # Two one-way carriageways 22 m apart (eastbound north, westbound south), crossed by a
    # two-way street at lon 27.110. Without the turn rule the zone runs east, turns into the
    # short connector between the carriageways and back west on the other carriageway.
    n = {
        1: (27.100, 38.4000), 2: (27.110, 38.4000), 3: (27.120, 38.4000),
        4: (27.120, 38.3998), 5: (27.110, 38.3998), 6: (27.100, 38.3998),
        7: (27.110, 38.4030), 8: (27.110, 38.3970),
    }  # fmt: skip
    _store(db, n, [([1, 2, 3], "yes"), ([4, 5, 6], "yes"), ([7, 2, 5, 8], "no")])
    driver(db, "ahead", 27.113, 38.4000, 90)
    driver(db, "turned-right", 27.110, 38.3985, 180)
    driver(db, "turned-left", 27.110, 38.4015, 0)
    driver(db, "other-carriageway-behind", 27.108, 38.3998, 270)
    driver(db, "other-carriageway-ahead", 27.114, 38.3998, 270)

    zone = build_zone(db, RoadGraph.load(db), 27.106, 38.4000, 90)

    assert select_drivers(db, zone, now=NOW) == ["ahead", "turned-left", "turned-right"]


# Tests: FR-15 rev 1, FR-16 rev 1
def test_zone_does_not_go_round_a_block_and_come_back_behind_the_vehicle(db) -> None:
    # Two parallel two-way streets 222 m apart, joined at lon 27.104 and 27.108. A vehicle
    # driving east at 27.105 could turn left at 27.108, left again on the north street and
    # drive back west, past the point where it started, all within 1 km.
    n = {
        1: (27.100, 38.400), 2: (27.104, 38.400), 3: (27.108, 38.400), 4: (27.112, 38.400),
        5: (27.100, 38.402), 6: (27.104, 38.402), 7: (27.108, 38.402), 8: (27.112, 38.402),
    }  # fmt: skip
    _store(db, n, [([1, 2, 3, 4], "no"), ([5, 6, 7, 8], "no"), ([2, 6], "no"), ([3, 7], "no")])
    driver(db, "north-street-ahead-going-west", 27.107, 38.402, 270)
    driver(db, "north-street-behind-going-west", 27.103, 38.402, 270)
    driver(db, "north-connector-behind-going-south", 27.104, 38.401, 180)

    zone = build_zone(db, RoadGraph.load(db), 27.105, 38.400, 90)

    assert select_drivers(db, zone, now=NOW) == ["north-street-ahead-going-west"]


def _store(db, nodes: dict[int, tuple[float, float]], ways: list[tuple[list[int], str]]) -> None:
    """Store a small network: `ways` are (node ids, oneway tag), all primary roads."""
    elements = [{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in nodes.items()]
    elements += [
        {"type": "way", "id": 300 + k, "nodes": ns, "tags": {"highway": "primary", "oneway": ow}}
        for k, (ns, ow) in enumerate(ways)
    ]
    store_edges(db, edges_from_overpass({"elements": elements}))


def _side_street_drivers(db) -> None:
    driver(db, "ahead", 27.106, 38.400, 90)
    driver(db, "one-way-in-near", 27.104, 38.4005, 180)  # 55 m before the main road
    driver(db, "one-way-in-deep", 27.104, 38.4015, 180)  # 166 m before it
    driver(db, "cross-street-toward-near", 27.110, 38.4007, 180)  # 78 m, from the north
    driver(db, "cross-street-from-south-near", 27.110, 38.3993, 0)  # 78 m, from the south
    driver(db, "cross-street-toward-deep", 27.110, 38.402, 180)  # 222 m
    driver(db, "cross-street-away", 27.110, 38.402, 0)  # turned off the main road
    driver(db, "one-way-out", 27.108, 38.4015, 0)


# Tests: FR-15 rev 1, FR-16 rev 1
def test_b_plus_warns_the_last_part_of_side_streets_leading_into_the_zone(db, roads) -> None:
    _side_street_drivers(db)

    zone = build_zone(db, roads, *VEHICLE, main_roads=MAIN_ROADS_B_PLUS)

    assert select_drivers(db, zone, now=NOW) == [
        "ahead", "cross-street-from-south-near", "cross-street-toward-near", "one-way-in-near",
    ]  # fmt: skip


# Tests: FR-15 rev 1
def test_an_empty_list_of_road_classes_is_the_zone_of_option_a(db, roads) -> None:
    _side_street_drivers(db)

    zone = build_zone(db, roads, *VEHICLE, main_roads=())

    assert select_drivers(db, zone, now=NOW) == ["ahead", "cross-street-away", "one-way-out"]


# Tests: FR-15 rev 1
def test_b_plus_follows_the_road_the_vehicle_is_on_whatever_its_class(db, roads) -> None:
    driver(db, "same-street-past-the-main-road", 27.110, 38.398, 180)
    driver(db, "main-road-east", 27.112, 38.400, 90)

    zone = build_zone(db, roads, 27.110, 38.403, 180, main_roads=MAIN_ROADS_B_PLUS)

    assert select_drivers(db, zone, now=NOW) == ["main-road-east", "same-street-past-the-main-road"]


# Tests: FR-15 rev 1
def test_zone_length_is_configurable(db, roads) -> None:
    driver(db, "ahead-305m", 27.106, 38.400, 90)

    assert selected(db, roads, length_m=250) == []
    assert selected(db, roads, length_m=400) == ["ahead-305m"]


# Tests: FR-15 rev 1
def test_zone_follows_the_vehicle_heading(db, roads) -> None:
    driver(db, "west-ahead", 27.1005, 38.400, 270)
    driver(db, "east-ahead", 27.106, 38.400, 90)

    zone = build_zone(db, roads, 27.1025, 38.400, 270)

    assert select_drivers(db, zone, now=NOW) == ["west-ahead"]


# Tests: FR-15 rev 1
def test_no_zone_when_the_vehicle_is_not_on_a_road(db, roads) -> None:
    assert build_zone(db, roads, 27.105, 38.410, 90) == []


# Tests: FR-14 rev 1
def test_only_the_latest_position_of_a_driver_is_stored(db) -> None:
    driver(db, "d1", 27.101, 38.400, 90, age_s=20)
    driver(db, "d1", 27.102, 38.400, 95, age_s=1)

    rows = db.execute(
        "SELECT driver_id, ST_X(geom), heading FROM driver_positions WHERE driver_id = 'd1'"
    ).fetchall()

    assert rows == [("d1", 27.102, 95.0)]


def test_cameras_are_stored_with_position_and_viewing_direction(db, tmp_path: Path) -> None:
    file = tmp_path / "cameras.toml"
    file.write_text(
        '[[camera]]\nid = "izum-002"\nname = "Test"\nlat = 38.4\nlon = 27.1\nview_bearing = 90\n',
        encoding="utf-8",
    )

    store_cameras(db, read_cameras(file))

    row = db.execute("SELECT id, ST_X(geom), ST_Y(geom), view_bearing FROM cameras").fetchone()
    assert row == ("izum-002", 27.1, 38.4, 90.0)


def test_a_camera_with_an_invalid_viewing_direction_is_rejected(tmp_path: Path) -> None:
    file = tmp_path / "cameras.toml"
    file.write_text(
        '[[camera]]\nid = "c"\nname = "c"\nlat = 38.4\nlon = 27.1\nview_bearing = 360\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="view_bearing"):
        read_cameras(file)

from app.roads import distance_m, edges_from_overpass


def node(i: int, lon: float, lat: float) -> dict:
    return {"type": "node", "id": i, "lon": lon, "lat": lat}


def way(i: int, nodes: list[int], **tags: str) -> dict:
    return {"type": "way", "id": i, "nodes": nodes, "tags": {"highway": "residential", **tags}}


def test_ways_are_split_at_junctions_into_edges_for_both_directions() -> None:
    data = {
        "elements": [
            node(1, 27.100, 38.4),
            node(2, 27.101, 38.4),  # only on way 10: not a junction
            node(3, 27.102, 38.4),  # shared with way 11: a junction
            node(4, 27.103, 38.4),
            node(5, 27.102, 38.401),
            way(10, [1, 2, 3, 4]),
            way(11, [5, 3]),
        ]
    }

    edges = {(e.osm_way_id, e.source, e.target) for e in edges_from_overpass(data)}

    assert edges == {
        (10, 1, 3), (10, 3, 1), (10, 3, 4), (10, 4, 3), (11, 5, 3), (11, 3, 5),
    }  # fmt: skip


def test_one_way_streets_have_one_edge_in_their_direction() -> None:
    data = {
        "elements": [
            node(1, 27.100, 38.4),
            node(2, 27.101, 38.4),
            way(10, [1, 2], oneway="yes"),
            way(11, [1, 2], oneway="-1"),
            way(12, [1, 2], junction="roundabout"),
            way(13, [1, 2], highway="motorway"),
            way(14, [1, 2], highway="motorway", oneway="no"),
        ]
    }

    edges = {(e.osm_way_id, e.source, e.target) for e in edges_from_overpass(data)}

    assert edges == {(10, 1, 2), (11, 2, 1), (12, 1, 2), (13, 1, 2), (14, 1, 2), (14, 2, 1)}


def test_edges_keep_the_road_class_of_their_way() -> None:
    data = {"elements": [node(1, 27.100, 38.4), node(2, 27.101, 38.4), way(10, [1, 2])]}

    assert {e.highway for e in edges_from_overpass(data)} == {"residential"}


def test_edge_geometry_follows_the_direction_and_length_is_in_metres() -> None:
    data = {"elements": [node(1, 27.100, 38.4), node(2, 27.110, 38.4), way(10, [1, 2])]}

    forward, backward = edges_from_overpass(data)

    assert forward.coords == ((27.100, 38.4), (27.110, 38.4))
    assert backward.coords == forward.coords[::-1]
    assert 870 < forward.length_m < 875  # 0.01° of longitude at 38.4° N is about 872 m
    assert abs(distance_m((27.1, 38.4), (27.1, 38.41)) - 1112) < 2  # 0.01° of latitude

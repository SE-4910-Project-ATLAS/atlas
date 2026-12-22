"""ATLAS alert in SUMO (S4PT-71): one run of the Göztepe scenario with a share of ATLAS users.

A simplified model of the ATLAS chain: when the ambulance passes a virtual camera, the alert
reaches ATLAS users after the NFR-09 latency; users inside the warning zone are warned. The
zone is walked with the backend's own code (`backend/app/zone.py`, FR-15) on the SUMO road
network, from the camera ahead of the ambulance, with zone option A or B+ (S4PT-88). A
warned car forms the rescue lane like SUMO's bluelight device does, but from 300 m instead
of 25 m. All other cars keep the default SUMO behaviour. The assumptions are listed in
README.md.

Usage: python simulation/atlas_alert.py <share 0..1> <seed> [--b-plus] [--gui]
(run_all.py runs all)
With --gui the run is shown in sumo-gui: normal cars yellow, ATLAS users blue, warned
ATLAS cars orange, warned cars forming the rescue lane red.
"""

import functools
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

import sumolib
import traci

HERE = Path(__file__).resolve().parent
SCENARIO = HERE / "goztepe"
OUTPUT = HERE / "output"

sys.path.insert(0, str(HERE.parent / "backend"))
from app.zone import DEFAULT_LENGTH_M, MAIN_ROADS_B_PLUS, RoadGraph, _Edge  # noqa: E402

ZONES = {"A": (), "B+": MAIN_ROADS_B_PLUS}  # road classes followed after the first junction

AMBULANCE = "ambulance_0"
ATLAS_TYPE = "atlas_user"
CAMERAS = 4  # evenly spaced stand-ins for İZUM cameras K19-K22 (positions unknown)
ALERT_DELAY = 2.0  # s, NFR-09: confirmed frame -> alert
REACTION_DIST = 300.0  # m, warned drivers; SUMO's default for everyone else is 25 m
# Strategic (follow the route) and sublane changes only, so a warned car does not move into
# the rescue lane but can still reach its next edge.
RESCUE_LANE_CHANGE_MODE = 0b011000000001
WARNED_COLOR = (255, 140, 0)  # orange; colours only change the sumo-gui view
RESCUE_COLOR = (255, 0, 0)  # red

TYPES = """<additional>
    <!-- Replaces the default type, so every normal car is drawn from it with sumo's seed. -->
    <vTypeDistribution id="DEFAULT_VEHTYPE">
        <vType id="normal_car" vClass="passenger" probability="{normal}"/>
        <vType id="{atlas}" vClass="passenger" probability="{share}" color="0,120,255"/>
    </vTypeDistribution>
</additional>
"""


def write_inputs(share: float) -> tuple[Path, Path]:
    """Write the type distribution for this share and the random trips without own type."""
    OUTPUT.mkdir(exist_ok=True)
    types = OUTPUT / f"types_{share * 100:.0f}.add.xml"
    types.write_text(TYPES.format(normal=1 - share, atlas=ATLAS_TYPE, share=share))
    # The S4PT-55 random trips use their own type "passenger"; drop it so they use the
    # distribution like the boulevard flow does.
    text = (SCENARIO / "goztepe.rou.xml").read_text(encoding="utf-8")
    text = text.replace('    <vType id="passenger" vClass="passenger"/>\n', "")
    text = text.replace(' type="passenger"', "")
    assert 'type="passenger"' not in text and 'id="passenger"' not in text, "route file changed"
    routes = OUTPUT / "goztepe.cars.rou.xml"
    routes.write_text(text, encoding="utf-8")
    return types, routes


def route_offsets() -> tuple[dict[str, float], list[float]]:
    """Distance from the ambulance's departure to the start of each edge of its route."""
    route = traci.vehicle.getRoute(AMBULANCE)
    start = traci.vehicle.getLanePosition(AMBULANCE)
    offsets = {route[0]: 0.0}
    for edge in route[1:]:
        offsets[edge] = start + traci.vehicle.getDrivingDistance(AMBULANCE, edge, 0.0)
    values = list(offsets.values())
    assert all(a < b for a, b in zip(values, values[1:], strict=False)), offsets
    length = offsets[route[-1]] + traci.lane.getLength(f"{route[-1]}_0")
    cameras = [length * k / (CAMERAS + 1) for k in range(1, CAMERAS + 1)]
    return offsets, cameras


def route_pos(veh: str, offsets: dict[str, float]) -> float | None:
    """Position of a vehicle along the ambulance's route, None if it is not on that route."""
    edge = traci.vehicle.getRoadID(veh)
    if edge not in offsets:
        return None
    return offsets[edge] + traci.vehicle.getLanePosition(veh)


def _lonlat(p: tuple[float, float]) -> tuple[float, float]:
    """SUMO x, y (m) as (lon, lat) near the equator, where both are metres / 111.32 km.

    The zone walk only compares positions in front of and behind the vehicle, so this keeps
    its geometry without pyproj for the network's real coordinates.
    """
    return p[0] / 111_320, p[1] / 111_320


def _bearing(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Direction from a to b in degrees clockwise from north (SUMO's y points north)."""
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360


@functools.cache
def network() -> tuple[sumolib.net.Net, RoadGraph]:
    """The SUMO network, and its car roads as the backend's road graph."""
    net = sumolib.net.readNet(str(SCENARIO / "goztepe.net.xml"))
    edges = []
    for e in net.getEdges(withInternal=False):
        if not e.allows("passenger"):
            continue
        shape = e.getShape()
        edges.append(
            _Edge(
                e.getID(),
                e.getFromNode().getID(),
                e.getToNode().getID(),
                e.getLength(),
                _bearing(shape[0], shape[1]),
                _bearing(shape[-2], shape[-1]),
                _lonlat(shape[0]),
                _lonlat(shape[-1]),
                e.getID().lstrip("-").split("#")[0],  # OSM way id: netconvert's "-123#4"
                e.getType().removeprefix("highway."),
            )
        )
    return net, RoadGraph(edges)


def camera_zone(
    offsets: dict[str, float], camera: float, main_roads: tuple[str, ...]
) -> dict[str, tuple[float, float]]:
    """The backend's zone for an ambulance seen at the camera: edge -> (from, to) fraction."""
    net, graph = network()
    edge = max((e for e in offsets if offsets[e] <= camera), key=offsets.__getitem__)
    f = min(1.0, (camera - offsets[edge]) / graph.edges[edge].length_m)
    shape = net.getEdge(edge).getShape()
    at = f * sumolib.geomhelper.polyLength(shape)
    before = sumolib.geomhelper.positionAtShapeOffset(shape, max(0.0, at - 1))
    after = sumolib.geomhelper.positionAtShapeOffset(shape, at + 1)
    origin = _lonlat(sumolib.geomhelper.positionAtShapeOffset(shape, at))
    parts = graph.walk(
        edge, f, DEFAULT_LENGTH_M, origin, _bearing(before, after), main_roads=main_roads
    )
    return {p.edge_id: (p.start, p.end) for p in parts}


def warn(warned: dict, zone: dict[str, tuple[float, float]]) -> tuple[int, int]:
    """Deliver one alert to the ATLAS users on the zone.

    Returns (newly warned cars on side streets, ATLAS users on the zone including those
    warned before). SUMO edges are directed, so a car on a zone edge drives in its
    direction (FR-16).
    """
    side = in_zone = 0
    for veh in traci.vehicle.getIDList():
        road = traci.vehicle.getRoadID(veh)
        if road not in zone or traci.vehicle.getTypeID(veh) != ATLAS_TYPE:
            continue
        f = traci.vehicle.getLanePosition(veh) / traci.lane.getLength(traci.vehicle.getLaneID(veh))
        if not zone[road][0] <= f <= zone[road][1]:
            continue
        in_zone += 1
        if veh not in warned:
            warned[veh] = None
            traci.vehicle.setColor(veh, WARNED_COLOR)
            side += network()[1].edges[road].highway not in MAIN_ROADS_B_PLUS
    return side, in_zone


def react(warned: dict, offsets: dict[str, float], amb_pos: float) -> None:
    """Warned cars within the reaction distance form the rescue lane until passed."""
    present = set(traci.vehicle.getIDList())
    for veh, saved in list(warned.items()):
        if veh not in present:
            del warned[veh]
            continue
        road = traci.vehicle.getRoadID(veh)
        if road.startswith(":"):  # inside a junction: decide on the next edge
            continue
        pos = route_pos(veh, offsets)
        gap = None if pos is None else pos - amb_pos
        if saved is None:
            if gap is not None and 0 < gap <= REACTION_DIST:
                # Same rule as the bluelight device: leftmost lane moves left, others right.
                warned[veh] = (
                    traci.vehicle.getLateralAlignment(veh),
                    traci.vehicle.getLaneChangeMode(veh),
                )
                lanes = traci.edge.getLaneNumber(road)
                leftmost = lanes > 1 and traci.vehicle.getLaneIndex(veh) == lanes - 1
                traci.vehicle.setLateralAlignment(veh, "left" if leftmost else "right")
                traci.vehicle.setLaneChangeMode(veh, RESCUE_LANE_CHANGE_MODE)
                traci.vehicle.setColor(veh, RESCUE_COLOR)
            elif gap is not None and gap <= 0:  # already passed: the alert ends
                del warned[veh]  # (a car off the route keeps it: it may still enter the route)
        elif (gap is None or gap <= 0) and not traci.vehicle.getParameter(veh, "rescueLane"):
            # Restore only after the device released the car, so it does not restore ours.
            traci.vehicle.setLateralAlignment(veh, saved[0])
            traci.vehicle.setLaneChangeMode(veh, saved[1])
            traci.vehicle.setColor(veh, WARNED_COLOR)
            del warned[veh]


def alert_loop(main_roads: tuple[str, ...], gui: bool = False) -> tuple[int, int, int]:
    """Step the simulation until the ambulance arrives.

    Returns the warned cars, those of them on side streets, and the ATLAS users on the zone
    summed over the alerts.
    """
    offsets: dict[str, float] = {}
    cameras: list[float] = []
    alerts: list[tuple[float, float]] = []  # (delivery time, camera position)
    warned: dict[str, tuple[str, int] | None] = {}  # dict, not set: fixed command order
    amb_pos = 0.0
    total = side = in_zone = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        if AMBULANCE in traci.simulation.getArrivedIDList():
            return total, side, in_zone
        if not offsets:
            if AMBULANCE not in traci.simulation.getDepartedIDList():
                continue
            offsets, cameras = route_offsets()
            if gui:
                traci.gui.trackVehicle("View #0", AMBULANCE)
                traci.gui.setZoom("View #0", 2500)  # as in the S4PT-55 screenshots
        now = traci.simulation.getTime()
        pos = route_pos(AMBULANCE, offsets)
        amb_pos = amb_pos if pos is None else pos  # keep the last value inside junctions
        while cameras and amb_pos >= cameras[0]:
            alerts.append((now + ALERT_DELAY, cameras.pop(0)))
        while alerts and now >= alerts[0][0]:
            before = len(warned)
            new_side, users = warn(warned, camera_zone(offsets, alerts.pop(0)[1], main_roads))
            side, in_zone = side + new_side, in_zone + users
            total += len(warned) - before
        react(warned, offsets, amb_pos)
    raise RuntimeError(f"{AMBULANCE} did not arrive")


def run(share: float, seed: int, zone: str = "A", gui: bool = False) -> dict:
    """One sumo run (headless unless gui); returns the ambulance's tripinfo values."""
    types, routes = write_inputs(share)
    tripinfo = OUTPUT / f"tripinfo_{zone}_{share * 100:.0f}_{seed}.xml"
    # 100 ms per step, so the ~400 s until the ambulance arrives take about 40 s to watch.
    view = ["--start", "--delay", "100"] if gui else []
    traci.start(
        [
            sumolib.checkBinary("sumo-gui" if gui else "sumo"),
            *view,
            "-c",
            str(SCENARIO / "goztepe_emergency.sumocfg"),
            "--route-files",
            f"{routes},{SCENARIO / 'goztepe.emergency.rou.xml'}",
            "--additional-files",
            str(types),
            "--seed",
            str(seed),
            "--tripinfo-output",
            str(tripinfo),
            "--no-step-log",
            "--no-warnings",
            "--duration-log.statistics",
            "false",
        ]
    )
    try:
        warned, side, in_zone = alert_loop(ZONES[zone], gui)
    finally:
        traci.close()
    trip = ElementTree.parse(tripinfo).find(f"tripinfo[@id='{AMBULANCE}']")
    return {
        "zone": zone,
        "atlas_share": round(share * 100),
        "seed": seed,
        "duration": float(trip.get("duration")),
        "timeLoss": float(trip.get("timeLoss")),
        "waitingTime": float(trip.get("waitingTime")),
        "warned": warned,
        "warned_side": side,
        "zone_users_per_alert": in_zone / CAMERAS,
    }


if __name__ == "__main__":
    zone = "B+" if "--b-plus" in sys.argv else "A"
    print(run(float(sys.argv[1]), int(sys.argv[2]), zone, "--gui" in sys.argv))

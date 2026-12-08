"""ATLAS alert in SUMO (S4PT-71): one run of the Göztepe scenario with a share of ATLAS users.

A simplified model of the ATLAS chain, not the real backend: when the ambulance passes a
virtual camera, the alert reaches ATLAS users after the NFR-09 latency; users inside the
warning zone (about 1 km ahead on the ambulance's route, same direction, as in FR-15 and
FR-16) are warned. A warned car forms the rescue lane like SUMO's bluelight device does,
but from 300 m instead of 25 m. All other cars keep the default SUMO behaviour. The
assumptions are listed in README.md.

Usage: python simulation/atlas_alert.py <share 0..1> <seed> [--gui]   (run_all.py runs all)
With --gui the run is shown in sumo-gui: normal cars yellow, ATLAS users blue, warned
ATLAS cars orange, warned cars forming the rescue lane red.
"""

import sys
from pathlib import Path
from xml.etree import ElementTree

import sumolib
import traci

HERE = Path(__file__).resolve().parent
SCENARIO = HERE / "goztepe"
OUTPUT = HERE / "output"

AMBULANCE = "ambulance_0"
ATLAS_TYPE = "atlas_user"
CAMERAS = 4  # evenly spaced stand-ins for İZUM cameras K19-K22 (positions unknown)
ALERT_DELAY = 2.0  # s, NFR-09: confirmed frame -> alert
ZONE_LENGTH = 1000.0  # m ahead of the camera, FR-15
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


def warn(warned: dict, offsets: dict[str, float], amb_pos: float, camera: float) -> None:
    """Deliver one alert: ATLAS users between the ambulance and 1 km past the camera."""
    for veh in traci.vehicle.getIDList():
        if veh in warned or traci.vehicle.getTypeID(veh) != ATLAS_TYPE:
            continue
        pos = route_pos(veh, offsets)
        if pos is not None and amb_pos < pos <= camera + ZONE_LENGTH:
            warned[veh] = None
            traci.vehicle.setColor(veh, WARNED_COLOR)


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
            elif gap is None or gap <= 0:  # left the route or already passed: alert ends
                del warned[veh]
        elif (gap is None or gap <= 0) and not traci.vehicle.getParameter(veh, "rescueLane"):
            # Restore only after the device released the car, so it does not restore ours.
            traci.vehicle.setLateralAlignment(veh, saved[0])
            traci.vehicle.setLaneChangeMode(veh, saved[1])
            traci.vehicle.setColor(veh, WARNED_COLOR)
            del warned[veh]


def alert_loop(gui: bool = False) -> int:
    """Step the simulation until the ambulance arrives; return the number of warned cars."""
    offsets: dict[str, float] = {}
    cameras: list[float] = []
    alerts: list[tuple[float, float]] = []  # (delivery time, camera position)
    warned: dict[str, tuple[str, int] | None] = {}  # dict, not set: fixed command order
    amb_pos = 0.0
    total = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        if AMBULANCE in traci.simulation.getArrivedIDList():
            return total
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
            warn(warned, offsets, amb_pos, alerts.pop(0)[1])
            total += len(warned) - before
        react(warned, offsets, amb_pos)
    raise RuntimeError(f"{AMBULANCE} did not arrive")


def run(share: float, seed: int, gui: bool = False) -> dict:
    """One sumo run (headless unless gui); returns the ambulance's tripinfo values."""
    types, routes = write_inputs(share)
    tripinfo = OUTPUT / f"tripinfo_{share * 100:.0f}_{seed}.xml"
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
        warned = alert_loop(gui)
    finally:
        traci.close()
    trip = ElementTree.parse(tripinfo).find(f"tripinfo[@id='{AMBULANCE}']")
    return {
        "atlas_share": round(share * 100),
        "seed": seed,
        "duration": float(trip.get("duration")),
        "timeLoss": float(trip.get("timeLoss")),
        "waitingTime": float(trip.get("waitingTime")),
        "warned": warned,
    }


if __name__ == "__main__":
    print(run(float(sys.argv[1]), int(sys.argv[2]), "--gui" in sys.argv))

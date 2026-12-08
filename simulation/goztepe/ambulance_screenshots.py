"""ATLAS S4PT-55: run the ambulance scenario in sumo-gui and save screenshots automatically.

Usage (from the goztepe folder):
    python ambulance_screenshots.py            # default zoom 2500
    python ambulance_screenshots.py 4000       # closer view

The script uses TraCI to start sumo-gui, follows the ambulance with the camera,
saves screenshots of normal traffic and of the ambulance to ..\\screenshots and prints the
ambulance's travel time.
"""

import os
import sys

import traci

HERE = os.path.dirname(os.path.abspath(__file__))
SHOT_DIR = os.path.normpath(os.path.join(HERE, "..", "screenshots"))
CONFIG = os.path.join(HERE, "goztepe_emergency.sumocfg")
VIEW = "View #0"  # name of the main sumo-gui view
AMBULANCE = "ambulance_0"
ZOOM = float(sys.argv[1]) if len(sys.argv) > 1 else 2500.0

# normal traffic before the ambulance: simulation time -> (centre x, centre y, zoom, file name)
# centre coordinates are SUMO network coordinates (metres) on Mustafa Kemal Sahil Bulvari
TRAFFIC_SHOTS = {
    250: (1150.0, 1480.0, 400.0, "03-normal-traffic.png"),  # about 1 km of the boulevard
    255: (700.0, 1565.0, ZOOM, "03b-normal-traffic-zoom.png"),  # signalised junction at Guzelyali
}

# seconds after the ambulance departs -> screenshot file name
SHOTS = {
    20: "04-ambulance-scenario.png",
    40: "04b-ambulance-scenario.png",
    60: "04c-ambulance-scenario.png",
}

os.makedirs(SHOT_DIR, exist_ok=True)
traci.start(["sumo-gui", "-c", CONFIG, "--start", "--quit-on-end", "--delay", "20"])

depart = None
max_speed = 0.0
while traci.simulation.getMinExpectedNumber() > 0:
    traci.simulationStep()
    now = traci.simulation.getTime()
    on_road = AMBULANCE in traci.vehicle.getIDList()

    if now in TRAFFIC_SHOTS:
        x, y, zoom, name = TRAFFIC_SHOTS.pop(now)
        traci.gui.setOffset(VIEW, x, y)
        traci.gui.setZoom(VIEW, zoom)
        traci.gui.screenshot(VIEW, os.path.join(SHOT_DIR, name))
        print(
            f"t={now:.0f} s: screenshot {name} ({traci.vehicle.getIDCount()} vehicles on the road)"
        )

    if depart is None and on_road:
        depart = now
        traci.gui.trackVehicle(VIEW, AMBULANCE)
        traci.gui.setZoom(VIEW, ZOOM)
        print(f"t={now:.0f} s: {AMBULANCE} departed, camera is following it")

    if depart is not None and on_road:
        speed = traci.vehicle.getSpeed(AMBULANCE)
        max_speed = max(max_speed, speed)
        elapsed = round(now - depart)
        if elapsed in SHOTS:
            name = SHOTS.pop(elapsed)
            traci.gui.screenshot(VIEW, os.path.join(SHOT_DIR, name))
            print(
                f"t={now:.0f} s: screenshot {name} "
                f"(speed {speed:.1f} m/s, lane {traci.vehicle.getLaneID(AMBULANCE)})"
            )

    if depart is not None and not on_road:
        print(f"t={now:.0f} s: {AMBULANCE} arrived")
        print(
            f"Travel time: {now - depart:.0f} s, max speed: {max_speed:.1f} m/s "
            f"({max_speed * 3.6:.0f} km/h)"
        )
        break

traci.close()

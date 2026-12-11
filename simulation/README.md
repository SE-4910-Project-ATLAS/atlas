# ATLAS simulation (SUMO)

Measures how ATLAS changes an ambulance's travel time when 0 %, 10 %, 20 %, 30 % or
50 % of the normal cars use the app (S4PT-71, NFR-23, O7). It builds on the Göztepe – Güzelyalı
scenario of S4PT-55 ([SUMO Setup and First Scenario](https://se-4910-project-n5lwhmz9.atlassian.net/wiki/spaces/SE/pages/32702467/SUMO+Setup+and+First+Scenario+S4PT-55)).
The ATLAS alert is a simplified TraCI model, not the real backend.

## How to run

Needs SUMO 1.28 with `SUMO_HOME` set and Python 3 with `traci` and `sumolib` (the SUMO
installer sets both up; installation steps are in the S4PT-55 note). From the repository
root:

```powershell
python simulation/run_all.py
```

This runs 5 settings × 10 seeds with headless `sumo` (about 2 minutes) and writes
`results.csv` and `results.md`. Running it again gives the same files byte for byte.
One run on its own: `python simulation/atlas_alert.py 0.2 7` (share, seed).

To watch one run with the ATLAS alerts in `sumo-gui`:

```powershell
python simulation/atlas_alert.py 0.5 1 --gui
```

The view follows the ambulance (about 40 s, the ambulance departs at t = 300 s). Normal
cars are yellow, ATLAS users blue, warned ATLAS cars orange, and warned cars forming the
rescue lane red. The colours change only the view; the numbers are the same as without
`--gui`. They are printed in the terminal when the run is over; if the script still waits
then, close the window.

## Contents

| Path | Content |
| --- | --- |
| `goztepe/` | S4PT-55 scenario, unchanged: network (`goztepe.net.xml`), 300 random car trips (`goztepe.rou.xml`), boulevard flow and `ambulance_0` (`goztepe.emergency.rou.xml`), configuration, sumo-gui view, screenshot script |
| `atlas_alert.py` | One run: ATLAS-user type distribution, virtual cameras, alert and driver reaction (TraCI) |
| `run_all.py` | All settings and seeds; writes the results |
| `results.csv` | One row per run: share, seed, ambulance `duration`, `timeLoss`, `waitingTime`, number of warned cars |
| `results.md` | Mean, standard deviation, min and max per setting |
| `output/` | Generated per run (type files, routes, tripinfo); not in Git |

The network is derived from OpenStreetMap data, © OpenStreetMap contributors, available
under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/). The original
`goztepe.osm.xml` is attached to the S4PT-55 page.

## Assumptions

- **ATLAS users:** the default car type is replaced by a type distribution of `normal_car`
  and `atlas_user` (probability 0, 0.1, 0.2, 0.3 or 0.5), so every normal car (random trips and
  boulevard flow) is an ATLAS user with that probability. SUMO draws the type with its
  random number generator, so `--seed` decides both the traffic and which cars are ATLAS
  users. The two types are identical apart from the name. The random trips of S4PT-55 had
  their own type `passenger`. Each run uses a copy of the trips without it (in `output/`),
  and the S4PT-55 files are not changed.
- **Seeds:** 1–10 for each setting. Settings with the same seed do not have the same
  traffic, because drawing the types uses the same random number generator as the drivers.
- **Cameras:** the positions of the İZUM cameras K19–K22 named in the S4PT-55 note are not
  known. Four virtual cameras stand in for them, evenly spaced on the ambulance's route at
  1/5, 2/5, 3/5 and 4/5 of its length (about 470, 935, 1405 and 1870 m from its
  departure).
- **Delay:** the alert reaches the cars 2 s after the ambulance passes a camera (NFR-09:
  ≤ 2.0 s from the confirmed frame to the alert). Detection and the camera stream delay are
  not modelled; the camera always sees the ambulance.
- **Warning zone:** ATLAS users on the ambulance's remaining route, between the ambulance
  and 1 km past the camera, at the moment the alert arrives (FR-15). Being on the
  ambulance's route means the same direction. Cars behind the ambulance, on other roads or
  inside a junction at that moment are not warned (FR-16).
- **What "warned" means:** a warned car keeps driving normally until the ambulance is
  within 300 m behind it on its route (instead of SUMO's default 25 m). It then forms the
  rescue lane as SUMO's bluelight device makes cars do: on the leftmost lane it moves to
  the left, on all other lanes to the right (sublane model), and it makes no lane changes
  except those its route needs. When the ambulance has passed (and the bluelight device has
  released the car), it drives normally again. Every warned driver reacts (compliance
  100 %), and no extra reaction time is modelled. As in FR-46, the alert does not say
  which side to move to.
- **Why not a per-car reaction distance:** in SUMO 1.28 the reaction distance
  (`device.bluelight.reactiondist`) belongs to the ambulance's bluelight device and applies
  to all cars around it. A car only has its own reaction probabilities. So the reaction of
  warned cars is done in TraCI with the same rules as the device. A warned car does not
  slow down, because the device does not slow cars down either.
- **Unwarned cars** (normal cars, and ATLAS users outside the zone) keep the default SUMO
  behaviour: rescue lane within 25 m of the ambulance, with SUMO's reaction probabilities.
- **Metrics:** `duration`, `timeLoss` and `waitingTime` of `ambulance_0` from the tripinfo
  output. A run stops when the ambulance arrives.

## Note on the settings

S4PT-71 asks for app-user shares of 0 %, 20 % and 50 %, NFR-23 for 10 %, 30 % and 50 %;
this folder runs all five. To change them, edit `SHARES` in `run_all.py`.

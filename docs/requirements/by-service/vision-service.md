> Generated – do not edit. Source: `docs/requirements/functional.md` and `docs/requirements/non-functional.md`; after changing them run `python scripts/check_requirements.py --generate`.

# Requirements: vision-service

The requirements whose Services line includes `vision-service` or `all`, in ID order. Notes in the code: `Implements: FR-xx rev N`, in tests `Tests: FR-xx rev N` (see `docs/requirements/README.md`).

## Functional requirements

### FR-01 · rev 1
- Services: vision-service
- NFR: NFR-02

The system shall read frames from configured camera sources: live streams, periodic
snapshots, and recorded video replayed at real-time speed as a simulated live stream.

**Verification:** Replay a recorded clip and a live source; check that frames arrive
continuously with the correct camera ID and timestamp.

### FR-02 · rev 1
- Services: vision-service, backend
- NFR: NFR-03

The system shall report the status of each camera (online, offline, alert) to the backend.

**Verification:** Cut a stream and restore it; check the status changes to offline and
back to online.

### FR-03 · rev 1
- Services: vision-service
- NFR: NFR-01

The system shall detect vehicles (car, bus, truck, motorcycle) in each processed frame and
output a bounding box, class and confidence for each one.

**Verification:** Offline evaluation on the labelled test set.

### FR-04 · rev 1
- Services: vision-service
- NFR: –

The system shall track each detected vehicle across consecutive frames with a persistent
track ID.

**Verification:** Run on annotated video and count lost tracks and ID switches.

### FR-05 · rev 1
- Services: vision-service
- NFR: NFR-06

The system shall estimate the speed and direction of travel of each tracked vehicle.

**Verification:** Compare estimates with a GPS-equipped test vehicle or with simulation
ground truth.

### FR-06 · rev 1
- Services: vision-service
- NFR: NFR-04

The system shall recognise ambulances, police cars and fire trucks among the detected
vehicles.

**Verification:** Per-class precision and recall on the emergency-vehicle test clips.

### FR-07 · rev 1
- Services: vision-service
- NFR: NFR-04, NFR-05

The system shall decide whether an emergency vehicle's beacons are active by analysing
light changes over consecutive frames.

**Verification:** Labelled clips with beacons on and off, including hard negatives (brake
lights, LED screens, roadside assistance vehicles).

### FR-08 · rev 1
- Services: vision-service
- NFR: NFR-04, NFR-05

The system shall create an emergency-vehicle event only when the vehicle type is
recognised **and** its beacons are active. The event shall contain the vehicle type,
beacon confidence, speed, direction, camera, time and a snapshot.

**Verification:** Clip with beacons off: no event is created. Clip with beacons on: an
event with all fields is created.

### FR-09 · rev 1
- Services: vision-service
- NFR: NFR-06

The system shall count vehicles per camera for each time interval.

**Verification:** Compare with manual counts on sampled 5-minute segments.

### FR-10 · rev 1
- Services: vision-service
- NFR: NFR-06, NFR-07

The system shall compute the average speed of each road segment and classify its
congestion level as **Low** (average speed ≥ 70% of the segment's free-flow speed),
**Medium** (40–70%) or **High** (< 40%). The free-flow speed is the segment's speed limit
from OpenStreetMap, or, where no limit is given, the 85th-percentile speed measured
off-peak. The level is updated at least every 60 s.

**Verification:** Feed segments with known average speeds and free-flow speeds and check
the level; compare levels with manual labels on sampled segments; log update times.

### FR-11 · rev 1
- Services: vision-service
- NFR: NFR-08

The system shall flag a vehicle that stays stationary inside the road area for more than
30 seconds, determine which lane it occupies (using the lane polygons configured for each
camera), and create a stalled-vehicle incident with its lane.

**Verification:** Recorded and CARLA clips with stalled vehicles in known lanes; check the
detection rate and that the lane matches the ground truth.

### FR-12 · rev 1
- Services: vision-service
- NFR: NFR-08

The system shall detect traffic accidents in the road area with a dedicated accident
detector, confirm each detection over consecutive frames, and create an accident incident
with the camera, time, the lanes affected (using the lane polygons of FR-11) and a
snapshot. The detection model and its place in the pipeline are defined on the Vision
Pipeline Definition page (stage S7).

**Verification:** At least 20 accidents from recorded footage, public traffic-accident
video datasets and CARLA scenarios; measure the detection rate and time to flag; count
false accident alerts on the same footage as NFR-05.

### FR-13 · rev 1
- Services: vision-service
- NFR: NFR-19

The system shall re-identify the same emergency vehicle at the next camera on its route
and update its position and speed.

**Verification:** Recorded multi-camera sequences and CARLA scenarios with known vehicle
identities.

### FR-42 · rev 1
- Services: vision-service
- NFR: NFR-21

The system shall blur licence plates and faces in every snapshot and recorded clip
**before** it is stored.

**Verification:** Inspect stored snapshots and clips with a checklist; no readable plate or
face.

## Non-functional requirements

### NFR-01 · rev 1
- Services: vision-service
- Category: Accuracy

The system shall detect vehicles in traffic camera images accurately.

**Acceptance criterion:** mAP@0.5 ≥ 0.85 for cars, buses and trucks (O1); motorcycles
reported separately because they appear very small at camera distance.

**Test method:** Offline evaluation on a held-out test set from pilot-camera footage,
UA-DETRAC and BDD100K.

### NFR-02 · rev 1
- Services: vision-service
- Category: Scalability

The system shall process all cameras of a pilot corridor at the same time.

**Acceptance criterion:** Up to 16 streams processed concurrently at ≥ 5 FPS each (or the
stream's own frame rate if lower); beacon verification uses the stream's full frame rate
on cameras with an emergency-vehicle candidate.

**Test method:** 1-hour load test with recorded streams replayed as live streams; FPS
logged per stream.

### NFR-03 · rev 1
- Services: vision-service, backend, dashboard
- Category: Reliability

The system shall recover automatically when a camera stream is interrupted.

**Acceptance criterion:** Camera shown as offline on the dashboard ≤ 15 s after the stream
stops; reconnected ≤ 30 s after the stream is available again.

**Test method:** Fault test: streams are cut and restored 20 times; times logged.

### NFR-04 · rev 1
- Services: vision-service
- Category: Accuracy

The system shall recognise emergency vehicles with active beacons.

**Acceptance criterion:** Overall precision ≥ 90% and recall ≥ 90% at clip level (O2);
per-class results (ambulance, police car, fire truck) reported separately. The
vehicle-type recognition (FR-06) and the beacon on/off decision (FR-07) are also measured
separately, each with precision ≥ 90% and recall ≥ 90%, so that a shortfall can be traced
to the model that causes it.

**Test method:** Labelled test clips with beacons on and off, including hard negatives
(brake lights, LED screens, roadside assistance vehicles).

### NFR-05 · rev 1
- Services: vision-service
- Category: Reliability

The system shall not create false emergency-vehicle alerts.

**Acceptance criterion:** ≤ 1 false alert per camera per 8 hours of footage.

**Test method:** Run on ≥ 10 hours of recorded footage; every alert raised is checked
manually and false alerts are counted.

### NFR-06 · rev 1
- Services: vision-service
- Category: Accuracy

The system shall estimate traffic density per camera and road segment.

**Acceptance criterion:** Vehicle counts within ±10% of manual counts (O3); average speed
within ±20% of the reference speed.

**Test method:** Manual counts on 10 sampled 5-minute segments; reference speed from a test
vehicle with GPS driving normally through the corridor, or from simulation.

### NFR-07 · rev 1
- Services: vision-service
- Category: Performance

Density values shall be up to date for routing and the heat map.

**Acceptance criterion:** Density per road segment refreshed at least every 60 s.

**Test method:** Timestamps of density updates logged for 1 hour.

### NFR-08 · rev 1
- Services: vision-service
- Category: Accuracy

The system shall detect vehicles stalled on the roadway and traffic accidents.

**Acceptance criterion:** Stalled vehicles: ≥ 80% of incidents detected (O4); each flagged
≤ 60 s after the vehicle stops. Accidents: ≥ 70% of accidents detected (O4); each flagged
≤ 60 s after the collision; ≤ 1 false accident alert per camera per 8 hours of footage.

**Test method:** ≥ 20 stalled-vehicle incidents and ≥ 20 accidents from recorded footage,
public traffic-accident video datasets and simulated (CARLA) scenarios; false accident
alerts counted on the same ≥ 10 hours of footage as NFR-05.

### NFR-09 · rev 1
- Services: vision-service, backend, mobile-app
- Category: Performance

Drivers ahead of an emergency vehicle shall be alerted in near real time.

**Acceptance criterion:** Processing chain (from the frame in which the emergency vehicle
is confirmed to the start of the spoken alert) ≤ 2.0 s (p95) with the app in Driving Mode;
full chain including camera stream delay ≤ 3.0 s (p95) where the stream delay allows (O5).

**Test method:** Timestamps at every stage over 100 test runs; camera stream delay and
background (FCM) delivery measured and reported separately.

### NFR-19 · rev 1
- Services: vision-service
- Category: Accuracy

The system shall follow the same emergency vehicle from camera to camera.

**Acceptance criterion:** ≥ 80% of camera-to-camera handovers matched to the correct
vehicle.

**Test method:** Recorded multi-camera sequences and CARLA scenarios with known vehicle
identities.

### NFR-21 · rev 1
- Services: all
- Category: Privacy (KVKK)

Personal data shall be minimised.

**Acceptance criterion:** Location collected only with consent and only in Driving Mode;
only each driver's latest position stored; from live streams only incident snapshots are
stored, with plates and faces blurred, and deleted after 30 days; plates and faces also
blurred in recorded clips.

**Test method:** Code review and database inspection with a checklist.

### NFR-22 · rev 1
- Services: all
- Category: Security

Data shall be protected in transit and the dashboard protected by login.

**Acceptance criterion:** All connections use HTTPS/WSS (TLS); dashboard access requires an
operator account.

**Test method:** Configuration review and access tests without login.

### NFR-23 · rev 1
- Services: all
- Category: Effectiveness

The system's effect on emergency-vehicle travel time shall be measured *(if simulation is
approved)*.

**Acceptance criterion:** Travel time with and without ATLAS reported for app-user shares
of 10%, 30% and 50% (O7).

**Test method:** SUMO scenarios on the pilot road network; ≥ 10 runs per setting.

### NFR-25 · rev 1
- Services: all
- Category: Portability

The system shall be easy to set up for development, testing and the demo.

**Acceptance criterion:** The whole system starts with one Docker Compose command on a
clean machine that meets the Special Requirements, using the setup guide in the repository
(D7).

**Test method:** Fresh setup by a team member who did not write the setup guide; steps and
time recorded.

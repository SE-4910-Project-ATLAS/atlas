# Functional requirements

Mirror of the Confluence page **Functional Requirements** (version 10, 22.12.2026).
Confluence is the source of truth: change a requirement there first, then mirror the
change here. Rules: see [README.md](README.md).

Each requirement has a heading `### FR-xx · rev N` and a `- Services:` line. Increase the
rev by 1 only when the meaning changes, not for typos or formatting. After a change, run
`python scripts/check_requirements.py --generate`.

## 1. Vision sub-system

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

## 2. Backend sub-system

### FR-14 · rev 1
- Services: backend
- NFR: NFR-21, NFR-17

The system shall receive the GPS position, heading and speed of app users while they are
in Driving Mode and store **only each user's latest position**, overwriting the previous
one; no location history is kept.

**Verification:** Send positions from simulated users; check that the database holds one
current row per user and no history.

### FR-15 · rev 2
- Services: backend
- NFR: NFR-10

The system shall build a warning zone on the road network ahead of an emergency vehicle,
in its direction of travel (about 1 km by default, configurable). After the first junction,
the zone shall follow only the main roads (by default OpenStreetMap motorway, trunk,
primary, secondary and tertiary, with their link roads) and the road the vehicle is on,
plus the last part (about 100 m by default) of each side road that leads into a junction of
the zone. The road classes and the side-road length are settings; with an empty list of
road classes, the zone follows every road.

**Verification:** Check the generated zone against the road network for test positions,
with and without the main-road setting. With the setting, side streets are in the zone
only for their last part before a junction of the zone. The NFR-10 measurement uses the
same zone definition as the code.

### FR-16 · rev 1
- Services: backend
- NFR: NFR-10

The system shall select the users inside the warning zone who are travelling in the same
direction as the emergency vehicle, and exclude users behind it or travelling in the
opposite direction.

**Verification:** Scripted GPS traces or SUMO virtual drivers ahead, behind and in the
opposite direction; only those ahead in the same direction are selected.

### FR-17 · rev 1
- Services: backend
- NFR: NFR-09, NFR-11

The system shall send an emergency-vehicle alert to the selected users automatically,
without operator approval: over the open WebSocket connection while the app is in Driving
Mode, and through FCM when the app is in the background.

**Verification:** End-to-end test from a replayed clip to an alert on a test phone;
timestamps at every stage.

### FR-18 · rev 1
- Services: backend
- NFR: NFR-10

The system shall move the warning zone as the emergency vehicle's estimated position
changes, alert drivers who enter the zone, and not alert the same driver twice for the
same incident.

**Verification:** Simulate a moving vehicle and moving users; new users are alerted once
and earlier users are not alerted again.

### FR-19 · rev 1
- Services: backend
- NFR: NFR-24

The system shall send an all-clear to a warned driver after the emergency vehicle has
passed them, and never before.

**Verification:** Test phones with simulated GPS positions and a replayed vehicle passing
them; count early all-clears (target: 0).

### FR-20 · rev 1
- Services: backend
- NFR: NFR-10, NFR-11

The system shall send an incident alert for a stalled vehicle (FR-11) or an accident
(FR-12), including the lane or lanes affected, to users approaching the incident on the
same road and direction.

**Verification:** Create test incidents of both types in known lanes; only approaching
users are alerted and the alert names the affected lanes.

### FR-21 · rev 1
- Services: backend
- NFR: NFR-18

The system shall record a timeline for each incident (detected, confirmed at each camera,
closed).

**Verification:** Replay a multi-camera scenario and check the timeline entries and their
times.

### FR-22 · rev 1
- Services: backend
- NFR: NFR-20

The system shall close an emergency-vehicle incident automatically: after the vehicle
leaves the last camera of the corridor, or, if the vehicle is not detected at the next
camera, after twice the expected travel time to that camera (at most 5 minutes). It shall
then store a summary with total duration, cameras that detected the vehicle, drivers
warned and average speed.

**Verification:** Scenario tests on replayed footage, including vehicles that leave the
corridor between cameras; check closing times and summary fields.

### FR-23 · rev 1
- Services: backend
- NFR: NFR-12

The system shall request candidate routes from an external routing service for a selected
destination, rank them using the congestion levels of FR-10, and return the best route
with its estimated arrival time.

**Verification:** 100 route requests inside the pilot area with and without congestion
data; check ranking and response times.

### FR-24 · rev 1
- Services: backend
- NFR: NFR-13, NFR-14

The system shall offer a new route, with the estimated time saved, when a stalled-vehicle
or accident incident is confirmed on a driver's current route. A new route shall be
offered only if it saves at least 2 minutes or 10% of the remaining travel time, and at
most once per incident.

**Verification:** A test phone follows a simulated GPS route while the incident footage is
replayed; check timing, the saving condition and the number of suggestions.

### FR-43 · rev 1
- Services: backend
- NFR: NFR-21

The system shall delete stored incident snapshots automatically 30 days after they were
taken.

**Verification:** Create snapshots with back-dated timestamps and run the clean-up job;
snapshots older than 30 days are gone.

### FR-44 · rev 1
- Services: backend, mobile-app
- NFR: NFR-09, NFR-11

The system shall store the push (FCM) token of each app installation, linked to its user,
and replace it when the app reports a new token.

**Verification:** Register a test phone, force a token refresh and check that alerts reach
the phone with the new token only.

### FR-46 · rev 1
- Services: backend
- NFR: NFR-11

The system shall build each driver alert from a fixed set of Turkish messages that state
**what** is happening, **where** it is (behind or ahead of the driver and, for incidents,
the affected lane known from the camera) and **what to do**. Because the phone's GPS
cannot determine the driver's own lane, an alert shall **never tell the driver which side
or lane to move to**. Examples: "Arkanızdan ambulans yaklaşıyor, güvenli şekilde yol
verin" ("Ambulance approaching from behind, make way safely"); "İleride sağ şeritte duran
araç var, dikkatli olun" ("Stalled vehicle ahead in the right lane, take care").

**Verification:** Trigger every alert type and check that each message contains the event,
its position and an action, and that no message names a side or lane for the driver to
move to.

### FR-48 · rev 1
- Services: backend
- NFR: NFR-11

The system shall keep the driver alert messages of FR-46 as configurable templates (one per
event type, with placeholders such as the direction and the lane) that can be changed in
the backend configuration without changing the code or releasing a new version of the
app. A template that names a side or lane for the driver to move to shall be rejected
(FR-46).

**Verification:** Change a template in the configuration, trigger the event and check that
the new text is shown and spoken; try to save a template that names a side and check that
it is rejected.

## 3. Mobile App sub-system

### FR-25 · rev 1
- Services: mobile-app
- NFR: NFR-21

The system shall explain why location and notification access are needed and ask for
consent and these permissions on first launch. If new-route offers are turned on, it shall
also ask for microphone access, used only to hear the driver's spoken answer to a
new-route offer (FR-32).

**Verification:** Fresh install on Android and iOS; the explanation, consent and permission
requests appear before any location is collected; refusing microphone access turns
new-route offers off (FR-32) and the alert settings say so.

### FR-26 · rev 1
- Services: mobile-app
- NFR: NFR-15

The system shall let the driver choose which notifications to receive by turning each
notification type on or off: emergency vehicles, stalled vehicles, accidents and new-route
offers (avoid-traffic routing). All types are on by default, and a type that is turned off
is not delivered to the driver.

**Verification:** Check the default settings; turn each type off in turn and check that it
is no longer delivered while the other types still are.

### FR-27 · rev 1
- Services: mobile-app
- NFR: NFR-12, NFR-07

The system shall let the driver select a destination, including saved places such as
"Work", and show a route preview with the arrival time and the congestion level of each
part of the route (Low / Medium / High from FR-10).

**Verification:** Select a saved destination with test congestion data; the preview shows
the route, ETA and the matching congestion colours.

### FR-28 · rev 1
- Services: mobile-app
- NFR: NFR-15, NFR-16

The system shall provide a Driving Mode with a minimal screen and voice-only guidance that
needs no input while driving. Answering a new-route offer (FR-32) is optional, and not
answering it is always safe.

**Verification:** Walk through a trip in Driving Mode without answering any offer; no step
requires a tap or a spoken answer.

### FR-29 · rev 1
- Services: mobile-app
- NFR: NFR-17, NFR-21

The system shall send the driver's location to the backend, also in the background, **only
while Driving Mode is on**.

**Verification:** Lock the phone during a test trip: positions keep arriving. End Driving
Mode: positions stop.

### FR-30 · rev 1
- Services: mobile-app
- NFR: NFR-11, NFR-09

The system shall speak the alert message (FR-46) in Turkish and show a full-screen,
high-contrast banner when an emergency-vehicle alert is received, without any action from
the driver.

**Verification:** Send test alerts in foreground, background and locked states on Android
and iOS.

### FR-31 · rev 1
- Services: mobile-app
- NFR: NFR-24

The system shall close the alert banner automatically when the all-clear is received and
return to Driving Mode.

**Verification:** Send an all-clear after a test alert; the banner closes.

### FR-32 · rev 1
- Services: mobile-app
- NFR: NFR-11, NFR-13, NFR-14, NFR-21

The system shall speak incident alerts (FR-20, FR-46). When a new route is offered (FR-24),
it shall announce the time saved and ask the driver to accept it by voice. **The new route
is applied only after the driver says "Evet" (yes).** If the driver says "Hayır" (no) or
does not answer within 10 seconds, the current route is kept. Acceptance and rejection are
confirmed by voice. The answer is given by voice only: no tap is asked for while driving
(Highway Traffic Law Art. 73; Social, Legal and Political Effects L3). Speech is
recognised on the phone, only during the 10-second answer window, and no audio is stored.
Without microphone access, no new-route offers are made and the current route is kept.

**Verification:** Send a test incident with a new route and answer "Evet", "Hayır" and no
answer; the route changes only for "Evet". Check that no screen input is offered, that no
audio is stored, and that no offer is made with microphone access refused.

### FR-33 · rev 1
- Services: mobile-app
- NFR: NFR-15

The system shall show a trip summary on arrival with the travel time and the alerts
received.

**Verification:** Finish a test trip and check the summary.

### FR-45 · rev 1
- Services: mobile-app
- NFR: NFR-17, NFR-21

The system shall end Driving Mode when the driver reaches the destination or ends it
manually, and then stop sending location.

**Verification:** Arrive at a test destination and end a trip manually; in both cases
location updates stop.

### FR-47 · rev 1
- Services: mobile-app
- NFR: NFR-11

The system shall read every notification that the driver receives aloud in Turkish
(emergency-vehicle alerts, incident alerts, all-clear messages and new-route offers), in
addition to showing it on the screen, so that no notification needs to be read while
driving.

**Verification:** Send one notification of each type in Driving Mode in foreground,
background and locked states; each one is spoken.

## 4. Operator Dashboard sub-system

### FR-34 · rev 1
- Services: dashboard, backend
- NFR: NFR-22

The system shall require traffic operators to log in before they can use the dashboard.

**Verification:** Open the dashboard without logging in; access is refused.

### FR-35 · rev 1
- Services: dashboard, backend
- NFR: NFR-03, NFR-18

The system shall show a live map of the cameras with their status, and summary tiles for
active cameras, active drivers in the area and incidents today.

**Verification:** Open the dashboard with test cameras and users; the map and tiles match
the test data.

### FR-36 · rev 1
- Services: dashboard, backend
- NFR: NFR-18

The system shall show an alert card with a short sound when an emergency-vehicle event is
received, and mark the camera on the map.

**Verification:** Trigger test events; log server and browser timestamps.

### FR-37 · rev 1
- Services: dashboard, backend
- NFR: NFR-21

The system shall show incident details: blurred camera snapshot with bounding box, vehicle
type, beacon state with confidence, estimated speed, direction and detection time.

**Verification:** Open a test incident and check every field.

### FR-38 · rev 1
- Services: dashboard, backend
- NFR: NFR-18

The system shall show the warning zone on the map and the number of drivers warned,
updated live as the incident progresses.

**Verification:** Run a moving-vehicle scenario; the zone moves and the count increases.

### FR-39 · rev 1
- Services: dashboard, backend
- NFR: NFR-20

The system shall show the incident timeline and mark the incident as completed when it
closes.

**Verification:** Run a multi-camera scenario and check the timeline and final status.

### FR-40 · rev 1
- Services: dashboard, backend
- NFR: NFR-07

The system shall show the incident history, summary statistics and a traffic-density heat
map coloured by the congestion levels of FR-10.

**Verification:** Closed test incidents appear in the history; the heat map matches test
density data.

### FR-41 · rev 1
- Services: dashboard, backend
- NFR: NFR-05, NFR-08

The system shall let the operator dismiss a false incident or alert, including a false
accident.

**Verification:** Dismiss a test incident; it is closed and marked as a false alarm.

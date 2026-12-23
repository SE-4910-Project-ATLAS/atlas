> Generated – do not edit. Source: `docs/requirements/functional.md` and `docs/requirements/non-functional.md`; after changing them run `python scripts/check_requirements.py --generate`.

# Requirements: backend

The requirements whose Services line includes `backend` or `all`, in ID order. Notes in the code: `Implements: FR-xx rev N`, in tests `Tests: FR-xx rev N` (see `docs/requirements/README.md`).

## Functional requirements

### FR-02 · rev 1
- Services: vision-service, backend
- NFR: NFR-03

The system shall report the status of each camera (online, offline, alert) to the backend.

**Verification:** Cut a stream and restore it; check the status changes to offline and
back to online.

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

## Non-functional requirements

### NFR-03 · rev 1
- Services: vision-service, backend, dashboard
- Category: Reliability

The system shall recover automatically when a camera stream is interrupted.

**Acceptance criterion:** Camera shown as offline on the dashboard ≤ 15 s after the stream
stops; reconnected ≤ 30 s after the stream is available again.

**Test method:** Fault test: streams are cut and restored 20 times; times logged.

### NFR-09 · rev 1
- Services: vision-service, backend, mobile-app
- Category: Performance

Drivers ahead of an emergency vehicle shall be alerted in near real time.

**Acceptance criterion:** Processing chain (from the frame in which the emergency vehicle
is confirmed to the start of the spoken alert) ≤ 2.0 s (p95) with the app in Driving Mode;
full chain including camera stream delay ≤ 3.0 s (p95) where the stream delay allows (O5).

**Test method:** Timestamps at every stage over 100 test runs; camera stream delay and
background (FCM) delivery measured and reported separately.

### NFR-10 · rev 1
- Services: backend
- Category: Correctness

Only drivers ahead of the event and travelling in the same direction shall be alerted.

**Acceptance criterion:** ≥ 95% of drivers in the warning zone alerted; ≤ 5% of alerts sent
to drivers outside the zone or in the opposite direction.

**Test method:** Scripted GPS traces (or SUMO virtual drivers) with known positions and
directions.

### NFR-12 · rev 1
- Services: backend
- Category: Performance

The system shall return a route for a selected destination quickly.

**Acceptance criterion:** Route returned ≤ 3 s (p95).

**Test method:** 100 route requests inside the pilot area; response times logged.

### NFR-13 · rev 1
- Services: backend
- Category: Performance

A new route shall be offered quickly when an incident is detected on the current route.

**Acceptance criterion:** New route offered ≤ 10 s (p95) after the incident is confirmed.

**Test method:** A test phone follows a simulated GPS route through the segment while the
incident footage is replayed; 30 runs.

### NFR-14 · rev 1
- Services: backend
- Category: Quality

Rerouting shall be useful and stable.

**Acceptance criterion:** A new route is offered only if it saves ≥ 2 min or ≥ 10% of the
remaining travel time; at most one suggestion per incident.

**Test method:** Scripted scenarios with known travel times; number and timing of
suggestions checked.

### NFR-18 · rev 1
- Services: backend, dashboard
- Category: Performance

The dashboard shall show new incidents almost immediately.

**Acceptance criterion:** Alert card shown ≤ 1 s after the incident is confirmed; map and
counters updated ≤ 2 s.

**Test method:** Timestamps logged on server and browser over 50 incidents.

### NFR-20 · rev 1
- Services: backend
- Category: Reliability

Incidents shall close automatically and not too early.

**Acceptance criterion:** Incident closed ≤ 60 s after the vehicle leaves the last camera
of the corridor. If the vehicle is not detected at the next camera, the incident stays
open for twice the expected travel time to that camera (at most 5 min) and is then closed;
summary stored.

**Test method:** Scenario tests on replayed footage, including vehicles that leave the
corridor between cameras; 20 incidents.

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

### NFR-24 · rev 1
- Services: backend, mobile-app
- Category: Safety / Performance

A warned driver shall be told when the emergency vehicle has passed, never too early.

**Acceptance criterion:** No all-clear sent before the vehicle has actually passed the
driver; all-clear delivered ≤ 30 s after it has passed.

**Test method:** Test phones with simulated GPS positions and a replayed vehicle passing
them; 20 runs; early all-clears counted (target: 0).

### NFR-25 · rev 1
- Services: all
- Category: Portability

The system shall be easy to set up for development, testing and the demo.

**Acceptance criterion:** The whole system starts with one Docker Compose command on a
clean machine that meets the Special Requirements, using the setup guide in the repository
(D7).

**Test method:** Fresh setup by a team member who did not write the setup guide; steps and
time recorded.

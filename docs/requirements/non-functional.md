# Non-functional requirements

Mirror of the Confluence page **Acceptance Criteria & Non-Functional Requirements**
(version 3, 11.11.2026). Confluence is the source of truth: change a requirement there
first, then mirror the change here. Rules: see [README.md](README.md).

Each requirement has a heading `### NFR-xx · rev N` and a `- Services:` line. Increase the
rev by 1 only when the meaning changes (including the acceptance criterion and the test
method), not for typos or formatting. After a change, run
`python scripts/check_requirements.py --generate`.

**p95:** 95% of all measured test runs meet the value. The NFR-09 latency budget and the
notes on initial targets are on the Confluence page.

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

### NFR-10 · rev 1
- Services: backend
- Category: Correctness

Only drivers ahead of the event and travelling in the same direction shall be alerted.

**Acceptance criterion:** ≥ 95% of drivers in the warning zone alerted; ≤ 5% of alerts sent
to drivers outside the zone or in the opposite direction.

**Test method:** Scripted GPS traces (or SUMO virtual drivers) with known positions and
directions.

### NFR-11 · rev 1
- Services: mobile-app
- Category: Usability / Safety

Alerts shall need no interaction from the driver.

**Acceptance criterion:** With the phone's sound on (not silent or Do Not Disturb), an
audible alert is played for ≥ 95% of delivered alerts in foreground, background and locked
states; spoken alerts ≤ 5 s (pre-recorded alert sound on iOS when locked).

**Test method:** Device tests on Android and iOS in all three states.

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

### NFR-15 · rev 1
- Services: mobile-app
- Category: Usability

The driver app shall be easy to use.

**Acceptance criterion:** SUS score ≥ 70 with ≥ 15 participants (O7).

**Test method:** Usability sessions with fixed tasks in a stationary setting (no real
driving), followed by the SUS questionnaire.

### NFR-16 · rev 1
- Services: mobile-app
- Category: Compatibility / Usability

Driving Mode shall be readable and usable on common phones.

**Acceptance criterion:** Works on Android and iOS phones with 5.5"–6.7" screens; touch
targets ≥ 48 dp on Android and ≥ 44 pt on iOS.

**Test method:** Tests on at least two physical phones and emulators of both sizes.

### NFR-17 · rev 1
- Services: mobile-app
- Category: Resource use

The app shall not drain the battery during a trip.

**Acceptance criterion:** Battery use ≤ 15% per hour in Driving Mode with the screen on;
location sent only while Driving Mode is on.

**Test method:** 1-hour drive simulation on a reference phone; battery statistics recorded.

### NFR-18 · rev 1
- Services: backend, dashboard
- Category: Performance

The dashboard shall show new incidents almost immediately.

**Acceptance criterion:** Alert card shown ≤ 1 s after the incident is confirmed; map and
counters updated ≤ 2 s.

**Test method:** Timestamps logged on server and browser over 50 incidents.

### NFR-19 · rev 1
- Services: vision-service
- Category: Accuracy

The system shall follow the same emergency vehicle from camera to camera.

**Acceptance criterion:** ≥ 80% of camera-to-camera handovers matched to the correct
vehicle.

**Test method:** Recorded multi-camera sequences and CARLA scenarios with known vehicle
identities.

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

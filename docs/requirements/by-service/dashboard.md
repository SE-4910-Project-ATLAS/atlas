> Generated – do not edit. Source: `docs/requirements/functional.md` and `docs/requirements/non-functional.md`; after changing them run `python scripts/check_requirements.py --generate`.

# Requirements: dashboard

The requirements whose Services line includes `dashboard` or `all`, in ID order. Notes in the code: `Implements: FR-xx rev N`, in tests `Tests: FR-xx rev N` (see `docs/requirements/README.md`).

## Functional requirements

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

## Non-functional requirements

### NFR-03 · rev 1
- Services: vision-service, backend, dashboard
- Category: Reliability

The system shall recover automatically when a camera stream is interrupted.

**Acceptance criterion:** Camera shown as offline on the dashboard ≤ 15 s after the stream
stops; reconnected ≤ 30 s after the stream is available again.

**Test method:** Fault test: streams are cut and restored 20 times; times logged.

### NFR-18 · rev 1
- Services: backend, dashboard
- Category: Performance

The dashboard shall show new incidents almost immediately.

**Acceptance criterion:** Alert card shown ≤ 1 s after the incident is confirmed; map and
counters updated ≤ 2 s.

**Test method:** Timestamps logged on server and browser over 50 incidents.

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

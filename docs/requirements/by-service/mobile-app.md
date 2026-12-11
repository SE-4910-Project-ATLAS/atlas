> Generated – do not edit. Source: `docs/requirements/functional.md` and `docs/requirements/non-functional.md`; after changing them run `python scripts/check_requirements.py --generate`.

# Requirements: mobile-app

The requirements whose Services line includes `mobile-app` or `all`, in ID order. Notes in the code: `Implements: FR-xx rev N`, in tests `Tests: FR-xx rev N` (see `docs/requirements/README.md`).

## Functional requirements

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

### FR-44 · rev 1
- Services: backend, mobile-app
- NFR: NFR-09, NFR-11

The system shall store the push (FCM) token of each app installation, linked to its user,
and replace it when the app reports a new token.

**Verification:** Register a test phone, force a token refresh and check that alerts reach
the phone with the new token only.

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

## Non-functional requirements

### NFR-09 · rev 1
- Services: vision-service, backend, mobile-app
- Category: Performance

Drivers ahead of an emergency vehicle shall be alerted in near real time.

**Acceptance criterion:** Processing chain (from the frame in which the emergency vehicle
is confirmed to the start of the spoken alert) ≤ 2.0 s (p95) with the app in Driving Mode;
full chain including camera stream delay ≤ 3.0 s (p95) where the stream delay allows (O5).

**Test method:** Timestamps at every stage over 100 test runs; camera stream delay and
background (FCM) delivery measured and reported separately.

### NFR-11 · rev 1
- Services: mobile-app
- Category: Usability / Safety

Alerts shall need no interaction from the driver.

**Acceptance criterion:** With the phone's sound on (not silent or Do Not Disturb), an
audible alert is played for ≥ 95% of delivered alerts in foreground, background and locked
states; spoken alerts ≤ 5 s (pre-recorded alert sound on iOS when locked).

**Test method:** Device tests on Android and iOS in all three states.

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

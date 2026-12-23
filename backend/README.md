# Backend

Event pipeline, warning zones and driver selection, alert delivery, routing and rerouting, emergency-vehicle tracking and incident lifecycle, API (HLF-5, HLF-6, HLF-9).

**Jira epic:** S4PT-29 Backend

## Setup

The backend starts with the rest of the system through `docker compose up --build` in the
repository root (see the root README). It listens on port 8000; `GET /health` returns
`{"status": "ok", "service": "backend"}` and the API documentation is at `/docs`.

To run it outside Docker during development (Python 3.15):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The database and Redis can still run in Docker: `docker compose up db redis`.
`requirements.in` lists the direct dependencies; `requirements.txt` is the lock file.

The commands below need `DATABASE_URL` (for the database from Docker Compose:
`postgresql://atlas:atlas@localhost:5432/atlas`, or the `DB_PORT` you set in `.env`).

## Database schema

The schema is created by plain SQL migrations in `app/migrations/` (`NNN_<what>.sql`),
applied once each in name order and recorded in `schema_migrations`. The backend container
applies them when it starts; outside Docker run `python -m app.db`. To change the schema,
add a new file; never edit a migration that is already on `main`.

## Road network, cameras and driver selection (S4PT-63)

**Road network (FR-15).** Import the roads of the pilot corridors from OpenStreetMap through
the Overpass API. The pilot area (S4PT-79) is one box around the İzmir corridors I1 + I5
(DEÜ Hospital, Balçova → Mustafa Kemal Sahil Blv → Konak → Tepecik EAH) and I8 (Alsancak Gar
→ Gazi Blv → Konak) of the Pilot Routes decision: bounding box `38.370,27.000,38.450,27.170`
(south,west,north,east; at least 2 km of margin in the west and south, where I1 starts at the DEÜ
Hospital). It replaces the first pilot area, Konak alone (S4PT-63). An
import replaces the roads stored before:

```bash
python -m app.roads                                   # the pilot corridors
python -m app.roads --bbox 38.40,27.10,38.42,27.13    # another area
```

The public Overpass server is often busy; the import then waits and tries again, and
`--overpass-url` selects another server. Every street is stored as directed edges, one
per direction in which cars may drive (`oneway`, roundabouts and motorways respected).

**Cameras.** `python -m app.cameras` stores the 19 cameras of the pilot corridors from
`app/data/pilot_cameras.toml`; `python -m app.cameras <file.toml>` stores another file. A
camera has the same `id` as in the vision service camera list (the source and the number of
the İZUM list, for example `izum-k54`), its position and the compass direction it looks in
(`view_bearing`, read once from one picture in S4PT-73, accurate to one of 8 compass points;
left out and stored as NULL when the camera never delivered a picture). `delivers_frames`
says whether the camera delivered frames in the stream measurements of S4PT-73: 10 of the 19
did. A camera that did not stays in the table with `delivers_frames = false` and is not
removed; NULL means not measured. The file has no stream addresses and can be committed.
Cameras that are not in the file are left as they are, so on a database that already holds
the test cameras of S4PT-63 (`izum-001` to `izum-003`) they would show up next to the pilot
cameras on the map: `python -m app.cameras --replace` removes every camera that is not in
the file. Check the list again before the pilot.

**Driver positions (FR-14).** `app.zone.save_position` keeps only the latest position of
each driver in `driver_positions`; a new position overwrites the old one.

**Warning zone and selection (FR-15, FR-16).** `app.zone.build_zone` walks the road
network forward from the emergency vehicle for 1 km by default (configurable), following
every branch it can take but never a U-turn. `app.zone.select_drivers` returns the drivers
on that zone whose heading matches the direction of the road they are on and whose
position is at most 15 s old (D2; K3, S4PT-75). Drivers behind the vehicle, in the
opposite lane or with an older position are not selected.

Zone option B+ (Warning Zone Width decision, S4PT-87) is the `main_roads` setting: after the
first junction the zone only follows these OpenStreetMap road classes and the road the
vehicle is on, plus the last 100 m (`side_m`) of the side roads that lead into one of its
junctions. Empty (the default) is option A, every road. B+ needs the road class of each edge,
so import the roads again after migration `006_road_class.sql`.

**Simulated drivers.** Places drivers on the roads around an example event (half against
the road direction, 10 % with an old position), then times the zone and the selection
(budget 0.2 s, NFR-09). Simulated drivers have ids starting with `sim-`; `--clear` removes
them.

```bash
python -m app.simulate --lat 38.41 --lon 27.12 --heading 90 --drivers 2000
python -m app.simulate --lat 38.41 --lon 27.12 --heading 90 --main-roads   # option B+
```

## Event consumer (S4PT-62)

The backend reads the Redis streams of the vision service as the consumer group `backend`
(I4, D1 on the System Architecture page). The consumer runs in the background of the API
process (`app/consumer.py`); the checks and the storage are in `app/events.py`.

| Stream | Messages (schema) | Stored in |
| --- | --- | --- |
| `atlas:events` | I2 `event`, `snapshot_stored` (`contracts/schemas/i2-event.schema.json`) | `incidents` |
| `atlas:camera-status` | I3 camera status (`i3-camera-status.schema.json`) | `camera_status` |

- **Acknowledged after storing.** An entry is acknowledged (`XACK`) only after it is
  stored. An entry that was read but not stored stays pending: after a database error it
  is retried every 5 s, and after a stop it is processed when the backend starts again.
  Redis keeps the streams on disk (append-only file, `redis-data` volume), so they also
  survive a restart of Redis.
- **Invalid entries** (not JSON, not valid against the schema, or trimmed from the stream
  before they were read) are logged and acknowledged, but not stored.
- **Late events (D1).** An event whose `ts` is more than 10 s older than the time the
  backend receives it is stored with `late = true`; it is shown on the dashboard but does
  not alert drivers.
- **One incident per event.** A repeated `event_id` updates the incident (speed, direction,
  scores, lanes, snapshot) and keeps the first `ts` and the late flag. `snapshot_stored`
  links the snapshot to the incident; for an unknown event it is ignored and logged.
- **Camera status.** Only a message with a newer `ts` changes the status of a camera.
- **Health.** `/health` reports the consumer state (`starting`, `running`,
  `redis_unreachable`, `stopped`, `disabled`). If the consumer stopped with an unexpected
  error, `/health` answers 503 and Docker marks the container as unhealthy; while Redis is
  unreachable it stays 200, because the consumer reconnects on its own.

Settings: `REDIS_URL`, `DATABASE_URL`; `CONSUMER_ENABLED=false` turns the consumer off;
`CONSUMER_NAME` (default `backend`) must stay the same across restarts, because pending
entries belong to the consumer name. `SCHEMA_DIR` points to `contracts/schemas` (set in the
Docker image; outside Docker the folder of the repository is used).

To try it with the stack from Docker Compose, add an event with a current `ts` and look
at the backend log (`docker compose logs backend`) and the `incidents` table:

```bash
docker compose exec redis redis-cli XADD atlas:events MAXLEN '~' 10000 '*' data '<I2 JSON>'
```

## Dashboard API: login, cameras and live updates (S4PT-66)

The operator dashboard talks to the backend through Caddy: REST under `/api` (Caddy removes
the prefix) and the WebSocket `/ws/operator` (I9, D4 on the System Architecture page). The
code is in `app/dashboard_api.py`; passwords and tokens in `app/auth.py`.

| Request | What it does |
| --- | --- |
| `POST /login` `{"username", "password"}` | `{"token", "expires_at"}`; 401 for a wrong username or password (the answer does not say which) |
| `GET /cameras` with `Authorization: Bearer <token>` | Every camera with `lat`, `lon`, `view_bearing` (`null` when not known) and its latest `status` (`online`, `offline`, or `null` until the vision service reported it) and `status_ts` |
| WebSocket `/ws/operator` | The first message must be `{"schema_version": 1, "msg": "auth", "token": "<JWT>"}` within 5 s, otherwise the socket is closed with code `4001`. Then the backend sends the current status of every camera as `camera_status` messages and the `alert_card` of the incidents of the last 24 hours (at most 50, oldest first), followed by every newer camera status, an `alert_card` for each new incident and a `snapshot_ready` when the snapshot of an incident is stored later (S4PT-77). A repeated event (same `event_id`) sends no second card. When the token expires the socket is closed with `4001`. |

- **Operator accounts (FR-34).** There is no sign-up page; the team creates the accounts:

  ```bash
  docker compose exec backend python -m app.operators add operator1   # asks for the password
  docker compose exec backend python -m app.operators list            # also: password, remove
  ```

  Usernames are 3-64 characters of a-z, 0-9, `.`, `_` and `-` (not case-sensitive at login);
  passwords need at least 10 characters. Only a salted scrypt hash is stored (`operators`
  table, migration 003). A removed account loses access at its next request.
- **Token (NFR-22).** A JWT signed with HS256 and `JWT_SECRET`, valid for `JWT_TTL_S`
  seconds (default 8 hours). The token is never put in a URL, because URLs end up in logs.
  Set `JWT_SECRET` (at least 32 characters) in `.env` for the demo; when it is empty the
  backend makes a random secret at every start and logs a warning, so logins end when the
  backend restarts. A shorter secret stops the backend at start.
- **Live updates.** The event consumer publishes each newer camera status to the open
  dashboard sockets (`app/live.py`). This works within one backend process; with several
  processes the updates would have to go through Redis.

## Driver app API: registration and positions (S4PT-65)

The driver app talks to the backend through Caddy like the dashboard: REST under `/api` and
the WebSocket `/ws/driver` (I6 on the System Architecture page, schema
`contracts/schemas/i6-driver-location.schema.json`). The code is in `app/driver_api.py`.

| Request | What it does |
| --- | --- |
| `POST /drivers` (no body) | Registers an installation of the app: `201 {"driver_id", "token", "expires_at"}`. There is no account and no name, phone number or e-mail (NFR-21). |
| WebSocket `/ws/driver` | The first message must be the I6 `auth` with the driver token within 5 s, otherwise the socket is closed with `4001`. Then the app sends a `position` every 5 s in Driving Mode; `driving_mode_off` deletes the stored position and the socket is closed with `1000`. After 20 invalid messages the socket is closed with `1008`; when the token expires, with `4001`; when a position cannot be stored (database down), with `1011`. The backend sends the I7 `alert` and `all_clear` on this socket and the app answers an alert with the I7 `ack` (see below). |
| `POST /location` with `Authorization: Bearer <driver token>` | One I6 `position` while the socket is down: `204`; `401` without a valid driver token; `422 {"detail": "invalid position"}` for an invalid body. |

- **Only the latest position (FR-14).** Each position overwrites the previous one in
  `driver_positions`. The time stored is the backend's receive time, not the phone's, because
  the age rule of `zone.select_drivers` (`MAX_AGE_S`) uses the backend's clock. A position
  whose `ts` is more than 60 s old is ignored; this compares the phone's clock with the
  backend's, so a phone whose clock is more than 60 s slow has its positions ignored (open
  point). The app itself sends a fix only while it is at most 10 s old by its own clock.
- **Coordinates are never logged (NFR-21).** They travel only in message bodies, never in a
  URL; no log line and no error answer contains a message (FastAPI's usual 422 answer would
  echo the body, so `/location` answers with a fixed text). Caddy writes no access log
  (`caddy/Caddyfile`, checked by `tests/test_privacy_config.py`).
- **Driver token.** A JWT like the operator token, with `role: "driver"` and the driver_id
  as `sub`, valid `DRIVER_TOKEN_TTL_DAYS` days (default 365). Operator tokens are refused on
  the driver endpoints and driver tokens on the dashboard endpoints. Deleting a row of the
  `drivers` table (migration 004) makes the token of that installation invalid.

## Driver alerts: alert, ack and all_clear (S4PT-75)

After the consumer stores a new or repeated emergency-vehicle event, `app/alerts.py` alerts
the drivers ahead of the vehicle (FR-17, D3 on the System Architecture page; messages I7,
schema `contracts/schemas/i7-driver-messages.schema.json`).

1. **Zone.** An I2 event has no coordinates, so the zone starts at the camera of the event
   and follows the event `direction` (the camera's `view_bearing` when it is missing). The
   drivers are selected as in S4PT-63, with positions at most 15 s old (K3).
2. **Alert.** Each selected driver with an open `/ws/driver` socket gets one I7 `alert`:
   `params` `{"position": "behind", "lanes": []}` and the Turkish text of FR-46, "Arkanızdan
   ambulans yaklaşıyor, güvenli şekilde yol verin." (polis aracı, itfaiye aracı; "acil durum
   aracı" for an unknown vehicle type). Every message is checked against the I7 schema
   before it is sent.
3. **Once per driver (FR-18).** `alert_deliveries` (migration 007) has one row per event
   and driver. A repeated event alerts drivers who have entered the zone since, but nobody
   gets a delivered alert twice. A driver without an open socket (or whose socket is too
   far behind; it is then closed with `1013`) is logged without a position and keeps
   `delivered = false`; the next repeat of the event tries again, until the incident is
   cleared. The FCM fallback is a later issue.
   The rows are committed before the alerts are sent, so a failed commit never leaves an
   alert without a row. `delivered` means "handed to the socket"; the ack is the proof
   that the app got the alert. A crash between sending and recording can send one alert
   twice, which the app ignores (same `event_id`).
4. **Ack.** The app's I7 `ack` sets `acked_at` once; a repeated ack keeps the first time.
5. **all_clear (FR-19).** There is no tracking of the vehicle yet, so an incident counts as
   over when no update came for `ALERT_IDLE_TIMEOUT_S` (default 60 s) and then
   `ALERT_CLEARANCE_S` (default 180 s) more have passed. An update starts both waits
   again. Then every alerted driver gets one I7 `all_clear`. A background task of the API
   checks this every `ALERT_CHECK_S` (default 1 s).

**Known limit (NFR-24).** NFR-24 asks for no early all-clear (met: the waits are long on
purpose) and for the all-clear at most 30 s after the vehicle has passed (not met yet).
Without following the vehicle from camera to camera (HLF-9) the backend cannot see it pass,
so with the defaults the all-clear can come about 4 min (60 s + 180 s) after the last update.

Not alerted, only logged: late events (D1), types other than `emergency_vehicle`, unknown
cameras and cameras off the road network. An error while alerting is logged and does not
stop the consumer; the entry is acknowledged anyway, because the event is stored.

The sockets of the API process are kept in `live.drivers`. When the app reconnects, the new
socket replaces the old one, and the old socket's clean-up does not remove the new one.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The zone and selection tests need PostGIS through `DATABASE_URL`, and the event consumer
tests also need Redis through `REDIS_URL` (for Docker Compose: `redis://localhost:6379/0`);
they are skipped without them, and CI starts both services. Most tests roll their changes
back; the consumer tests empty `incidents`, `camera_status` and the two streams of the test
Redis before and after each test, the dashboard API tests empty `operators`, `cameras`
and `camera_status`, the driver API tests empty `drivers` and `driver_positions`, and the
alert socket tests also empty `alert_deliveries`, `incidents`, `road_edges` and `cameras`,
so do not point them at data you want to keep.

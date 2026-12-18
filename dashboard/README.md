# Operator Dashboard

Web dashboard for traffic operators: live camera map, alert cards, incident details, warning zone, density heat map, history and statistics (HLF-8).

**Jira epic:** S4PT-31 Operator Dashboard

## Setup

The dashboard starts with the rest of the system through `docker compose up --build` in
the repository root (see the root README). Open it through Caddy at **https://localhost**
(accept the local certificate once): Caddy forwards `/api` and `/ws` to the backend. The
nginx container on http://localhost:8080 serves only the files (`GET /health` returns
`{"status":"ok","service":"dashboard"}`); the login does not work there, because it has no
`/api`.

Create an operator account first (there is no sign-up page):

```bash
docker compose exec backend python -m app.operators add operator1
```

For development with hot reload (Node.js 24 LTS):

```bash
cd dashboard
npm ci
npm run dev        # http://localhost:5173
```

`npm run dev` forwards `/api` and `/ws` to the backend on http://localhost:8000
(`vite.config.js`), so start the backend too (`docker compose up backend` or
`uvicorn` as in `backend/README.md`).

`npm test` runs the unit tests (`src/*.test.js`, Node's built-in test runner; also in CI).

`package-lock.json` is the lock file; always commit it together with `package.json`.

## Login and camera map (S4PT-66)

- **Login (FR-34).** Nothing but the login is shown until the operator has logged in. The
  token is kept in memory only (not in `localStorage`, not in a URL), so reloading the page
  asks for the login again. When the token expires (8 hours by default) or the backend closes
  the WebSocket with `4001`, the dashboard returns to the login with a short notice.
- **Camera map (FR-35).** Leaflet with OpenStreetMap tiles; each camera is a dot coloured by
  its status (green online, red offline, grey no status yet), with the name and status in a
  tooltip and a popup, and the same information in the list next to the map. The tiles above
  the map count the cameras by status. The map shows "© OpenStreetMap contributors" (ODbL,
  `THIRD_PARTY_LICENSES.md`).
- **Live updates (D4).** The cameras are loaded with `GET /api/cameras` when the page opens
  and after every reconnect; status changes arrive over `/ws/operator` without reloading.
  The first WebSocket message is the token (`auth`); the connection reconnects on its own
  with a growing delay (1 s up to 15 s). A status only replaces one with an older `ts`, so
  the order in which REST and WebSocket answers arrive does not matter.
- **Alert cards (FR-36, S4PT-77).** Each new incident arrives over `/ws/operator` as an
  `alert_card` and is shown above the camera list, newest first: the vehicle (or the kind of
  incident), the camera, the time, the lanes if known, and whether the snapshot is stored
  yet. A new emergency-vehicle card plays a short sound (Web Audio, no sound file) and puts
  a thick ring around its camera on the map for 10 minutes. Late cards (older than 10 s when
  the backend received them, D1) are grey and say that no driver alert was sent. After the
  login and after every reconnect the backend sends the cards of the last 24 hours again;
  they are kept once per `event_id`, and a card older than 30 s plays no sound.
- **Source code (AGPL-3.0).** The footer links to the repository, as the licence decision
  requires for users who reach ATLAS over a network.

Not in this version: the summary tiles for active drivers and incidents today (FR-35), the
number of alerted drivers and the warning zone (FR-38, with S4PT-75), and the incident
details with the snapshot (FR-37); the vision service does not store snapshots yet (FR-05).

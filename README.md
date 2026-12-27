# ATLAS: Advanced Traffic & Location-aware Alert System

SE 4910 Senior Project – Yaşar University.

ATLAS analyses live traffic camera streams to detect emergency vehicles with active
beacons, accidents and stalled vehicles, and sends targeted, voice-first alerts to the
drivers who are affected. A web dashboard gives traffic operators a live view of the
detected events. Route planning with camera-aware rerouting is part of the scope with
lower priority.

Project documentation (Proposal, Statement of Work) is kept in Confluence; work is
tracked in Jira (project key **S4PT**).

## Repository structure

This is a monorepo: each sub-system has its own folder.

| Folder | Sub-system | Jira epic | Planned technology* |
| --- | --- | --- | --- |
| `vision-service/` | Camera stream processing, detection, tracking | S4PT-28 Vision Service | Python, YOLO-based models |
| `camera-replay/` | Recorded clips served as live camera streams (tests and demo) | S4PT-32 Data & Infrastructure | Python, FastAPI, OpenCV |
| `backend/` | Event pipeline, driver selection, alerts, routing, API | S4PT-29 Backend | Python, FastAPI, PostgreSQL/PostGIS |
| `mobile-app/` | Driver mobile application | S4PT-30 Mobile App | Flutter |
| `dashboard/` | Web dashboard for traffic operators | S4PT-31 Operator Dashboard | React |
| `data-infra/` | Dataset scripts, evaluation, deployment, CI | S4PT-32 Data & Infrastructure | Docker Compose |
| `simulation/` | SUMO simulation of the effect of ATLAS on ambulance travel time (NFR-23) | S4PT-32 Data & Infrastructure | SUMO, TraCI (Python) |
| `contracts/` | Shared API and event schemas used by more than one sub-system | – | OpenAPI / JSON Schema |
| `docs/` | Technical notes and diagrams that belong with the code; requirements mirrored from Confluence (`docs/requirements/`) | – | Markdown |

\*Technologies are the current plan and may change after a decision in a technical
meeting (see Statement of Work > Scope of Work > Technology note).

**Not stored in Git:** datasets, model weights, recorded camera footage, secrets.
Large files are kept outside the repository (see `data-infra/README.md`); secrets go
in a local `.env` file that is never committed (copy `.env.example`).

## Workflow (GitHub Flow)

1. Every piece of work starts from a Jira issue.
2. Create a branch from `main` named after the issue type and key:
   - `story/S4PT-<id>`, `task/S4PT-<id>`, `bug/S4PT-<id>` – for example `task/S4PT-39`.
3. Start every commit message with the issue key, for example
   `S4PT-39 Add repository structure`. Commits without an issue key are not linked to
   Jira.
4. Open a Pull Request to `main` using the PR template. At least one approving review is
   required; nobody pushes directly to `main`.
5. After the review the team leader of the current sprint merges the PR (advisor's rule);
   the branch is kept after the merge.

## Getting started

**Requirements:** Git and Docker with Docker Compose v2 (Docker Desktop on Windows and
macOS, Docker Engine on Linux). Nothing else is needed to run the system.

```bash
git clone https://github.com/SE-4910-Project-ATLAS/atlas.git
cd atlas
cp .env.example .env   # optional: change local values, never commit .env
docker compose up --build
```

The first start downloads the base images and takes a few minutes. When every service
reports `healthy` in `docker compose ps`, the system is running.

Caddy is the entry point: it serves the dashboard and forwards `/api` and `/ws` to the
backend over HTTPS. In development every service is also published on its own port
(`compose.override.yaml`, which `docker compose up` reads automatically):

| Service | URL | Check |
| --- | --- | --- |
| Caddy (entry point) | https://localhost | https://localhost/api/health (backend through Caddy) |
| Backend (FastAPI) | http://localhost:8000 | http://localhost:8000/health, API docs at `/docs` |
| Vision service | http://localhost:8001 | http://localhost:8001/health |
| Dashboard (React) | http://localhost:8080 | http://localhost:8080/health |
| Camera replay (optional) | http://localhost:8002 | http://localhost:8002/health, started with `--profile replay` (see below) |
| PostgreSQL/PostGIS | `localhost:5432` | user, password and database `atlas`; this machine only |
| Redis | `localhost:6379` | this machine only |

Stop the system with `docker compose down` (add `-v` to also delete the database and
Caddy volumes).
If a port is already in use, change it in `.env`; Caddy needs ports 80 and 443.

**HTTPS in development.** For `localhost` Caddy issues a certificate from its own local
CA, so the browser warns until that CA is trusted. To trust it, copy the root certificate
out of the container and import it as a trusted root (Windows: double-click it → Install
Certificate → Local Machine → Trusted Root Certification Authorities):

```bash
docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt caddy-root.crt
```

The CA is kept in the `caddy-data` volume, so this is needed only once. With `curl`, use
`-k` instead.

**Demo setup.** Only Caddy publishes ports (80 and 443); the backend, vision service,
dashboard, database and Redis are reachable only inside the Docker network:

```bash
docker compose -f compose.yaml up --build
```

On the demo machine, set `SITE_ADDRESS` in `.env` to its domain; Caddy then gets a
public certificate automatically (ports 80 and 443 must be reachable from the internet).

**GPU.** By default the vision service runs on the CPU, which is enough for
development. On a machine with an NVIDIA GPU and the NVIDIA Container Toolkit (SR-02),
start it with GPU access. Naming files with `-f` leaves out `compose.override.yaml`, so
this is the demo setup; add `-f compose.override.yaml` for the development ports:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

**Camera replay.** To test and demo without the third-party streams, the optional
`camera-replay` service serves recorded, blurred clips as MJPEG cameras. The clips stay
outside Git. Start it with `docker compose --profile replay up --build camera-replay`; see
`camera-replay/README.md` for adding clips and using the cameras in the vision service.

**Detection pipeline.** The vision service starts its cameras only when `ATLAS_CAMERAS_FILE`
is set in `.env`; the model weights and the camera file stay outside Git. How to run it with
and without a GPU, on a recorded clip and as a load test is in `vision-service/README.md`
("Running the detection pipeline").

**Mobile app.** The Flutter app is not part of Docker Compose; it runs on a phone or an
emulator. See `mobile-app/README.md`.

Each sub-system's own `README.md` explains how to run it outside Docker for development.

## Integration check: from a clip to the phone (S4PT-94)

These steps run the whole chain on one computer: a recorded clip → vision service → backend →
alert card on the dashboard and alert on a phone. The files that are not in Git (blurred clip,
model weights) are shared privately in the team.

1. **Files.** Put the clip with the ambulance in `replay-clips/izum-k54.mp4` and the weights in
   `models/`:

   - Required: `yolo11s.pt` and `ambulance-classifier.pt`.
   - Optional: `ambulance-classifier-2.pt` and `-3.pt` (without them one model scores the
     vehicles instead of the mean of three) and `beacon-classifier.pt` (without it the beacons
     are not checked, so FR-08 is not applied). The run of 27.12.2026 used all five files.

   Create `vision-config/cameras.local.toml`:

   ```toml
   [[camera]]
   id = "izum-k54"
   type = "mjpeg"
   url = "http://camera-replay:8002/cameras/izum-k54.mjpg"
   ```

2. **Settings** in `.env`: `ATLAS_CAMERAS_FILE=/config/cameras.local.toml` and
   `VISION_INSTALL_MODELS=true`.
3. **Start** the system: `docker compose --profile replay up --build -d`. The first build is
   slow: with `VISION_INSTALL_MODELS=true` it downloads PyTorch with the CUDA packages, several
   GB, even on a computer without a GPU. Do it on a fast connection and before the day of the
   test; later builds use the Docker cache.
4. **Data, only once per database.** Without the roads there is no warning zone and no driver
   is alerted. The last command asks for a password of at least 10 characters.

   ```bash
   docker compose exec backend python -m app.cameras
   docker compose exec backend python -m app.roads
   docker compose restart backend
   docker compose exec backend python -m app.operators add operator1
   ```

5. **Dashboard:** sign in at https://localhost (not on port 8080, which has no API).
6. **Phone:** build the app with the address of this computer and install it
   (`mobile-app/README.md`, "On a phone"). Start Driving Mode; it must show "Bağlı".
7. **Position:** the driver has to be ahead of the camera, so put the phone on a test point.
   Keep this running; it prints `1 phone(s) in the zone` and later the times of the alert:

   ```bash
   docker compose exec -T backend python - < scripts/integration_driver.py
   ```

   In PowerShell: `cmd /c "docker compose exec -T backend python - < scripts\integration_driver.py"`.
8. **Start the clip again** in a second terminal: `docker compose restart camera-replay
   vision-service`. When the ambulance is confirmed, the card appears on the dashboard and the
   alert on the phone. On a CPU the clip is processed slower than real time, so this can take
   some minutes: about 2.2 fps was measured on the CPU of one computer (S4PT-94, target 5).
   `http://localhost:8001/pipeline` shows the value of your computer.
9. **End:** `docker compose stop vision-service`. The clip repeats until you do this, and every
   repeat can raise a new alert, so the alert on the phone stays open. Keep the backend and
   Driving Mode running: about 4 minutes after the last alert it closes by itself.

## Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) checks every Pull Request to `main` and every
push to `main`. Only the sub-systems whose files changed are checked; a change to the
workflow or to `ruff.toml` checks everything.

| Job | Runs when these change | Checks |
| --- | --- | --- |
| Backend | `backend/` | `ruff check`, `ruff format --check`, `pytest` (Python 3.15.2 image) |
| Vision service | `vision-service/` | `ruff check`, `ruff format --check`, `pytest tests` (Python 3.15.2 image; also runs when `contracts/` changes, because the tests validate events against its schemas); the training tools in `vision-service/training/` are not checked, they have their own environment (see its README) |
| Camera replay | `camera-replay/` | `ruff check`, `ruff format --check`, `pytest tests` (Python 3.15.2 image) |
| Contracts | `contracts/` | `ruff`, schema and example tests (`pytest contracts`) |
| Dashboard | `dashboard/` | `npm run lint` (ESLint), `npm run build` |
| Mobile app | `mobile-app/` | `flutter analyze`, `flutter test` (Flutter 3.50.0) |
| Docker Compose | Compose files, `.env.example`, Dockerfiles, lock files | `docker compose config` (also with `compose.gpu.yaml`), then `docker compose --profile replay up --wait` and the four `/health` endpoints |
| Requirements | always | `ruff` and `pytest` for `scripts/`, then `python scripts/check_requirements.py` (source files, generated views, `Implements:` / `Tests:` notes; see `docs/requirements/README.md`) |
| CI result | always | Fails if any job above failed or was cancelled; skipped jobs count as passed |

**Branch protection.** Only **CI result** has to be set as a required status check for
`main` (Settings > Branches > `main` > Require status checks to pass). Because it always
runs and collects the other jobs, a Pull Request that touches only one sub-system is not
blocked by the skipped jobs of the others. Together with the existing rule of one
approving review, a Pull Request with a failing lint or test cannot be merged.

**Run the same checks locally** before pushing:

```bash
# Backend or vision service (in the sub-system folder, Python 3.15)
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && python -m pytest tests -q

# Camera replay: the same commands in camera-replay/ (pip install -r requirements.txt -r requirements-dev.txt)

# Contracts (in the repository root)
pip install -r contracts/requirements.txt ruff==0.17.6
ruff check contracts && python -m pytest contracts -q

# Requirements check (in the repository root, Python 3 standard library only)
python scripts/check_requirements.py

# Dashboard
cd dashboard && npm ci && npm run lint && npm run build

# Mobile app
cd mobile-app && flutter analyze && flutter test
```

`ruff format .` and `ruff check --fix .` fix most Python lint errors automatically.

## Versions

Versions follow the software version policy (Statement of Work > Standards & Special
Requirements, SR-16): the latest stable version when development started, pinned in
lock files and Docker image tags, and changed only through a reviewed Pull Request.

| Component | Version | Pinned in |
| --- | --- | --- |
| Python | 3.15.2 | `backend/Dockerfile`, `vision-service/Dockerfile`, `camera-replay/Dockerfile` |
| FastAPI / Uvicorn | 0.162.5 / 0.54.0 | `requirements.in`, lock file `requirements.txt` |
| PostgreSQL / PostGIS | 18 / 3.7 | `compose.yaml` (`postgis/postgis:18-3.7-alpine`) |
| Redis | 8.10.3 | `compose.yaml` |
| Node.js (LTS) | 24.22.3 | `dashboard/Dockerfile` |
| React / Vite | 19.3.1 / 8.3.8 | `dashboard/package.json`, lock file `package-lock.json` |
| nginx | 1.30.6 | `dashboard/Dockerfile` |
| Caddy | 2.11.9 | `compose.yaml` (`caddy:2.11.9-alpine`) |
| Flutter / Dart | 3.50.0 / 3.14.0 | `mobile-app/pubspec.yaml`, lock file `pubspec.lock` |
| ruff / pytest / httpx2 | 0.17.6 / 9.2.0 / 2.16.2 | `requirements-dev.in`, lock file `requirements-dev.txt` |
| ESLint | 10.15.0 | `dashboard/package.json`, lock file `package-lock.json` |
| GitHub Actions | checkout 7.0.1, setup-node 7.1.0, paths-filter 4.0.3, flutter-action 2.23.0; runner `ubuntu-24.04` | `.github/workflows/ci.yml` |

### Updating dependencies

- **Python:** change the version in `requirements.in`, then regenerate the lock file
  inside the pinned image so it matches the container:

  ```bash
  docker run --rm -v "$PWD/backend:/w" -w /w python:3.15.2-slim \
    sh -c "pip install -q -r requirements.in && pip freeze > requirements.txt"
  ```

  (use `vision-service` or `camera-replay` instead of `backend` for those services). The test and lint
  tools are in `requirements-dev.in`; regenerate `requirements-dev.txt` the same way with
  `pip install -q -r requirements.txt -r requirements-dev.in && pip freeze > requirements-dev.txt`.
- **Dashboard:** `npm install <package>@<version>` in `dashboard/` and commit
  `package.json` together with `package-lock.json`.
- **Base images:** change the tag in the Dockerfile or `compose.yaml` and update the table
  above in the same Pull Request.

## License

ATLAS is licensed under the GNU Affero General Public License, version 3 or later
(SPDX: `AGPL-3.0-or-later`); the full text is in [LICENSE](LICENSE). The vision service
uses Ultralytics YOLO11, which is AGPL-3.0, so the whole repository uses the same licence
(technical decision of 01.12.2026, S4PT-60).

AGPL-3.0 also covers software that is only used over a network: anyone who runs a changed
version of ATLAS as a service must offer its source code to the users. For this reason
the dashboard and the driver app get a "Source code" link to this repository
(S4PT-66, S4PT-65).

The licences of the third-party models, datasets, data sources and libraries are listed
in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Model weights, datasets and recorded
footage are not part of the repository and are not covered by its licence.

## Team

| Name | Student ID |
| --- | --- |
| Cemil Gökay Pekşen | 23070006028 |
| Eren Türkan | 22070006020 |
| İsmail Tekin | 23070006008 |
| Lokman Efe Demir | 23070006127 |
| Mehmet Ozan Kaya | 22070006046 |
| Salih Ağralı | 23070006007 |

Advisor: Korhan Karabulut

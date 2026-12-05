# Data & Infrastructure

Dataset scripts, annotation exports, evaluation, deployment setup (Docker Compose) and CI (HLF-10).

## Large files

Datasets, model weights and recorded footage are **not** committed to Git. Store them in the team's shared storage and keep only scripts, configuration and small samples here. If versioning of large files is needed, the team decides on Git LFS or DVC in a technical meeting.

## Recorded test footage (S4PT-51)

Test clips of the pilot cameras are recorded with `python -m app.recording.record` in
`vision-service/` (see "Recording blurred test footage" in `vision-service/README.md`).
The recording follows this data handling rule (KVKK; FR-42, NFR-21, SR-07; Standards &
Special Requirements, Table 1.2):

1. **Nothing unblurred is stored.** Every frame is blurred in memory before it is
   written: whole people (RF-DETR person boxes) and licence plates are pixelated. The
   original frame is never written to disk. Only frames on which the detectors ran are
   written, so a moving person or plate is never stored under an older blur box.
2. **Where.** Clips are stored outside Git, on the computer of the team member who
   records, in a folder only their user account can read (for example
   `C:\Users\<you>\ATLAS-recordings`). They are shared only with the six team members;
   the shared location is added here when the team chooses it. Camera addresses stay
   in `cameras.local.toml`, which is never committed.
3. **How long.** Clips are kept for **30 days** – in development and in the live system
   alike, the same period as incident snapshots (FR-43). Every recording first deletes
   the clips older than 30 days (by the start time in their sidecar), and
   `--purge` does the same without recording. Clips needed later are recorded again.
4. **Checking.** After recording, frames of every clip are checked by eye (20 random
   frames plus every frame with a detection). A clip in which a readable face or plate
   is found is deleted at once, and the cause is fixed before recording again.
5. **Model comparison frames.** To compare detectors, a few original frames may be kept
   for hand counting; they stay outside Git and are deleted the same day.

**Jira epic:** S4PT-32 Data & Infrastructure

## Camera replay (S4PT-64)

The optional `camera-replay` service (`camera-replay/`) serves the recorded clips as live
MJPEG cameras for tests and the demo. It mounts the clip folder read-only, does not copy or
write clips and logs only camera ids, clip names and sending times. The 30-day rule above
applies to the clips in the replay folder as well. See `camera-replay/README.md`.

## Setup

The Docker Compose files are in the repository root, so that one command starts the
whole system (D7, NFR-25):

- `compose.yaml` – database (PostgreSQL/PostGIS), Redis, backend, vision service and
  dashboard, with health checks and start-up order.
- `compose.gpu.yaml` – optional override that gives the vision service access to an
  NVIDIA GPU.
- The `camera-replay` service of `compose.yaml` has the Compose profile `replay` and is
  only started with `--profile replay`.

See the root README for the commands.

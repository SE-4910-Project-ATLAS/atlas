# Camera Replay

Serves recorded, blurred clips (S4PT-51) as live MJPEG cameras, like a real camera (I1 of
the System Architecture, Section 7). The demo and the tests then do not depend on the
third-party streams, which drop and arrive in bursts (S4PT-50).

**Jira:** S4PT-64 · **Epic:** S4PT-32 Data & Infrastructure

- The vision service has no special code for recordings: a replayed camera is one more
  `type = "mjpeg"` entry in its camera list.
- Every connection starts at the first frame and plays in real time at the frame rate of
  the clip. Playing the same clip twice gives the same frames in the same order.
- The sending time of every frame is logged (NFR-09 measurements on replays).
- Clips stay outside Git and are mounted read-only; the service never writes a clip.

## Start the replay

1. Put the clips in a folder on your computer (see "Add a clip"). It stays outside Git.
2. Tell Compose where the folder is, in your `.env` (copy `.env.example`) or in the shell:

   ```
   REPLAY_CLIPS_PATH=C:\Users\<you>\ATLAS-replay-clips
   ```

   Without it, Compose uses `./replay-clips` in the repository root (ignored by Git).
3. Start the service in the repository root (it is optional, so it has a Compose profile):

   ```bash
   docker compose --profile replay up --build camera-replay
   ```

4. Check it: http://localhost:8002/health and http://localhost:8002/cameras (the cameras
   found in the folder). Open `http://localhost:8002/cameras/<id>.mjpg` in a browser or
   VLC to watch a camera.

In the development setup the service is published on port 8002 (`REPLAY_PORT` in `.env`).
In the demo setup (`-f compose.yaml`) it is only reachable inside the Docker network, as
`http://camera-replay:8002`.

## Add a clip

Copy the clip into the clip folder; no restart is needed, the folder is read on every
request.

| In the clip folder | Camera `<id>` | Plays |
| --- | --- | --- |
| `izum-002.mp4` | `izum-002` | this one clip |
| `izum-002/` with `*_20261130T071800Z.mp4`, … | `izum-002` | all clips of the folder, one after the other, in the order of their names (the recording tool names clips `<camera>_<UTC start time>.mp4`, so this is time order) |

The camera id is the file name without `.mp4`, or the folder name; it may contain letters,
digits, `.`, `_` and `-`. Clips lying directly in the folder are one camera each, so put the
clips of one camera together in a folder. Clips of the İZUM cameras that only show a frozen
low-resolution stream (S4PT-51, "Frozen stream") are no use for tests: leave them out.
Other files, such as the `.json` sidecars of the recording tool, are ignored. `.mp4`,
`.avi`, `.mkv` and `.mov` files are read.

A camera plays forever: after the last clip the first one follows (`?loop=false` plays the
clips once and ends the stream).

## Use a replayed camera in the vision service

Add the camera to your camera file (never committed, see `vision-service/README.md`):

```toml
[[camera]]
id = "replay-izum-002"
type = "mjpeg"
url = "http://camera-replay:8002/cameras/izum-002.mjpg"   # inside Docker
# url = "http://localhost:8002/cameras/izum-002.mjpg"     # vision service run outside Docker
```

The stream reader of S4PT-50 reads it like a real camera. For example, the measurement
tool gives the frame rate of a replay (it equals the frame rate of the clip):

```bash
python -m app.ingest.measure --config cameras.local.toml --camera replay-izum-002 --duration 60
```

## Sending times

The service writes one CSV file per start, `frames-<UTC start time>.csv`, to the `/logs`
volume (`replay-logs`), with one row per frame sent:

| Column | Meaning |
| --- | --- |
| `stream_id` | one connection of one client (`s1`, `s2`, …) |
| `camera_id` | the replayed camera |
| `frame_index` | number of the frame in the stream, from 0 |
| `clip`, `clip_frame` | file name of the clip (never a path) and the number of the frame in it |
| `sent_at` | UTC time at which the frame was handed to the network layer |

A stream reader sees the same frames in the same order, so the n-th frame it reads after it
opened the connection is the row with `frame_index` n−1 of that stream. Every part of the
stream also carries the headers `X-Frame-Index` and `X-Sent-At`, which an HTTP client (not
OpenCV) can read. Copy the log out of the volume:

```bash
docker compose cp camera-replay:/logs ./replay-logs
```

A log of 16 streams at 10 fps grows by about 45 MB per hour; delete the volume with
`docker compose --profile replay down --volumes` when it is not needed.

## Data handling

The clips are the blurred recordings of S4PT-51 and follow the data handling rule in
`data-infra/README.md` (stored outside Git, deleted after 30 days). The replay mounts the
folder read-only and does not copy clips; if you copy clips into another folder for the
replay, that folder follows the same rule. The log contains camera ids, clip names and
times only, never stream addresses or paths.

## Limits

- Only MJPEG is served. The bursts of the İBB HLS streams are not reproduced; HLS can be
  added if a test needs it.
- Every open stream uses one worker thread; the service allows up to 128 streams (the
  load test of S4PT-61 needs 16).
- A clip is decoded and encoded again for every stream, so a replay uses CPU in proportion
  to the number of streams.
- The frames are JPEG images made from the clip, so they are not the original bytes of a
  camera; the vision service sees the same pixels as in the clip.

## Run outside Docker (development)

```bash
cd camera-replay
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
REPLAY_CLIPS_DIR=/path/to/clips REPLAY_LOG_DIR=./logs uvicorn app.main:app --port 8002
```

Without `REPLAY_LOG_DIR` the sending times are not logged. Tests and lint (Python 3.15):

```bash
ruff check . && ruff format --check . && python -m pytest tests -q
```

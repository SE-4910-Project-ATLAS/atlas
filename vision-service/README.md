# Vision Service

Reads traffic camera streams, detects and tracks vehicles, recognises emergency vehicles and active beacons, estimates density, and detects accidents and stalled vehicles (HLF-1 – HLF-4). Separate models are used for separate tasks.

**Jira epic:** S4PT-28 Vision Service

## Setup

The vision service starts with the rest of the system through `docker compose up --build`
in the repository root (see the root README). It listens on port 8001; `GET /health`
returns `{"status": "ok", "service": "vision-service"}`.

By default it runs on the CPU. On a machine with an NVIDIA GPU and the NVIDIA Container
Toolkit, add `compose.gpu.yaml` to give it GPU access (see the root README).

To run it outside Docker during development (Python 3.15):

```bash
cd vision-service
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8001
```

`requirements.txt` is the lock file. PyTorch and Ultralytics are not in it: they are large
and only needed to run the detection pipeline with the real models (`requirements-models.in`,
see "Running the detection pipeline").


## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests -q
```

The tests of `training/` have their own environment (see `training/README.md`).

## Running the detection pipeline (S4PT-61)

The pipeline reads the cameras of the camera file and, for every vehicle track, decides
whether it is an ambulance (FR-06, UC-2.1, stages S1 to S4 of the Vision Pipeline
Definition). One event per ambulance track goes to the Redis stream `atlas:events`
(interface I2, `contracts/schemas/i2-event.schema.json`, schema version 2).

**Chain** (the final system of S4PT-52, `training/RESULTS.md` section 5):

1. COCO YOLO11s finds cars, buses and trucks (960 px) and ByteTrack tracks them.
2. The crop classifier (YOLO11s-cls, 224 px) gives p(ambulance) for each vehicle in each
   processed frame.
3. A track is an ambulance when it has at least 5 frames and the mean of its
   p(ambulance) is at least 0.7. A track that meets this where an earlier alarm was raised
   in the last 30 minutes (same place, same size) is held back, so a parked ambulance
   does not alarm again and again.
4. The event is published once, when the track is confirmed. `event_id` is new,
   `track_id` is `<UTC start of the run>-<tracker id>`, `ts` is the time the confirming
   frame was read, `confidence` is the mean score of the track. `speed`, `direction`
   and `beacon_confidence` (FR-05, FR-07) and `snapshot_id` are `null` for now.
5. Rate (NFR-02): a stream is processed at 5 frames per second, at 12.5 for 3 seconds
   while a vehicle with p(ambulance) of at least 0.3 is in view. A stream that delivers
   less than 5 frames per second (İZUM: about 5) is processed completely.

The values are in `app/pipeline/settings.py`. The camera ids must be written as in the
events (lower-case letters, digits and single hyphens, for example `izum-001`); the
pipeline refuses other ids when it starts.

### Model weights

The weights are not in Git (licence: Ultralytics and the trained weights are AGPL-3.0,
see `training/RESULTS.md` section 12). They are read from the folder in `ATLAS_MODELS_DIR`
(default `models/` in the working directory; the recording tool keeps its detectors in
the same folder under other names):

| File | What | From |
| --- | --- | --- |
| `yolo11s.pt` | COCO vehicle detector | the Ultralytics release (`training/atlas_training/download.py` fetches it into `training/weights/`) |
| `ambulance-classifier.pt` | crop classifier `crops_v5g` | `training/runs/cls/crops_v5g/weights/best.pt` of the S4PT-52 author, renamed |

### Run it on a recorded clip, without Docker

Use the environment of `training/` (Python 3.14, PyTorch, Ultralytics; see its README). It
has everything the command needs, so no further installation is necessary.

```bash
cd vision-service
cp cameras.example.toml cameras.local.toml     # keep only the recorded-example entry, set its path
training/.venv/Scripts/python -m app.pipeline --config cameras.local.toml \
    --camera recorded-example --models-dir models --events-file events.jsonl
```

(Linux and macOS: `training/.venv/bin/python`.) A `file` camera is replayed at real-time
speed and the run ends with the clip; the summary lists frames read and processed per
second and events. `events.jsonl` has one I2 event per line. Add `--redis-url
redis://localhost:6379/0` to publish to a running Redis (`docker compose up redis`; the
development ports are on 127.0.0.1) and read it back:

```bash
docker compose exec redis redis-cli XRANGE atlas:events - +
```

`--device cuda:0` or `--device cpu` chooses the processor; without it PyTorch uses the GPU
if there is one.

### Run it in Docker

The service starts the cameras only if `ATLAS_CAMERAS_FILE` names a camera file; without
it, the container answers `/health` and nothing else. Put the weights and the camera
file in folders outside Git and give their paths in `.env` (see `.env.example`):

```
ATLAS_MODELS_PATH=C:/atlas/models           # yolo11s.pt, ambulance-classifier.pt
ATLAS_CONFIG_PATH=C:/atlas/vision-config    # cameras.local.toml
ATLAS_CAMERAS_FILE=/config/cameras.local.toml
```

- **With an NVIDIA GPU** (NVIDIA driver and Container Toolkit on the host):
  `docker compose -f compose.yaml -f compose.gpu.yaml up --build`. This installs PyTorch
  and Ultralytics in the image (several GB, the first build is slow) and sets
  `ATLAS_DEVICE=cuda:0`.
- **Without a GPU:** set `VISION_INSTALL_MODELS=true` in `.env` and start with
  `docker compose up --build`. The detector then runs on the CPU, which is slow and
  fine for a short test, not for many streams. The PyTorch wheel installed is the same
  as for the GPU (it is large); a CPU-only wheel can be used later if the image size matters.
- **Without the real models** (development of everything else): leave `ATLAS_CAMERAS_FILE`
  empty.

`GET http://localhost:8001/pipeline` lists, for every camera, the frames read and
processed, the processed frames per second, the events and the errors.

If Redis does not answer, the events wait in memory (the newest 1000) and are sent in
order when it is back; a frame that fails is counted as an error and the camera goes on.

### Camera status (S4PT-74)

When the stream of a camera stops or comes back, the service writes an I3 message
(`contracts/schemas/i3-camera-status.schema.json`) to the Redis stream
`atlas:camera-status`; the backend keeps the latest status of each camera and the
dashboard map shows it (FR-02). `ts` is the time of the change.

- **Online** when the first frame arrives, also after a reconnect. **Offline** when a
  stream cannot be opened, when it ends (the server closes it), or when it gives no frame
  for 10 s (the read timeout of the reader). When the service stops, every stream camera
  is reported offline and the messages are sent before the service ends: the service waits
  up to 30 s for the readers, because a reader can be blocked for 10 s in a read or an
  open, and Compose gives it 40 s (`stop_grace_period`) before it kills it. If the service
  is killed instead, nothing is sent and the dashboard keeps the last status. A recorded
  `file` camera is not reported offline at the end of the clip.
- The reader tries to reconnect after 1, 2, 4, 8 and then every 15 s, and gives up opening
  after 10 s, so a camera is online again at most about 25 s after its stream is back
  (NFR-03 allows 30 s).
- The messages are sent by their own thread, so a slow Redis does not hold up a camera.
  If Redis does not answer, the latest status of each camera waits and is sent when Redis
  is back (older unsent changes of the same camera are dropped; the backend keeps only the
  latest anyway). The error is logged once per outage, without the Redis address.
- With `python -m app.pipeline`, the status is published only with `--redis-url`.

NFR-03 asks that a stopped stream is shown offline on the dashboard within 15 s: a stream
whose server closes it is reported at once, a stream that only stops sending after the
10 s read timeout. The camera id must also be in the backend's `cameras` table
(`python -m app.cameras`, see `backend/README.md`), or the map does not show it. To check
it, stop a stream of the `camera-replay` service and watch the dashboard map, and read the
stream back with:

```bash
docker compose exec redis redis-cli XRANGE atlas:camera-status - +
```

### Load test (NFR-02, SR-02)

`app.pipeline.loadtest` runs many streams at once and reports the processed frames per
second of every stream, and CPU, RAM and GPU use. Serve recorded clips with the
`camera-replay` service (S4PT-64, `docker compose --profile replay up camera-replay`)
and add them as `mjpeg` cameras; the replay loops, so the streams do not end. If the
camera file has fewer entries than `--streams`, the first one is repeated.

```bash
python -m app.pipeline.loadtest --config cameras.local.toml --streams 16 \
    --duration 600 --csv load.csv --device cuda:0
```

The result states whether every stream reached 5 frames per second (NFR-02), or the
lowest rate measured, and the GPU, CPU and RAM use for the sizing point SR-02. Run it on
the reference GPU (SR-01, 8 GB VRAM) and report the numbers in the Pull Request and on
the Standards & Special Requirements page. CPU and RAM are those of the service process
(`psutil`); the GPU is read with `nvidia-smi`.

### Tests

The tests of the pipeline use stand-ins for the models, so they run without PyTorch or
weights. They check every published event against `contracts/schemas/i2-event.schema.json`
and every camera status against `i3-camera-status.schema.json` (this is why `contracts/**`
is in the path filter of the vision job in CI). A test with a
real Redis runs if a `redis-server` program is installed and is skipped otherwise.

## Measuring the real frame rate of a camera (S4PT-50)

1. Copy `cameras.example.toml` to `cameras.local.toml` and put the camera addresses in it.
   `*.local.toml` is ignored by Git. Never commit camera addresses.
2. Run the measurement (10 minutes by default):

```bash
python -m app.ingest.measure --config cameras.local.toml --camera <id> --duration 600 --csv results.csv
```

The result lists the frame rate, frame intervals, stalls and status changes (online or
offline). Only the delay of the first frame is reported: a third-party stream carries no
reference clock, so the end-to-end delay cannot be measured. HLS players deliver frames
in bursts, so use a long measurement and the per-minute rates for HLS streams.

### Measuring with FFmpeg

`app.ingest.measure_ffmpeg` takes the same options and reports the same values, but
reads the stream with the FFmpeg program instead of OpenCV. Use it to check whether a
problem comes from the stream or from the reader. FFmpeg must be installed, or pass
`--ffmpeg <path>`.

```bash
python -m app.ingest.measure_ffmpeg --config cameras.local.toml --camera <id> --duration 600 --warmup 30
```

### Camera types and recorded video

Every `[[camera]]` entry in the configuration file has an `id`, a `type` and a `url`.
The types are `mjpeg` (İZUM streams), `hls` (İBB streams) and `file`. For `file`, `url` is
the path of a video file. The file is replayed at real-time speed like a live stream, and
the reader stops when the file ends.

### Replayed clips

A recorded clip can be served as a live camera by the `camera-replay` service (S4PT-64):
add it as a `type = "mjpeg"` camera (the entry is shown in `camera-replay/README.md`).
The service has no special code for it.

### Frame timestamps

The timestamp of a frame is the UTC time at which the service read it, not the time at
which the camera captured it.

## Recording blurred test footage (S4PT-51)

`app.recording.record` records a camera of the camera file as video clips in which
people and licence plates are blurred. Every frame is blurred in memory before it is
written, so no unblurred footage is ever stored. The data handling rule (where clips are
kept, 30 days, checking) is in `data-infra/README.md`.

**Environment.** The detectors run with ONNX Runtime, which has no Python 3.15 package
yet, so recording uses Python 3.14 (Windows lock file):

```bash
cd vision-service
py -3.14 -m venv .venv-recording
.venv-recording\Scripts\activate
pip install -r requirements-recording.txt
```

**Record.** The first run downloads the two detector models (about 128 MB) into
`models/` and checks them against the pinned SHA-256:

```bash
python -m app.recording.record --config cameras.local.toml --camera ibb-002 --duration 5400 --out C:/Users/<you>/ATLAS-recordings
```

- `--duration` stops after this many seconds (default 5400 = 1.5 h); Ctrl+C stops earlier
  and keeps the open clip.
- `--segment` (default 300 s) cuts the recording into clips; a stream drop also starts a
  new clip.
- `--detect-every` (default 3) runs the detectors on every third frame, and **only those
  frames are written**. On the frames in between, a moving person or plate can already be
  outside the boxes of the last detection, so they are never stored. The clip still keeps
  real time (each written frame is repeated until the next one); it is only less smooth.
- `--purge` only deletes clips older than 30 days (this also happens before every recording).

Each clip `<camera>_<UTC start>.mp4` has a JSON sidecar with the camera, the time span,
the frame size, the number of frames, the processing rate, the people and plates
detected and the model names. The stream address is never written. The sidecar is
written when the clip starts and updated when it is closed, so a clip whose recording was
killed hard is still deleted after 30 days.

**Stop after the first ambulances.** `--stop-after-ambulances 2 --ambulance-classifier
<crops_v5g best.pt>` counts ambulances with the two-stage recognition of S4PT-52 on the
original frame and stops after that many different ambulances; their times are listed in
the sidecar (`ambulances`). This also needs the training environment
(`training/requirements.txt`: PyTorch, Ultralytics) and the classifier weights, which are
not in Git (ask the S4PT-52 author).

**Choosing the detectors.** `python -m tools.compare_blur_detectors` compares the
candidate detectors on a folder of sample frames (see its docstring). Results and
licences: Confluence note "Recorded Test Footage (S4PT-51)".

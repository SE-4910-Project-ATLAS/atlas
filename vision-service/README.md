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
whether it is an ambulance with its beacons on (FR-06, FR-07, FR-08, UC-2.1, stages S1 to
S5 of the Vision Pipeline Definition). One event per ambulance track goes to the Redis stream `atlas:events`
(interface I2, `contracts/schemas/i2-event.schema.json`, schema version 2).

**Chain** (the final system of S4PT-52, `training/RESULTS.md` section 5):

1. COCO YOLO11s finds cars, buses and trucks (960 px) and ByteTrack tracks them.
2. The crop classifier (YOLO11s-cls, 224 px) gives p(ambulance) for each vehicle in each
   processed frame.
3. A track is an ambulance when it has at least 5 frames and the mean of its
   p(ambulance) is at least 0.7. A track that meets this where an earlier alarm was raised
   in the last 30 minutes (same place, same size) is held back, so a parked ambulance
   does not alarm again and again.
4. Beacons (FR-07, FR-08, S4PT-68): the beacon classifier (YOLO11s-cls, padded 224 px
   crop, trained on Turkish ambulances only) gives p(beacon on) for each vehicle with
   p(ambulance) of at least 0.3. A frame counts as lit when p(beacon on) is at least 0.7.
   `beacon_confidence` is the highest share of lit frames among the last 25 scored frames,
   over the track so far; the beacons are active when, at some point with at least 3
   scored frames, more than 20 % of them were lit (the rule measured in S4PT-68, decided
   once per track). A confirmed ambulance whose beacons are not active waits
   and sends nothing (FR-08); its event goes out when the beacons come on while it is in
   view.
5. The event is published once, when the track is confirmed and its beacons are active.
   `event_id` is new, `track_id` is `<UTC start of the run>-<tracker id>`, `ts` is the
   time the deciding frame was read, `confidence` is the mean score of the track,
   `beacon_confidence` is the share above. `speed` and `direction` (FR-05) and
   `snapshot_id` are `null` for now.
6. Rate (NFR-02): a stream is processed at 5 frames per second, at 12.5 for 3 seconds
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
| `ambulance-classifier.pt` | crop classifier `crops_v5u` (seed 0) | `training/runs/cls/crops_v5u/weights/best.pt` of the S4PT-69 author, renamed |
| `ambulance-classifier-2.pt`, `ambulance-classifier-3.pt` | seeds 1 and 2 of `crops_v5u` | `training/runs/cls/crops_v5u_s1/` and `crops_v5u_s2/`, `weights/best.pt`, renamed |
| `beacon-classifier.pt` | beacon on/off classifier `beacon_v2_crop` | `training/runs/cls/beacon_v2_crop/weights/best.pt` of the S4PT-68 author, renamed |

p(ambulance) of a vehicle is the mean of `ambulance-classifier.pt` and every
`ambulance-classifier-<n>.pt` in the folder (the chosen system of S4PT-69 is the mean of
the three v5u seeds; with only the first file the service runs one seed). Other names, such
as a backup `ambulance-classifier-old.pt`, are left out with a warning. Then the livery gate sets it to 0 for a daylight crop that is too
yellow for a Turkish ambulance (taxis; `app/pipeline/livery.py`, `livery_gate` in
`PipelineSettings`).

Without `beacon-classifier.pt` the pipeline still runs, but it logs a warning that FR-08 is
not applied: every confirmed ambulance is sent and `beacon_confidence` is `null`. This
keeps demos and load tests without the beacon weights working; a real run must have them.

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

### Run it on many recorded clips, in recording time (S4PT-89)

To count alarms per camera on blurred recordings, the clips do not have to be replayed in
real time:

```bash
training/.venv/Scripts/python -m app.pipeline.recorded D:/atlas-recordings/ibb-s269_*.mp4 \
    --models-dir models --device 0 --out D:/atlas-runs/ibb-s269
```

The clips of each camera (id = file name before the first `_`, or `--camera`) go through one
pipeline in the order of their start, with the frame times of the recording (sidecar start
plus position in the clip), so the place memory and the beacon vote carry over between
clips as in the service. `--out` (outside Git) gets `alarms.jsonl` (one line per confirmed
track: clip, second, mean p, beacon confidence, `event` if it is sent or `no_beacon` if
FR-08 holds it back), `alarms/<n>.jpg` (the frame with the box, for the eye check) and
`density.jsonl` (the traffic density of each minute, I3b, S4PT-81) and `summary.json`
(`run`: the weights with the first 12 digits of their SHA-256 and every pipeline setting;
`cameras`: hours, frames, alarms and density messages per camera). `--livery-gate off` (or
another share) runs the same clips without the gate, to report its effect. On an RTX 4070
Laptop GPU about 3 times faster than real time on the 10 fps İBB clips and 5 times on 30
fps clips.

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

### Traffic density (S4PT-81, HLF-3)

From the tracked vehicles the service reports, for each camera and minute, an I3b message
(`contracts/schemas/i3b-density.schema.json`) on the Redis stream `atlas:density`:

- `vehicle_count` (FR-09): the vehicles that crossed the camera's counting line in the
  minute. The line is `count_line` of the camera entry (`cameras.example.toml`): two
  points as fractions of the image, drawn across the lanes of the road segment. Each track
  is counted once, when the bottom centre of its box crosses the line between two
  processed frames. Without a line every track seen in 3 processed frames is counted,
  which counts parked vehicles, side roads and a vehicle whose track is lost and found
  again under a new id too, so a camera used for the density needs a line.
- `relative_speed`: how fast the tracked vehicles (with a line: the counted ones) move in
  the image, in box heights per second (the movement of the box centre between a track's
  first and last frame of the minute, divided by its box height). A far vehicle moves
  fewer pixels but has a smaller box, so the value depends little on the distance; it can
  be compared between minutes of one camera, not between cameras. A vehicle that stands still gives about 0.
- `avg_speed_kmh` and `congestion` (FR-10) are `null`: km/h needs a calibration of each
  camera (image distances to metres), and the level needs km/h and the free-flow speed.
- `observed_s`: the seconds of the minute with processed frames (pauses of more than 2 s
  are not counted), so a minute in which the stream dropped can be recognised. A minute
  without any frame gives no message; the open minute is sent when the camera stops.

**Manual check (S4PT-81).** One minute of a blurred İBB clip (ibb-003, 30.11.2026,
12:24–12:25 UTC, `python -m app.pipeline.recorded`): about 42 vehicles passed on the main
road by eye (cars, buses and trucks; not exact, see below). Without a line the service
counted 114, with the line `0.02,0.70,0.47,0.70` across the main road 25. With the line
the count is about 40 % too low, so NFR-06 (±10 %) is not met yet. The reason is the
recording, not only the counter: the recording tool processed only about 2.6 frames per
second while it blurred them, so the clip jumps every few seconds; the tracker then loses
every vehicle and gives it a new id, and a vehicle that crosses the line during a jump is
never seen crossing it. The same jumps made the count by eye uncertain. Lines at other
heights (0.40 to 0.80 of the image) gave 22 to 27.

To check the counter without these jumps, one minute of a free stock video was counted as
well (Pexels 854671: fixed camera, daylight, 25 fps, one direction, two lanes; line
`0.28,0.65,0.95,0.65`): 31 vehicles by eye, 30 by the service (-3 %). This is one minute of
an easier scene and not one of our cameras, so it checks the counting method only. The full
NFR-06 check (10 random 5-minute segments) is still open and needs footage of our cameras
without these jumps, for example a live stream.

The message of a minute is sent with the first frame of the next minute (NFR-07: at least
every 60 s). The minutes are aligned to the clock, so all cameras report the same minutes.
To compare the counts with a count by eye on a recorded clip (NFR-06: ±10 %), use
`python -m app.pipeline.recorded` (above): it writes `density.jsonl` to `--out`, with the
minutes in recording time, so a minute of the file is a minute of the clip (second in the
clip = `ts` minus the clip start minus 60 s); `--count-line x1,y1,x2,y2` sets the
counting line. `python -m app.pipeline` with a `file` camera
uses the time of the run instead: on a computer slower than real time a minute of the run
covers less than a minute of the clip. There `--density-file density.jsonl` writes the
messages to a file.

The backend does not read `atlas:density` yet; storing it and the heat map (FR-40) come
later.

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
weights. They check every published event against `contracts/schemas/i2-event.schema.json`,
every camera status against `i3-camera-status.schema.json` and every density message
against `i3b-density.schema.json` (this is why `contracts/**`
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
  and keeps the open clip. A stop request from outside (SIGTERM; on Windows also closing
  the console, logging off or shutting down) is handled the same way, so the open clip
  stays readable; only a hard kill ("End task") loses it.
- `--segment` (default 300 s) cuts the recording into clips; a stream drop also starts a
  new clip.
- `--detect-every` (default 3) runs the detectors on every third frame, and **only those
  frames are written**. On the frames in between, a moving person or plate can already be
  outside the boxes of the last detection, so they are never stored. The clip still keeps
  real time (each written frame is repeated until the next one); it is only less smooth.
- `--purge` only deletes clips older than 30 days (this also happens before every recording).
- `--device` chooses where the detectors run: `auto` (default, as before), `cpu` or `cuda`.
  On the CPU the two detectors take about 225–350 ms per 1280×720 frame, so with
  `--detect-every 1` only about 3 frames/s are written, below the 5 frames/s that the
  service reads (NFR-02). On an NVIDIA GPU they take about 40 ms (RTX 4070 Laptop GPU,
  01.12.2026), so every frame up to `--fps` is blurred and written. The sidecar names the
  provider that ran (`models.onnx_provider`); `cuda` stops at the start if the GPU cannot
  be used, instead of falling back to the CPU without notice.
- If a detector fails on a frame (for example a CUDA error), the recording **stops**: the
  frame is not written, the open clip is closed, and the error is in the log. The detector
  library only logs such errors and reports "no boxes", which would write the frame
  unblurred; on 06.12.2026 this happened for an hour on both İBB cameras before the fix (those clips were
  deleted on 11.12.2026).

**GPU environment (optional).** A second environment with `onnxruntime-gpu`; the CUDA and
cuDNN libraries come as pip packages (about 3 GB), no separate CUDA install is needed:

```bash
py -3.14 -m venv .venv-recording-gpu
.venv-recording-gpu\Scripts\activate
pip install -r requirements-recording.txt
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"
python -m app.recording.record --config cameras.local.toml --camera ibb-002 --detect-every 1 --device cuda --duration 86400 --out C:/Users/<you>/ATLAS-recordings
```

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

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

The detection libraries are added to `requirements.in` when the detection stage is
implemented (the models were chosen in S4PT-52); `requirements.txt` is the lock file.


## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests -q
```

The tests of `training/` have their own environment (see `training/README.md`).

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
  unblurred; on 06.12.2026 this happened for an hour on both İBB cameras before the fix.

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

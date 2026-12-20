"""Run the camera pipeline on recorded clips, in recording time (S4PT-89).

    python -m app.pipeline.recorded D:/atlas-data/recordings/ibb/ibb-s269_*.mp4 \
        --models-dir models --out runs/s89/ibb-s269

The clips of one camera go through one `CameraPipeline` in the order of their start, as
if the camera had run without breaks: the place memory (30 min) and the beacon vote carry
over from one clip to the next, as they would in the service. Every frame gets the time
at which it was recorded (start in the clip's JSON sidecar of the recording tool, plus
its position in the clip), so the processing rate (5 / 12.5 frames per second), the track
rule and the beacon vote see the same times as on the live stream. Unlike
`python -m app.pipeline` with a `file` camera, the clips are not replayed in real time.

A clip without a sidecar (a video that was not made by the recording tool) starts where
the previous one ended. The camera id is the part of the file name before the first "_",
or --camera.

Written to --out (outside Git; recordings and images are never committed):

- `alarms.jsonl`: one line per alarm: the clip, the second in the clip, the track, the mean
  p(ambulance), the beacon confidence, and whether the alarm needed the beacon check
  (`event`: it would be sent; `no_beacon`: confirmed, but its beacons were never on, so the
  service sends nothing, FR-08).
- `alarms/<n>.jpg`: the frame of each alarm with the box drawn, for the eye check.
- `density.jsonl`: the traffic density (I3b, S4PT-81) of each camera and minute of recording
  time, for example to compare the vehicle count of a minute with a count by eye.
- `summary.json`: `run`, the weights (file name and SHA-256 prefix) and every pipeline
  setting the numbers were made with; `cameras`, the hours, frames and alarms with and
  without the beacon check of each camera.

--livery-gate sets the livery gate share (default 0.10) or turns the gate off (`off`), to
report the alarms with and without it on the same clips.
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from app.ingest.config import parse_count_line
from app.ingest.models import CountLine, Frame
from app.pipeline.beacon import beacon_of
from app.pipeline.camera import CameraPipeline
from app.pipeline.models import Box, TrackedVehicle, VehicleTracker
from app.pipeline.settings import PipelineSettings

logger = logging.getLogger(__name__)

DEFAULT_FPS = 25.0


@dataclass(frozen=True)
class Clip:
    path: Path
    camera_id: str
    start: datetime | None  # from the sidecar; None without one


@dataclass
class CameraResult:
    camera_id: str
    clips: int = 0
    seconds: float = 0.0
    frames_seen: int = 0
    frames_processed: int = 0
    alarms: list[dict[str, Any]] = field(default_factory=list)
    density: list[dict[str, Any]] = field(default_factory=list)  # I3b messages

    def summary(self) -> dict[str, Any]:
        events = sum(a["kind"] == "event" for a in self.alarms)
        hours = self.seconds / 3600
        return {
            "camera_id": self.camera_id,
            "clips": self.clips,
            "hours": round(hours, 3),
            "frames_seen": self.frames_seen,
            "frames_processed": self.frames_processed,
            "alarms_without_beacon_check": len(self.alarms),
            "alarms_with_beacon_check": events,
            "density_messages": len(self.density),
        }


class RememberingTracker:
    """Passes the tracker through and keeps the boxes of the last frame (for the images)."""

    def __init__(self, tracker: VehicleTracker) -> None:
        self._tracker = tracker
        self.last: dict[int, Box] = {}

    def track(self, image: Any) -> list[TrackedVehicle]:
        vehicles = self._tracker.track(image)
        self.last = {v.track_id: v.box for v in vehicles}
        return vehicles


def camera_of(path: Path) -> str:
    return path.stem.split("_", 1)[0]


def read_start(path: Path) -> datetime | None:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return None
    start = json.loads(sidecar.read_text(encoding="utf-8")).get("start")
    if not start:
        return None
    moment = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def collect(paths: list[Path], camera: str | None = None) -> dict[str, list[Clip]]:
    """The clips per camera, each camera's clips in the order of their start (then name)."""
    clips: dict[str, list[Clip]] = defaultdict(list)
    for path in paths:
        cid = camera or camera_of(path)
        clips[cid].append(Clip(path, cid, read_start(path)))
    for cid in clips:
        clips[cid].sort(key=_order)
    return dict(clips)


def _order(clip: Clip) -> tuple[bool, datetime, str]:
    return clip.start is None, clip.start or datetime.min.replace(tzinfo=UTC), clip.path.name


def frames_of(clip: Clip, begin: datetime):
    """(frame time, second in the clip, image) for every frame of the clip."""
    import cv2

    capture = cv2.VideoCapture(str(clip.path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        index = 0
        while True:
            ok, image = capture.read()
            if not ok or image is None:
                return
            second = index / fps
            yield begin + timedelta(seconds=second), second, image
            index += 1
    finally:
        capture.release()


# Implements: FR-09 rev 1
def run_camera(
    clips: list[Clip],
    pipeline: CameraPipeline,
    tracker: RememberingTracker,
    out: Path | None,
    counter: list[int],
) -> CameraResult:
    result = CameraResult(clips[0].camera_id)
    clock: datetime | None = None
    for clip in clips:
        begin = clip.start or clock or datetime(2000, 1, 1, tzinfo=UTC)
        if clock is not None and begin < clock:
            begin = clock  # overlapping sidecar times: keep the clock going forward
        last_second = 0.0
        for moment, second, image in frames_of(clip, begin):
            last_second = second
            frame = Frame(clip.camera_id, moment, image)
            events = pipeline.process(frame)
            result.density.extend(pipeline.last_density)
            confirmed = pipeline.last_confirmations
            if not confirmed and not events:
                continue
            sent = {e["track_id"].rsplit("-", 1)[1]: e for e in events}
            for c in confirmed:
                kind = "event" if str(c.track_id) in sent else "no_beacon"
                result.alarms.append(
                    _alarm(
                        clip,
                        second,
                        moment,
                        c.track_id,
                        c.confidence,
                        kind,
                        sent.get(str(c.track_id)),
                        tracker,
                        image,
                        out,
                        counter,
                    )
                )
            confirmed_ids = {str(c.track_id) for c in confirmed}
            for tid, event in sent.items():
                if tid in confirmed_ids:
                    continue
                # Confirmed earlier with its beacons off; sent now that they are on.
                _upgrade(result.alarms, clip, int(tid), second, event)
        duration = last_second
        result.clips += 1
        result.seconds += duration
        clock = begin + timedelta(seconds=duration)
    result.density.extend(pipeline.flush_density())
    result.frames_seen = pipeline.frames_seen
    result.frames_processed = pipeline.frames_processed
    return result


def _alarm(clip, second, moment, track_id, confidence, kind, event, tracker, image, out, counter):
    counter[0] += 1
    number = counter[0]
    box = tracker.last.get(track_id)
    if out is not None and box is not None:
        _save_image(out / "alarms" / f"{number:04d}.jpg", image, box)
    return {
        "n": number,
        "camera_id": clip.camera_id,
        "clip": clip.path.name,
        "second": round(second, 1),
        "ts": moment.isoformat(),
        "track": track_id,
        "confidence": round(confidence, 3),
        "beacon_confidence": None if event is None else event["beacon_confidence"],
        "kind": kind,
        "box": None if box is None else [round(v) for v in box],
    }


def _upgrade(alarms, clip, track_id, second, event) -> None:
    for alarm in reversed(alarms):
        if alarm["track"] == track_id and alarm["kind"] == "no_beacon":
            alarm["kind"] = "event"
            alarm["beacon_confidence"] = event["beacon_confidence"]
            alarm["sent_clip"], alarm["sent_second"] = clip.path.name, round(second, 1)
            return


def _save_image(path: Path, image: Any, box: Box) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    marked = image.copy()
    x1, y1, x2, y2 = (round(v) for v in box)
    cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.imwrite(str(path), marked)


def livery_gate(value: str) -> float | None:
    """--livery-gate: a share between 0 and 1, or `off`."""
    if value.lower() == "off":
        return None
    try:
        share = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number or 'off': {value}") from None
    if not 0.0 <= share <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1: {value}")
    return share


def count_line_arg(value: str) -> CountLine:
    try:
        x1, y1, x2, y2 = (float(v) for v in value.split(","))
        line = parse_count_line([[x1, y1], [x2, y2]], "--count-line")
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected x1,y1,x2,y2 between 0 and 1") from error
    assert line is not None
    return line


def run_record(files: dict[str, str], settings: PipelineSettings) -> dict[str, Any]:
    """What a run was made with: the weights and all pipeline settings."""
    return {"models": files, "settings": asdict(settings)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--camera", help="camera id for all clips (default: from the file name)")
    parser.add_argument("--out", type=Path, required=True, help="output folder, outside Git")
    parser.add_argument(
        "--livery-gate",
        type=livery_gate,
        default=PipelineSettings().livery_gate,
        help="yellow share of the livery gate, or 'off' (default %(default)s)",
    )
    parser.add_argument(
        "--count-line",
        type=count_line_arg,
        help="counting line of the density as fractions of the image: x1,y1,x2,y2 "
        "(default: every track is counted)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from app.pipeline.ultralytics_models import UltralyticsModels

    settings = replace(PipelineSettings(), livery_gate=args.livery_gate)
    models = UltralyticsModels(args.models_dir, settings, args.device)
    beacon = beacon_of(models)
    args.out.mkdir(parents=True, exist_ok=True)
    counter = [0]
    summaries = []
    with (
        (args.out / "alarms.jsonl").open("w", encoding="utf-8") as lines,
        (args.out / "density.jsonl").open("w", encoding="utf-8") as density,
    ):
        for camera_id, clips in collect(args.clips, args.camera).items():
            tracker = RememberingTracker(models.tracker())
            pipeline = CameraPipeline(
                camera_id,
                tracker,
                models.classifier(),
                settings,
                run_id="recorded",
                beacon=beacon,
                count_line=args.count_line,
            )
            result = run_camera(clips, pipeline, tracker, args.out, counter)
            for alarm in result.alarms:
                lines.write(json.dumps(alarm) + "\n")
            for message in result.density:
                density.write(json.dumps(message) + "\n")
            summaries.append(result.summary())
            logger.info("%s", json.dumps(summaries[-1]))
    summary = {"run": run_record(models.files, settings), "cameras": summaries}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

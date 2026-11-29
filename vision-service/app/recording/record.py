"""Record a camera stream as blurred video clips.

Every frame is blurred in memory (people and licence plates, app.privacy) before it
is written; the original frame is never stored. Each clip gets a JSON sidecar with
the camera, the time span and the detection counts - never the stream address.

    python -m app.recording.record --config cameras.local.toml --camera ibb-002 \
        --duration 5400 --out C:/Users/<you>/ATLAS-recordings

Clips older than 30 days are deleted at the start of every recording, or with --purge.
Runs in the recording environment (requirements-recording.txt, Python 3.14).
"""

import argparse
import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.ingest.models import Frame
from app.privacy.anonymizer import AnonymizedFrame

logger = logging.getLogger(__name__)

RETENTION_DAYS = 30  # data handling rule of S4PT-51
DROP_GAP_S = 5.0  # a longer gap between two frames means the stream dropped


class FrameAnonymizer(Protocol):
    def process(self, image: np.ndarray) -> AnonymizedFrame: ...


class VideoWriter(Protocol):
    def write(self, image: np.ndarray) -> None: ...
    def release(self) -> None: ...


WriterFactory = Callable[[Path, float, tuple[int, int]], VideoWriter]


def opencv_writer(path: Path, fps: float, size: tuple[int, int]) -> VideoWriter:
    return cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)


def _utc_text(t: datetime) -> str:
    return t.astimezone(UTC).isoformat().replace("+00:00", "Z")


@dataclass
class _Segment:
    camera_id: str
    start: datetime
    path: Path
    writer: VideoWriter
    frame_size: tuple[int, int]
    end: datetime = field(init=False)
    frames: int = 0
    people: int = 0
    plates: int = 0
    started_at: float = field(default_factory=time.monotonic)

    def add(self, frame: Frame, anonymized: AnonymizedFrame) -> None:
        self.writer.write(anonymized.image)
        self.end = frame.timestamp
        self.frames += 1
        self.people += anonymized.people
        self.plates += anonymized.plates

    def close(self, fps: float, models: dict[str, str]) -> Path:
        self.writer.release()
        seconds = max(time.monotonic() - self.started_at, 1e-9)
        meta = {
            "camera_id": self.camera_id,
            "start": _utc_text(self.start),
            "end": _utc_text(self.end),
            "frame_size": list(self.frame_size),
            "fps": fps,
            "frames_written": self.frames,
            "processing_fps": round(self.frames / seconds, 2),
            "people_detected": self.people,
            "plates_detected": self.plates,
            "models": models,
        }
        self.path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Closed %s (%d frames)", self.path.name, self.frames)
        return self.path


def record(
    frames: Iterable[Frame],
    anonymizer: FrameAnonymizer,
    out_dir: Path,
    duration_s: float,
    segment_s: float,
    fps: float,
    models: dict[str, str],
    writer_factory: WriterFactory = opencv_writer,
) -> list[Path]:
    """Write blurred clips of `frames` for `duration_s` seconds; return the clip paths.

    A new clip starts every `segment_s` seconds and after a stream drop. Ctrl+C ends the
    recording; the open clip is closed and kept.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    segment: _Segment | None = None
    first: datetime | None = None
    last: datetime | None = None
    try:
        for frame in frames:
            first = first or frame.timestamp
            if (frame.timestamp - first).total_seconds() >= duration_s:
                break
            dropped = last is not None and (frame.timestamp - last).total_seconds() > DROP_GAP_S
            if segment is not None and (
                dropped or (frame.timestamp - segment.start).total_seconds() >= segment_s
            ):
                clips.append(segment.close(fps, models))
                segment = None
            anonymized = anonymizer.process(frame.image)
            if segment is None:
                height, width = frame.image.shape[:2]
                name = f"{frame.camera_id}_{frame.timestamp.astimezone(UTC):%Y%m%dT%H%M%SZ}.mp4"
                path = out_dir / name
                segment = _Segment(
                    frame.camera_id,
                    frame.timestamp,
                    path,
                    writer_factory(path, fps, (width, height)),
                    (width, height),
                )
            segment.add(frame, anonymized)
            last = frame.timestamp
    except KeyboardInterrupt:
        logger.info("Recording stopped by the user")
    finally:
        if segment is not None:
            clips.append(segment.close(fps, models))
    return clips


def delete_expired(
    out_dir: Path, max_age_days: int = RETENTION_DAYS, now: datetime | None = None
) -> list[Path]:
    """Delete clips (and their sidecars) whose recording started more than `max_age_days` ago.

    The age is taken from the sidecar's start time, not from the file date, so copying
    a clip does not reset it. Returns the deleted clip paths.
    """
    now = now or datetime.now(UTC)
    deleted: list[Path] = []
    for meta_path in sorted(out_dir.glob("*.json")):
        start = datetime.fromisoformat(
            json.loads(meta_path.read_text(encoding="utf-8"))["start"].replace("Z", "+00:00")
        )
        if now - start > timedelta(days=max_age_days):
            clip = meta_path.with_suffix(".mp4")
            clip.unlink(missing_ok=True)
            meta_path.unlink()
            deleted.append(clip)
    return deleted


def main() -> None:
    from app.ingest.config import load_cameras
    from app.ingest.reader import CameraReader
    from app.privacy.anonymizer import Anonymizer
    from app.privacy.detectors import PERSON_MODEL, PLATE_MODEL, person_detector, plate_detector

    parser = argparse.ArgumentParser(description="Record a camera as blurred video clips.")
    parser.add_argument("--out", type=Path, required=True, help="folder for the clips")
    parser.add_argument("--config", type=Path, help="camera file (cameras.local.toml)")
    parser.add_argument("--camera", help="camera id in the camera file")
    parser.add_argument("--duration", type=float, default=5400, help="seconds (default 1.5 h)")
    parser.add_argument("--segment", type=float, default=300, help="seconds per clip")
    parser.add_argument("--fps", type=float, default=10, help="frame rate of the clips")
    parser.add_argument("--detect-every", type=int, default=3, help="run detectors every n frames")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--purge", action="store_true", help="only delete clips older than 30 days")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    for clip in delete_expired(args.out) if args.out.exists() else []:
        logger.info("Deleted %s (older than %d days)", clip.name, RETENTION_DAYS)
    if args.purge:
        return
    if not args.config or not args.camera:
        parser.error("--config and --camera are needed to record")

    camera = next((c for c in load_cameras(args.config) if c.camera_id == args.camera), None)
    if camera is None:
        parser.error(f"camera '{args.camera}' is not in the camera file")
    anonymizer = Anonymizer(
        people=person_detector(args.models_dir),
        plates=plate_detector(args.models_dir),
        hold_frames=max(5, args.detect_every - 1),
        detect_every=args.detect_every,
    )
    clips = record(
        CameraReader(camera).frames(),
        anonymizer,
        out_dir=args.out,
        duration_s=args.duration,
        segment_s=args.segment,
        fps=args.fps,
        models={"person": PERSON_MODEL.name, "plate": PLATE_MODEL.name},
    )
    logger.info("Recorded %d clip(s) into %s", len(clips), args.out)


if __name__ == "__main__":
    main()

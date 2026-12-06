"""Record a camera stream as blurred video clips.

Every frame is blurred in memory (people and licence plates, app.privacy) before it
is written; the original frame is never stored. Each clip gets a JSON sidecar with
the camera, the time span and the detection counts - never the stream address.

    python -m app.recording.record --config cameras.local.toml --camera ibb-002 \
        --duration 5400 --out C:/Users/<you>/ATLAS-recordings

Clips older than 30 days are deleted at the start of every recording, or with --purge.
Runs in the recording environment (requirements-recording.txt, Python 3.14).

To stop after the first ambulances, add `--stop-after-ambulances 2
--ambulance-classifier <crops_v5o best.pt>`; this also needs the training environment
of vision-service/training (PyTorch, Ultralytics) and its vehicle detector weights.
"""

import argparse
import json
import logging
import math
import signal
import threading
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
from app.recording.ambulance import AmbulanceCounter, AmbulanceSighting

logger = logging.getLogger(__name__)

RETENTION_DAYS = 30  # data handling rule of S4PT-51
DROP_GAP_S = 5.0  # a longer gap between two frames means the stream dropped


class FrameAnonymizer(Protocol):
    def process(self, image: np.ndarray) -> AnonymizedFrame: ...


class VideoWriter(Protocol):
    def write(self, image: np.ndarray) -> None: ...
    def release(self) -> None: ...


WriterFactory = Callable[[Path, float, tuple[int, int]], VideoWriter]


MP4V = cv2.VideoWriter.fourcc(*"mp4v")


def opencv_writer(path: Path, fps: float, size: tuple[int, int]) -> VideoWriter:
    """An OpenCV writer; it raises instead of silently writing nothing."""
    writer = cv2.VideoWriter(str(path), MP4V, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open a video writer for {path.name}")
    return writer


def _clip_path(out_dir: Path, camera_id: str, start: datetime) -> Path:
    """`<camera>_<UTC start>.mp4`, with `_2`, `_3` ... if a clip of that second exists."""
    stem = f"{camera_id}_{start.astimezone(UTC):%Y%m%dT%H%M%SZ}"
    path, number = out_dir / f"{stem}.mp4", 1
    while path.exists():
        number += 1
        path = out_dir / f"{stem}_{number}.mp4"
    return path


def _utc_text(t: datetime) -> str:
    return t.astimezone(UTC).isoformat().replace("+00:00", "Z")


@dataclass
class _Segment:
    camera_id: str
    start: datetime
    path: Path
    writer: VideoWriter
    frame_size: tuple[int, int]
    fps: float
    end: datetime = field(init=False)
    frames: int = 0  # frames written, including repeated ones
    received: int = 0  # camera frames written (frames the detectors ran on)
    people: int = 0
    plates: int = 0
    ambulances: list[AmbulanceSighting] | None = None  # None: ambulances were not counted
    started_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.end = self.start

    def add(self, frame: Frame, anonymized: AnonymizedFrame) -> None:
        """Write the frame so that the clip keeps real time at the clip's frame rate.

        When frames arrive slower than `fps` (slow processing), the frame is repeated;
        when they arrive faster, frames that are not due yet are skipped. A replayed clip
        then takes as long as the recording did.
        """
        elapsed = (frame.timestamp - self.start).total_seconds()
        due = math.floor(elapsed * self.fps + 1e-6) + 1
        while self.frames < due:
            self.writer.write(anonymized.image)
            self.frames += 1
        self.end = frame.timestamp
        self.received += 1
        self.people += anonymized.people
        self.plates += anonymized.plates

    def write_sidecar(self, models: dict[str, str]) -> None:
        """Write the sidecar; called when the clip starts and again when it is closed.

        Writing it at the start means that a clip whose recording was killed hard still
        has a start time, so the 30-day deletion finds it.
        """
        seconds = max(time.monotonic() - self.started_at, 1e-9)
        meta = {
            "camera_id": self.camera_id,
            "start": _utc_text(self.start),
            "end": _utc_text(self.end),
            "frame_size": list(self.frame_size),
            "fps": self.fps,
            "frames_written": self.frames,
            "frames_received": self.received,
            "processing_fps": round(self.received / seconds, 2),
            "people_detected": self.people,
            "plates_detected": self.plates,
            "models": models,
        }
        if self.ambulances is not None:
            meta["ambulances"] = [
                {"ts": _utc_text(s.ts), "track_id": s.track_id, "confidence": s.confidence}
                for s in self.ambulances
            ]
        self.path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def close(self, models: dict[str, str]) -> Path:
        self.writer.release()
        self.write_sidecar(models)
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
    counter: AmbulanceCounter | None = None,
    stop_after: int | None = None,
    on_deadline: Callable[[], None] | None = None,
) -> list[Path]:
    """Write blurred clips of `frames` for `duration_s` seconds; return the clip paths.

    Only frames on which the detectors ran are written (see `AnonymizedFrame.detected`);
    the clip still keeps real time, because each written frame is repeated until the
    next one. A new clip starts every `segment_s` seconds and after a stream drop. Ctrl+C ends the
    recording; the open clip is closed and kept. With a `counter`, ambulances are counted
    on the original frame (before blurring) and listed in the sidecars; with
    `stop_after`, the recording ends after that many different ambulances.

    The duration is measured on frame timestamps; `on_deadline` (for example the camera
    reader's stop) is also called after `duration_s` seconds of wall-clock time, so a
    camera that stays offline cannot keep the recording waiting forever.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    segment: _Segment | None = None
    first: datetime | None = None
    last: datetime | None = None
    seen_tracks: set[str] = set()
    pending: list[AmbulanceSighting] = []  # sightings for the next written frame
    deadline = None
    if on_deadline is not None:
        deadline = threading.Timer(duration_s, on_deadline)
        deadline.daemon = True
        deadline.start()
    try:
        for frame in frames:
            first = first or frame.timestamp
            if (frame.timestamp - first).total_seconds() >= duration_s:
                break
            height, width = frame.image.shape[:2]
            dropped = last is not None and (frame.timestamp - last).total_seconds() > DROP_GAP_S
            if segment is not None and (
                dropped
                or (frame.timestamp - segment.start).total_seconds() >= segment_s
                or segment.frame_size != (width, height)  # a writer drops frames of another size
            ):
                clips.append(segment.close(models))
                segment = None
            for sighting in counter.update(frame) if counter is not None else []:
                if sighting.track_id not in seen_tracks:
                    seen_tracks.add(sighting.track_id)
                    pending.append(sighting)
                    logger.info("Ambulance %d at %s", len(seen_tracks), _utc_text(sighting.ts))
            last = frame.timestamp
            anonymized = anonymizer.process(frame.image)
            if anonymized.detected:  # never write a frame blurred with boxes of an older frame
                if segment is None:
                    path = _clip_path(out_dir, frame.camera_id, frame.timestamp)
                    segment = _Segment(
                        frame.camera_id,
                        frame.timestamp,
                        path,
                        writer_factory(path, fps, (width, height)),
                        (width, height),
                        fps,
                        ambulances=[] if counter is not None else None,
                    )
                    segment.write_sidecar(models)
                segment.add(frame, anonymized)
                if segment.ambulances is not None:
                    segment.ambulances += pending
                pending = []
            if stop_after is not None and len(seen_tracks) >= stop_after:
                logger.info("Stopping after %d ambulances", len(seen_tracks))
                break
    except KeyboardInterrupt:
        logger.info("Recording stopped by the user")
    finally:
        if deadline is not None:
            deadline.cancel()
        if segment is not None:
            if segment.ambulances is not None:
                segment.ambulances += pending  # seen after the last written frame
            clips.append(segment.close(models))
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
        try:
            text = json.loads(meta_path.read_text(encoding="utf-8"))["start"]
            start = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError, KeyError, TypeError:
            logger.warning("Skipping %s: not a clip sidecar", meta_path.name)
            continue
        if now - start > timedelta(days=max_age_days):
            clip = meta_path.with_suffix(".mp4")
            clip.unlink(missing_ok=True)
            meta_path.unlink()
            deleted.append(clip)
    return deleted


STOP_SIGNALS = ("SIGTERM", "SIGBREAK")


def _stop_recording(signum, frame) -> None:
    raise KeyboardInterrupt


def install_stop_signals() -> list[int]:
    """Treat a stop from outside like Ctrl+C, so the open clip is closed and stays readable.

    SIGTERM is a normal stop request; on Windows, closing the console window, logging off
    and shutting down arrive as SIGBREAK. Without this, the MP4 of the open clip is never
    finished and cannot be read. A hard kill (Task Manager "End task") cannot be caught;
    `--segment` bounds what is lost then."""
    installed = []
    for name in STOP_SIGNALS:
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, _stop_recording)
            installed.append(number)
    return installed


def main() -> None:
    from app.ingest.config import load_cameras
    from app.ingest.reader import CameraReader
    from app.privacy.anonymizer import Anonymizer
    from app.privacy.detectors import (
        DEVICES,
        PERSON_MODEL,
        PLATE_MODEL,
        onnx_providers,
        person_detector,
        plate_detector,
    )

    parser = argparse.ArgumentParser(description="Record a camera as blurred video clips.")
    parser.add_argument("--out", type=Path, required=True, help="folder for the clips")
    parser.add_argument("--config", type=Path, help="camera file (cameras.local.toml)")
    parser.add_argument("--camera", help="camera id in the camera file")
    parser.add_argument("--duration", type=float, default=5400, help="seconds (default 1.5 h)")
    parser.add_argument("--segment", type=float, default=300, help="seconds per clip")
    parser.add_argument("--fps", type=float, default=10, help="frame rate of the clips")
    parser.add_argument("--detect-every", type=int, default=3, help="run detectors every n frames")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--device",
        choices=DEVICES,
        default="auto",
        help="where the detectors run; cuda needs onnxruntime-gpu (README)",
    )
    parser.add_argument("--purge", action="store_true", help="only delete clips older than 30 days")
    parser.add_argument(
        "--stop-after-ambulances", type=int, help="stop after this many different ambulances"
    )
    parser.add_argument(
        "--ambulance-classifier",
        type=Path,
        help="classifier weights of S4PT-52 (crops_v5o best.pt); needed to count ambulances",
    )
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
    providers = onnx_providers(args.device)
    people = person_detector(args.models_dir, providers=providers)
    plates = plate_detector(args.models_dir, providers=providers)
    anonymizer = Anonymizer(
        people=people,
        plates=plates,
        hold_frames=max(5, args.detect_every - 1),
        detect_every=args.detect_every,
    )
    counter = None
    if args.stop_after_ambulances is not None or args.ambulance_classifier is not None:
        if args.ambulance_classifier is None:
            parser.error("--stop-after-ambulances needs --ambulance-classifier")
        from app.recording.ambulance import AtlasTrainingCounter

        counter = AtlasTrainingCounter(args.ambulance_classifier)
    install_stop_signals()
    reader = CameraReader(camera)
    clips = record(
        reader.frames(),
        anonymizer,
        out_dir=args.out,
        duration_s=args.duration,
        segment_s=args.segment,
        fps=args.fps,
        models={
            "person": PERSON_MODEL.name,
            "plate": PLATE_MODEL.name,
            "onnx_provider": people.provider,
        },
        counter=counter,
        stop_after=args.stop_after_ambulances,
        on_deadline=reader.stop,
    )
    logger.info("Recorded %d clip(s) into %s", len(clips), args.out)


if __name__ == "__main__":
    main()

"""Counting ambulances during a recording, to stop after the first N (S4PT-51).

AtlasTrainingCounter runs the final ambulance recognition of S4PT-52 frame by frame,
the same chain as `atlas_training.demo`: COCO vehicle boxes -> ByteTrack -> square crop
-> classifier p(ambulance); a track is an ambulance when its running mean is at least
`threshold` over at least `min_frames` frames. Each track is reported once.

It needs the training environment (PyTorch, Ultralytics; vision-service/training) and
the trained classifier weights, which are not in Git. Both are imported only when the
counter is created.
"""

import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from app.ingest.models import Frame

TRAINING_DIR = Path(__file__).resolve().parents[2] / "training"


@dataclass(frozen=True)
class AmbulanceSighting:
    camera_id: str
    ts: datetime  # time of the frame in which the track was confirmed
    track_id: str
    confidence: float  # running mean of p(ambulance) of the track


class AmbulanceCounter(Protocol):
    def update(self, frame: Frame) -> list[AmbulanceSighting]:
        """Ambulances confirmed in this frame; each track at most once."""
        ...


class AtlasTrainingCounter:
    def __init__(
        self,
        classifier: Path,
        detector: Path = TRAINING_DIR / "weights" / "yolo11s.pt",
        tracker: Path = TRAINING_DIR / "configs" / "tracker_ambulance.yaml",
        every: int = 2,
        det_conf: float = 0.1,
        imgsz: int = 960,
        pad: float = 0.2,
        size: int = 224,
        min_frames: int = 5,
        threshold: float = 0.7,
    ) -> None:
        if str(TRAINING_DIR) not in sys.path:
            sys.path.insert(0, str(TRAINING_DIR))
        from atlas_training.crops import VEHICLE_CLASSES, square_crop
        from atlas_training.evaluate import class_index
        from atlas_training.tracks import TrackVotes
        from ultralytics import YOLO

        self._detector, self._classifier = YOLO(str(detector)), YOLO(str(classifier))
        self._amb = class_index(self._classifier.names, "ambulance")
        self._vehicle_classes, self._square_crop = VEHICLE_CLASSES, square_crop
        self._votes = TrackVotes()
        self._tracker, self._every, self._index = str(tracker), every, 0
        self._det_conf, self._imgsz, self._pad, self._size = det_conf, imgsz, pad, size
        self._min_frames, self._threshold = min_frames, threshold
        self._reported: set[int] = set()

    def update(self, frame: Frame) -> list[AmbulanceSighting]:
        import cv2

        self._index += 1
        if (self._index - 1) % self._every:
            return []
        r = self._detector.track(
            frame.image,
            persist=True,
            tracker=self._tracker,
            conf=self._det_conf,
            imgsz=self._imgsz,
            classes=self._vehicle_classes,
            agnostic_nms=True,
            verbose=False,
        )[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist()
        crops = [
            cv2.resize(self._square_crop(frame.image, b, self._pad), (self._size, self._size))
            for b in boxes
        ]
        probs = [
            c.probs.data[self._amb].item()
            for c in self._classifier.predict(crops, imgsz=self._size, verbose=False)
        ]
        sightings = []
        for tid, p in zip(ids, probs, strict=True):
            self._votes.add(tid, p)
            if tid not in self._reported and self._votes.is_ambulance(
                tid, self._min_frames, self._threshold
            ):
                self._reported.add(tid)
                mean = self._votes.total[tid] / self._votes.count[tid]
                sightings.append(
                    AmbulanceSighting(frame.camera_id, frame.timestamp, str(tid), round(mean, 3))
                )
        return sightings

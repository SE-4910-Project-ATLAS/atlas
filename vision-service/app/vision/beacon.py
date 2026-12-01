"""Beacon on/off of emergency-vehicle tracks and the emergency-vehicle event (FR-07, FR-08).

Stage S5 of the Vision Pipeline Definition. A per-frame classifier scores p(beacon on) on
the crop of every frame of a track that stage S4 recognised as an emergency vehicle; the
track is decided by a vote over its last frames (Fan et al., arXiv 2212.13696), because a
flashing beacon is dark in some frames and the pilot cameras give only 1-12 frames/s, too
few to measure a 1-4 Hz flash frequency (S4PT-68, vision-service/training/RESEARCH.md).

    vote = BeaconVote()
    confidence = vote.update(track_id, p)   # None until MIN_FRAMES frames are seen
    if vote.active(track_id):               # FR-08: only then an event is created
        event = emergency_vehicle_event(..., beacon_confidence=confidence)

The classifier (beacon_v2_crop, YOLO11s-cls on the 224 px padded vehicle crop) is loaded
only by UltralyticsBeaconClassifier, so this module has no model dependency of its own.
The numbers below were chosen on development data only (S4PT-68); the result on held-out
videos is on the Confluence page of S4PT-68.
"""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

LEVEL = 0.7  # a frame counts as "beacon lit" at p >= LEVEL
SHARE = 0.2  # a track is active when more than SHARE of its recent frames are lit
MIN_FRAMES = 3  # no decision before this many frames of the track
LAST = 25  # frames of the track that vote
PAD = 0.2  # crop padding per side, as in training (atlas_training.crops.square_crop)
SIZE = 224  # classifier input


@dataclass
class BeaconVote:
    """Vote of per-frame beacon scores per track."""

    level: float = LEVEL
    share: float = SHARE
    min_frames: int = MIN_FRAMES
    last: int = LAST
    _scores: dict[str, deque] = field(default_factory=dict)

    def update(self, track_id: str, p: float) -> float | None:
        """Adds the score of one frame; returns the beacon confidence of the track (share of
        lit frames among the last `last`), or None while fewer than `min_frames` are seen."""
        scores = self._scores.setdefault(track_id, deque(maxlen=self.last))
        scores.append(float(p))
        return self.confidence(track_id)

    def confidence(self, track_id: str) -> float | None:
        scores = self._scores.get(track_id)
        if not scores or len(scores) < self.min_frames:
            return None
        return sum(s >= self.level for s in scores) / len(scores)

    def active(self, track_id: str) -> bool:
        """FR-07: the beacons of the track are active."""
        c = self.confidence(track_id)
        return c is not None and c > self.share

    def forget(self, track_id: str) -> None:
        """Drops a track that has ended."""
        self._scores.pop(track_id, None)


def square_crop(image: np.ndarray, box, pad: float = PAD) -> np.ndarray:
    """Square crop around box (x1 y1 x2 y2) with `pad` x size added per side; parts outside
    the image are filled by repeating the edge (same as the training crops)."""
    import cv2

    x1, y1, x2, y2 = (float(v) for v in box[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    h, w = image.shape[:2]
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(1, int(round(side)))
    inside = image[max(0, b) : min(h, b + s), max(0, a) : min(w, a + s)]
    top, left = max(0, -b), max(0, -a)
    bottom, right = max(0, b + s - h), max(0, a + s - w)
    if top or bottom or left or right:
        inside = cv2.copyMakeBorder(inside, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return inside


class BeaconClassifier(Protocol):
    def predict(self, crops: list[np.ndarray]) -> list[float]:
        """p(beacon on) for each 224 px vehicle crop."""
        ...


class UltralyticsBeaconClassifier:
    """beacon_v2_crop weights (not in Git; trained in vision-service/training, S4PT-68)."""

    def __init__(self, weights: Path) -> None:
        from ultralytics import YOLO  # imported only here; licence decision S4PT-60

        self._model = YOLO(str(weights))
        self._on = next(k for k, v in self._model.names.items() if v == "on")

    def predict(self, crops: list[np.ndarray]) -> list[float]:
        if not crops:
            return []
        results = self._model.predict(crops, imgsz=SIZE, verbose=False)
        return [r.probs.data[self._on].item() for r in results]


def crops_for(image: np.ndarray, boxes) -> list[np.ndarray]:
    """Classifier inputs for the boxes of one frame."""
    import cv2

    return [cv2.resize(square_crop(image, b), (SIZE, SIZE)) for b in boxes]


def utc_iso(ts: datetime) -> str:
    """UTC time with the 'Z' suffix and milliseconds, as common.schema.json asks."""
    ts = ts.astimezone(UTC)
    return ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"


def emergency_vehicle_event(
    *,
    track_id: str,
    camera_id: str,
    ts: datetime,
    vehicle_type: str,
    confidence: float,
    beacon_confidence: float,
    event_id: str | None = None,
    speed: float | None = None,
    direction: float | None = None,
    snapshot_id: str | None = None,
) -> dict:
    """I2 message (contracts/schemas/i2-event.schema.json) for a recognised emergency
    vehicle whose beacons are active. FR-08: call it only when BeaconVote.active is true;
    a track without active beacons creates no event."""
    if not 0.0 <= beacon_confidence <= 1.0:
        raise ValueError("beacon_confidence must be between 0 and 1")
    return {
        "schema_version": 1,
        "event_id": event_id or str(uuid.uuid4()),
        "track_id": track_id,
        "type": "emergency_vehicle",
        "vehicle_type": vehicle_type,
        "camera_id": camera_id,
        "ts": utc_iso(ts),
        "speed": speed,
        "direction": direction,
        "confidence": round(float(confidence), 4),
        "beacon_confidence": round(float(beacon_confidence), 4),
        "lanes": [],
        "snapshot_id": snapshot_id,
    }

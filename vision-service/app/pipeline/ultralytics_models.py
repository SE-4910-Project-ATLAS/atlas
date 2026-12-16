"""The real models: COCO YOLO11s + ByteTrack for vehicles, a YOLO11s-cls crop classifier.

Needs PyTorch and Ultralytics (requirements-models.txt) and the weights, which are not
in Git. The libraries are imported only when the models are loaded, so the rest of the
service and its tests run without them.

Weights folder (ATLAS_MODELS_DIR, default `models/` next to the working directory):

    yolo11s.pt              COCO vehicle detector (Ultralytics download, see README)
    ambulance-classifier.pt the trained crop classifier (S4PT-69: v5u, best.pt of seed 0)
    ambulance-classifier-2.pt, ambulance-classifier-3.pt
                            optional, more seeds of the same classifier (v5u: seeds 1
                            and 2); p(ambulance) is the mean of all of them. Only
                            files named with a number join the mean: a backup such as
                            ambulance-classifier-old.pt is left out, with a warning
    beacon-classifier.pt    beacon on/off of the crop (S4PT-68, beacon_v2_crop, best.pt);
                            optional: without it FR-08 is not applied (see beacon())
"""

import hashlib
import logging
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.crops import square_crop
from app.pipeline.livery import not_turkish
from app.pipeline.models import Box, TrackedVehicle
from app.pipeline.settings import PipelineSettings

DETECTOR_FILE = "yolo11s.pt"
CLASSIFIER_FILE = "ambulance-classifier.pt"
CLASSIFIER_SEEDS_GLOB = "ambulance-classifier-*.pt"
CLASSIFIER_SEED_NAME = re.compile(r"ambulance-classifier-(\d+)\.pt")
BEACON_FILE = "beacon-classifier.pt"
TRACKER_FILE = Path(__file__).with_name("bytetrack.yaml")
VEHICLE_CLASSES = [2, 5, 7]  # COCO car, bus, truck

logger = logging.getLogger(__name__)


def seed_files(models_dir: Path) -> list[Path]:
    """The extra seeds of the classifier, in the order of their number. Other files that
    match the glob (a backup, a copy) are left out with a warning, so they never join the
    mean without notice."""
    seeds = []
    for path in models_dir.glob(CLASSIFIER_SEEDS_GLOB):
        match = CLASSIFIER_SEED_NAME.fullmatch(path.name)
        if match:
            seeds.append((int(match.group(1)), path))
        else:
            logger.warning("Ignored %s: seed files are named ambulance-classifier-<n>.pt", path)
    return [path for _, path in sorted(seeds)]


def file_digest(path: Path) -> str:
    """First 12 hex digits of the SHA-256 of a weights file, to trace a result to it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:12]


def class_index(names: dict[int, str], wanted: str) -> int:
    for index, name in names.items():
        if name.lower() == wanted.lower():
            return int(index)
    raise ValueError(
        f"Class '{wanted}' not found in the classes of the model: {list(names.values())}"
    )


class UltralyticsTracker:
    """Vehicle detection and ByteTrack of one camera (a tracker keeps the tracks of one stream)."""

    def __init__(self, model: Any, settings: PipelineSettings, device: str | None) -> None:
        self._model, self._settings, self._device = model, settings, device

    def track(self, image: np.ndarray) -> list[TrackedVehicle]:
        result = self._model.track(
            image,
            persist=True,
            tracker=str(TRACKER_FILE),
            conf=self._settings.det_conf,
            imgsz=self._settings.det_imgsz,
            classes=VEHICLE_CLASSES,
            agnostic_nms=True,
            device=self._device,
            verbose=False,
        )[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()
        return [
            TrackedVehicle(int(i), (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            for i, b in zip(ids, boxes, strict=True)
        ]


class UltralyticsClassifier:
    """The crop classifier, shared by all cameras; calls are taken one at a time.

    With several models (seeds of the same classifier) p(ambulance) is the mean of their
    probabilities, as the chosen system v5u is judged (S4PT-69, RESULTS.md 6.5). With
    `settings.livery_gate` set, a daylight crop too yellow for a Turkish ambulance gets 0.
    """

    def __init__(
        self, model: Any | Sequence[Any], settings: PipelineSettings, device: str | None
    ) -> None:
        models = list(model) if isinstance(model, list | tuple) else [model]
        if not models:
            raise ValueError("at least one classifier is needed")
        self._models, self._settings, self._device = models, settings, device
        self._ambulance = [class_index(m.names, "ambulance") for m in models]
        self._lock = threading.Lock()

    @property
    def members(self) -> int:
        return len(self._models)

    def ambulance_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]:
        if not boxes:
            return []
        import cv2

        size = self._settings.crop_size
        crops = [
            cv2.resize(square_crop(image, b, self._settings.crop_pad), (size, size)) for b in boxes
        ]
        with self._lock:
            totals = [0.0] * len(crops)
            for model, index in zip(self._models, self._ambulance, strict=True):
                results = model.predict(crops, imgsz=size, device=self._device, verbose=False)
                for k, r in enumerate(results):
                    totals[k] += float(r.probs.data[index].item())
        scores = [t / len(self._models) for t in totals]
        gate = self._settings.livery_gate
        if gate is None:
            return scores
        return [0.0 if not_turkish(c, gate) else p for p, c in zip(scores, crops, strict=True)]


class UltralyticsBeaconClassifier:
    """beacon_v2_crop: p(beacon on) of the padded vehicle crop (stage S5, S4PT-68).

    Trained on the same square crop as the ambulance classifier (pad 0.2, 224 px), so
    both use `square_crop`. One classifier shared by all cameras, one call at a time.
    """

    def __init__(self, model: Any, settings: PipelineSettings, device: str | None) -> None:
        self._model, self._settings, self._device = model, settings, device
        self._on = class_index(model.names, "on")
        self._lock = threading.Lock()

    def beacon_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]:
        if not boxes:
            return []
        import cv2

        size = self._settings.crop_size
        crops = [
            cv2.resize(square_crop(image, b, self._settings.crop_pad), (size, size)) for b in boxes
        ]
        with self._lock:
            results = self._model.predict(crops, imgsz=size, device=self._device, verbose=False)
        return [float(r.probs.data[self._on].item()) for r in results]


class UltralyticsModels:
    """Loads the weights once and hands out the parts of a camera pipeline."""

    def __init__(
        self, models_dir: Path, settings: PipelineSettings, device: str | None = None
    ) -> None:
        detector, classifier = models_dir / DETECTOR_FILE, models_dir / CLASSIFIER_FILE
        for path in (detector, classifier):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Model weights not found: {path.name} in {models_dir} "
                    "(see 'Model weights' in vision-service/README.md)"
                )
        from ultralytics import YOLO

        self._yolo, self._detector_path = YOLO, detector
        self._settings, self._device = settings, device
        seeds = seed_files(models_dir)
        self._classifier = UltralyticsClassifier(
            [YOLO(str(path)) for path in [classifier, *seeds]], settings, device
        )
        beacon = models_dir / BEACON_FILE
        loaded = [detector, classifier, *seeds] + ([beacon] if beacon.is_file() else [])
        # The weights this pipeline runs on (name: SHA-256 prefix), for reports.
        self.files = {path.name: file_digest(path) for path in loaded}
        self._beacon = (
            UltralyticsBeaconClassifier(YOLO(str(beacon)), settings, device)
            if beacon.is_file()
            else None
        )

    def tracker(self) -> UltralyticsTracker:
        """A new tracker with its own detector, for one camera."""
        return UltralyticsTracker(
            self._yolo(str(self._detector_path)), self._settings, self._device
        )

    def classifier(self) -> UltralyticsClassifier:
        return self._classifier

    def beacon(self) -> UltralyticsBeaconClassifier | None:
        """The beacon classifier, or None if beacon-classifier.pt is not in the folder.
        Then every ambulance track gives an event with beacon_confidence null and FR-08
        (no event without active beacons) is not applied."""
        return self._beacon

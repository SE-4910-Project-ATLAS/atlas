"""The real models: COCO YOLO11s + ByteTrack for vehicles, a YOLO11s-cls crop classifier.

Needs PyTorch and Ultralytics (requirements-models.txt) and the weights, which are not
in Git. The libraries are imported only when the models are loaded, so the rest of the
service and its tests run without them.

Weights folder (ATLAS_MODELS_DIR, default `models/` next to the working directory):

    yolo11s.pt              COCO vehicle detector (Ultralytics download, see README)
    ambulance-classifier.pt the trained crop classifier (S4PT-52, crops_v5g, best.pt)
"""

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.crops import square_crop
from app.pipeline.models import Box, TrackedVehicle
from app.pipeline.settings import PipelineSettings

DETECTOR_FILE = "yolo11s.pt"
CLASSIFIER_FILE = "ambulance-classifier.pt"
TRACKER_FILE = Path(__file__).with_name("bytetrack.yaml")
VEHICLE_CLASSES = [2, 5, 7]  # COCO car, bus, truck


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
    """One classifier shared by all cameras; calls are taken one at a time."""

    def __init__(self, model: Any, settings: PipelineSettings, device: str | None) -> None:
        self._model, self._settings, self._device = model, settings, device
        self._ambulance = class_index(model.names, "ambulance")
        self._lock = threading.Lock()

    def ambulance_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]:
        if not boxes:
            return []
        import cv2

        size = self._settings.crop_size
        crops = [
            cv2.resize(square_crop(image, b, self._settings.crop_pad), (size, size)) for b in boxes
        ]
        with self._lock:
            results = self._model.predict(crops, imgsz=size, device=self._device, verbose=False)
        return [float(r.probs.data[self._ambulance].item()) for r in results]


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
        self._classifier = UltralyticsClassifier(YOLO(str(classifier)), settings, device)

    def tracker(self) -> UltralyticsTracker:
        """A new tracker with its own detector, for one camera."""
        return UltralyticsTracker(
            self._yolo(str(self._detector_path)), self._settings, self._device
        )

    def classifier(self) -> UltralyticsClassifier:
        return self._classifier

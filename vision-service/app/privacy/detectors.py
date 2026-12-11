"""Person and licence-plate detectors for blurring.

The models are the ONNX exports published by open-image-models (code MIT); they run
with ONNX Runtime through open-image-models, on model files pinned below and checked
by SHA-256. ONNX Runtime has no Python 3.15 package yet, so open_image_models is
imported only when a detector is created: the recording tool runs in a Python 3.14
environment, while the service and CI (Python 3.15) do not need it.

OpenCV's own DNN engine is not used: it fails on the plate model's built-in
non-maximum suppression once frames with different numbers of plates follow each other.

Model choice and licences: Confluence note "Recorded Test Footage (S4PT-51)".
"""

import hashlib
import logging
import threading
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from app.privacy.blur import Box

ASSETS_URL = "https://github.com/ankandrew/open-image-models/releases/download/assets"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


PERSON_MODEL = ModelFile(
    "rf-detr-nano-384-coco.onnx",
    f"{ASSETS_URL}/rf-detr-nano-384-coco.onnx",
    "fdcdd1c566ed4ab4d3700ca1ce6f03edadfec2a0655432e40e4c2734623feaec",
)
PLATE_MODEL = ModelFile(
    "yolo-v9-t-384-license-plates-end2end.onnx",
    f"{ASSETS_URL}/yolo-v9-t-384-license-plates-end2end.onnx",
    "888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
)

Download = Callable[[str, Path], None]


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Box]: ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _urlretrieve(url: str, target: Path) -> None:
    urllib.request.urlretrieve(url, target)  # noqa: S310 - fixed https URLs above


def ensure_model(model: ModelFile, models_dir: Path, download: Download = _urlretrieve) -> Path:
    """Return the path of `model` in `models_dir`, downloading it if it is missing.

    The file is checked against the pinned SHA-256; a file that does not match is deleted.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / model.name
    if path.exists() and _sha256(path) == model.sha256:
        return path
    partial = path.with_suffix(path.suffix + ".part")
    download(model.url, partial)
    if _sha256(partial) != model.sha256:
        partial.unlink()
        raise ValueError(f"{model.name}: checksum does not match the pinned SHA-256")
    partial.replace(path)
    return path


def boxes_from_results(results: Iterable[Any], label: str | None = None) -> list[Box]:
    """Turn open-image-models detection results into (x, y, w, h) boxes.

    With `label`, only results of that class are kept.
    """
    boxes: list[Box] = []
    for result in results:
        if label is not None and result.label != label:
            continue
        b = result.bounding_box
        boxes.append((int(b.x1), int(b.y1), int(b.x2 - b.x1), int(b.y2 - b.y1)))
    return boxes


DEVICES = ("auto", "cpu", "cuda")
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def onnx_providers(device: str, available: Sequence[str] | None = None) -> list[str] | None:
    """ONNX Runtime providers for `device`.

    "auto" returns None: open-image-models then uses every available provider, as before.
    "cuda" needs the onnxruntime-gpu package (README); it loads the CUDA and cuDNN
    libraries installed with it, because ONNX Runtime does not find them by itself.
    """
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}")
    if device == "auto":
        return None
    if device == "cpu":
        return [CPU]
    if available is None:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        available = ort.get_available_providers()
    if CUDA not in available:
        raise RuntimeError("CUDA is not available: install onnxruntime-gpu (see README)")
    return [CUDA, CPU]


LIBRARY_LOGGER = "open_image_models"
SWALLOWED = "error occurred during model inference"


class InferenceError(RuntimeError):
    """A detector failed on a frame, so the frame cannot be blurred."""


class _SwallowedErrors(logging.Handler):
    """Keeps the inference errors that open-image-models logs instead of raising.

    On an error (for example a CUDA failure) the library logs a warning and returns no
    boxes, which looks like a frame without people or plates: the frame would be written
    unblurred. The recording of 06.12.2026 kept writing such frames for an hour.
    """

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self._local = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        if SWALLOWED in record.getMessage():
            errors = getattr(self._local, "errors", None)
            if errors is not None:
                errors.append(record.getMessage())

    def run(self, predict: Callable[[], Any]) -> Any:
        self._local.errors = []
        try:
            result = predict()
            errors = self._local.errors
        finally:
            self._local.errors = None
        if errors:
            raise InferenceError(errors[0])
        return result


_SWALLOWED_ERRORS = _SwallowedErrors()
logging.getLogger(LIBRARY_LOGGER).addHandler(_SWALLOWED_ERRORS)


def predict_or_raise(predict: Callable[[], Any]) -> Any:
    """Run `predict`; raise InferenceError if open-image-models logged an inference error."""
    return _SWALLOWED_ERRORS.run(predict)


class OnnxDetector:
    """A detector of open-image-models running a pinned local model file."""

    def __init__(
        self,
        model_path: Path,
        backend: str,
        min_score: float,
        label: str | None = None,
        class_labels: Sequence[str] | Mapping[int, str] | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        from open_image_models import create_detector

        self._detector = create_detector(
            model_path,
            backend=backend,
            class_labels=class_labels,
            conf_thresh=min_score,
            providers=providers,
        )
        self._label = label
        if providers and self.provider != providers[0]:
            # ONNX Runtime falls back to the CPU with only a log message.
            raise RuntimeError(f"{model_path.name} runs on {self.provider}, not {providers[0]}")

    @property
    def provider(self) -> str:
        """The ONNX Runtime provider that runs the model."""
        return self._detector.model.get_providers()[0]

    def detect(self, image: np.ndarray) -> list[Box]:
        results = predict_or_raise(lambda: self._detector.predict(image))
        return boxes_from_results(results, self._label)


def person_detector(
    models_dir: Path, min_score: float = 0.5, providers: Sequence[str] | None = None
) -> OnnxDetector:
    """People (RF-DETR nano, COCO class "person"); the whole person is blurred."""
    from open_image_models.detection.core.coco import COCO_CLASSES

    return OnnxDetector(
        ensure_model(PERSON_MODEL, models_dir),
        backend="rf_detr",
        min_score=min_score,
        label="person",
        class_labels=COCO_CLASSES,
        providers=providers,
    )


def plate_detector(
    models_dir: Path, min_score: float = 0.4, providers: Sequence[str] | None = None
) -> OnnxDetector:
    """Licence plates (YOLOv9 tiny, 384 px, end-to-end)."""
    return OnnxDetector(
        ensure_model(PLATE_MODEL, models_dir),
        backend="yolo_v9",
        min_score=min_score,
        class_labels=("License Plate",),
        providers=providers,
    )

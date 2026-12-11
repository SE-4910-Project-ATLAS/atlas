import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.privacy.detectors import (
    InferenceError,
    ModelFile,
    boxes_from_results,
    ensure_model,
    onnx_providers,
    predict_or_raise,
)

URL = "https://example.invalid/m.onnx"


@dataclass
class FakeBox:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class FakeResult:
    label: str
    confidence: float
    bounding_box: FakeBox


def test_results_become_xywh_boxes() -> None:
    results = [FakeResult("plate", 0.9, FakeBox(40, 50, 80, 60))]

    assert boxes_from_results(results) == [(40, 50, 40, 10)]


def test_results_of_other_labels_are_dropped() -> None:
    results = [
        FakeResult("person", 0.9, FakeBox(10, 10, 30, 60)),
        FakeResult("car", 0.9, FakeBox(50, 50, 150, 100)),
    ]

    assert boxes_from_results(results, label="person") == [(10, 10, 20, 50)]


def test_no_results_give_no_boxes() -> None:
    assert boxes_from_results([]) == []


def _fake_download(content: bytes):
    def download(url: str, target: Path) -> None:
        target.write_bytes(content)

    return download


def test_ensure_model_downloads_and_checks_the_file(tmp_path: Path) -> None:
    content = b"model bytes"
    model = ModelFile("m.onnx", URL, hashlib.sha256(content).hexdigest())

    path = ensure_model(model, tmp_path, download=_fake_download(content))

    assert path == tmp_path / "m.onnx"
    assert path.read_bytes() == content


def test_ensure_model_rejects_wrong_checksum(tmp_path: Path) -> None:
    model = ModelFile("m.onnx", URL, "0" * 64)

    with pytest.raises(ValueError, match="checksum"):
        ensure_model(model, tmp_path, download=_fake_download(b"tampered"))

    assert not (tmp_path / "m.onnx").exists()
    assert not (tmp_path / "m.onnx.part").exists()


def test_ensure_model_does_not_download_an_existing_valid_file(tmp_path: Path) -> None:
    content = b"model bytes"
    (tmp_path / "m.onnx").write_bytes(content)
    model = ModelFile("m.onnx", URL, hashlib.sha256(content).hexdigest())

    def no_download(url: str, target: Path) -> None:
        raise AssertionError("must not download")

    assert ensure_model(model, tmp_path, download=no_download) == tmp_path / "m.onnx"


def test_importing_detectors_does_not_need_onnx_runtime() -> None:
    # CI runs on Python 3.15, where ONNX Runtime is not available.
    import sys

    import app.privacy.detectors  # noqa: F401

    assert "onnxruntime" not in sys.modules
    assert "open_image_models" not in sys.modules


def test_auto_device_keeps_the_default_providers() -> None:
    assert onnx_providers("auto") is None


def test_cpu_device_uses_only_the_cpu() -> None:
    assert onnx_providers("cpu") == ["CPUExecutionProvider"]


def test_cuda_device_puts_cuda_first_and_keeps_the_cpu_fallback() -> None:
    available = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    assert onnx_providers("cuda", available) == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_cuda_device_without_cuda_fails_early() -> None:
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        onnx_providers("cuda", ["CPUExecutionProvider"])


def test_unknown_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="device"):
        onnx_providers("gpu")


LIBRARY_MODULE = "open_image_models.detection.core.yolo_v9.inference"


def test_a_swallowed_inference_error_is_raised() -> None:
    def predict():
        logging.getLogger(LIBRARY_MODULE).warning(
            "An error occurred during model inference: %s", "CUDA failure 700"
        )
        return []  # what the library returns: no boxes, as if the frame had none

    with pytest.raises(InferenceError, match="CUDA failure 700"):
        predict_or_raise(predict)


def test_a_normal_prediction_passes_and_later_calls_start_clean() -> None:
    def failing():
        logging.getLogger(LIBRARY_MODULE).warning("An error occurred during model inference: x")
        return []

    with pytest.raises(InferenceError):
        predict_or_raise(failing)

    assert predict_or_raise(lambda: ["box"]) == ["box"]


def test_other_library_warnings_do_not_stop_the_recording() -> None:
    def predict():
        logging.getLogger(LIBRARY_MODULE).warning("Model input size differs")
        return ["box"]

    assert predict_or_raise(predict) == ["box"]

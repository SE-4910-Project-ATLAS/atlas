"""The glue to Ultralytics, tested with stand-ins for the models (no PyTorch needed)."""

from pathlib import Path

import numpy as np
import pytest

from app.pipeline.crops import square_crop
from app.pipeline.settings import PipelineSettings
from app.pipeline.ultralytics_models import (
    BEACON_FILE,
    TRACKER_FILE,
    UltralyticsBeaconClassifier,
    UltralyticsClassifier,
    UltralyticsModels,
    UltralyticsTracker,
    class_index,
)


class Tensor:
    def __init__(self, data):
        self._data = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self._data

    def int(self):
        return self

    def tolist(self):
        return self._data.tolist()

    def item(self):
        return self._data.item()


class FakeDetector:
    def __init__(self, boxes, ids):
        self._boxes, self._ids, self.options = boxes, ids, None

    def track(self, image, **options):
        self.options = options

        class Boxes:
            xyxy = Tensor(self._boxes)
            id = None if self._ids is None else Tensor(self._ids)

        class Result:
            boxes = Boxes()

        return [Result()]


class FakeClassifier:
    names = {0: "other", 1: "Ambulance"}

    def __init__(self):
        self.crops = None

    def predict(self, crops, **options):
        self.crops = crops

        class Result:
            def __init__(self, p):
                self.probs = type("P", (), {"data": [Tensor(1 - p), Tensor(p)]})()

        return [Result(0.25 * (i + 1)) for i in range(len(crops))]


def test_tracker_returns_the_vehicles_with_their_ids():
    model = FakeDetector([[10, 20, 50, 60], [100, 20, 150, 70]], [3, 4])
    vehicles = UltralyticsTracker(model, PipelineSettings(), None).track(
        np.zeros((100, 200, 3), np.uint8)
    )
    assert [(v.track_id, v.box) for v in vehicles] == [
        (3, (10.0, 20.0, 50.0, 60.0)),
        (4, (100.0, 20.0, 150.0, 70.0)),
    ]
    # The chain of S4PT-52: vehicle classes only, ByteTrack with our settings, 960 px.
    assert model.options["classes"] == [2, 5, 7]
    assert model.options["imgsz"] == 960
    assert model.options["persist"] is True
    assert model.options["tracker"] == str(TRACKER_FILE)


def test_tracker_without_ids_gives_no_vehicles():
    model = FakeDetector([[10, 20, 50, 60]], None)
    assert (
        UltralyticsTracker(model, PipelineSettings(), None).track(np.zeros((9, 9, 3), np.uint8))
        == []
    )


def test_classifier_scores_the_ambulance_class_of_every_crop():
    model = FakeClassifier()
    scores = UltralyticsClassifier(model, PipelineSettings(), None).ambulance_scores(
        np.zeros((100, 200, 3), np.uint8), [(10, 20, 50, 60), (100, 20, 150, 70)]
    )
    assert scores == [0.25, 0.5]
    assert all(crop.shape == (224, 224, 3) for crop in model.crops)


def test_classifier_with_no_boxes_does_not_run_the_model():
    model = FakeClassifier()
    assert (
        UltralyticsClassifier(model, PipelineSettings(), None).ambulance_scores(
            np.zeros((9, 9, 3), np.uint8), []
        )
        == []
    )
    assert model.crops is None


def test_class_index_ignores_case_and_reports_the_classes():
    assert class_index({0: "other", 1: "Ambulance"}, "ambulance") == 1
    with pytest.raises(ValueError, match="other"):
        class_index({0: "other", 1: "car"}, "ambulance")


def test_missing_weights_are_reported_before_anything_is_loaded(tmp_path):
    with pytest.raises(FileNotFoundError, match="yolo11s.pt"):
        UltralyticsModels(tmp_path, PipelineSettings())
    (tmp_path / "yolo11s.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="ambulance-classifier.pt"):
        UltralyticsModels(tmp_path, PipelineSettings())


def test_square_crop_is_square_and_padded_at_the_edge():
    image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    inside = square_crop(image, (50, 20, 90, 60), 0.2)
    assert inside.shape[0] == inside.shape[1] == 56
    at_edge = square_crop(image, (0, 0, 40, 40), 0.2)
    assert at_edge.shape[0] == at_edge.shape[1] == 56


def test_the_tracker_settings_are_the_ones_of_the_training_tools():
    training = (
        Path(__file__).resolve().parents[1] / "training" / "configs" / "tracker_ambulance.yaml"
    )
    assert TRACKER_FILE.read_text() == training.read_text()


class FakeBeaconModel:
    names = {0: "off", 1: "on"}

    def predict(self, crops, **options):
        class Result:
            def __init__(self, p):
                self.probs = type("P", (), {"data": [Tensor(1 - p), Tensor(p)]})()

        return [Result(0.8) for _ in crops]


def test_beacon_classifier_gives_p_on_per_box():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    beacon = UltralyticsBeaconClassifier(FakeBeaconModel(), PipelineSettings(), None)
    assert beacon.beacon_scores(image, [(10, 10, 50, 40), (60, 10, 90, 40)]) == pytest.approx(
        [0.8, 0.8]
    )
    assert beacon.beacon_scores(image, []) == []


def test_the_beacon_weights_are_optional():
    assert BEACON_FILE == "beacon-classifier.pt"

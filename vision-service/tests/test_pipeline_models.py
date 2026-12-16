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


class SeedClassifier:
    names = {0: "ambulance", 1: "other"}

    def __init__(self, p):
        self.p, self.calls = p, 0

    def predict(self, crops, **options):
        self.calls += 1
        p = self.p

        class Result:
            probs = type("P", (), {"data": [Tensor(p), Tensor(1 - p)]})()

        return [Result() for _ in crops]


def test_several_seeds_give_the_mean_of_their_probabilities():
    seeds = [SeedClassifier(0.9), SeedClassifier(0.6), SeedClassifier(0.3)]
    classifier = UltralyticsClassifier(seeds, PipelineSettings(), None)
    scores = classifier.ambulance_scores(np.zeros((100, 200, 3), np.uint8), [(10, 20, 50, 60)])
    assert scores == [pytest.approx(0.6)]
    assert classifier.members == 3 and all(s.calls == 1 for s in seeds)


def yellow_image():
    image = np.full((100, 200, 3), (0, 200, 230), np.uint8)  # BGR: strong daylight yellow
    return image


def test_the_livery_gate_sets_a_yellow_daylight_crop_to_zero():
    classifier = UltralyticsClassifier([SeedClassifier(0.95)], PipelineSettings(), None)
    assert classifier.ambulance_scores(yellow_image(), [(10, 20, 50, 60)]) == [0.0]


def test_the_livery_gate_keeps_white_and_dark_crops_and_can_be_turned_off():
    from dataclasses import replace

    white = np.full((100, 200, 3), 230, np.uint8)
    classifier = UltralyticsClassifier([SeedClassifier(0.95)], PipelineSettings(), None)
    assert classifier.ambulance_scores(white, [(10, 20, 50, 60)]) == [0.95]
    # Night: yellow under sodium light with many dark pixels is not gated.
    night = yellow_image()
    night[:, :, :] = (0, 40, 46)
    night[40:60, 20:40] = (0, 200, 230)
    assert classifier.ambulance_scores(night, [(10, 20, 50, 60)]) == [0.95]
    off = UltralyticsClassifier(
        [SeedClassifier(0.95)], replace(PipelineSettings(), livery_gate=None), None
    )
    assert off.ambulance_scores(yellow_image(), [(10, 20, 50, 60)]) == [0.95]


def test_the_gate_is_the_one_of_the_training_tools():
    from app.pipeline import livery

    assert livery.YELLOW_GATE == 0.10 and livery.DARK_LIMIT == 0.10


def test_only_numbered_seed_files_join_the_mean(tmp_path, caplog):
    from app.pipeline.ultralytics_models import seed_files

    for name in [
        "ambulance-classifier-10.pt",
        "ambulance-classifier-2.pt",
        "ambulance-classifier-old.pt",
    ]:
        (tmp_path / name).write_bytes(b"w")
    assert [p.name for p in seed_files(tmp_path)] == [
        "ambulance-classifier-2.pt",
        "ambulance-classifier-10.pt",
    ]
    assert "ambulance-classifier-old.pt" in caplog.text


def test_a_weights_file_is_traced_by_its_digest(tmp_path):
    from app.pipeline.ultralytics_models import file_digest

    (tmp_path / "a.pt").write_bytes(b"one")
    (tmp_path / "b.pt").write_bytes(b"two")
    assert len(file_digest(tmp_path / "a.pt")) == 12
    assert file_digest(tmp_path / "a.pt") != file_digest(tmp_path / "b.pt")

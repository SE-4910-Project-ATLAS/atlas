import numpy as np
import pytest

from app.privacy.anonymizer import Anonymizer
from app.privacy.blur import Box


class ScriptedDetector:
    """Returns the boxes given for each call in turn, then nothing."""

    def __init__(self, per_frame: list[list[Box]]) -> None:
        self._per_frame = list(per_frame)

    def detect(self, image: np.ndarray) -> list[Box]:
        return self._per_frame.pop(0) if self._per_frame else []


def _noise_image() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)


def _is_blurred(result: np.ndarray, original: np.ndarray, box: Box) -> bool:
    x, y, w, h = box
    return not np.array_equal(result[y : y + h, x : x + w], original[y : y + h, x : x + w])


def test_all_detector_boxes_are_blurred() -> None:
    person, plate = (10, 10, 30, 30), (100, 70, 40, 20)
    anonymizer = Anonymizer(
        people=ScriptedDetector([[person]]), plates=ScriptedDetector([[plate]]), hold_frames=0
    )
    image = _noise_image()

    frame = anonymizer.process(image)

    assert _is_blurred(frame.image, image, person)
    assert _is_blurred(frame.image, image, plate)
    assert (frame.people, frame.plates) == (1, 1)


def test_region_stays_blurred_for_hold_frames_after_last_detection() -> None:
    box = (40, 30, 40, 30)
    anonymizer = Anonymizer(
        people=ScriptedDetector([[box]]), plates=ScriptedDetector([]), hold_frames=5
    )
    image = _noise_image()

    results = [anonymizer.process(image) for _ in range(7)]

    for index in range(6):  # the detection frame and the 5 held frames
        assert _is_blurred(results[index].image, image, box), f"frame {index + 1}"
    assert not _is_blurred(results[6].image, image, box), "frame 7"


def test_held_regions_are_not_counted_as_detections() -> None:
    box = (40, 30, 40, 30)
    anonymizer = Anonymizer(
        people=ScriptedDetector([[box]]), plates=ScriptedDetector([]), hold_frames=5
    )
    image = _noise_image()

    first, second = anonymizer.process(image), anonymizer.process(image)

    assert (first.people, second.people) == (1, 0)


class CountingDetector:
    """Always finds the same box and counts how often it was called."""

    def __init__(self, box: Box) -> None:
        self.box, self.calls = box, 0

    def detect(self, image: np.ndarray) -> list[Box]:
        self.calls += 1
        return [self.box]


def test_detectors_run_every_nth_frame_and_boxes_are_held_between() -> None:
    box = (40, 30, 40, 30)
    people = CountingDetector(box)
    anonymizer = Anonymizer(
        people=people, plates=ScriptedDetector([]), hold_frames=5, detect_every=3
    )
    image = _noise_image()

    results = [anonymizer.process(image) for _ in range(6)]

    assert people.calls == 2  # frames 1 and 4
    assert all(_is_blurred(r.image, image, box) for r in results)


def test_hold_must_cover_the_frames_between_detections() -> None:
    with pytest.raises(ValueError, match="hold_frames"):
        Anonymizer(
            people=ScriptedDetector([]), plates=ScriptedDetector([]), hold_frames=1, detect_every=3
        )


def test_returned_image_is_not_the_input_object() -> None:
    anonymizer = Anonymizer(people=ScriptedDetector([]), plates=ScriptedDetector([]))
    image = _noise_image()

    frame = anonymizer.process(image)

    assert frame.image is not image
    assert np.array_equal(frame.image, image)

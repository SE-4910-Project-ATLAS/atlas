from dataclasses import dataclass

import numpy as np

from app.privacy.blur import Box, blur_regions
from app.privacy.detectors import Detector


@dataclass(frozen=True)
class AnonymizedFrame:
    image: np.ndarray  # blurred copy; the only version that may be stored
    people: int  # people detected in this frame (held regions not counted)
    plates: int  # plates detected in this frame (held regions not counted)
    # False when the detectors did not run on this frame: its blur boxes come from an
    # earlier frame, and an object that moved since then can be partly outside them.
    detected: bool = True


class Anonymizer:
    """Blurs people and licence plates in each frame of one camera.

    A detected region stays blurred for `hold_frames` frames after it was last seen,
    so a detection that flickers between frames does not leave single frames
    unblurred. With `detect_every` > 1 the detectors run only on every n-th frame;
    the frames in between are marked `detected=False`, because a moving person or
    plate can be partly outside the held boxes there. Do not store those frames.
    """

    def __init__(
        self, people: Detector, plates: Detector, hold_frames: int = 5, detect_every: int = 1
    ) -> None:
        if detect_every < 1:
            raise ValueError("detect_every must be at least 1")
        if hold_frames < detect_every - 1:
            raise ValueError("hold_frames must cover the frames between two detections")
        self._people, self._plates = people, plates
        self._hold, self._every = hold_frames, detect_every
        self._frame = 0
        self._held: list[tuple[Box, int]] = []  # box and the last frame it is blurred in

    def process(self, image: np.ndarray) -> AnonymizedFrame:
        people: list[Box] = []
        plates: list[Box] = []
        detected = self._frame % self._every == 0
        if detected:
            people, plates = self._people.detect(image), self._plates.detect(image)
            until = self._frame + self._hold
            self._held += [(box, until) for box in people + plates]
        self._held = [(box, until) for box, until in self._held if until >= self._frame]
        blurred = blur_regions(image, [box for box, _ in self._held])
        self._frame += 1
        return AnonymizedFrame(blurred, len(people), len(plates), detected)

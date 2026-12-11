"""What the pipeline needs from the vehicle tracker and the crop classifier.

The pipeline only knows these two interfaces, so that the tests run with fakes and the
real models (Ultralytics, see ultralytics_models.py) are loaded only when they are used.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class TrackedVehicle:
    track_id: int
    box: Box


class VehicleTracker(Protocol):
    """Stage S1: vehicles with a track id. Keeps its state between calls (one per camera)."""

    def track(self, image: np.ndarray) -> list[TrackedVehicle]: ...


class CropClassifier(Protocol):
    """Stage S4: p(ambulance) of the crop around each box, in the order of the boxes."""

    def ambulance_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]: ...


class BeaconClassifier(Protocol):
    """Stage S5: p(beacon on) of the crop around each box, in the order of the boxes."""

    def beacon_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]: ...

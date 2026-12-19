"""Fakes and helpers for the tests of app.pipeline."""

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from app.ingest.models import Frame
from app.pipeline.models import Box, TrackedVehicle

START = datetime(2026, 12, 5, 10, 0, 0, tzinfo=UTC)
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "contracts" / "schemas"


def _load(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


_SCHEMAS = [
    _load("common.schema.json"),
    _load("i2-event.schema.json"),
    _load("i3-camera-status.schema.json"),
    _load("i3b-density.schema.json"),
]
_REGISTRY = Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in _SCHEMAS)
I2_VALIDATOR = Draft202012Validator(_SCHEMAS[1], registry=_REGISTRY)
I3_VALIDATOR = Draft202012Validator(_SCHEMAS[2], registry=_REGISTRY)
I3B_VALIDATOR = Draft202012Validator(_SCHEMAS[3], registry=_REGISTRY)


def frame_at(seconds: float, camera_id: str = "izum-001") -> Frame:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    return Frame(camera_id, START + timedelta(seconds=seconds), image)


def vehicle(track_id: int, x: float = 100.0, width: float = 40.0) -> TrackedVehicle:
    return TrackedVehicle(track_id, (x, 50.0, x + width, 80.0))


class ScriptedTracker:
    """Returns what `script(call number)` says; counts the calls."""

    def __init__(self, script: Callable[[int], list[TrackedVehicle]]) -> None:
        self._script, self.calls = script, 0

    def track(self, image: np.ndarray) -> list[TrackedVehicle]:
        self.calls += 1
        return self._script(self.calls - 1)


class ScriptedClassifier:
    """p(ambulance) of a box: `score(box)`."""

    def __init__(self, score: Callable[[Box], float]) -> None:
        self._score = score

    def ambulance_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]:
        return [self._score(b) for b in boxes]


class ScriptedBeacon:
    """p(beacon on) of a box at a frame: `score(frame number, box)`; counts the boxes scored."""

    def __init__(self, score: Callable[[int, Box], float]) -> None:
        self._score, self.calls, self.boxes = score, 0, 0

    def beacon_scores(self, image: np.ndarray, boxes: Sequence[Box]) -> list[float]:
        self.calls += 1
        self.boxes += len(boxes)
        return [self._score(self.calls - 1, b) for b in boxes]

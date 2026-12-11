import json
from pathlib import Path

import numpy as np

from app.ingest.models import Frame
from app.recording.ambulance import AmbulanceSighting
from app.recording.record import record
from tests.test_recording import MarkingAnonymizer, WriterFactory, frames


class ScriptedCounter:
    """Reports a sighting of `track_id` on the given frame numbers (0-based)."""

    def __init__(self, sightings: dict[int, str]) -> None:
        self._sightings, self._index = sightings, 0
        self.seen: list[np.ndarray] = []

    def update(self, frame: Frame) -> list[AmbulanceSighting]:
        self.seen.append(frame.image)
        track = self._sightings.get(self._index)
        self._index += 1
        if track is None:
            return []
        return [AmbulanceSighting(frame.camera_id, frame.timestamp, track, 0.9)]


def run(tmp_path: Path, counter, stop_after: int | None, count: int = 100, duration_s=600.0):
    factory = WriterFactory()
    clips = record(
        frames(count),
        MarkingAnonymizer(),
        out_dir=tmp_path,
        duration_s=duration_s,
        segment_s=300.0,
        fps=10.0,
        models={},
        writer_factory=factory,
        counter=counter,
        stop_after=stop_after,
    )
    return clips, sum(len(w.frames) for w in factory.writers)


def test_stops_after_n_distinct_ambulances(tmp_path: Path) -> None:
    counter = ScriptedCounter({10: "a", 30: "b", 50: "c"})

    _, written = run(tmp_path, counter, stop_after=2)

    assert written == 31  # frames 0..30; the second ambulance is on frame 30


def test_same_track_is_counted_once(tmp_path: Path) -> None:
    counter = ScriptedCounter({10: "a", 20: "a", 30: "b"})

    _, written = run(tmp_path, counter, stop_after=2)

    assert written == 31


def test_stops_at_max_duration_when_no_ambulance(tmp_path: Path) -> None:
    _, written = run(tmp_path, ScriptedCounter({}), stop_after=2, duration_s=5.0)

    assert written == 50


def test_sidecar_lists_ambulance_times(tmp_path: Path) -> None:
    clips, _ = run(tmp_path, ScriptedCounter({10: "a", 30: "b"}), stop_after=None, count=40)

    meta = json.loads(clips[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["ambulances"] == [
        {"ts": "2026-11-30T08:15:01Z", "track_id": "a", "confidence": 0.9},
        {"ts": "2026-11-30T08:15:03Z", "track_id": "b", "confidence": 0.9},
    ]


def test_counter_sees_original_frame_and_writer_gets_blurred_frame(tmp_path: Path) -> None:
    counter = ScriptedCounter({})
    factory = WriterFactory()

    record(
        frames(3),
        MarkingAnonymizer(),
        out_dir=tmp_path,
        duration_s=60.0,
        segment_s=300.0,
        fps=10.0,
        models={},
        writer_factory=factory,
        counter=counter,
    )

    assert all((image == 10).all() for image in counter.seen)  # original pixels
    assert all((image == 255).all() for image in factory.writers[0].frames)  # blurred copy


def test_importing_the_counter_does_not_need_the_training_environment() -> None:
    import sys

    import app.recording.ambulance  # noqa: F401

    assert "ultralytics" not in sys.modules
    assert "torch" not in sys.modules


def test_without_counter_the_sidecar_has_no_ambulance_list(tmp_path: Path) -> None:
    clips = record(
        frames(3),
        MarkingAnonymizer(),
        out_dir=tmp_path,
        duration_s=60.0,
        segment_s=300.0,
        fps=10.0,
        models={},
        writer_factory=WriterFactory(),
    )

    assert "ambulances" not in json.loads(clips[0].with_suffix(".json").read_text("utf-8"))


class EveryThirdAnonymizer(MarkingAnonymizer):
    """Like an Anonymizer with detect_every=3: only every third frame is detected."""

    def process(self, image: np.ndarray):
        frame = super().process(image)
        return type(frame)(frame.image, 0, 0, detected=(self.calls - 1) % 3 == 0)


def test_ambulance_on_a_frame_that_is_not_written_is_still_listed(tmp_path: Path) -> None:
    clips = record(
        frames(20),
        EveryThirdAnonymizer(),
        out_dir=tmp_path,
        duration_s=600.0,
        segment_s=300.0,
        fps=10.0,
        models={},
        writer_factory=WriterFactory(),
        counter=ScriptedCounter({10: "a", 19: "b"}),  # frames 10 and 19 are not written
    )

    meta = json.loads(clips[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert [a["track_id"] for a in meta["ambulances"]] == ["a", "b"]


def test_stop_signals_end_the_recording_like_ctrl_c() -> None:
    import signal

    import pytest

    from app.recording.record import install_stop_signals

    saved = {
        n: signal.getsignal(n)
        for n in (signal.SIGTERM, getattr(signal, "SIGBREAK", signal.SIGTERM))
    }
    try:
        installed = install_stop_signals()
        assert signal.SIGTERM in installed
        with pytest.raises(KeyboardInterrupt):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    finally:
        for number, handler in saved.items():
            signal.signal(number, handler)

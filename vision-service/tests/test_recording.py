import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ingest.models import Frame
from app.privacy.anonymizer import AnonymizedFrame
from app.recording.record import delete_expired, opencv_writer, record

START = datetime(2026, 11, 30, 8, 15, 0, tzinfo=UTC)
URL = "https://secret-camera.example/stream.m3u8"


def frames(count: int, fps: float = 10.0, gap_after: int | None = None, gap_s: float = 0.0):
    """Frames of camera izum-001, one every 1/fps s; optionally a gap after frame `gap_after`."""
    t = START
    for i in range(count):
        yield Frame("izum-001", t, np.full((48, 64, 3), 10, dtype=np.uint8))
        t += timedelta(seconds=1 / fps)
        if gap_after is not None and i == gap_after:
            t += timedelta(seconds=gap_s)


class MarkingAnonymizer:
    """Returns the frame with every pixel set to 255, so written frames can be recognised."""

    def __init__(self, people: int = 0, plates: int = 0) -> None:
        self.calls, self._people, self._plates = 0, people, plates

    def process(self, image: np.ndarray) -> AnonymizedFrame:
        self.calls += 1
        return AnonymizedFrame(np.full_like(image, 255), self._people, self._plates)


class FakeWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self.path, self.fps, self.size = path, fps, size
        self.frames: list[np.ndarray] = []
        self.closed = False
        path.write_bytes(b"")  # the clip file exists while it is written

    def write(self, image: np.ndarray) -> None:
        self.frames.append(image)

    def release(self) -> None:
        self.closed = True


class WriterFactory:
    def __init__(self) -> None:
        self.writers: list[FakeWriter] = []

    def __call__(self, path: Path, fps: float, size: tuple[int, int]) -> FakeWriter:
        writer = FakeWriter(path, fps, size)
        self.writers.append(writer)
        return writer


def run(tmp_path: Path, source, anonymizer=None, duration_s=600.0, segment_s=300.0):
    factory = WriterFactory()
    clips = record(
        source,
        anonymizer or MarkingAnonymizer(),
        out_dir=tmp_path,
        duration_s=duration_s,
        segment_s=segment_s,
        fps=10.0,
        models={"person": "p.onnx", "plate": "q.onnx"},
        writer_factory=factory,
    )
    return clips, factory


def sidecar(clip: Path) -> dict:
    return json.loads(clip.with_suffix(".json").read_text(encoding="utf-8"))


def test_writes_only_anonymized_frames(tmp_path: Path) -> None:
    anonymizer = MarkingAnonymizer()

    _, factory = run(tmp_path, frames(20), anonymizer)

    written = [f for w in factory.writers for f in w.frames]
    assert len(written) == 20 == anonymizer.calls
    assert all((f == 255).all() for f in written)


def test_file_names_use_camera_and_utc_start(tmp_path: Path) -> None:
    clips, _ = run(tmp_path, frames(5))

    assert [c.name for c in clips] == ["izum-001_20261130T081500Z.mp4"]


def test_stops_at_duration(tmp_path: Path) -> None:
    _, factory = run(tmp_path, frames(100), duration_s=3.0)

    assert sum(len(w.frames) for w in factory.writers) == 30


def test_segments_split_at_segment_length(tmp_path: Path) -> None:
    clips, factory = run(tmp_path, frames(50), segment_s=2.0)

    assert [len(w.frames) for w in factory.writers] == [20, 20, 10]
    assert all(w.closed for w in factory.writers)
    assert len(clips) == 3


def test_stream_drop_closes_segment_and_starts_new_one(tmp_path: Path) -> None:
    clips, factory = run(tmp_path, frames(20, gap_after=9, gap_s=30.0))

    assert [len(w.frames) for w in factory.writers] == [10, 10]
    assert clips[1].name == "izum-001_20261130T081531Z.mp4"


def test_interrupt_finalises_open_segment(tmp_path: Path) -> None:
    def interrupted():
        yield from frames(5)
        raise KeyboardInterrupt

    clips, factory = run(tmp_path, interrupted())

    assert factory.writers[0].closed
    assert sidecar(clips[0])["frames_written"] == 5


def test_metadata_records_frame_size_and_detection_counts(tmp_path: Path) -> None:
    clips, _ = run(tmp_path, frames(10), MarkingAnonymizer(people=2, plates=1))

    meta = sidecar(clips[0])
    assert meta["camera_id"] == "izum-001"
    assert meta["start"] == "2026-11-30T08:15:00Z"
    assert meta["end"] == "2026-11-30T08:15:00.900000Z"
    assert meta["frame_size"] == [64, 48]
    assert meta["fps"] == 10.0
    assert meta["frames_written"] == 10
    assert (meta["people_detected"], meta["plates_detected"]) == (20, 10)
    assert meta["models"] == {"person": "p.onnx", "plate": "q.onnx"}


def test_metadata_never_contains_stream_url(tmp_path: Path) -> None:
    clips, _ = run(tmp_path, frames(10))

    assert URL not in clips[0].with_suffix(".json").read_text(encoding="utf-8")
    assert "url" not in sidecar(clips[0])


def test_slow_frames_are_repeated_so_the_clip_keeps_real_time(tmp_path: Path) -> None:
    # Frames arrive at 2 fps (slow processing), the clip is written at 10 fps.
    clips, factory = run(tmp_path, frames(3, fps=2.0))

    assert len(factory.writers[0].frames) == 11  # 0.0 s .. 1.0 s at 10 fps
    assert sidecar(clips[0])["frames_received"] == 3


def test_fast_frames_are_skipped_so_the_clip_keeps_real_time(tmp_path: Path) -> None:
    # Frames arrive at 20 fps, the clip is written at 10 fps.
    _, factory = run(tmp_path, frames(20, fps=20.0))

    assert len(factory.writers[0].frames) == 10


def test_wall_clock_deadline_stops_a_camera_that_stays_offline(tmp_path: Path) -> None:
    import threading

    stopped = threading.Event()

    def offline_after_three():
        yield from frames(3)
        stopped.wait(10)  # the reader keeps waiting for the camera until it is stopped

    factory = WriterFactory()
    start = time.monotonic()
    clips = record(
        offline_after_three(),
        MarkingAnonymizer(),
        out_dir=tmp_path,
        duration_s=0.3,
        segment_s=300.0,
        fps=10.0,
        models={},
        writer_factory=factory,
        on_deadline=stopped.set,
    )

    assert time.monotonic() - start < 5
    assert stopped.is_set()
    assert len(clips) == 1 and factory.writers[0].closed


class BrightBoxDetector:
    """A perfect plate detector: the box around all pixels of value 255."""

    def detect(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        ys, xs = np.nonzero((image == 255).all(axis=2))
        if len(xs) == 0:
            return []
        return [(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)]


class NoDetector:
    def detect(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        return []


def test_moving_plate_is_never_written_unblurred_between_detections(tmp_path: Path) -> None:
    from app.privacy.anonymizer import Anonymizer

    def moving_plate():
        # A striped 40x12 plate on an 800x480 frame (izum-002), moving 20 px per frame.
        for i in range(12):
            image = np.zeros((480, 800, 3), np.uint8)
            x = 100 + 20 * i
            image[200:212, x : x + 40 : 2] = 255
            yield Frame("izum-002", START + timedelta(seconds=i / 10), image)

    anonymizer = Anonymizer(NoDetector(), BrightBoxDetector(), hold_frames=5, detect_every=3)

    _, factory = run(tmp_path, moving_plate(), anonymizer)

    written = [f for w in factory.writers for f in w.frames]
    assert len(written) >= 10  # the clip keeps real time
    assert all((f != 255).any(axis=2).all() for f in written), "plate pixels written unblurred"


def test_sidecar_is_written_when_a_clip_starts(tmp_path: Path) -> None:
    # If the recorder is killed hard, the open clip must still have a sidecar,
    # so that the 30-day deletion finds it.
    seen: list[dict] = []

    def checked():
        for i, frame in enumerate(frames(5)):
            if i == 3:  # the clip is open and has 3 frames
                seen.extend(
                    json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*.json")
                )
            yield frame

    run(tmp_path, checked())

    assert [(m["camera_id"], m["start"]) for m in seen] == [("izum-001", "2026-11-30T08:15:00Z")]


def test_frame_size_change_starts_a_new_clip(tmp_path: Path) -> None:
    def resized():
        for i, frame in enumerate(frames(10)):
            if i >= 5:  # an HLS stream can switch to another resolution
                frame = Frame(frame.camera_id, frame.timestamp, np.zeros((72, 96, 3), np.uint8))
            yield frame

    clips, factory = run(tmp_path, resized())

    assert [(w.size, len(w.frames)) for w in factory.writers] == [((64, 48), 5), ((96, 72), 5)]
    # Both clips start in the same second; the second must not overwrite the first.
    assert [c.name for c in clips] == [
        "izum-001_20261130T081500Z.mp4",
        "izum-001_20261130T081500Z_2.mp4",
    ]


def test_writer_that_cannot_open_raises(tmp_path: Path, monkeypatch) -> None:
    class ClosedWriter:
        def __init__(self, *args) -> None:
            pass

        def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
            return False

    monkeypatch.setattr(cv2, "VideoWriter", ClosedWriter)

    with pytest.raises(RuntimeError, match="cannot open"):
        opencv_writer(tmp_path / "x.mp4", 10.0, (64, 48))


def test_delete_expired_skips_files_that_are_not_valid_sidecars(tmp_path: Path) -> None:
    (tmp_path / "notes.json").write_text('{"other": 1}', encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    old = _clip_from(tmp_path, START - timedelta(days=40))

    assert delete_expired(tmp_path, max_age_days=30, now=START) == [old]
    assert (tmp_path / "notes.json").exists() and (tmp_path / "broken.json").exists()


def test_opencv_writer_produces_a_playable_clip(tmp_path: Path) -> None:
    clips = record(
        frames(15),
        MarkingAnonymizer(),
        out_dir=tmp_path,
        duration_s=60.0,
        segment_s=300.0,
        fps=10.0,
        models={},
    )

    capture = cv2.VideoCapture(str(clips[0]))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    assert count == 15


def _clip_from(tmp_path: Path, start: datetime) -> Path:
    clip = tmp_path / f"izum-001_{start:%Y%m%dT%H%M%SZ}.mp4"
    clip.write_bytes(b"video")
    start_text = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    clip.with_suffix(".json").write_text(json.dumps({"start": start_text}), encoding="utf-8")
    return clip


def test_delete_expired_removes_clip_and_sidecar_older_than_30_days(tmp_path: Path) -> None:
    clip = _clip_from(tmp_path, START - timedelta(days=30, minutes=1))

    deleted = delete_expired(tmp_path, max_age_days=30, now=START)

    assert deleted == [clip]
    assert not clip.exists() and not clip.with_suffix(".json").exists()


def test_delete_expired_keeps_clip_of_29_days(tmp_path: Path) -> None:
    clip = _clip_from(tmp_path, START - timedelta(days=29))

    assert delete_expired(tmp_path, max_age_days=30, now=START) == []
    assert clip.exists()


def test_a_detector_failure_stops_the_recording_without_writing_the_frame(
    tmp_path: Path,
) -> None:
    from app.privacy.detectors import InferenceError

    class FailingAfterFive(MarkingAnonymizer):
        def process(self, image: np.ndarray) -> AnonymizedFrame:
            if self.calls == 5:
                raise InferenceError("CUDA failure 700")
            return super().process(image)

    factory = WriterFactory()
    with pytest.raises(InferenceError):
        record(
            frames(20),
            FailingAfterFive(),
            out_dir=tmp_path,
            duration_s=600.0,
            segment_s=300.0,
            fps=10.0,
            models={"person": "p.onnx", "plate": "q.onnx"},
            writer_factory=factory,
        )

    assert [len(w.frames) for w in factory.writers] == [5]  # nothing after the failure
    assert factory.writers[0].closed  # the clip written so far stays readable

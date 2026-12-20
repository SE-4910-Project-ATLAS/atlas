"""Traffic density of one camera (S4PT-81): app/pipeline/density.py."""

from datetime import timedelta

import pytest

from app.pipeline.density import DensityCounter
from app.pipeline.models import TrackedVehicle
from tests.pipeline_helpers import I3B_VALIDATOR, START


def at(seconds: float):
    return START + timedelta(seconds=seconds)  # START is 10:00:00, the start of a minute


def box_at(track_id: int, x: float, height: float = 30.0) -> TrackedVehicle:
    return TrackedVehicle(track_id, (x, 50.0, x + 40.0, 50.0 + height))


def run(counter: DensityCounter, frames: dict[float, list[TrackedVehicle]]) -> list[dict]:
    """Feed the frames in time order; the messages returned by update, then by flush."""
    messages = []
    for seconds in sorted(frames):
        messages += counter.update(at(seconds), frames[seconds])
    return messages + counter.flush()


def every(step: float, start: float, end: float) -> list[float]:
    n = round((end - start) / step)
    return [round(start + i * step, 3) for i in range(n)]


# Tests: FR-09 rev 1
def test_each_track_is_counted_once_and_short_tracks_not_at_all() -> None:
    frames = {t: [box_at(1, 100), box_at(2, 200)] for t in every(0.2, 0, 10)}
    frames[10.0] = [box_at(3, 300)]  # seen in one frame only: a wrong detection
    frames[10.2] = [box_at(3, 300)]
    (message,) = run(DensityCounter("izum-k54"), frames)
    assert message["vehicle_count"] == 2


# Tests: FR-09 rev 1, NFR-07 rev 1
def test_one_message_per_minute_when_the_next_minute_starts() -> None:
    counter = DensityCounter("izum-k54")
    frames = {t: [box_at(int(t // 20) + 1, 100)] for t in every(0.2, 0, 120)}
    messages = []
    for seconds in sorted(frames):
        new = counter.update(at(seconds), frames[seconds])
        if new:
            assert seconds == 60.0  # the first frame of the next minute closes the first
        messages += new
    messages += counter.flush()

    assert [m["ts"] for m in messages] == ["2026-12-05T10:01:00.000Z", "2026-12-05T10:02:00.000Z"]
    assert [m["vehicle_count"] for m in messages] == [3, 3]  # a new track every 20 s
    for message in messages:
        I3B_VALIDATOR.validate(message)
        assert message["interval_s"] == 60
        assert message["observed_s"] == pytest.approx(60, abs=0.3)
        assert message["avg_speed_kmh"] is None and message["congestion"] is None


def test_relative_speed_is_box_heights_per_second() -> None:
    # Track 1 moves 30 px/s with a 30 px high box: 1 box height per second. Track 2 stands.
    frames = {t: [box_at(1, 100 + 30 * t), box_at(2, 400)] for t in every(0.2, 0, 10)}
    (message,) = run(DensityCounter("izum-k54"), frames)
    assert message["relative_speed"] == pytest.approx(0.5, abs=0.01)  # mean of 1 and 0


def test_a_far_vehicle_gets_the_same_relative_speed() -> None:
    # Half the box height and half the pixels per second: the same relative speed.
    near = {t: [box_at(1, 100 + 30 * t, height=30)] for t in every(0.2, 0, 10)}
    far = {t: [box_at(1, 100 + 15 * t, height=15)] for t in every(0.2, 0, 10)}
    (a,) = run(DensityCounter("izum-k54"), near)
    (b,) = run(DensityCounter("izum-k54"), far)
    assert a["relative_speed"] == pytest.approx(b["relative_speed"]) == pytest.approx(1.0)


def test_no_speed_without_a_track_seen_long_enough() -> None:
    (message,) = run(DensityCounter("izum-k54"), {0.0: [box_at(1, 100)], 0.2: []})
    assert message["relative_speed"] is None
    I3B_VALIDATOR.validate(message)


# Tests: NFR-07 rev 1
def test_a_camera_that_stops_gives_no_message_for_the_missing_minutes() -> None:
    frames = {t: [box_at(1, 100)] for t in every(0.2, 0, 10)}  # 10 s, then offline
    frames |= {t: [box_at(2, 100)] for t in every(0.2, 200, 210)}  # back at 10:03:20
    messages = run(DensityCounter("izum-k54"), frames)
    assert [m["ts"] for m in messages] == ["2026-12-05T10:01:00.000Z", "2026-12-05T10:04:00.000Z"]
    assert [m["observed_s"] for m in messages] == [pytest.approx(9.8), pytest.approx(9.8)]


def test_a_pause_longer_than_two_seconds_is_not_observed_time() -> None:
    frames = {t: [] for t in every(0.2, 0, 10) + every(0.2, 30, 40)}
    (message,) = run(DensityCounter("izum-k54"), frames)
    assert message["observed_s"] == pytest.approx(19.6)
    assert message["vehicle_count"] == 0


def test_flush_gives_the_open_interval_once() -> None:
    counter = DensityCounter("izum-k54")
    assert counter.flush() == []
    counter.update(at(1), [])
    assert len(counter.flush()) == 1
    assert counter.flush() == []


def test_the_camera_id_must_be_allowed_in_messages() -> None:
    with pytest.raises(ValueError):
        DensityCounter("İzum K54")


SIZE = (1000, 500)  # width, height of the frames in the counting line tests
ACROSS = ((0.5, 0.0), (0.5, 1.0))  # a vertical line through the middle: x = 500 px


def run_sized(counter: DensityCounter, frames: dict[float, list[TrackedVehicle]]) -> list[dict]:
    messages = []
    for seconds in sorted(frames):
        messages += counter.update(at(seconds), frames[seconds], SIZE)
    return messages + counter.flush()


# Tests: FR-09 rev 1, NFR-06 rev 1
def test_with_a_counting_line_only_vehicles_crossing_it_are_counted() -> None:
    frames = {}
    for t in every(0.2, 0, 10):
        vehicles = [box_at(1, 380 + 30 * t), box_at(2, 200)]  # 1 crosses x = 500, 2 is parked
        # Track 3 crosses, is lost and found again as track 4 on the other side.
        vehicles.append(box_at(3, 440 + 30 * t) if t < 5 else box_at(4, 440 + 30 * t))
        frames[t] = vehicles
    (message,) = run_sized(DensityCounter("izum-k54", count_line=ACROSS), frames)
    assert message["vehicle_count"] == 2
    # The speed is the mean of the counted vehicles (1 box height per second); the parked
    # vehicle is left out.
    assert message["relative_speed"] == pytest.approx(1.0, abs=0.01)


# Tests: FR-09 rev 1
def test_a_vehicle_passing_beside_the_end_of_the_line_is_not_counted() -> None:
    short = ((0.5, 0.0), (0.5, 0.1))  # from y = 0 to y = 50 px; the boxes end at y = 80
    frames = {t: [box_at(1, 380 + 30 * t)] for t in every(0.2, 0, 10)}
    (message,) = run_sized(DensityCounter("izum-k54", count_line=short), frames)
    assert message["vehicle_count"] == 0
    assert message["relative_speed"] is None


def test_a_counting_line_needs_the_frame_size() -> None:
    counter = DensityCounter("izum-k54", count_line=ACROSS)
    with pytest.raises(ValueError, match="frame size"):
        counter.update(at(0), [box_at(1, 100)])

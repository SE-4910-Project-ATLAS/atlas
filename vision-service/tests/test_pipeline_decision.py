from app.pipeline.decision import TrackDecider
from app.pipeline.settings import PipelineSettings
from tests.pipeline_helpers import vehicle


def run(decider: TrackDecider, track_id: int, scores: list[float], start: float = 0.0, x=100.0):
    """Feed one vehicle at 5 frames per second; return the frames that confirmed it."""
    confirmed = []
    for i, p in enumerate(scores):
        result = decider.update(start + i * 0.2, [vehicle(track_id, x=x)], [p])
        if result:
            confirmed.append((i, result))
    return confirmed


# Tests: FR-06 rev 1
def test_needs_five_frames():
    decider = TrackDecider(PipelineSettings())
    confirmed = run(decider, 1, [0.95] * 8)
    assert [i for i, _ in confirmed] == [4]  # the fifth frame


def test_needs_a_mean_of_0_7():
    decider = TrackDecider(PipelineSettings())
    assert run(decider, 1, [0.69] * 20) == []


def test_the_mean_decides_not_single_frames():
    decider = TrackDecider(PipelineSettings())
    # Mean after five frames: 0.74, although two frames are below 0.7.
    confirmed = run(decider, 1, [1.0, 1.0, 1.0, 0.35, 0.35])
    assert confirmed[0][1][0].confidence == 0.74


def test_a_track_is_confirmed_once():
    decider = TrackDecider(PipelineSettings())
    assert len(run(decider, 1, [0.9] * 50)) == 1


def test_a_second_vehicle_somewhere_else_is_confirmed_too():
    decider = TrackDecider(PipelineSettings())
    assert len(run(decider, 1, [0.9] * 10, x=100)) == 1
    assert len(run(decider, 2, [0.9] * 10, start=10.0, x=600)) == 1


def test_the_same_place_alarms_once():
    # A parked ambulance is lost and found again: the new track id is the same place.
    decider = TrackDecider(PipelineSettings())
    assert len(run(decider, 1, [0.9] * 10)) == 1
    assert run(decider, 2, [0.9] * 10, start=10.0) == []
    assert run(decider, 3, [0.9] * 10, start=20.0) == []


def test_a_held_back_track_is_confirmed_when_it_drives_away():
    decider = TrackDecider(PipelineSettings())
    run(decider, 1, [0.9] * 10)
    assert run(decider, 2, [0.9] * 10, start=10.0) == []
    moved = run(decider, 2, [0.9] * 3, start=12.0, x=400)  # far from the first place
    assert len(moved) == 1


def test_the_place_is_free_again_after_the_window():
    settings = PipelineSettings(place_window_s=60.0)
    decider = TrackDecider(settings)
    assert len(run(decider, 1, [0.9] * 10)) == 1
    assert len(run(decider, 2, [0.9] * 10, start=100.0)) == 1


def test_a_vehicle_that_stays_keeps_its_place_alive():
    settings = PipelineSettings(place_window_s=60.0)
    decider = TrackDecider(settings)
    assert len(run(decider, 1, [0.9] * 400)) == 1  # stays 80 s at the same place
    assert run(decider, 2, [0.9] * 10, start=100.0) == []


def test_a_different_size_is_a_different_place():
    decider = TrackDecider(PipelineSettings())
    run(decider, 1, [0.9] * 10)
    # Same centre, but twice as wide: another vehicle in the same spot of the picture.
    confirmed = []
    for i in range(10):
        confirmed += decider.update(10 + i * 0.2, [vehicle(2, x=80, width=80)], [0.9])
    assert len(confirmed) == 1


def test_old_tracks_are_forgotten():
    decider = TrackDecider(PipelineSettings())
    run(decider, 1, [0.9] * 10)
    decider.update(1000.0, [vehicle(2, x=500)], [0.1])
    decider.update(2000.0, [vehicle(2, x=500)], [0.1])
    assert decider._total.keys() == {2}
    assert decider._places == []

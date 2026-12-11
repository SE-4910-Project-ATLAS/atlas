from app.pipeline.rate import RateController
from app.pipeline.settings import PipelineSettings


def processed(rate: RateController, stream_fps: float, start: float, end: float) -> list[float]:
    times = []
    for i in range(round((end - start) * stream_fps)):
        t = start + i / stream_fps
        if rate.due(t):
            times.append(t)
    return times


# Tests: NFR-02 rev 1
def test_base_rate_is_5_fps_on_a_25_fps_stream():
    taken = processed(RateController(PipelineSettings()), 25, 0, 10)
    assert 49 <= len(taken) <= 51


def test_base_rate_on_a_10_fps_stream():
    taken = processed(RateController(PipelineSettings()), 10, 0, 10)
    assert 49 <= len(taken) <= 51


def test_a_slow_stream_is_processed_completely():
    # The İZUM streams give about 5 frames per second: nothing may be skipped.
    taken = processed(RateController(PipelineSettings()), 5, 0, 10)
    assert len(taken) == 50


def test_candidate_raises_the_rate_for_three_seconds():
    rate = RateController(PipelineSettings())
    before = processed(rate, 25, 0, 2)
    rate.note_scores(2.0, 0.5)  # a vehicle with p(ambulance) 0.5 is in view
    during = processed(rate, 25, 2, 5)  # 3 s at 12.5 fps
    after = processed(rate, 25, 5.1, 7.1)  # back to 5 fps
    assert 9 <= len(before) <= 11
    assert 36 <= len(during) <= 39
    assert 9 <= len(after) <= 11


def test_a_low_score_is_not_a_candidate():
    rate = RateController(PipelineSettings())
    rate.note_scores(0.0, 0.29)
    assert 49 <= len(processed(rate, 25, 0, 10)) <= 51


def test_a_candidate_seen_again_keeps_the_fast_rate():
    rate = RateController(PipelineSettings())
    rate.note_scores(0.0, 0.9)
    rate.note_scores(2.5, 0.9)
    assert 60 <= len(processed(rate, 25, 0, 5.5)) <= 70  # 5.5 s at 12.5 fps = about 69

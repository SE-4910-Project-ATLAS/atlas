import numpy as np
import pytest

from atlas_training.beacon import box_in_crop, counts, flicker_rule, roof_box, subsample, vote


def test_box_in_crop_is_centred_with_padding():
    # 100 x 50 box, pad 0.2: crop side 140, box from 20 to 120 horizontally
    x1, y1, x2, y2 = box_in_crop([0, 0, 100, 50], 0.2)
    assert x1 == pytest.approx(20 / 140, abs=1e-3)
    assert x2 == pytest.approx(120 / 140, abs=1e-3)
    assert (y1 + y2) / 2 == pytest.approx(0.5, abs=1e-3)


def test_roof_box_is_upper_part():
    assert roof_box([10, 100, 50, 200], 0.4) == [10, 100, 50, 140]


def test_subsample_keeps_rate():
    times = [i * 0.08 for i in range(26)]  # 12.5 fps, 2 s
    assert len(subsample(times, 12.5)) == 26
    assert len(subsample(times, 5.0)) in (10, 11)
    assert len(subsample(times, 2.0)) in (4, 5)


def test_vote_needs_min_frames_and_share():
    lit = [0.05, 0.0, 0.05, 0.05, 0.0, 0.05]
    assert vote(lit, level=0.02, share=0.5, min_frames=6)          # 4 of 6
    assert not vote(lit[:5], level=0.02, share=0.5, min_frames=6)  # too few frames
    assert not vote([0.0] * 10 + [0.05], level=0.02, share=0.3, min_frames=6)


def test_vote_uses_last_frames_only():
    lit = [0.0] * 30 + [0.05] * 20
    assert vote(lit, level=0.02, share=0.5, min_frames=6, last=25)


def test_flicker_rule_sees_change_not_steady_light():
    times = [i * 0.2 for i in range(10)]
    steady = [0.05] * 10
    flashing = [0.05, 0.0] * 5
    zeros = [0.0] * 10
    assert not flicker_rule(times, steady, zeros, min_flicker=0.01)
    assert flicker_rule(times, flashing, zeros, min_flicker=0.01)


def test_counts():
    c = counts([True, True, False, False], [True, False, True, False])
    assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 1)
    assert c["precision"] == 0.5 and c["recall"] == 0.5
    assert np.isclose(c["f1"], 0.5)

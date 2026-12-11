from atlas_training.evidence import Calibration, size_bin, sprt


def _cal():
    samples = []
    for side in (30, 70, 150):
        samples += [(0.95, side, False, True)] * 50 + [(0.05, side, False, False)] * 50
        samples += [(0.95, side, False, False)] * 2 + [(0.05, side, False, True)] * 2
    samples += [(0.5, 70, True, True), (0.5, 70, True, False)]
    return Calibration.fit(samples)


def test_size_bins():
    assert size_bin(10) == 0 and size_bin(60) == 1 and size_bin(300) == 2


def test_clear_ambulance_alarms_and_clear_other_is_dropped():
    cal = _cal()
    times = [i * 0.4 for i in range(20)]
    assert sprt(times, [0.95] * 20, [150] * 20, False, cal)[0] == "ambulance"
    assert sprt(times, [0.05] * 20, [150] * 20, False, cal)[0] == "other"


def test_one_confident_frame_cannot_decide_alone():
    cal = _cal()
    assert sprt([0.0], [0.99], [150], False, cal)[0] == "undecided"


def test_frames_closer_than_spacing_count_once():
    cal = _cal()
    times = [i * 0.04 for i in range(50)]  # 2 s at 25 fps -> about 5 votes
    one_vote_each = sprt(times, [0.95] * 50, [150] * 50, False, cal, spacing=0.4, alpha=1e-6)
    assert one_vote_each[0] == "undecided"

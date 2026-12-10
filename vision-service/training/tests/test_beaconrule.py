from atlas_training.beaconrule import BeaconTracks, with_beacons


def _run(lights, moving, w=60.0, n=40, dt=0.08):
    times = [i * dt for i in range(n)]
    frames = [{1: 0.0} for _ in times]
    boxes = [{1: [100.0 + (i * 3.0 if moving else 0.0), 100.0, w]} for i in range(n)]
    lit = [{1: lights(i)} for i in range(n)]
    return times, frames, boxes, lit


P = dict(flicker=0.01, k=3, span=1.0, move=0.5, min_w=20.0, min_p=0.0)


def test_flashing_moving_vehicle_becomes_ambulance_track():
    t, f, b, lit = _run(lambda i: [0.0, 0.05 if i % 3 == 0 else 0.0], moving=True)
    out = with_beacons(t, f, b, lit, P)
    assert out[-1][1] == 1.0 and out[0][1] == 0.0


def test_steady_blue_light_does_not_count():
    t, f, b, lit = _run(lambda i: [0.0, 0.05], moving=True)
    assert all(fr[1] == 0.0 for fr in with_beacons(t, f, b, lit, P))


def test_parked_vehicle_does_not_count_even_if_flashing():
    t, f, b, lit = _run(lambda i: [0.0, 0.05 if i % 3 == 0 else 0.0], moving=False)
    assert all(fr[1] == 0.0 for fr in with_beacons(t, f, b, lit, P))


def test_tiny_box_does_not_count():
    t, f, b, lit = _run(lambda i: [0.0, 0.05 if i % 3 == 0 else 0.0], moving=True, w=10.0)
    assert all(fr[1] == 0.0 for fr in with_beacons(t, f, b, lit, P))


def test_min_p_keeps_low_scored_tracks_out():
    t, f, b, lit = _run(lambda i: [0.0, 0.05 if i % 3 == 0 else 0.0], moving=True)
    assert all(fr[1] == 0.0 for fr in with_beacons(t, f, b, lit, {**P, "min_p": 0.5}))


def test_once_on_stays_on():
    bt = BeaconTracks(0.0, 1, 0.0, 0.0, 0.0)
    assert bt.update(1, 0.0, [0.0, 0.0], [0, 0, 50])
    assert bt.update(1, 0.1, None, None)

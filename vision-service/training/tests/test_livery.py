import numpy as np

from atlas_training.livery import YELLOW_GATE, gate, yellow_share


def solid(bgr):
    return np.full((100, 100, 3), bgr, np.uint8)


def test_a_yellow_taxi_is_gated_out():
    taxi = solid((0, 210, 240))  # BGR yellow
    assert yellow_share(taxi) > YELLOW_GATE
    assert gate(0.95, taxi) == 0.0


def test_a_white_ambulance_with_red_strips_keeps_its_score():
    amb = solid((245, 245, 245))
    amb[45:55] = (30, 30, 220)  # red strip
    assert yellow_share(amb) == 0.0
    assert gate(0.95, amb) == 0.95


def test_only_the_centre_counts():
    img = solid((245, 245, 245))
    img[:15] = (0, 210, 240)  # yellow sign at the top edge
    assert yellow_share(img) == 0.0


def test_a_night_crop_under_a_sodium_light_is_not_gated():
    night = solid((10, 10, 10))
    night[25:75, 25:75] = (0, 200, 230)  # white body lit yellow, dark around it
    assert yellow_share(night) > YELLOW_GATE
    assert gate(0.95, night) == 0.95

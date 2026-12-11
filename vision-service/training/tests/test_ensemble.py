from types import SimpleNamespace

import pytest
import torch

from atlas_training.ensemble import Ensemble


class Fake:
    def __init__(self, names, rows):
        self.names = names
        self.rows = rows

    def predict(self, crops, **kwargs):
        return [SimpleNamespace(probs=SimpleNamespace(data=torch.tensor(r))) for r in self.rows[: len(crops)]]


def test_probabilities_are_averaged_per_crop():
    names = {0: "ambulance", 1: "other"}
    a = Fake(names, [[0.9, 0.1], [0.2, 0.8]])
    b = Fake(names, [[0.5, 0.5], [0.0, 1.0]])
    out = Ensemble([a, b]).predict(["c1", "c2"], imgsz=224)
    assert out[0].probs.data[0].item() == pytest.approx(0.7)
    assert out[1].probs.data[0].item() == pytest.approx(0.1)


def test_members_must_share_class_names():
    with pytest.raises(ValueError):
        Ensemble([Fake({0: "ambulance", 1: "other"}, []), Fake({0: "other", 1: "ambulance"}, [])])

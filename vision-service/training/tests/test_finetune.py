import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from atlas_training import finetune
from atlas_training.ensemble import Ensemble


def _checkpoint(tmp_path):
    model = finetune.build(pretrained=False)
    path = tmp_path / "m.pth"
    torch.save({"model": finetune.MODEL, "classes": finetune.CLASSES, "state": model.state_dict()}, path)
    return path


def test_yolo_like_gives_probabilities_per_crop(tmp_path):
    clf = finetune.YoloLike(_checkpoint(tmp_path))
    clf.inner.model.to("cpu"); clf.inner.device = "cpu"
    crops = [np.zeros((50, 80, 3), np.uint8), np.full((224, 224, 3), 255, np.uint8)]
    out = clf.predict(crops, imgsz=224, verbose=False)
    assert clf.names == {0: "ambulance", 1: "other"}
    assert len(out) == 2
    for r in out:
        assert r.probs.data.shape == (2,)
        assert abs(float(r.probs.data.sum()) - 1.0) < 1e-4


def test_classifier_flip_is_mean_of_both_views(tmp_path):
    clf = finetune.Classifier(_checkpoint(tmp_path), device="cpu")
    im = np.random.default_rng(0).integers(0, 255, (60, 90, 3), dtype=np.uint8)
    p, pf = clf.p_ambulance([im]), clf.p_ambulance([im[:, ::-1].copy()])
    assert np.allclose(clf.p_ambulance([im], flip=True), (p + pf) / 2, atol=1e-4)


def test_ensemble_mixes_finetuned_with_other_members(tmp_path):
    a = finetune.YoloLike(_checkpoint(tmp_path))
    a.inner.model.to("cpu"); a.inner.device = "cpu"
    ens = Ensemble([a, a])
    r = ens.predict([np.zeros((40, 40, 3), np.uint8)])
    assert np.allclose(r[0].probs.data.numpy(), a.predict([np.zeros((40, 40, 3), np.uint8)])[0].probs.data.numpy())

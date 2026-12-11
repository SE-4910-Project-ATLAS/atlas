import cv2
import numpy as np

from atlas_training.probe import degrade


def test_degrade_keeps_size_and_loses_detail(tmp_path):
    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    path = tmp_path / "c.jpg"
    cv2.imwrite(str(path), im)
    out = degrade(path, np.random.default_rng(1))
    assert out.shape == (224, 224, 3)
    assert out.std() < cv2.imread(str(path)).std()

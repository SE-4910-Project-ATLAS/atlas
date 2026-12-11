import numpy as np

from atlas_training import bench


def test_and_or_and_mean(monkeypatch):
    fake = {"a.pt": np.array([0.9, 0.2]), "b.pt": np.array([0.1, 0.8])}
    monkeypatch.setattr(bench, "score", lambda tracks, w, flip=False: {"t": fake[str(w)]})
    tracks = [{"id": "t", "files": []}]
    assert np.allclose(bench.score_spec(tracks, "a.pt&b.pt", {})["t"], [0.1, 0.2])
    assert np.allclose(bench.score_spec(tracks, "a.pt|b.pt", {})["t"], [0.9, 0.8])
    assert np.allclose(bench.score_spec(tracks, "a.pt+b.pt", {})["t"], [0.5, 0.5])

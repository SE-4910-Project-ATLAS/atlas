from types import SimpleNamespace

import numpy as np


class _Tensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def int(self):
        return self

    def tolist(self):
        return self.a.astype(int).tolist()


class _FakeDetector:
    """One vehicle box (track 7) in every frame."""

    def track(self, image, **kwargs):
        boxes = SimpleNamespace(xyxy=_Tensor([[10, 10, 60, 50]]), id=_Tensor([7]))
        return [SimpleNamespace(boxes=boxes)]


def _video(path, n=6):
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (96, 64))
    for _ in range(n):
        w.write(np.full((64, 96, 3), 128, np.uint8))
    w.release()


def test_blind_mining_needs_no_classifier_and_keeps_every_track(tmp_path):
    from atlas_training.trackmine import mine_video

    video = tmp_path / "v.mp4"
    _video(video)
    args = SimpleNamespace(target_fps=5.0, tracker="t.yaml", det_conf=0.1, imgsz=96, min_side=20, pad=0.2,
                           size=32, candidate_p=0.3, min_frames=3)
    tracks = mine_video(video, _FakeDetector(), None, None, args)
    assert list(tracks) == [7] and len(tracks[7]) >= 3
    assert all(p == 0.0 for _, p, _ in tracks[7])


def test_blind_contact_sheet_shows_no_score(tmp_path):
    import cv2

    from atlas_training.trackmine import contact_sheet

    crop = np.zeros((32, 32, 3), np.uint8)
    tracks = {1: [(0.0, 0.9, crop), (0.2, 0.9, crop)]}
    contact_sheet(tracks, tmp_path / "a.jpg", scores=True)
    contact_sheet(tracks, tmp_path / "b.jpg", scores=False)
    a, b = cv2.imread(str(tmp_path / "a.jpg")), cv2.imread(str(tmp_path / "b.jpg"))
    assert a.shape == b.shape and not np.array_equal(a, b)  # only the score text differs

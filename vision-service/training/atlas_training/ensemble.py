"""Average the class probabilities of several crop classifiers (seed ensemble).

    classifier = load_classifier("runs/cls/a/weights/best.pt+runs/cls/b/weights/best.pt")

Classifiers trained on the same crops with another seed differ by up to 35 points of
track recall on the benches (S4PT-69, 07.12.2026), more than most data changes; the mean of
their probabilities is steadier than any one of them (Lakshminarayanan et al., NeurIPS 2017,
deep ensembles). A single path loads the plain Ultralytics model, so nothing changes for it.
"""

from __future__ import annotations

from types import SimpleNamespace


class Ensemble:
    """Ultralytics-like classifier: `.names` and `.predict(...)` with `.probs.data` per crop."""

    def __init__(self, members: list) -> None:
        if not members:
            raise ValueError("an ensemble needs at least one classifier")
        names = dict(members[0].names)
        for m in members[1:]:
            if dict(m.names) != names:
                raise ValueError(f"classifiers disagree on class names: {names} vs {dict(m.names)}")
        self.members = members
        self.names = names

    def predict(self, crops, **kwargs) -> list:
        outputs = [m.predict(crops, **kwargs) for m in self.members]
        mean = []
        for per_crop in zip(*outputs, strict=True):
            data = sum(r.probs.data.cpu() for r in per_crop) / len(per_crop)
            mean.append(SimpleNamespace(probs=SimpleNamespace(data=data)))
        return mean


def load_classifier(spec: str):
    """One weights path, or several joined by '+' (averaged)."""
    from ultralytics import YOLO

    def one(path: str):
        if path.endswith(".pth"):  # DINOv2 fine-tuned with finetune.py
            from .finetune import YoloLike

            return YoloLike(path)
        return YOLO(path)

    paths = [p for p in str(spec).split("+") if p]
    if len(paths) == 1:
        return one(paths[0])
    return Ensemble([one(p) for p in paths])

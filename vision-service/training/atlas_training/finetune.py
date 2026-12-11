"""A crop classifier fine-tuned from DINOv2 (ViT-S/14), as a candidate to replace YOLO11s-cls.

    python -m atlas_training.finetune train datasets/crops_v5x --out runs/ft/dino_v5x_s42.pth --seed 42

Why: the linear probe on frozen DINOv2 features (probe.py) raised night recall on the
development bench (0.65 vs 0.51 for v5u) but at six times the false-alarm tracks: the
features see night ambulances better, a linear layer cannot separate them from white
vans. Fine-tuning the whole network (small learning rate for the backbone, larger for
the head) lets the features adapt to the Turkish livery. Data, crop size (224 px) and
the two classes are the same as for YOLO11s-cls, so the bench compares models, not data.

No model choice is made on validation numbers: the last epoch is kept, and the model is
judged on the development benches only (`bench`, member name ending in `.pth`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

MODEL = "vit_small_patch14_dinov2.lvd142m"
CLASSES = ("ambulance", "other")


def build(pretrained: bool = True):
    import timm

    return timm.create_model(MODEL, pretrained=pretrained, num_classes=len(CLASSES), img_size=224)


def transforms(train: bool):
    from torchvision import transforms as T

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if not train:
        return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean, std)])
    # Mild: crops are already tight detector boxes; a strong crop or hue shift would cut
    # off or recolour the red strips that tell a Turkish ambulance from a white van.
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.2, 0.0),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def train(data: Path, out: Path, epochs: int, batch: int, lr: float, seed: int, workers: int) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = ImageFolder(str(data / "train"), transforms(True))
    va = ImageFolder(str(data / "val"), transforms(False))
    assert tuple(tr.classes) == CLASSES, tr.classes
    dl = DataLoader(tr, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                    persistent_workers=workers > 0, generator=torch.Generator().manual_seed(seed))
    dv = DataLoader(va, batch_size=128, num_workers=workers)
    model = build().to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 20}], weight_decay=0.05)
    steps = epochs * len(dl); warm = len(dl) // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    amp = torch.float16 if dev == "cuda" else torch.bfloat16
    log = []
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y)
        model.eval(); correct = {0: [0, 0], 1: [0, 0]}; vloss = 0.0
        with torch.inference_mode(), torch.autocast(dev, dtype=amp):
            for x, y in dv:
                x, y = x.to(dev), y.to(dev); o = model(x)
                vloss += torch.nn.functional.cross_entropy(o.float(), y, reduction="sum").item()
                pred = o.argmax(1)
                for c in (0, 1):
                    m = y == c; correct[c][0] += int((pred[m] == c).sum()); correct[c][1] += int(m.sum())
        row = {"epoch": ep + 1, "train_loss": tot / len(tr), "val_loss": vloss / len(va),
               "val_recall_ambulance": correct[0][0] / max(1, correct[0][1]),
               "val_recall_other": correct[1][0] / max(1, correct[1][1]), "seconds": round(time.time() - t0)}
        log.append(row); print(json.dumps(row), flush=True)
        torch.save({"model": MODEL, "classes": CLASSES, "state": model.state_dict()}, out)
    out.with_suffix(".json").write_text(json.dumps({"data": str(data), "epochs": epochs, "batch": batch, "lr": lr,
                                                    "seed": seed, "log": log}, indent=1), encoding="utf-8")


class Classifier:
    """p(ambulance) for BGR images (numpy) or image paths, from a fine-tuned checkpoint."""

    def __init__(self, path: Path, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
        self.model = build(pretrained=False)
        self.model.load_state_dict(ck["state"]); self.model.eval().to(self.device)
        self.amb = list(ck["classes"]).index("ambulance")
        self.tf = transforms(False)

    def p_ambulance(self, images: list, batch: int = 64, flip: bool = False) -> np.ndarray:
        import cv2
        from PIL import Image

        out = []
        for i in range(0, len(images), batch):
            ims = [im if isinstance(im, np.ndarray) else cv2.imread(str(im)) for im in images[i:i + batch]]
            x = self.torch.stack([self.tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))) for im in ims]).to(self.device)
            with self.torch.inference_mode():
                p = self.model(x).float().softmax(1)[:, self.amb]
                if flip:
                    p = (p + self.model(x.flip(3)).float().softmax(1)[:, self.amb]) / 2
            out.append(p.cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("data", type=Path, help="ImageFolder root with train/ and val/ (ambulance, other)")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.cmd == "train":
        train(a.data, a.out, a.epochs, a.batch, a.lr, a.seed, a.workers)


if __name__ == "__main__":
    main()


class YoloLike:
    """Ultralytics-like wrapper (`.names`, `.predict(crops)` with `.probs.data`), so `tracks`
    and `ensemble.load_classifier` can use a fine-tuned checkpoint like a YOLO11-cls model."""

    def __init__(self, path: Path):
        self.inner = Classifier(path)
        self.names = dict(enumerate(CLASSES))

    def predict(self, crops, **_kwargs) -> list:
        from types import SimpleNamespace

        import cv2
        from PIL import Image

        torch = self.inner.torch
        ims = [im if isinstance(im, np.ndarray) else cv2.imread(str(im)) for im in crops]
        if not ims:
            return []
        x = torch.stack([self.inner.tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))) for im in ims]).to(self.inner.device)
        with torch.inference_mode():
            p = self.inner.model(x).float().softmax(1).cpu()
        return [SimpleNamespace(probs=SimpleNamespace(data=row)) for row in p]

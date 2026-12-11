"""A second opinion for the crop classifier: logistic regression on frozen DINOv2 features.

    python -m atlas_training.probe train datasets/crops_v5u --out runs/probe/v5u.npz

The YOLO11s-cls members of an ensemble share one architecture and one dataset, so their
mistakes are alike (three seeds averaged still raise the same white vans). A linear probe on
self-supervised ViT features (DINOv2 ViT-S/14, the leakcheck embedder) sees the crop
differently. In `bench` and `tracks` a member ending in `.npz` is this probe, e.g.
`a.pt+b.pt+c.pt+probe.npz`; it is measured on the benches only, never on held-out sets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .leakcheck import Embedder


def embed_images(embedder: Embedder, images: list, batch: int = 64) -> np.ndarray:
    """Unit-length features of BGR images (numpy arrays) or image paths."""
    import cv2
    from PIL import Image

    out = []
    torch = embedder.torch
    for i in range(0, len(images), batch):
        chunk = []
        for im in images[i:i + batch]:
            if not isinstance(im, np.ndarray):
                im = cv2.imread(str(im))
            chunk.append(embedder.transform(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))))
        with torch.inference_mode():
            e = embedder.model(torch.stack(chunk).to(embedder.device)).float()
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


class Probe:
    """Callable like the YOLO classifier in `tracks`: predict(crops) -> results with probs."""

    def __init__(self, path: Path, device: str = "cpu"):
        # Plain arrays (no pickle): weights, bias and class names of a two-class probe.
        saved = np.load(path, allow_pickle=False)
        self.w, self.b, self.names = saved["w"], float(saved["b"]), [str(n) for n in saved["names"]]
        self.embedder = Embedder(device)

    def p_ambulance(self, images: list) -> np.ndarray:
        if not len(images):
            return np.zeros(0)
        return 1 / (1 + np.exp(-(embed_images(self.embedder, images) @ self.w + self.b)))

    def predict(self, crops, **kwargs):
        from types import SimpleNamespace

        import torch

        p = self.p_ambulance(list(crops))
        out = []
        for x in p:
            data = torch.zeros(len(self.names))
            data[self.names.index("ambulance")] = float(x)
            data[[i for i in range(len(self.names)) if self.names[i] != "ambulance"][0]] = 1 - float(x)
            out.append(SimpleNamespace(probs=SimpleNamespace(data=data)))
        return out


def degrade(path: Path, rng: np.random.Generator, lo: int = 24, hi: int = 64) -> np.ndarray:
    """The crop as a far CCTV camera would give it: shrunk to lo..hi pixels and blown back
    up, so the probe learns from the resolution it meets on far and night vehicles."""
    import cv2

    im = cv2.imread(str(path))
    side = int(rng.integers(lo, hi + 1))
    small = cv2.resize(im, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)


def train(root: Path, out: Path, device: str, c: float, lowres: float = 0.0, balanced: bool = True) -> None:
    from sklearn.linear_model import LogisticRegression

    names = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    assert len(names) == 2 and "ambulance" in names, names
    embedder = Embedder(device)
    feats, labels = {}, {}
    for split in ("train", "val"):
        files, ys = [], []
        for name in names:
            got = sorted((root / split / name).glob("*.jpg"))
            files += got
            ys += [int(name == "ambulance")] * len(got)
        print(f"{split}: {len(files)} crops", flush=True)
        feats[split], labels[split] = embed_images(embedder, files), np.array(ys)
        if split == "train" and lowres > 0:
            # resolution matching: a share of the training crops again, degraded
            rng = np.random.default_rng(0)
            pick = rng.choice(len(files), int(len(files) * lowres), replace=False)
            extra = embed_images(embedder, [degrade(files[i], rng) for i in pick])
            feats[split] = np.concatenate([feats[split], extra])
            labels[split] = np.concatenate([labels[split], labels[split][pick]])
            print(f"train: +{len(pick)} low-resolution copies", flush=True)
    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced" if balanced else None).fit(
        feats["train"], labels["train"])
    print(f"val accuracy {clf.score(feats['val'], labels['val']):.3f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, w=clf.coef_[0].astype(np.float32), b=np.float32(clf.intercept_[0]), names=np.array(names))
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("root", type=Path, help="crop dataset with train/ and val/ class folders")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--c", type=float, default=1.0, help="inverse regularisation strength")
    t.add_argument("--lowres", type=float, default=0.0, help="share of training crops added again at 24-64 px")
    t.add_argument("--unbalanced", action="store_true", help="no class weights: a more cautious probe")
    args = parser.parse_args()
    train(args.root, args.out, args.device, args.c, args.lowres, not args.unbalanced)


if __name__ == "__main__":
    main()

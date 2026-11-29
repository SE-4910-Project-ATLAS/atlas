"""Compare face and licence-plate detectors for blurring (S4PT-51, stage S9).

Runs every candidate on a folder of sample frames and prints, per candidate, the
number of detections, the frames with at least one detection, the recall against
hand counts (if a labels file is given) and the time per frame on the CPU.

The sample frames are original camera frames: keep them outside Git and delete them
when the comparison is finished. This script never writes images unless
--overlay-dir is given (for checking the boxes by eye), and that folder must also be
deleted afterwards.

    python -m tools.compare_blur_detectors --frames <dir> --models <dir> \
        [--labels labels.csv] [--overlay-dir <dir>]

Run from vision-service/ in the recording environment (requirements-recording.txt).

labels.csv: `file,faces,plates` with the number of readable faces (or visible people)
and plates per frame. The models folder must contain face_detection_yunet_2023mar.onnx;
the open-image-models detectors download their own models
(pip install "open-image-models[onnx]==0.6.0").
"""

import argparse
import csv
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.privacy.blur import Box
from app.privacy.detectors import boxes_from_results

PERSON = "rf-detr-nano-384-coco"


@dataclass
class Result:
    name: str
    kind: str  # "faces" or "plates"
    detections: int = 0
    frames_with_detection: int = 0
    found_labelled: int = 0
    seconds: float = 0.0
    per_frame: dict[str, int] = field(default_factory=dict)


def yunet(models: Path) -> Callable[[np.ndarray], list[Box]]:
    detector = cv2.FaceDetectorYN.create(
        str(models / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6
    )

    def detect(image: np.ndarray) -> list[Box]:
        detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = detector.detect(image)
        return [] if faces is None else [tuple(int(v) for v in f[:4]) for f in faces]

    return detect


def open_image_model(
    model_name: str, conf_thresh: float, label: str | None = None
) -> Callable[[np.ndarray], list[Box]]:
    """A detector of the open-image-models package; `label` keeps only that class."""
    from open_image_models import create_detector

    detector = create_detector(model_name, conf_thresh=conf_thresh)
    return lambda image: boxes_from_results(detector.predict(image), label)


def load_labels(path: Path | None) -> dict[str, dict[str, int]]:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as f:
        return {
            row["file"]: {"faces": int(row["faces"]), "plates": int(row["plates"])}
            for row in csv.DictReader(f)
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--overlay-dir", type=Path)
    args = parser.parse_args()

    # OpenCV 5 no longer contains Haar cascades, so the second "faces" candidate is a
    # person detector: it blurs the whole person instead of only the face.
    plate_384, plate_640 = (f"yolo-v9-t-{size}-license-plate-end2end" for size in (384, 640))
    candidates = [
        ("YuNet 2023mar (face)", "faces", yunet(args.models)),
        ("RF-DETR nano 384 (person)", "faces", open_image_model(PERSON, 0.5, "person")),
        ("yolo-v9-t-384 plate", "plates", open_image_model(plate_384, 0.4)),
        ("yolo-v9-t-640 plate", "plates", open_image_model(plate_640, 0.4)),
    ]  # fmt: skip
    labels = load_labels(args.labels)
    frames = sorted(args.frames.glob("*.png")) + sorted(args.frames.glob("*.jpg"))
    results = [Result(name, kind) for name, kind, _ in candidates]
    if args.overlay_dir:
        args.overlay_dir.mkdir(parents=True, exist_ok=True)

    for path in frames:
        image = cv2.imread(str(path))
        overlay = image.copy() if args.overlay_dir else None
        for (_, kind, detect), result in zip(candidates, results, strict=True):
            start = time.perf_counter()
            boxes = detect(image)
            result.seconds += time.perf_counter() - start
            result.detections += len(boxes)
            result.frames_with_detection += bool(boxes)
            result.per_frame[path.name] = len(boxes)
            expected = labels.get(path.name, {}).get(kind, 0)
            result.found_labelled += min(len(boxes), expected)
            if overlay is not None:
                colour = (0, 255, 0) if kind == "faces" else (0, 0, 255)
                for x, y, w, h in boxes:
                    cv2.rectangle(overlay, (x, y), (x + w, y + h), colour, 2)
        if overlay is not None:
            cv2.imwrite(str(args.overlay_dir / path.name), overlay)

    total = {kind: sum(v[kind] for v in labels.values()) for kind in ("faces", "plates")}
    print(f"{len(frames)} frames; labelled faces {total['faces']}, plates {total['plates']}")
    header = ("candidate", "kind", "detections", "frames", "recall", "ms/frame")
    print(f"{header[0]:34} {header[1]:6} " + " ".join(f"{h:>10}" for h in header[2:]))
    for r in results:
        recall = f"{r.found_labelled / total[r.kind]:.2f}" if labels and total[r.kind] else "-"
        ms = 1000 * r.seconds / max(len(frames), 1)
        print(
            f"{r.name:34} {r.kind:6} {r.detections:>10} {r.frames_with_detection:>10}"
            f" {recall:>10} {ms:>10.1f}"
        )


if __name__ == "__main__":
    main()

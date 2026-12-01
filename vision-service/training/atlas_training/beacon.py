"""Beacon on/off of emergency-vehicle tracks (FR-07, S4PT-68): mine, label, evaluate.

    # 1. crops of candidate tracks at 12.5 frames/s, with the vehicle box inside each crop
    python -m atlas_training.beacon mine D:/code/atlas-data/clips/tr/*.mp4 \
        --classifier runs/cls/crops_v5g/weights/best.pt --out D:/code/atlas-data/labeling/beacon_dev
    # 2. contact sheets of the tracks that have no label yet
    python -m atlas_training.beacon sheets D:/code/atlas-data/labeling/beacon_dev
    # 3. after labelling (labels.csv), track-level precision and recall per rule and rate
    python -m atlas_training.beacon evaluate D:/code/atlas-data/labeling/beacon_dev --out runs/eval/beacon_dev.json

Candidates are the tracks the ambulance classifier scores >= --candidate-p in some frame
(emergency vehicles and the vans it confuses) and, as hard negatives, the tracks with the
most lit red or blue light on their roof (brake lights, shop light, advertising).

labels.csv has one line per track looked at: video,track,kind,beacon,note
- kind: ambulance, police, fire, other_ev (other vehicle with a beacon, e.g. roadside
  assistance), vehicle (no beacon), skip (track jumps between vehicles, unclear)
- beacon: on (flashing in the track), off, unclear

The decision per track is a vote of per-frame evidence (Fan et al., arXiv 2212.13696), so
that it works at the low frame rates of the pilot cameras (1-12 fps, S4PT-50), where a
1-4 Hz flash frequency (SAE J845) cannot be measured. Evidence per frame: the lit red and
blue share of the roof part of the vehicle box (lights.py thresholds).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import config as cfg
from .crops import VEHICLE_CLASSES, square_crop
from .lights import lit_fractions

ROOF = 0.45  # upper share of the vehicle box searched for the beacon
RATES = (12.5, 5.0, 2.0)  # frames/s: candidate rate, NFR-02 minimum, slow İZUM camera
KINDS = {"ambulance", "police", "fire", "other_ev", "vehicle", "skip"}
STATES = {"on", "off", "unclear"}


def box_in_crop(box, pad: float) -> list[float]:
    """The vehicle box (x1 y1 x2 y2, image pixels) in the coordinates of square_crop,
    as fractions 0-1 of the crop side."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    a, b = cx - side / 2, cy - side / 2
    return [round((x1 - a) / side, 4), round((y1 - b) / side, 4), round((x2 - a) / side, 4), round((y2 - b) / side, 4)]


def roof_box(box, roof: float = ROOF) -> list[float]:
    """Upper `roof` share of a box (x1 y1 x2 y2)."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return [x1, y1, x2, y1 + roof * (y2 - y1)]


def roof_lit(image: np.ndarray, box, roof: float = ROOF) -> tuple[float, float]:
    """Lit red and blue share of the roof part of the box."""
    return lit_fractions(image, roof_box(box, roof))


def subsample(times: list[float], rate: float) -> list[int]:
    """Indices of the frames kept when reading at about `rate` frames/s."""
    keep, due = [], None
    step = 1.0 / rate
    for i, t in enumerate(times):
        if due is None or t >= due - 1e-6:
            keep.append(i)
            due = (t if due is None else due) + step
            while due <= t + 1e-6:  # a gap in the track: restart the grid
                due += step
    return keep


def vote(lit: list[float], level: float, share: float, min_frames: int = 6, last: int = 25) -> bool:
    """Fan et al.: active when, among the last `last` frames (at least `min_frames`), more
    than `share` have a lit roof share >= `level`. Decided once, at any point of the track."""
    for end in range(min_frames, len(lit) + 1):
        window = lit[max(0, end - last):end]
        if sum(v >= level for v in window) / len(window) > share:
            return True
    return False


def flicker_rule(times: list[float], red: list[float], blue: list[float], min_flicker: float,
                 window: float = 1.0, min_frames: int = 3) -> bool:
    """Baseline of S4PT-52 (lights.py): the lit red or blue share changes by at least
    `min_flicker` within `window` seconds, seen over at least `min_frames` frames."""
    start = 0
    for i, t in enumerate(times):
        while times[start] < t - window:
            start += 1
        if i - start + 1 < min_frames:
            continue
        r, b = red[start:i + 1], blue[start:i + 1]
        if max(max(r) - min(r), max(b) - min(b)) >= min_flicker:
            return True
    return False


# ---------------------------------------------------------------------------- mine

def mine_video(video: Path, detector, classifier, amb: int, args) -> dict[int, list[dict]]:
    """{track id: [{t, p, box, red, blue, crop}]} for candidate and lit tracks of one video."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(fps / args.target_fps))
    tracks: dict[int, list[dict]] = {}
    index = 0
    while True:
        ok = capture.grab()
        if not ok:
            break
        if index % stride == 0:
            ok, image = capture.retrieve()
            if not ok:
                break
            r = detector.track(image, persist=True, tracker=str(args.tracker), conf=args.det_conf, imgsz=args.imgsz,
                               classes=VEHICLE_CLASSES, agnostic_nms=True, verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None:
                boxes = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.int().cpu().tolist()
                keep = [k for k, b in enumerate(boxes) if min(b[2] - b[0], b[3] - b[1]) >= args.min_side]
                crops = [cv2.resize(square_crop(image, boxes[k], args.pad), (args.size, args.size)) for k in keep]
                if crops:
                    ps = [c.probs.data[amb].item() for c in classifier.predict(crops, imgsz=args.size, verbose=False)]
                    for k, crop, p in zip(keep, crops, ps, strict=True):
                        red, blue = roof_lit(image, boxes[k])
                        tracks.setdefault(ids[k], []).append({
                            "t": round(index / fps, 3), "p": round(p, 4), "box": box_in_crop(boxes[k], args.pad),
                            "width": round(float(boxes[k][2] - boxes[k][0]), 1),
                            "red": round(red, 4), "blue": round(blue, 4), "crop": crop})
        index += 1
    capture.release()
    long_enough = {t: v for t, v in tracks.items() if len(v) >= args.min_frames}
    candidates = {t for t, v in long_enough.items() if max(f["p"] for f in v) >= args.candidate_p}
    lit_score = {t: max(max(f["red"], f["blue"]) for f in v) for t, v in long_enough.items() if t not in candidates}
    lit = [t for t, s in sorted(lit_score.items(), key=lambda x: -x[1]) if s >= args.lit_min][:args.lit_tracks]
    return {t: long_enough[t] for t in sorted(candidates | set(lit))}


def save_track(folder: Path, items: list[dict], candidate_p: float) -> dict:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    for f in items:
        cv2.imwrite(str(folder / f"{f['t']:08.2f}.jpg"), f["crop"])
    frames = [{k: v for k, v in f.items() if k != "crop"} for f in items]
    (folder / "track.json").write_text(json.dumps(frames), encoding="utf-8")
    ps = [f["p"] for f in items]
    return {"frames": len(items), "mean_p": round(float(np.mean(ps)), 3), "max_p": round(max(ps), 3),
            "source": "classifier" if max(ps) >= candidate_p else "lit",
            "start_s": round(items[0]["t"], 1), "end_s": round(items[-1]["t"], 1),
            "width": round(float(np.median([f["width"] for f in items])), 1)}


def cmd_mine(args) -> None:
    from ultralytics import YOLO

    from .evaluate import class_index

    classifier = YOLO(str(args.classifier))
    amb = class_index(classifier.names, "ambulance")
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "tracks.csv"
    rows = list(csv.DictReader(index_path.open(encoding="utf-8"))) if index_path.exists() else []
    done = {r["video"] for r in rows}
    for video in args.videos:
        if video.stem in done:
            print(f"{video.stem}: already mined", flush=True)
            continue
        detector = YOLO(str(args.detector))  # fresh tracker state per video
        tracks = mine_video(video, detector, classifier, amb, args)
        for tid, items in tracks.items():
            info = save_track(args.out / video.stem / str(tid), items, args.candidate_p)
            rows.append({"video": video.stem, "track": tid, **info})
        print(f"{video.stem}: {len(tracks)} tracks", flush=True)
        with index_path.open("w", newline="", encoding="utf-8") as f:  # after every video
            writer = csv.DictWriter(f, fieldnames=["video", "track", "frames", "mean_p", "max_p", "source",
                                                   "start_s", "end_s", "width"])
            writer.writeheader()
            writer.writerows(rows)


# ---------------------------------------------------------------------------- sheets

def read_labels(root: Path) -> dict[tuple[str, str], dict]:
    path = root / "labels.csv"
    if not path.exists():
        return {}
    labels = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r["kind"] not in KINDS or r["beacon"] not in STATES:
            raise ValueError(f"labels.csv: bad line {r}")
        labels[(r["video"], str(r["track"]))] = r
    return labels


def roof_strip(crop: np.ndarray, box, width: int, height: int) -> np.ndarray:
    """The roof part of the vehicle box inside a saved crop, resized to width x height."""
    import cv2

    side = crop.shape[0]
    x1, y1, x2, y2 = (float(v) * side for v in box)
    top, bottom = max(0, int(y1 - 0.05 * (y2 - y1))), int(round(y1 + ROOF * (y2 - y1)))
    left, right = max(0, int(x1)), min(side, int(round(x2)))
    part = crop[top:max(bottom, top + 1), left:max(right, left + 1)]
    return cv2.resize(part, (width, height), interpolation=cv2.INTER_CUBIC)


def track_sheet(folder: Path, tile: int = 128, per_row: int = 12, max_tiles: int = 36) -> np.ndarray:
    """One track for labelling: the whole vehicle once (middle frame), then the roof part of
    every frame (evenly thinned to `max_tiles`), with time and lit red / blue share."""
    import cv2

    frames = json.loads((folder / "track.json").read_text(encoding="utf-8"))
    pick = np.linspace(0, len(frames) - 1, min(max_tiles, len(frames))).astype(int)
    strips = []
    for i in pick:
        f = frames[i]
        img = cv2.imread(str(folder / f"{f['t']:08.2f}.jpg"))
        s = roof_strip(img, f["box"], tile, tile // 2)
        cv2.putText(s, f"{f['t']:.1f}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
        cv2.putText(s, f"r{f['red']:.2f} b{f['blue']:.2f}", (2, tile // 2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                    (255, 255, 0), 1)
        strips.append(s)
    strips += [np.zeros((tile // 2, tile, 3), np.uint8)] * (-len(strips) % per_row)
    grid = np.vstack([np.hstack(strips[i:i + per_row]) for i in range(0, len(strips), per_row)])
    middle = frames[len(frames) // 2]
    whole = cv2.resize(cv2.imread(str(folder / f"{middle['t']:08.2f}.jpg")), (tile, tile))
    whole = np.vstack([whole, np.zeros((max(0, grid.shape[0] - tile), tile, 3), np.uint8)])[:max(grid.shape[0], tile)]
    if grid.shape[0] < whole.shape[0]:
        grid = np.vstack([grid, np.zeros((whole.shape[0] - grid.shape[0], grid.shape[1], 3), np.uint8)])
    return np.hstack([whole, grid])


def cmd_sheets(args) -> None:
    import cv2

    labels = read_labels(args.root)
    rows = list(csv.DictReader((args.root / "tracks.csv").open(encoding="utf-8")))
    out = args.root / "sheets"
    out.mkdir(exist_ok=True)
    todo = [r for r in rows if (r["video"], r["track"]) not in labels
            and (r["source"] == "lit" or float(r["mean_p"]) >= args.min_mean_p)]
    for r in todo:
        sheet = track_sheet(args.root / r["video"] / r["track"])
        head = np.zeros((22, sheet.shape[1], 3), np.uint8)
        cv2.putText(head, f"{r['video']} track {r['track']}  {r['source']}  n={r['frames']}  "
                          f"t={r['start_s']}-{r['end_s']}s  mean p={r['mean_p']}  width={r['width']}px",
                    (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imwrite(str(out / f"{r['video']}__{r['track']}.jpg"), np.vstack([head, sheet]))
    print(f"{len(todo)} sheets in {out} ({len(labels)} tracks already labelled, "
          f"{len(rows) - len(todo) - len(labels)} below --min-mean-p)")


# ---------------------------------------------------------------------------- evaluate

def load_examples(root: Path) -> list[dict]:
    """Labelled tracks with a clear beacon state: {video, track, kind, on, times, red, blue, width}."""
    examples = []
    for (video, track), r in read_labels(root).items():
        if r["kind"] == "skip" or r["beacon"] == "unclear":
            continue
        frames = json.loads((root / video / track / "track.json").read_text(encoding="utf-8"))
        examples.append({"video": video, "track": track, "kind": r["kind"], "on": r["beacon"] == "on",
                         "times": [f["t"] for f in frames], "red": [f["red"] for f in frames],
                         "blue": [f["blue"] for f in frames], "width": float(np.median([f["width"] for f in frames]))})
    return examples


def counts(decisions: list[bool], truth: list[bool]) -> dict:
    tp = sum(d and t for d, t in zip(decisions, truth, strict=True))
    fp = sum(d and not t for d, t in zip(decisions, truth, strict=True))
    fn = sum(t and not d for d, t in zip(decisions, truth, strict=True))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": round(f1, 4)}


def decide(example: dict, rate: float, rule: dict) -> bool:
    keep = subsample(example["times"], rate)
    times = [example["times"][i] for i in keep]
    red = [example["red"][i] for i in keep]
    blue = [example["blue"][i] for i in keep]
    if rule["name"] == "vote":
        lit = [max(r, b) for r, b in zip(red, blue, strict=True)]
        return vote(lit, rule["level"], rule["share"], rule["min_frames"])
    return flicker_rule(times, red, blue, rule["min_flicker"], rule["window"], rule["min_frames"])


def rule_grid() -> list[dict]:
    grid = []
    for level in (0.002, 0.005, 0.01, 0.02, 0.04):
        for share in (0.3, 0.4, 0.5):
            for m in (3, 6):
                grid.append({"name": "vote", "level": level, "share": share, "min_frames": m})
    for f in (0.003, 0.005, 0.01, 0.02, 0.03):
        for window in (1.0, 2.0):
            grid.append({"name": "flicker", "min_flicker": f, "window": window, "min_frames": 3})
    return grid


def cmd_evaluate(args) -> None:
    examples = load_examples(args.root)
    truth = [e["on"] for e in examples]
    print(f"{len(examples)} tracks: {sum(truth)} beacon on, {len(truth) - sum(truth)} off")
    results = []
    for rate in RATES:
        for rule in rule_grid():
            c = counts([decide(e, rate, rule) for e in examples], truth)
            results.append({"rate": rate, **rule, **c})
    best = {}
    for rate in RATES:
        for name in ("vote", "flicker"):
            rows = [r for r in results if r["rate"] == rate and r["name"] == name]
            best[f"{name}@{rate}"] = max(rows, key=lambda r: r["f1"])
    for key, r in best.items():
        p = "-" if r["precision"] is None else f"{r['precision']:.2f}"
        rc = "-" if r["recall"] is None else f"{r['recall']:.2f}"
        print(f"{key:14s} P {p} R {rc} F1 {r['f1']:.2f}  {r}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"tracks": len(examples), "on": sum(truth), "best": best, "grid": results},
                                       indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mine", help="save crops and roof light of candidate and lit tracks")
    m.add_argument("videos", nargs="+", type=Path)
    m.add_argument("--classifier", type=Path, required=True)
    m.add_argument("--detector", type=Path, default=cfg.WEIGHTS_DIR / "yolo11s.pt")
    m.add_argument("--tracker", type=Path, default=cfg.TRAINING_DIR / "configs" / "tracker_ambulance.yaml")
    m.add_argument("--det-conf", type=float, default=0.1)
    m.add_argument("--imgsz", type=int, default=960)
    m.add_argument("--pad", type=float, default=0.2)
    m.add_argument("--size", type=int, default=224)
    m.add_argument("--min-side", type=int, default=20)
    m.add_argument("--target-fps", type=float, default=12.5)
    m.add_argument("--candidate-p", type=float, default=0.3)
    m.add_argument("--min-frames", type=int, default=6)
    m.add_argument("--lit-min", type=float, default=0.02, help="roof lit share that makes a hard-negative candidate")
    m.add_argument("--lit-tracks", type=int, default=5, help="at most this many lit tracks per video")
    m.add_argument("--out", type=Path, required=True, help="output folder, outside the repository")
    m.set_defaults(func=cmd_mine)

    s = sub.add_parser("sheets", help="contact sheets of tracks without a label")
    s.add_argument("root", type=Path)
    s.add_argument("--min-mean-p", type=float, default=0.3,
                   help="classifier tracks below this mean are other vehicles seen briefly; lit tracks are always shown")
    s.set_defaults(func=cmd_sheets)

    e = sub.add_parser("evaluate", help="track-level precision and recall of the rules at each rate")
    e.add_argument("root", type=Path)
    e.add_argument("--out", type=Path)
    e.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

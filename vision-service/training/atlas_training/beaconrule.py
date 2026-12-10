"""A second way to alarm: a flashing beacon on a moving vehicle (night and far views).

    python -m atlas_training.beaconrule --design runs/eval/tracks/s69_night_nightsplit_tr_v5uEg.json \
        --measure runs/eval/tracks/s69_night_nightsplit_ev_v5uEg.json runs/eval/tracks/s69_night_trackmine_s713_v5uEg.json \
        --out runs/eval/tracks/beacon_night.json

Why: on a distant camera at night the crop classifier cannot see the white body and red
strips of a Turkish ambulance (test9, RESULTS 6.7: every passage scored p < 0.13); what
shows is a blue or red light that flashes. The livery rule (`place`) stays; a track that
meets the beacon criteria counts as an ambulance track as well (its p is set to 1 before
the once-per-place memory, so a beacon at one place also alarms only once).

Beacon criteria, causal, per track (lights.py gives the lit red and blue share of the box
per frame):
- flash frames: frames where the red or blue share changed by at least `flicker` within
  the last second; at least `k` of them, the first and last at least `span` s apart, so one
  headlight glint or a box jump is not enough;
- the box centre moved at least `move` box widths since the track started: a steady or
  blinking light on a parked vehicle or a shop front does not alarm (the main false
  alarm on ibb-s258 was a white van parked under a blue shop light);
- the box is at least `min_w` pixels wide (far headlight glare boxes are tiny).

Limit: police and fire vehicles also flash blue and red; a beacon alone does not say
"ambulance". The classifier's p can be asked to be at least `min_p` as well. Rules are
chosen on `--design` runs only and then scored once on `--measure` runs (development data,
never the held-out sets).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path


class BeaconTracks:
    """Which tracks have shown a beacon so far (see the module docstring)."""

    def __init__(self, flicker: float, k: int, span: float, move: float, min_w: float, window: float = 1.0):
        self.flicker, self.k, self.span, self.move, self.min_w, self.window = flicker, k, span, move, min_w, window
        self.hist: dict[int, list] = {}      # track -> [(t, red, blue)] within the window
        self.flash_times: dict[int, list[float]] = {}
        self.start: dict[int, tuple[float, float, float]] = {}  # first centre and width
        self.moved: set[int] = set()
        self.on: set[int] = set()

    def update(self, track: int, t: float, lit, box) -> bool:
        if track in self.on:
            return True
        if box is not None:
            cx, cy, w = box
            if track not in self.start:
                self.start[track] = (cx, cy, w)
            x0, y0, w0 = self.start[track]
            if ((cx - x0) ** 2 + (cy - y0) ** 2) ** 0.5 >= self.move * max(w0, 1.0):
                self.moved.add(track)
        if lit is not None:
            h = self.hist.setdefault(track, [])
            h.append((t, lit[0], lit[1]))
            while h[0][0] < t - self.window:
                h.pop(0)
            reds, blues = [x[1] for x in h], [x[2] for x in h]
            if max(max(reds) - min(reds), max(blues) - min(blues)) >= self.flicker:
                self.flash_times.setdefault(track, []).append(t)
        ft = self.flash_times.get(track, [])
        wide = box is not None and box[2] >= self.min_w
        if len(ft) >= self.k and ft[-1] - ft[0] >= self.span and track in self.moved and wide:
            self.on.add(track)
        return track in self.on


def with_beacons(times: list[float], frames: list[dict], boxes: list[dict], lights: list[dict],
                 params: dict) -> list[dict]:
    """Frames where every track that meets the beacon criteria (and has p >= min_p on
    average so far) gets p = 1, so the place rule alarms on it."""
    bt = BeaconTracks(params["flicker"], params["k"], params["span"], params["move"], params["min_w"])
    total: dict[int, float] = {}
    count: dict[int, int] = {}
    out = []
    for t, probs, frame, lit in zip(times, frames, boxes, lights, strict=True):
        new = {}
        for track, p in probs.items():
            total[track] = total.get(track, 0.0) + p
            count[track] = count.get(track, 0) + 1
            box = frame.get(track) or frame.get(str(track))
            fr = lit.get(track) or lit.get(str(track))
            beacon = bt.update(track, t, fr, box)
            new[track] = 1.0 if beacon and total[track] / count[track] >= params.get("min_p", 0.0) else p
        out.append(new)
    return out


GRID = [dict(flicker=f, k=k, span=s, move=m, min_w=w, min_p=p)
        for f, k, s, m, w, p in itertools.product((0.005, 0.01, 0.02, 0.04), (3, 6), (1.0, 2.0), (0.5, 1.5),
                                                  (20.0, 40.0), (0.0, 0.02))]
PLACE = {"n": 5, "threshold": 0.7, "radius": 0.5, "window": 1800.0}


def main() -> None:
    from .rules import score_rule

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design", nargs="+", type=Path, required=True, help="runs to choose the beacon rule on")
    parser.add_argument("--measure", nargs="*", type=Path, default=[], help="runs to score the chosen rule on, once")
    parser.add_argument("--max-false-per-hour", type=float, default=1.0,
                        help="on the design runs, the most false spans per hour of video a rule may add")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def load(paths):
        runs = {}
        for p in paths:
            runs.update(json.loads(p.read_text(encoding="utf-8"))["runs"])
        return runs

    def hours(runs):
        return sum((r["times"][-1] - r["times"][0]) / 3600 for r in runs.values() if len(r["times"]) > 1)

    def score(runs, params):
        if params is None:
            return score_rule(runs, {}, "place", PLACE, None)
        conv = {}
        for name, r in runs.items():
            frames = [{int(k): v for k, v in f.items()} for f in r["frames"]]
            boxes = [{int(k): v for k, v in b.items()} for b in r["boxes"]]
            lights = [{int(k): v for k, v in g.items()} for g in r.get("lights", [{}] * len(r["times"]))]
            conv[name] = {**r, "frames": with_beacons(r["times"], frames, boxes, lights, params)}
        return score_rule(conv, {}, "place", PLACE, None)

    design = load(args.design)
    h = hours(design)
    base = score(design, None)
    rows = []
    for params in GRID:
        s = score(design, params)
        rows.append({"params": params, "found": s["found"], "events": s["events"],
                     "false": s["false_spans"] + s["fa_spans"]})
    base_false = base["false_spans"] + base["fa_spans"]
    ok = [r for r in rows if (r["false"] - base_false) / max(h, 1e-9) <= args.max_false_per_hour]
    best = max(ok, key=lambda r: (r["found"], -r["false"])) if ok else None
    print(f"design: {h:.2f} h, livery rule alone {base['found']}/{base['events']} passages, {base_false} false spans")
    for r in sorted(rows, key=lambda r: (-r["found"], r["false"]))[:10]:
        print(f"  {r['found']}/{r['events']} found, {r['false']} false  {r['params']}")
    result = {"design_hours": h, "design_base": {"found": base["found"], "events": base["events"], "false": base_false},
              "grid": rows, "chosen": best}
    if best:
        print("chosen:", best)
        if args.measure:
            m = load(args.measure)
            mb, mc = score(m, None), score(m, best["params"])
            result["measure_hours"] = hours(m)
            result["measure"] = {"livery_only": {k: mb[k] for k in ("found", "events", "false_spans", "fa_spans")},
                                 "with_beacon": {k: mc[k] for k in ("found", "events", "false_spans", "fa_spans")},
                                 "per_run": mc["per_run"]}
            print(f"measure ({result['measure_hours']:.2f} h): livery only {mb['found']}/{mb['events']} passages, "
                  f"{mb['false_spans'] + mb['fa_spans']} false; with beacon {mc['found']}/{mc['events']}, "
                  f"{mc['false_spans'] + mc['fa_spans']} false")
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

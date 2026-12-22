"""Run every setting of the ATLAS simulation (S4PT-71, S4PT-88) and write the results.

2 zone options x 5 ATLAS-user shares x 10 seeds, headless sumo; writes results.csv (one row
per run) and results.md (mean, standard deviation, min and max per setting). Same seeds,
same numbers.

Usage: python simulation/run_all.py

Implements: NFR-23 rev 1
"""

import csv
import statistics

from atlas_alert import CAMERAS, HERE, ZONES, run

SHARES = (0.0, 0.1, 0.2, 0.3, 0.5)  # S4PT-71: 0/20/50 %, NFR-23: 10/30/50 %
SEEDS = range(1, 11)
METRICS = {
    "duration": "Travel time (s)",
    "timeLoss": "Time loss (s)",
    "waitingTime": "Waiting time (s)",
    "warned": "Warned ATLAS cars",
    "warned_side": "Warned on side streets",
    "zone_users_per_alert": "ATLAS users on the zone per alert",
}
# False alarms per hour and camera from S4PT-89 (30.4 h of clips): on average, its 95 %
# upper bound, and on the worst camera.
FALSE_ALARMS_PER_H = {"average": 0.10, "95 % upper bound": 0.26, "worst camera (IBB s258)": 0.45}


def main() -> None:
    rows = []
    for zone in ZONES:
        for share in SHARES:
            for seed in SEEDS:
                rows.append(run(share, seed, zone))
                print(rows[-1])

    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Ambulance travel time with ATLAS users, zone options A and B+ (S4PT-71, S4PT-88)",
        "",
        f"`ambulance_0`, {len(SEEDS)} runs per setting (seeds {SEEDS[0]}-{SEEDS[-1]}), "
        "from the tripinfo output; written by `python simulation/run_all.py`.",
        "SD is the sample standard deviation. One row per run: `results.csv`.",
        "",
        "| Zone | ATLAS users | Metric | Mean | SD | Min | Max |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for zone in ZONES:
        for share in SHARES:
            runs = [r for r in rows if r["zone"] == zone and r["atlas_share"] == round(share * 100)]
            for key, name in METRICS.items():
                values = [r[key] for r in runs]
                lines.append(
                    f"| {zone} | {share:.0%} | {name} | {statistics.mean(values):.2f} "
                    f"| {statistics.stdev(values):.2f} | {min(values):.2f} | {max(values):.2f} |"
                )
    lines += [
        "",
        "## Cost of false alarms",
        "",
        "A false alarm opens the same zone as a real one and warns every ATLAS user on it. "
        f"ATLAS users on the zone per alert (mean over the {CAMERAS} alerts of each run) "
        "times the false alarms per hour of a camera (S4PT-89) gives the drivers warned for "
        "nothing per hour and camera.",
        "",
        "| Zone | ATLAS users | Users on the zone per alert | "
        + " | ".join(f"Per hour, {k} ({v}/h)" for k, v in FALSE_ALARMS_PER_H.items())
        + " |",
        "| --- | --- | ---: | " + " | ".join("---:" for _ in FALSE_ALARMS_PER_H) + " |",
    ]
    for zone in ZONES:
        for share in SHARES[1:]:
            runs = [r for r in rows if r["zone"] == zone and r["atlas_share"] == round(share * 100)]
            per_alert = statistics.mean(r["zone_users_per_alert"] for r in runs)
            lines.append(
                f"| {zone} | {share:.0%} | {per_alert:.2f} | "
                + " | ".join(f"{per_alert * v:.2f}" for v in FALSE_ALARMS_PER_H.values())
                + " |"
            )
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

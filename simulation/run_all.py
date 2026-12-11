"""Run every setting of the ATLAS simulation (S4PT-71) and write the results.

5 ATLAS-user shares x 10 seeds, headless sumo; writes results.csv (one row per run) and
results.md (mean, standard deviation, min and max per setting). Same seeds, same numbers.

Usage: python simulation/run_all.py

Implements: NFR-23 rev 1
"""

import csv
import statistics

from atlas_alert import HERE, run

SHARES = (0.0, 0.1, 0.2, 0.3, 0.5)  # S4PT-71: 0/20/50 %, NFR-23: 10/30/50 %
SEEDS = range(1, 11)
METRICS = {
    "duration": "Travel time (s)",
    "timeLoss": "Time loss (s)",
    "waitingTime": "Waiting time (s)",
    "warned": "Warned ATLAS cars",
}


def main() -> None:
    rows = []
    for share in SHARES:
        for seed in SEEDS:
            rows.append(run(share, seed))
            print(rows[-1])

    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Ambulance travel time with ATLAS users (S4PT-71)",
        "",
        f"`ambulance_0`, {len(SEEDS)} runs per setting (seeds {SEEDS[0]}-{SEEDS[-1]}), "
        "from the tripinfo output; written by `python simulation/run_all.py`.",
        "SD is the sample standard deviation. One row per run: `results.csv`.",
        "",
        "| ATLAS users | Metric | Mean | SD | Min | Max |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for share in SHARES:
        runs = [r for r in rows if r["atlas_share"] == round(share * 100)]
        for key, name in METRICS.items():
            values = [r[key] for r in runs]
            lines.append(
                f"| {share:.0%} | {name} | {statistics.mean(values):.2f} "
                f"| {statistics.stdev(values):.2f} | {min(values):.2f} | {max(values):.2f} |"
            )
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Summarize a bounds study: python3 bounds.py DIR

Read bounds-time.csv from DIR. Report median, minimum and maximum bake
times for the whole Ridge and median times per stage, in milliseconds.
For each group and round, compare the bake time with grid. Show the
median percentage change and the percentage of comparisons that were faster.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

runs = defaultdict(dict)
with open(Path(sys.argv[1]) / "bounds-time.csv", newline="") as f:
    for r in csv.DictReader(f):
        key = (int(r["round"]), int(r["group"]))
        runs[r["probe"], r["case"], r["stage"]][key] = float(r["ms"])


def ridge(probe, case, stage):
    """Sum group times per round and return the median, minimum and maximum in ms."""
    totals = defaultdict(float)
    for (n, _), ms in runs[probe, case, stage].items():
        totals[n] += ms
    return median(totals.values()), min(totals.values()), max(totals.values())


cases = list(dict.fromkeys(case for _, case, _ in runs))
stages = list(dict.fromkeys(s for p, _, s in runs if p == "stages" and s != "total"))

print(f"{'case':>14} {'ridge ms':>9} {'min':>8} {'max':>8} {'paired':>8} {'faster':>7}")
base = runs["whole", "grid", "total"]
for case in cases:
    mid, low, high = ridge("whole", case, "total")
    ratios = [ms / base[k] for k, ms in runs["whole", case, "total"].items()]
    wins = sum(r < 1 for r in ratios) / len(ratios)
    print(f"{case:>14} {mid:9.2f} {low:8.2f} {high:8.2f} {median(ratios) - 1:+8.1%} {wins:7.0%}")

print(f"\n{'stage ms':>14} " + " ".join(f"{s[:13]:>13}" for s in stages))
for case in cases:
    row = [ridge("stages", case, s)[0] for s in stages]
    print(f"{case:>14} " + " ".join(f"{ms:13.2f}" for ms in row))

"""Summarise static aggregate trials. Keep selection and confirmation separate."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def summary(path, quality):
    images = {(r["mode"], r["px"], r["view"]): r for r in read(quality / "quality.csv")}
    hist = {int(r["bounds"]): int(r["area"]) for r in read(quality / "density.csv")}
    density = sum(i*n for i, n in hist.items()) / (sum(hist.values()) - hist[0])
    groups = defaultdict(list)
    for row in read(path / "times.csv"):
        groups[row["mode"], row["size"], row["px"]].append(row)
    for (mode, size, px), rows in groups.items():
        assert {r["round"] for r in rows} == {"0", "1"}
        assert len(rows) % 16 == 0
        camera = images[mode, px, "camera"]
        sun = images[mode, px, "light"]
        grazing = images[mode, px, "grazing"]
        # Incremental error with respect to the input fields. Original
        # geometry error is additional and needs an independent check.
        accepted = (abs(float(camera["bias_pp"])) <= 2.5
                    and float(camera["mae_pp"]) <= 5
                    and float(sun["mae_pp"]) <= 3)
        stats = dict(case=path.name, mode=mode, size=size, px=px, n=len(rows),
                     mean_overlap=round(density, 3),
                     empty_pct=round(100*hist[0]/sum(hist.values()), 2),
                     screen=int(accepted), bias=camera["bias_pp"], front=camera["mae_pp"],
                     light=sun["mae_pp"], grazing=grazing["mae_pp"],
                     depth=camera["depth_px"], rgb=camera["rgb"])
        for key in ["camera", "s0", "s1", "copy", "full", "cpu_us"]:
            values = sorted(float(r[key]) for r in rows)
            stats[key] = round(median(values), 5)
            stats[key+"_p95"] = round(values[((len(values)-1)*95+99)//100], 5)
        for i in ("0", "1"):
            stats["camera_"+i] = round(median(float(r["camera"]) for r in rows if r["round"] == i), 5)
        for key in ["fields", "instances", "index", "batches"]:
            stats[key] = max(int(r[key]) for r in rows)
        yield stats


def report(root):
    trials = []
    for file in sorted(root.glob("*/times.csv")):
        case = file.parent.name
        if case in {"pilot", "cards"}:
            continue
        source = "trees-256" if case == "trees-edge" or case.startswith("confirm-") else case
        trials.extend(summary(file.parent, root / source))
    with (root / "summary.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    return trials


if __name__ == "__main__":
    report(Path(sys.argv[1]))

"""Check and match the camera, lighting and resident data from matched.sh."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

# One-sided non-inferiority limits, set before the main sweep. A better
# shadow cannot compensate for thinning foliage, or vice versa.
LIMITS = dict(coverage_pp=0.25, bias_pp=0.25, shadow_pp=0.5, luma=0.002, flicker=0.002)
POSES = ("fit", "side", "test")
SIZES = ("resident_bytes", "table_bytes", "instance_bytes", "levels")
TIMES = ("camera_ms", "shadow0_ms", "shadow1_ms", "copy_ms")
COUNTS = ("rays", "steps", "empty_jumps", "coarse_steps", "hits", "selections")


def read(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty {path}")
    for row in rows:
        for key, value in row.items():
            if key in ("policy", "pass", "round"):
                continue
            row[key] = float(value)
            if not math.isfinite(row[key]):
                raise ValueError(f"invalid {key} in {path}")
    return rows


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quality(folder):
    result = {}
    for pose in POSES:
        rows = read(folder / pose / "quality.csv")
        result[pose] = {r["policy"]: r for r in rows}
        if len(rows) != len(result[pose]) or result[pose].keys() != result["fit"].keys():
            raise ValueError(f"inconsistent candidates at {folder}/{pose}")
        for row in rows:
            k = row["policy"].split("-")[0]
            active = sum(row[f"active{i}"] > 0 for i in range(4))
            if k in ("whole", "pair", "shallow", "hierarchy") and not (
                active == {"whole": 1, "pair": 2, "shallow": 2, "hierarchy": 3}[k]
                or (k == "hierarchy" and active == 4)
            ):
                raise ValueError(f"wrong level count for {row['policy']}")
    return result


def groups(path, field, labels, names, frames):
    by_name = defaultdict(list)
    for r in read(path):
        by_name[r["policy"], r[field]].append(r)
    if set(by_name) != {(n, k) for n in names for k in labels}:
        raise ValueError(f"missing replay in {path}")
    for key, rows in by_name.items():
        if [r["frame"] for r in rows] != list(range(frames)):
            raise ValueError(f"missing or duplicate frames for {key} in {path}")
    return by_name


def costs(folder, names, frames):
    timed = groups(folder / "times.csv", "round", ("0", "1"), names, frames)
    counted = groups(folder / "work.csv", "pass", ("camera", "shadows"), names, 8)
    results = {}
    for name in names:
        fit, test = timed[name, "0"], timed[name, "1"]
        r = {"policy": name}
        for key in SIZES:
            values = {x[key] for x in fit + test}
            if len(values) != 1:
                raise ValueError(f"unstable residency {key} in {folder}/{name}")
            r[key] = int(values.pop())
        r["total_bytes"] = r["resident_bytes"] + r["instance_bytes"]
        if not 0 <= r["table_bytes"] < r["resident_bytes"]:
            raise ValueError(f"inconsistent field bytes for {name}")
        r["fit_ms"] = statistics.median(x["camera_ms"] for x in fit)
        for key in TIMES:
            values = sorted(x[key] for x in test)
            if key != "copy_ms" and values[0] <= 0:
                raise ValueError(f"missing {key} for {name}")
            r[key] = statistics.median(values)
            r[key.replace("_ms", "_p95_ms")] = values[math.ceil(frames * 0.95) - 1]
        for view in ("camera", "shadows"):
            for key in COUNTS:
                r[f"{view}_{key}"] = statistics.mean(x[key] for x in counted[name, view])
        results[name] = r
    return results


def failures(q, target, name, poses):
    return [f"{pose}/{metric}" for pose in poses for metric, margin in LIMITS.items()
            if abs(q[pose][name][metric]) > abs(q[pose][target][metric]) + margin + 1e-9]


def match(q, times, target, family, objective):
    choices = [n for n in times if n.split("-")[0] == family]
    eligible = [n for n in choices if not failures(q, target, n, POSES[:-1])]
    row = dict(target=target, family=family, goal=objective, candidates=len(choices),
               eligible=len(eligible), choice="", status="no-fit" if choices else "no-cut",
               misses="", camera_pct="", steps_pct="", shadows_steps_pct="", bytes_pct="")
    if not eligible:
        return row
    # Lock a choice before reading the third pose or the reverse run.
    keys = ("fit_ms", "total_bytes") if objective == "time" else ("total_bytes", "fit_ms")
    name = min(eligible, key=lambda n: (times[n][keys[0]], times[n][keys[1]], n))
    missed = failures(q, target, name, POSES[-1:])
    row.update(choice=name, status="miss" if missed else "match", misses=" ".join(missed))
    if not missed:
        for col, metric in [("camera_pct", "camera_ms"), ("steps_pct", "camera_steps"),
                            ("shadows_steps_pct", "shadows_steps"), ("bytes_pct", "total_bytes")]:
            row[col] = round(100 * (times[name][metric] / times[target][metric] - 1), 2)
    return row


def evaluate(folder, scene, frames):
    q = quality(folder)
    t = costs(folder / scene, q["fit"].keys(), frames)
    if not {"auto", "capped", "whole-0"} <= set(t):
        raise ValueError(f"missing controls in {folder}")
    detail = []
    for name, data in t.items():
        r = dict(case=folder.name, scene=scene, **data)
        for pose in POSES:
            for key, value in q[pose][name].items():
                if key != "policy":
                    r[f"{pose}_{key}"] = value
        detail.append(r)
    matches = []
    for target in ["auto", *(n for n in t if n.startswith("whole-"))]:
        for family in ("whole", "pair", "shallow", "hierarchy", "capped"):
            for goal in ("time", "bytes"):
                m = match(q, t, target, family, goal)
                matches.append(dict(case=folder.name, scene=scene, **m))
    return detail, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--scene", choices=["stand", "overlap"], default="stand")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--cases", nargs="+")
    opts = parser.parse_args()
    cases = opts.cases or sorted(p.name for p in opts.path.glob("*-[0-9]*") if p.is_dir())
    if not cases or opts.pairs < 8 or opts.pairs % 8:
        parser.error("expected case folders and an integral number of jitter cycles")
    details, matches = [], []
    for case in cases:
        d, m = evaluate(opts.path / case, opts.scene, opts.pairs)
        details.extend(d)
        matches.extend(m)
    write(opts.path / f"{opts.scene}-detail.csv", details)
    write(opts.path / f"{opts.scene}-matches.csv", matches)
    for r in matches:
        if r["target"] == "auto" and r["goal"] == "time":
            print(r["case"], r["family"], r["choice"], r["status"], r["misses"],
                  r["camera_pct"], r["steps_pct"], r["bytes_pct"])


if __name__ == "__main__":
    main()

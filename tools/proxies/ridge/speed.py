"""Check and summarize Wooded Ridge --trace-study and --schedule-study runs."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median, quantiles
import sys

from times import table


def cases(path):
    rows = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows[row["case"]].append(row)
    if not rows:
        raise ValueError(f"Empty study in {path}")
    return rows


def samples(rows, field):
    xs = [float(r[field]) for r in rows]
    if not xs or not all(0 < x < float("inf") for x in xs):
        raise ValueError(f"Invalid {field} timing")
    return median(xs), quantiles(xs, n=100, method="inclusive")[94]


def expected(name, schedule):
    steps = [7]
    if schedule and name == "progressive":
        steps = [3, 7]
    if schedule and name == "sliced":
        steps = range(1, 8)
    return {(group, step) for group in range(70) for step in steps}


def bakes(root, schedule):
    name = "slices" if schedule else "trace"
    results = []
    reference = {}
    for case, rows in cases(root / f"{name}.csv").items():
        groups = expected(case, schedule)
        counts = Counter((int(r["round"]), int(r["group"]), int(r.get("views", 7))) for r in rows)
        if counts != Counter((k, *pair) for pair in groups for k in range(3)):
            raise ValueError(f"Incomplete or duplicated submissions in {case}")
        for r in rows:
            group, faces = int(r["group"]), int(r["faces"])
            if int(r.get("views", 7)) in (3, 7):
                if not faces or reference.setdefault(group, faces) != faces:
                    raise ValueError(f"Geometry mismatch in {case} group {group}")

        def total(field):
            return median(sum(float(r[field]) for r in rows if int(r["round"]) == k)
                          for k in range(3))

        med, p95 = samples(rows, "gpu_ms")
        result = dict(case=case, ridge_gpu_ms=total("gpu_ms"), submission_ms=med,
                      submission_p95_ms=p95, scratch_mib=max(int(r["scratch"]) for r in rows) / 2**20,
                      triangles=sum(reference.values()) * 2)
        if schedule:
            result.update(serial_wall_ms=total("wall_ms"), encode_ms=total("encode_ms"),
                          retries=sum(int(r["fallbacks"]) for r in rows))
        results.append(result)
        print(f"{case:12} {result['ridge_gpu_ms']:7.2f} ms   {med:.3f} / {p95:.3f} ms"
              f"   {result['scratch_mib']:5.1f} MiB")
    table(root / f"{name}-summary.csv", results)


def publication(root):
    results = []
    for case, rows in cases(root / "publication.csv").items():
        active = [r for r in rows if int(r["views"])]
        steps = Counter((int(r["group"]), int(r["views"])) for r in active)
        if steps != Counter(expected(case, True)) or any(
            (r["ready"], r["active"], r["fading"]) != ("70", "70", "0") for r in rows[-8:]
        ):
            raise ValueError(f"Incomplete publication for {case}")
        wall, p95 = samples(active, "synced_wall_ms")
        view, view95 = samples(active, "view_gpu_ms")
        results.append(dict(case=case, frames=len(active), synced_ms=wall, synced_p95_ms=p95,
                            view_gpu_ms=view, view_gpu_p95_ms=view95))
        print(f"{case:12} {len(active):3} frames   {wall:.2f} / {p95:.2f} ms synchronized")
    table(root / "publication-summary.csv", results)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: speed.py STUDY_DIR [STUDY_DIR ...]")
    for root in map(Path, sys.argv[1:]):
        print((root / "device.txt").read_text().strip())
        if (root / "trace.csv").exists():
            bakes(root, False)
        if (root / "slices.csv").exists():
            bakes(root, True)
            publication(root)
        elif not (root / "trace.csv").exists():
            raise SystemExit(f"No trace or schedule data in {root}")

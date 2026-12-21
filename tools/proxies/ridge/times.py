"""Summarize the fixed --timings experiment. All time columns are milliseconds."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import statistics as stats
import sys


def p95(xs):
    return sorted(xs)[math.ceil(.95 * len(xs)) - 1]


def table(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        for row in rows:
            out.writerow({k: round(x, 5) if isinstance(x, float) else x for k, x in row.items()})


def run(path):
    print((path / "device.txt").read_text())
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with (path / "bakes.csv").open() as f:
        for row in csv.DictReader(f):
            key = (int(row["round"]), int(row["group"]))
            case = groups[row["case"]][row["probe"]]
            for field in list(row)[4:]:
                assert key not in case[field]
                case[field][key] = float(row[field])

    def total(case, mode, field):
        rounds = defaultdict(list)
        for (cycle, _), value in groups[case][mode][field].items():
            rounds[cycle].append(value)
        assert all(len(v) == 70 for v in rounds.values())
        assert len(rounds) == (2 if mode == "detail" else 3)
        return stats.median([sum(v) for v in rounds.values()])

    out = []
    for case, samples in groups.items():
        gpu = samples["gpu"]["total_ms"]
        assert len(gpu) == 210 and min(gpu.values()) > 0
        assert min(samples["gpu"]["faces"].values()) > 0
        assert min(samples["wall"]["wall_ms"].values()) > 0
        values = dict(case=case, gpu=total(case, "gpu", "total_ms"),
                      group_median=stats.median(gpu.values()), group_p95=p95(gpu.values()),
                      wall=total(case, "wall", "wall_ms"), encode=total(case, "wall", "encode_ms"),
                      detailed=total(case, "detail", "total_ms"),
                      net=total(case, "detail", "geometry_ms"),
                      gather=total(case, "detail", "gather_ms"),
                      fit=total(case, "detail", "fit_ms"),
                      display_mib=total(case, "gpu", "display_bytes") / 2**20,
                      max_paint_scratch_mib=max(samples["gpu"]["paint_scratch_bytes"].values()) / 2**20)
        print(case, " ".join(f"{k} {v:.3f}" for k, v in list(values.items())[1:]))
        out.append(values)
    table(path / "bake-summary.csv", out)
    for key in ("", "-bricks", "-cells"):
        for probe, field in (("gpu", "total_ms"), ("wall", "wall_ms")):
            a, b = [groups[case + key][probe][field] for case in ("two", "detail")]
            assert a.keys() == b.keys()
            pct = [100 * (b[k] / a[k] - 1) for k in a]
            print(key or "trace", probe, "paired median %", round(stats.median(pct), 2),
                  "positive pairs", sum(x > 0 for x in pct), "of", len(pct))

    if not (path / "draws.csv").exists():
        return
    if (path / "projections.csv").exists():
        batches = defaultdict(lambda: defaultdict(list))
        with (path / "projections.csv").open() as f:
            for row in csv.DictReader(f):
                key = (row["case"], row["round"])
                for field in list(row)[3:]:
                    batches[key][field].append(float(row[field]))
        assert len(batches) == 6
        summary = []
        for name in ("two", "detail"):
            rounds = [values for (case, _), values in batches.items() if case == name]
            assert all(len(r["total_ms"]) == 70 for r in rounds)
            totals = {key: stats.median([sum(r[key]) for r in rounds]) for key in rounds[0]}
            print(name, " ".join(f"{key} {v:.3f}" for key, v in totals.items()))
            summary.append(dict(case=name, **totals))
        table(path / "projection-summary.csv", summary)
    draws = defaultdict(list)
    with (path / "draws.csv").open() as f:
        for row in csv.DictReader(f):
            draws[(row["case"], row["angle"])].append((float(row["view_ms"]), float(row["proxy_ms"])))
    rows = []
    assert len(draws) == 18
    for (case, angle), frames in sorted(draws.items(), key=lambda t: (int(t[0][1]), t[0][0])):
        assert len(frames) == 96
        view, proxy = zip(*frames)
        assert min(view) > 0 and (case == "individual" or min(proxy) > 0)
        base = stats.median(t for t, _ in draws[("individual", angle)])
        values = dict(case=case, angle=angle, view=stats.median(view), view_p95=p95(view),
                      proxy=stats.median(proxy), proxy_p95=p95(proxy),
                      vs_individual_pct=100 * (stats.median(view) / base - 1))
        rows.append(values)
        print(angle, case, " ".join(f"{k} {v:.3f}" for k, v in list(values.items())[2:]))
    table(path / "draw-summary.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

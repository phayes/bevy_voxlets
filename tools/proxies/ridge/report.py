"""Make a self-contained visual comparison from the untimed --sweep capture."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

VIEWS = ("oblique", "low", "top", "relit", "pan", "step")
W, H = 320, 256


def load(root, view, name):
    raw = np.fromfile(root / f"{view}-{name}.mom", "<f4")
    z, a = raw.reshape(H, W, 2).astype(float).transpose(2, 0, 1)
    assert np.isfinite(raw).all() and 0 <= a.min() <= a.max() <= 1 and a.sum() > 0
    return z / a.clip(1e-8), a


def compare(ref, out):
    zr, a = ref
    z, b = out
    delta = abs(a - b)
    weight = np.minimum(a, b)
    solid = (a >= 0.5) | (b >= 0.5)
    return dict(
        bias=100 * (b.sum() / a.sum() - 1),
        coverage=100 * delta.sum() / a.sum(),
        silhouette=100 * ((a >= 0.5) ^ (b >= 0.5)).sum() / solid.sum(),
        depth=(weight * abs(z - zr)).sum() / weight.sum(),
        filled=100 * b[a == 0].sum() / a.sum(),
        missing=100 * a[b == 0].sum() / a.sum(),
    )


def radiance(root, view, name, alpha):
    rgb = np.fromfile(root / f"{view}-{name}.rgb", "u1").reshape(H, W, 3) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    a = alpha[:, :, None]
    return np.clip(linear - (1 - a) * np.array([.79, .832, .843]), 0, a)


def diagnostics(root, name):
    ref = {v: load(root, v, "individual") for v in VIEWS}
    out = {v: load(root, v, name) for v in VIEWS}
    measures = {v: compare(ref[v], out[v]) for v in VIEWS}
    for v in VIEWS:
        original = radiance(root, v, "individual", ref[v][1])
        candidate = radiance(root, v, name, out[v][1])
        measures[v]["rgb"] = 100 * abs(original - candidate).sum() / (3 * ref[v][1].sum())
    # Compare differences during two consecutive half-pixel steps. The
    # measured effect includes stochastic noise and sampling of the gaps.
    error = [out[v][1] - ref[v][1] for v in ("oblique", "pan", "step")]
    motion = abs(np.diff(error, axis=0)).sum() / sum(ref[v][1].sum() for v in ("pan", "step"))
    # Axis-aligned top view, one-pixel bands on either side of the
    # internal 32-unit root partition lines, in the ground rectangle.
    y, x = np.indices((H, W))
    x = x + 0.5 - W / 2
    y = y + 0.5 - H / 2
    sx = min_distance(x, 10)
    sy = min_distance(y, 7)
    ridge = (abs(x) < 160 * .6) & (abs(y) < 112 * .6)
    seam = (sx <= 1) | (sy <= 1)
    delta = abs(out["top"][1] - ref["top"][1])
    edge, inner = (100 * delta[m].mean() for m in (ridge & seam, ridge & ~seam))
    return measures, dict(motion=100 * motion, edge=edge, inner=inner)


def min_distance(coords, count):
    return np.minimum.reduce([abs(coords - (i - count / 2) * 32 * .6) for i in range(1, count)])


def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def run(root, bevy=None):
    with (root / "nets.csv").open() as f:
        nets = list(csv.DictReader(f))
    names = {"original": "7 · reference", "queued": "7 · queued", "three": "3 · axes only",
             "four": "4 · one diagonal", "five": "5 · two diagonals", "mixed": "7 · 0.75 m diagonals",
             "wide": "7 · 0.75 m all", "sparse": "7 · 1 m all"}
    study = bool(nets) and nets[0]["name"] == "original"
    assert len(nets) == (len(names) if study else 5)
    assert all(int(n["groups"]) == 70 for n in nets)
    if study and bevy:
        raise ValueError("Use the ordinary geometry sweep with --bevy")
    items = [{"name": "individual", "label": "Individual Voxlets"}]
    report = []
    for n in nets:
        name = n["name"]
        assert int(n.get("unpublished", 0)) == 0
        pitch = "⅔" if name == "control" else n["pitch"]
        side = n["side"]
        n["label"] = names[name] if study else f"{pitch} m · {side}×{side}"
        n["views"], n["extra"] = diagnostics(root, name)
        items.append(n)
        for view, values in n["views"].items():
            report.append(dict(name=name, view=view, **values, **n["extra"]))
        print(n["label"], n["triangles"], "triangles")
        for view in ("oblique", "low", "top"):
            print(view, " ".join(f"{k} {v:.2f}" for k, v in n["views"][view].items()))
        print(" ".join(f"{k} {v:.2f}" for k, v in n["extra"].items()))
    with (root / "coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report[0])
        writer.writeheader()
        writer.writerows(report)
    if not study:
        with (root / "scale-check.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("view", "changed_coverage_pixels", "changed_depth_pixels", "changed_rgb_bytes"))
            for view in VIEWS:
                z, a = load(root, view, "two")
                zs, b = load(root, view, "scaled")
                colours = [np.fromfile(root / f"{view}-{name}.rgb", "u1") for name in ("two", "scaled")]
                writer.writerow((view, (a != b).sum(), (z != zs).sum(), (colours[0] != colours[1]).sum()))
    for item in items:
        item["images"] = {v: data_uri(root / f"{v}-{item['name']}.png") for v in VIEWS}
    if bevy is not None:
        for i, key in ((0, "baseline"), (1, "proxy"), (3, "two")):
            items[i]["images"]["deferred"] = data_uri(bevy / f"{key}.png")
    template = Path(__file__).with_name("compare.html").read_text()
    if study:
        template = template.replace("How much shape do we need?", "How many projections do we need?")
        template = template.replace("Grid · chart", "Views · tracing")
        template = template.replace("Each net uses seven projections spaced 0.5 m apart and a quadratic coverage fit.",
                                    "Every net has 372,808 triangles, a 2 m lattice and 2×2 charts. "
                                    "Projection spacing is 0.5 m unless marked. The first three views form the preview. "
                                    "The remaining four refine directional coverage.")
        template = template.replace("a=0,b=3", "a=2,b=3")
    (root / "compare.html").write_text(template.replace("/*CAPTURES*/[]", json.dumps(items)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bevy", type=Path, help="Optional baseline.png, proxy.png and two.png from --capture")
    args = parser.parse_args()
    run(args.directory, args.bevy)

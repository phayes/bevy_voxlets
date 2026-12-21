"""Report image errors from the untimed painting captures. Requires NumPy."""
import csv
from pathlib import Path
import sys

import numpy as np

SCENES = {"grove": "", "dense": "dense-", "control": "test-"}
VIEWS = ("low", "high", "top", "mid", "side", "left", "back")
CLOSE = ("low", "high", "top", "left")
METHODS = (
    "direct2", "three2", "seven2", "full2", "trio2", "pure2", "quad2",
    "cells", "cells_prior", "bricks", "direct1", "three1", "seven1",
    "full1", "trio1", "pure1", "quad1",
    "ray2", "splat2", "brick2", "ray1", "splat1", "brick1",
)


def load(tag, method):
    base = Path("frames") / f"{tag}-{method}"
    z, a = np.fromfile(base.with_suffix(".mom"), "<f4").reshape(-1, 2).T.astype(float)
    check = np.fromfile(base.with_suffix(".alpha"), "u1").astype(float) / 255
    assert np.all(np.isfinite(z)) and np.max(abs(check - a)) < 0.005
    assert a.min() >= 0 and a.max() <= 1.00001
    # Undo sRGB and remove the known background in linear space. The
    # compositor and saved PNGs both have 8-bit rounding.
    rgb = np.fromfile(base.with_suffix(".rgb"), "u1").reshape(-1, 3).astype(float) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    color = np.clip(linear - (1 - a[:, None]) * np.array([.79, .832, .843]), 0, a[:, None])
    return z, a, color


def measure(ref, proxy):
    zr, a, rgb = ref
    zp, b, out = proxy
    w = np.minimum(a, b)
    assert a.sum() > 0 and w.sum() > 0
    depth = abs(zr / a.clip(1e-8) - zp / b.clip(1e-8))
    edge = np.logical_xor(a >= .5, b >= .5).sum() / np.logical_or(a >= .5, b >= .5).sum()
    return [
        100 * (b.sum() / a.sum() - 1),
        100 * abs(b - a).sum() / a.sum(),
        100 * edge,
        (w * depth).sum() / w.sum(),
        100 * abs(rgb - out).sum() / (3 * a.sum()),
        100 * np.maximum(a - b, 0)[a > .9].sum() / a.sum(),
        100 * b[a == 0].sum() / a.sum(),
    ]


def pan_error(tag, method):
    total = error = 0
    for i, view in enumerate(("mid", "step1", "step2", "step3", "step4")):
        a = load(tag.removeprefix("fine-") + view, "ref")[1]
        b = load(tag + view, method)[1]
        if i:
            error += abs((a - b) - previous).sum()
            total += a.sum()
        previous = a - b
    return 100 * error / total


def report(prefix="", scenes=SCENES):
    with open(f"{prefix}painting.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "scale", "view", "method", "bias_pct", "l1_pct",
                         "one_minus_iou_pct", "depth_mae_m", "linear_rgb_pct", "interior_loss_pct",
                         "outside_pct", "pan_delta_pct"])
        for scene in scenes:
            for scale, views in [("far", VIEWS + ("relit",)), ("close", CLOSE)]:
                tag = prefix + SCENES[scene] + ("far-" if scale == "far" else "")
                refs = {v: load(tag.removeprefix("fine-") + v, "ref") for v in views}
                print(scene, scale, "   bias   L1   1-IoU  zMAE   RGB    loss  outside    pan")
                for method in METHODS + ("z", "zonly"):
                    if not Path(f"frames/{tag}top-{method}.mom").exists():
                        continue
                    pan = pan_error(tag, method) if (
                        scale == "far" and scene != "control" and method not in ("z", "zonly")
                    ) else None
                    rows = []
                    for v, ref in refs.items():
                        if method in ("z", "zonly") and v != "top":
                            continue
                        metrics = measure(ref, load(tag + v, method))
                        writer.writerow([scene, scale, v, method, *metrics, pan if v == "mid" else ""])
                        if v != "relit":
                            rows.append(metrics)
                    print(f"{method:12}", " ".join(f"{x:6.2f}" for x in np.mean(rows, axis=0)),
                          f"{pan:6.2f}" if pan is not None else "")


if __name__ == "__main__":
    report("fine-" if "fine" in sys.argv else "",
           [k for k in SCENES if k in sys.argv] or SCENES)

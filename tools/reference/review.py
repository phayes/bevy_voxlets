#!/usr/bin/env python3
"""Build a self-contained local review from the outputs of experiments.sh."""
import argparse
import base64
import json
from pathlib import Path
import struct


def read(path):
    return json.loads(path.read_text())


def image(path):
    return base64.b64encode((path / "preview.png").read_bytes()).decode()


def coverage(path, size):
    data = (path / "pixels.f32le").read_bytes()
    if len(data) != 20 * size:
        raise ValueError(f"Invalid pixel count in {path}")
    # Only the display copy is quantized. The error table uses f64 reports.
    values = [round(s * 65535) for (s,) in struct.iter_unpack("<f16x", data)]
    return base64.b64encode(struct.pack(f"<{size}H", *values)).decode()


def dataset(folder, code):
    groups = {}
    refs = {}
    for src in sorted(folder.glob("h*-n8-seed1")):
        manifest = read(src / "bake.json")
        grid = manifest["spec"]["grid"]
        shift = manifest["shift"]
        key = f"{grid['edge']}-{shift:g}"
        views = {}
        groups[key] = dict(edge=grid["edge"], shift=shift, dims=grid["dims"], views=views)
        for view in ("orbit", "side", "patch-40", "overhead", "oblique"):
            path = src / view
            run = read(path / "comparison.json")
            geometry = run["geometry"]
            size = geometry["grid"]["width"] * geometry["grid"]["height"]
            if run["bake"]["cells_sha256"] != manifest["cells_sha256"]:
                raise ValueError(f"Outdated comparison in {path}")
            if view not in refs:
                refs[view] = dict(sky=coverage(path / "geometry", size),
                                  mean=geometry["mean"]["sky"], grid=geometry["grid"],
                                  digest=geometry["pixels_sha256"])
            if refs[view]["digest"] != geometry["pixels_sha256"]:
                raise ValueError(f"Geometry mismatch in {path}")
            views[view] = {}
            for name, v in run["methods"].items():
                views[view][name] = dict(
                    sky=coverage(path / name, size) if name != "sparse" else None,
                    mean=v["mean"]["sky"], metrics=v["metrics"], worst=v["error"]["worst_pixel"],
                    steps=v["steps_per_ray"], size=v["bytes"], n=v["grid"]["samples_per_axis"])
    if len(groups) != 10:
        raise ValueError(f"Expected ten grids in {folder}, found {len(groups)}")
    anchor = "0.1" if code == "TICO5" else "0.05"
    history = folder / f"h{anchor}-offset0-n8-seed1" / "temporal"
    temporal = read(history / "temporal.json")
    still = temporal["still"]
    seq = {}
    for mode in ("anchored", "varying"):
        frames = temporal[mode]["frames"]
        for data in frames:
            d = history / mode / f"{data['frame']:04d}"
            data["images"] = [image(d / m) for m in ("raw", "filtered", "unchecked")]
        seq[mode] = frames
    for v in still["snapshots"]:
        v["image"] = image(history / "still" / f"{v['frames']:04d}")
    still["expected"] = image(history / "still" / "integral")
    return dict(groups=groups, refs=refs, seq=seq, still=still, anchor=anchor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("bakes/experiments"))
    args = parser.parse_args()
    db = {code: dataset(args.root / code, code) for code in ("TICO5", "PISY5")}
    html = Path(__file__).with_name("review.html").read_text()
    dest = args.root / "index.html"
    dest.write_text(html.replace("__CAPTURES__", json.dumps(db, separators=(",", ":"))))
    print(dest)


if __name__ == "__main__":
    main()

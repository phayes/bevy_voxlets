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
    zoom = history.parent / "transition"
    timeline = read(zoom / "transition.json")["frames"]
    images = {}

    def intern(path):
        data = image(path)
        return images.setdefault(data, len(images))

    frames = []
    for i, row in enumerate(timeline):
        path = zoom / f"{i:04d}"
        frame = dict(span=row["span"], near=row["near"], weight=row["weight"],
                     geometry=intern(path / "geometry"))
        for key in ("scalar", "random", "hashed"):
            frame[key] = [
                dict(image=intern(path / key / policy),
                     change=row[key][policy]["switch_mae_pp"],
                     error=row[key][policy]["vs_geometry"]["mae_pp"])
                for policy in ("hard", "dither")
            ]
        frames.append(frame)
    return dict(groups=groups, refs=refs, seq=seq, still=still, anchor=anchor,
                zoom=frames, images=list(images))


def gpu_dataset(root, code):
    result = {}
    for view in ("front", "oblique", "below", "strips", "budget"):
        panels = {}
        for key in ("scalar", "random", "hashed"):
            folder = view
            if view == "budget":
                folder = "mask-budget" if key == "hashed" else "packed-budget"
            path = root / code / folder
            report = read(path / "gpu.json")
            data = report["methods"][key]
            err = data.get("vs_geometry", {})
            panels[key] = dict(image=image(path / key), mae=err.get("mean_absolute_pp"),
                               median=data["timing"]["median_ms"], p95=data["timing"]["p95_ms"],
                               size=data["bytes"], cell=report["bake"]["spec"]["grid"]["edge"],
                               delta=data["parity"]["p95_depth_delta_m"],
                               outliers=data["parity"]["depth_outliers_over_cm"])
        result[view] = dict(device=report["device"]["adapter"], backend=report["device"]["backend"],
                            rays=report["gpu_grid"], panels=panels, runs=report["runs"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("bakes/experiments"))
    parser.add_argument("--gpu", type=Path, help="Optional output of tools/bevy_lab/probes.sh")
    args = parser.parse_args()
    db = {code: dataset(args.root / code, code) for code in ("TICO5", "PISY5")}
    if args.gpu:
        for code in db:
            db[code]["gpu"] = gpu_dataset(args.gpu, code)
    html = Path(__file__).with_name("review.html").read_text()
    dest = args.root / "index.html"
    dest.write_text(html.replace("__CAPTURES__", json.dumps(db, separators=(",", ":")).replace("<", r"\u003c")))
    print(dest)


if __name__ == "__main__":
    main()

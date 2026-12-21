"""Build an offline viewer for the captures written by replay.sh."""

import argparse
from base64 import b64encode
import csv
import json
from pathlib import Path


STILLS = {
    "linden": ("Linden", "TICO5  /  Broadleaf"),
    "pine": ("Scots pine", "PISY5  /  Needles"),
    "maple": ("Maple card", "Single alpha mask"),
    "cross": ("Crossed maple", "Two alpha masks"),
    "fir": ("Fir branch", "Four alpha masks"),
    "linden-back": ("Linden · low sun", "Sun elevation 9°"),
    "linden-fine": ("Linden · fine bake", "50 mm finest level"),
    "grazing": ("Maple · grazing angle", "76° azimuth  /  Low sun"),
    "grazing-fine": ("Maple · grazing, fine bake", "76° azimuth  /  Low sun"),
    "fir-mip3": ("Fir branch · mip 3", "Filtered alpha mask"),
    "fir-mip6": ("Fir branch · mip 6", "Filtered alpha mask"),
}


def scenes():
    for key in ("linden", "pine", "maple"):
        yield f"motion-{key}", *STILLS[key], 240
    for key, (name, description) in STILLS.items():
        yield key, name, description, 240
    for tree in ("linden", "pine"):
        for px in (108, 43):
            key = f"{tree}-{px}"
            name = f"{STILLS[tree][0]} · {px} px"
            yield key, name, "1.5 px cell limit", px
            yield f"{key}-fine", f"{name} · fine", "0.5 px cell limit", px


def image(path):
    return "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def load(folder, key, name, description, diameter):
    case = folder / key
    motion = key.startswith("motion-")
    data = dict(name=name, desc=description, px=diameter, motion=motion,
                stats=read_rows(case / "summary.csv"))
    if motion:
        rows = read_rows(case / "motion.csv")
        data["series"] = [
            [{k: float(row[k]) for k in ("luma_mae", "excess_jump")}
             for row in rows if row["handoff"] == mode and int(row["frame"]) <= 24]
            for mode in ("hard", "fade")
        ]
        data["pictures"] = [
            [image(case / mode / f"{i:02}.png") for i in range(25)]
            for mode in ("reference", "hard", "fade")
        ]
    else:
        data["pictures"] = [[image(case / f"{mode}.png")] for mode in ("mesh", "auto", "voxels")]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("bakes/quality"))
    args = parser.parse_args()
    data = {key: load(args.folder, key, *info) for key, *info in scenes()}
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output = args.folder / "gallery.html"
    output.write_text(template.replace("__CAPTURES__", payload), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

"""Turn the measurement CSVs and linear buffers into a self-contained local viewer."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from review import METHODS, load, patches

SCENES = {"TICO5": "Small-leaved linden", "PISY5": "Scots pine",
          "single": "Maple card", "cross": "Crossed maple", "branch": "Fir branch"}
VIEWS = {"front": "Front", "below": "From below", "oblique": "Oblique", "grazing": "Grazing",
         "reverse": "Reverse", "half": "50% fade", "poles": "Depth poles", "pbr": "Deferred lighting",
         "sun0": "Sun in front", "sun90": "Side light", "sun180": "Backlight",
         "shadowed": "Backlight with shadows", "hybridback": "Continuous self-shadow"}


def encode(values):
    data = io.BytesIO()
    Image.fromarray(np.rint(values.clip(0, 1)*255).astype(np.uint8)).save(data, "WEBP", lossless=True, method=1)
    return base64.b64encode(data.getvalue()).decode("ascii")


def srgb(a):
    return encode(np.where(a < .0031308, 12.92*a, 1.055*np.maximum(a, 0)**(1/2.4)-.055))


def build(root, summary, output):
    def rows(name):
        with (summary/(name+".csv")).open() as file:
            return list(csv.DictReader(file))

    budgets = {(r["case"].split("-")[0], r["match"], r["method"]):r for r in rows("budgets")}
    costs = {(r["case"], r["method"]):r for r in rows("timings") if r["taa"] == "True" and
             not r["case"].endswith(("-directional", "-controls"))}
    files, choices, clips = {}, {}, {}
    for species in SCENES:
        tree = species in ["TICO5", "PISY5"]
        main = species + ("-main" if tree else "-mip0")
        choices[species] = {}
        sets = ({"Shared grid": "grid", "Equal memory ceiling": "memory", "Closest GPU times": "time",
                 "Four trees": "grove", "Nine overlapping": "dense", "Directional density": "directional"}
                if tree else {"Mip 0": "mip0", "Mip 3": "mip3", "Mip 6": "mip6", "Directional density": "directional"})
        for label, kind in sets.items():
            names = []
            for i, method in enumerate(METHODS):
                if kind in ("grid", "memory", "time"):
                    case = main if i == 0 else budgets[(species, kind, method)]["case"]
                else:
                    case = species+"-"+kind
                if case not in files:
                    path = root/case
                    metadata = json.loads((path/"meta.json").read_text())
                    files[case] = dict(meta=metadata, methods={})
                source = files[case]
                names.append(case)
                if method in source["methods"]:
                    continue
                path = root/case
                record = dict(cost=costs.get((case,method)), images={})
                source["methods"][method] = record
                for view in VIEWS:
                    m = view
                    if view == "hybridback" and i in [0,3] and kind == "directional":
                        m = "shadowed"
                    if not (path/f"{m}-{i}.bin").exists():
                        continue
                    a, s = load(path, f"{m}-{i}", source["meta"])
                    px = patches(a[...,3])
                    record["images"][view] = dict(rgb=srgb(a[..., :3]), mask=encode(1-a[...,3]),
                                      shadow=encode((s==0).astype(float)), light=patches((s>0).astype(float)).round(6).tolist(), patches=px.round(6).tolist())
            choices[species][label] = names
        clips[species] = {}
        # Scrub the actual Bevy frames. Geometry is reused across the three replays.
        for i, method in enumerate(METHODS):
            clips[species][method] = {}
            for kind in (["move"] if i == 0 else ["move", "hard", "fade"]):
                frames = []
                for frame in range(32):
                    a, _ = load(root/main, f"{kind}{frame:02}-{i}", files[main]["meta"])
                    frames.append(srgb(a[..., :3]))
                clips[species][method][kind] = frames
    payload = dict(views=VIEWS, scenes=SCENES, files=files, choices=choices,
                   methods=METHODS, clips=clips, motion=rows("motion"))
    template = Path(__file__).with_name("gallery.html").read_text()
    output.write_text(template.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    o = parser.parse_args()
    build(o.root, o.summary, o.output)

"""Summarize raw Stage 4 captures. Needs NumPy and Pillow. No external services."""
import argparse
import csv
import json
import itertools
from pathlib import Path
import numpy as np

METHODS = ("geometry", "integrated", "sampled", "frozen")
PASSES = ("shadow", "gbuffer", "main", "composite", "taa", "total")
ANGLES = (0, 45, 90, 135, 180)


def luminance(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def load(path, name, meta):
    n, light = meta["size"], meta["shadow"]
    data = np.fromfile(path / (name + ".bin"), "<f4")
    assert len(data) == 12*n*n + 4*light*light and np.isfinite(data).all(), (path, name)
    a = data[:12*n*n].reshape(n, n, 12)
    assert a[..., 3].min() >= 0 and a[..., 3].max() <= 1.001
    return a, data[12*n*n::4].reshape(light, light)


def patches(a):
    # 12 by 12 on 192px, 16 by 16 in the 256px shadow map.
    n = len(a)
    assert n % 16 == 0
    return a.reshape(16, n//16, 16, n//16).mean((1, 3))


def gaps(ref, test, prefix=""):
    r, t = patches(ref), patches(test)
    active = r > 0
    delta = (r-t) * 100
    i, j = np.unravel_index(np.abs(delta).argmax(), delta.shape)
    signed = delta[active] if active.any() else delta.ravel()
    return {prefix+k: v for k, v in dict(
        ref_sky=100*(1-ref.mean()), sky=100*(1-test.mean()),
        bias_pp=signed.mean(), mae_pp=np.abs(signed).mean(), worst_pp=delta[i, j],
        worst_x=j, worst_y=i, active=int(active.sum()),
        full_bias_pp=delta.mean(), full_mae_pp=np.abs(delta).mean(),
        silhouette_pp=100*np.mean((ref >= 0.5) != (test >= 0.5))).items()}


def compare(r, a, rs, s):
    values = gaps(r[..., 3], a[..., 3])
    values.update(gaps((rs > 0).astype(float), (s > 0).astype(float), "light_"))
    both = (r[..., 3] >= 0.5) & (a[..., 3] >= 0.5)
    depth = a[..., 4][both] - r[..., 4][both]
    values.update(common=int(both.sum()), depth_p50_m=np.median(abs(depth)) if both.any() else None,
                  depth_p95_m=np.percentile(abs(depth), 95) if both.any() else None)
    return values


def lighting(ref, test):
    r, t = luminance(ref), luminance(test)
    active = patches(ref[..., 3]) > 0
    e = patches(t) - patches(r)
    return dict(y_ref=r.mean(), y=t.mean(), y_bias_pct=100*(t.mean()/max(r.mean(), 1e-10)-1),
                y_patch_mae=np.abs(e[active]).mean() if active.any() else 0,
                rgb_mae=np.abs(ref[..., :3]-test[..., :3]).mean())


def reproject(previous, current):
    # Use the velocity actually consumed by Bevy, including the uncovered
    # background velocity for the post-lighting integral.
    n = len(previous)
    v, u = np.mgrid[0:n, 0:n]
    x = np.clip(u - current[..., 8]*n, 0, n-1.001)
    y = np.clip(v - current[..., 9]*n, 0, n-1.001)
    i, j = y.astype(int), x.astype(int)
    s, t = x-j, y-i
    return ((1-s)*(1-t)*previous[i, j]+s*(1-t)*previous[i, j+1]
            +(1-s)*t*previous[i+1, j]+s*t*previous[i+1, j+1])


def motion(path, meta, mode, kind):
    jump, flicker, residue, bias, errors = [], [], [], [], []
    last = None
    frames = 88 if kind == "move" and (path/f"move87-{mode}.bin").exists() else 32
    for j in range(frames):
        name = f"{kind}{j:02}-{mode}"
        a = load(path, name, meta)[0]
        y = luminance(a)
        reference = load(path, f"move{j:02}-0", meta)[0]
        r = luminance(reference)
        if last is not None:
            jump.append(abs(float(y.mean()-last.mean())))
            flicker.append(np.mean(abs(y-reproject(last, a))))
        bias.append(y.mean()-r.mean())
        errors.append(abs(patches(y)-patches(r)).mean())
        if kind == "move" and j >= 24:
            control = load(path, f"hold{j:02}-{mode}", meta)[0]
            # Identical inputs after stopping, but different histories.
            assert np.array_equal(a[..., 3], control[..., 3]), (name, "Halton phase")
            target = luminance(control)
            residue.append(100*np.abs(y-target).sum()/max(1e-9, target.sum()))
        last = y
    summary = dict(kind=kind, reproject_mae=np.mean(flicker[:24]), peak_jump=max(jump),
                   peak_excess_jump=max(abs(np.diff(bias))), patch_y_mae=np.mean(errors[:25]),
                   turn_jump=max(jump[11:13]), stationary_mae=np.mean(flicker[24:31]))
    if residue:
        # First sample after which less than 5% of control energy differs.
        summary["trail_frames"] = max([i+1 for i, v in enumerate(residue) if v >= 5] or [0])
        summary["censored"] = summary["trail_frames"] == len(residue)
    summary.update({f"trail_{i}_pct": v for i, v in enumerate(residue)})
    return summary


def velocity_check(path, meta, mode, image):
    """Project the diagnostic ray distance with an independent CPU camera model."""
    frames = {item["name"]:item["frame"] for item in json.loads((path/"frames.json").read_text())}

    def camera(f):
        a, e = np.deg2rad([f["az"], f["el"]])
        z = np.array([np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)])
        x = np.array([np.cos(a), 0, -np.sin(a)])
        return z * meta["span"] * f["distance"], np.stack([x, np.cross(z, x), -z])

    here = frames[f"move08-{mode}"]
    eye, basis = camera(here)
    prev, old = camera(frames[f"move07-{mode}"])
    n = len(image)
    y, x = np.nonzero(image[..., 3] >= 0.5)
    if not len(x):
        return None
    # Ignoring the subpixel TAA offset here affects both projected locations.
    # The independent check allows 0.2 px for that and FP16 distances.
    uv = (np.stack([x, y], axis=1)+0.5)/n-0.5
    scale = np.array([2., -2.])*np.tan(np.deg2rad(18))
    ray = np.column_stack((uv*scale, np.ones(len(x)))) @ basis
    p = eye + ray*(image[y, x, 4]/np.linalg.norm(ray, axis=1))[:, None]
    p[:, 0] += (here["last"]-here["sway"])*p[:, 1]
    q = (p-prev) @ old.T
    velocity = uv-q[:, :2]/q[:, 2:3]/scale
    error = np.linalg.norm(velocity-image[y, x, 5:7], axis=1)*n
    p95 = np.percentile(error, 95)
    assert p95 < 0.2, (path, mode, p95)
    return p95


def audit(path, meta, mode):
    def read(view, m=mode):
        return load(path, f"{view}-{m}", meta)[0]

    front = read("front")
    raw = read("pbr")
    poles = read("poles")
    ref = read("front", 0)
    half = read("half")
    # With complementary selection, coverage and diagnostic depth are taken
    # together from ONE source, including when that source is a miss.
    ab = half[..., 3:5]
    bad = np.all([np.any(abs(ab-x[..., 3:5]) > 0.0001, axis=2) for x in [ref, front]], axis=0)
    assert not bad.any(), (path, mode, "fade", bad.sum())
    mask = raw[..., 3] > 0
    n = len(raw)
    covered = poles[..., 11] == 6
    delta = abs(raw[..., 7]-raw[..., 4])
    if mode != 1:
        assert np.all(raw[..., 10][mask] == 1) and np.all(raw[..., 11][mask] == 4), (path, mode, "route")
        assert np.all(delta[mask] <= 0.001*raw[..., 4][mask] + 1e-5), (path, mode, "depth")
        assert np.all(raw[..., 7][~mask] == 0)
    else:
        assert np.all(raw[..., 7] == 0), (path, "integral wrote depth")
    p = read("move08")
    selected = p[..., 3] >= 0.5
    mv = np.linalg.norm(p[..., 5:7]-p[..., 8:10], axis=2)*n
    # Every non-foliage depth in the pole scene must belong to an ordinary pole.
    assert np.all((poles[..., 7] > 0) == (poles[..., 10] == 1))
    assert not ((poles[..., 3] > 0) & covered & (poles[..., 4] > poles[..., 7]+meta["span"]*0.002)).any()
    # Count the front, middle and back pole using the actual screen projections.
    uv = (np.arange(n)+0.5)/n-0.5
    pole_columns = [(uv > a) & (uv < b) for a, b in [(-.12, -.04), (-.04, .04), (.04, .14)]]
    out = dict(half_mismatches=int(bad.sum()), cpu_velocity_p95_px=velocity_check(path, meta, mode, p), pbr_y=luminance(raw).mean(), gbuffer_hits=int((mask & (raw[..., 10] == 1)).sum()),
               snapshot_error_m=delta[mask].max(initial=0) if mode != 1 else None,
               motion_error_px_p95=np.percentile(mv[selected], 95) if selected.any() else None,
               front_pole=int(covered[:, pole_columns[0]].sum()), inside_pole=int(covered[:, pole_columns[1]].sum()),
               rear_pole=int(covered[:, pole_columns[2]].sum()))
    if mode:
        a = read("resample")
        assert np.array_equal(a[..., 3:5], front[..., 3:5]), (path, mode, "normal RNG changed depth")
        out.update(normal_y_mae=abs(luminance(a)-luminance(front)).mean(),
                   reseed_pp=abs(read("reseed")[..., 3]-front[..., 3]).mean()*100)
    if meta["specimen"] in ("single", "cross", "branch") and not mode:
        flat, authored = read("map0"), read("map1")
        for alt in [flat, authored]:
            assert np.array_equal(front[..., 3:5], alt[..., 3:5]), "normals changed the holes"
        out.update(vertex_y_mae=abs(luminance(flat)-luminance(authored)).mean(),
                   normal_map_y_mae=abs(luminance(front)-luminance(authored)).mean())
    if mode==2 and (path/"blocked-2.bin").exists():
        blocked=read("blocked")
        out.update(retained_near_pp=100*(blocked[...,3].mean()-half[...,3].mean()),
                   retained_mismatch_pp=100*np.mean(blocked[...,3]!=half[...,3]))
    # Alpha rejection must leave a black background under the measurement light.
    assert np.count_nonzero(front[..., :3][front[..., 3]==0])==0, (path, mode, "fringe")
    return out


def timings(path, meta):
    for item in json.loads((path/"timings.json").read_text()):
        frame = item["frame"]
        mode = frame["mode"]
        idx = (0, 1, 1, 2)[mode]
        records = item["records"]
        row = dict(case=path.name, method=METHODS[mode], taa=frame["taa"], lighting=frame["lighting"], samples=len(records), rejected=item["invalid"],
                   edge=meta["edge"], payload_bytes=meta["bytes"][idx], upload_ms=meta["upload_ms"][idx],
                   probes_s=meta["bake_s"], fit_s=meta["fit_s"])
        for key, series in [("wall", [r["wall"] for r in records])] + [
                (key, [r["gpu"][i] for r in records]) for i, key in enumerate(PASSES) if records[0]["gpu"]]:
            for p in [50, 95]:
                row[f"{key}_p{p}_ms"] = np.percentile(series, p)
        yield row


def summarize(path, tables):
    meta = json.loads((path/"meta.json").read_text())
    case = path.name
    tables["timings"].extend(timings(path, meta))
    for mode, method in enumerate(METHODS):
        ident = dict(case=case, method=method)
        for view in ["front", "below", "oblique", "grazing", "reverse", "half", "poles", "pbr"]:
            if not (path/f"{view}-0.bin").exists():
                continue
            ref, rs = load(path, view+"-0", meta)
            test, s = load(path, f"{view}-{mode}", meta)
            row = compare(ref, test, rs, s)
            row.update(lighting(ref, test))
            tables["views"].append(dict(**ident, view=view, **row))
        for view, variant in [("front", "hybrid"), ("shadowed", "hybridback")]:
            if not (path/f"{variant}-{mode}.bin").exists():
                continue
            ref = load(path, view+"-0", meta)[0]
            before = load(path, f"{view}-{mode}", meta)[0]
            after = load(path, f"{variant}-{mode}", meta)[0]
            assert np.array_equal(before[...,3:5], after[...,3:5]), "shadow method changed camera hits"
            tables["hybrid"].append(dict(**ident, view=view,
                binary=lighting(ref,before)["y_patch_mae"], integrated=lighting(ref,after)["y_patch_mae"]))
        if (path/"move31-0.bin").exists():
            tables["checks"].append(dict(**ident, **audit(path, meta, mode)))
            for seq in (["move", "hard", "fade"] if mode else ["move"]):
                tables["motion"].append(dict(**ident, **motion(path, meta, mode, seq)))
        elif mode==2 and (path/"blocked-2.bin").exists():
            blocked, half = (load(path, name, meta)[0] for name in ["blocked-2","half-2"])
            tables["checks"].append(dict(**ident, retained_near_pp=100*(blocked[...,3].mean()-half[...,3].mean()),
                                        retained_mismatch_pp=100*np.mean(blocked[...,3]!=half[...,3])))
        if not (path/"sun0-0.bin").exists():
            continue
        for angle in ANGLES:
            ref = load(path, f"sun{angle}-0", meta)[0]
            for kind in ["sun", "fixed", "quad"] + (["shadowed", "reflect"] if angle == 180 else []):
                suffix = "" if kind in ["shadowed", "reflect"] else str(angle)
                if not (path/f"{kind}{suffix}-{mode}.bin").exists():
                    continue
                test = load(path, f"{kind}{suffix}-{mode}", meta)[0]
                reference = ref if suffix else load(path, f"{kind}-0", meta)[0]
                tables["lighting"].append(dict(**ident, angle=angle, kind=kind, **lighting(reference, test)))


def budgets(tables):
    # Choose the closest timed triplet using time alone, before looking at error.
    for asset in ["TICO5", "PISY5"]:
        levels = ["main", "coarse", "coarsest", "match", "fine"]
        lookup = {(r["method"], r["case"]):r for r in tables["timings"] if r["taa"] and "total_p50_ms" in r}
        choices = [[lookup.get((m, f"{asset}-{k}")) for k in levels] for m in METHODS[1:]]
        if not all(all(row) for row in choices):
            continue
        def spread(group):
            costs = [r["total_p50_ms"] for r in group]
            return max(costs)/min(costs)
        equal_grid = [row[0] for row in choices]
        equal_memory = [choices[0][0], choices[1][0], choices[2][3]]
        equal_time = min(itertools.product(*choices), key=spread)
        for match, group in [("grid", equal_grid), ("memory", equal_memory), ("time", equal_time)]:
            for r in group:
                views = [v for v in tables["views"] if v["view"] in ("front", "below", "oblique")
                         and v["case"]==r["case"] and v["method"]==r["method"]]
                fields = "bias_pp mae_pp full_mae_pp silhouette_pp depth_p50_m depth_p95_m light_mae_pp y_patch_mae"
                avg = {k:np.mean([v[k] for v in views if v[k] is not None]) for k in fields.split()}
                worst = max(views, key=lambda v:abs(v["worst_pp"]))
                tables["budgets"].append(dict(match=match, case=r["case"], method=r["method"],
                    h=r["edge"], bytes=r["payload_bytes"], median=r["total_p50_ms"], p95=r["total_p95_ms"],
                    **avg, worst=worst["worst_pp"], view=worst["view"], x=worst["worst_x"], y=worst["worst_y"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    out = opts.out or opts.root
    out.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ["views", "timings", "checks", "lighting", "motion", "hybrid", "budgets"]}
    for timing in sorted(opts.root.glob("*/timings.json")):
        print(timing.parent.name, flush=True)
        summarize(timing.parent, tables)
    if not tables["views"]:
        raise RuntimeError("No completed captures")
    budgets(tables)
    for k, rows in tables.items():
        with (out/f"{k}.csv").open("w", newline="") as f:
            cols = dict.fromkeys(key for row in rows for key in row)
            writer = csv.DictWriter(f, fieldnames=list(cols), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.8g}" if isinstance(v, (np.floating, float)) else v for k, v in row.items()})


if __name__ == "__main__":
    main()

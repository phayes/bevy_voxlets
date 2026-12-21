"""Pair two release binaries on the same GPU. Time the CLI and the bake separately."""
import argparse
import csv
import hashlib
import re
import statistics
import subprocess
import time
from pathlib import Path

FIXTURES = {
    "linden": ("rami/TICO5.glb", "0.05,0.1,0.2,0.4"),
    "pine": ("rami/PISY5.glb", "0.05,0.1,0.2"),
    "branch": ("cards/branch.json", "0.025,0.05,0.1", "--bilinear"),
    "maple": ("cards/single.json", "0.0025,0.005,0.01,0.02", "--bilinear"),
    "pinefine": ("rami/PISY5.glb", "0.025,0.05,0.1,0.2"),
    "lindenwood": ("rami/TICO5.glb", "0.1,0.2,0.4", "--include-wood"),
    "pinewood": ("rami/PISY5.glb", "0.05,0.1,0.2", "--include-wood"),
}


def check_power(folder):
    script = Path(__file__).resolve().with_name("power.sh")
    subprocess.run(
        ["sh", "-ec", 'out="$1"; . "$2"; power_check', "sh", folder, script],
        check=True,
    )


def command_line(asset, args, folder):
    source, edges, *flags = FIXTURES[asset]
    return [args.assets / source, folder / (asset + ".voxlets"), "--edges", edges, "--gpu", *flags]


def measure_batch(args):
    folder = args.output / "batch"
    folder.mkdir()
    command = [args.candidate.resolve()]
    for i, asset in enumerate(args.cases):
        if i:
            command.append("--next")
        command.extend(command_line(asset, args, folder))
    times = []
    with (folder / "batch.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "wall_s"])
        for i in range(args.pairs + 1):
            check_power(args.output)
            start = time.perf_counter()
            result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
            elapsed = time.perf_counter() - start
            check_power(args.output)
            (folder / f"batch-{i}.log").write_text(result.stdout)
            if len(re.findall("^GPU ", result.stdout, re.M)) != 1:
                raise RuntimeError("expected one GPU initialization")
            for asset in args.cases:
                output = folder / (asset + ".voxlets")
                single = args.output / "candidate" / output.name
                if output.read_bytes() != single.read_bytes():
                    raise RuntimeError(f"different batched output for {asset}")
            writer.writerow([i, round(elapsed, 6)])
            file.flush()
            if i:
                times.append(elapsed)
    print("combined candidate median (s)", statistics.median(times))


def launch(binary, label, asset, args, iteration):
    folder = args.output / label
    folder.mkdir(exist_ok=True)
    command = [binary, *command_line(asset, args, folder)]
    target = folder / (asset + ".voxlets")
    check_power(args.output)
    start = time.perf_counter()
    run = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    elapsed = time.perf_counter() - start
    check_power(args.output)
    (folder / f"{asset}-{iteration}.log").write_text(run.stdout)

    def seconds(stage):
        return float(re.search(rf"^{stage} .* in ([0-9.]+)s$", run.stdout, re.M)[1])

    return dict(
        asset=asset, version=label, iteration=iteration,
        device=re.search("^GPU (.*)$", run.stdout, re.M)[1],
        wall_s=round(elapsed, 6), prepare_s=seconds("Prepared"), bake_s=seconds("Baked"),
        bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("assets/local"))
    parser.add_argument("--cases", nargs="+", choices=FIXTURES, default=list(FIXTURES)[:4])
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--batch", action="store_true",
                        help="also compare all candidate jobs sharing one device")
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("select each fixture only once")
    if args.pairs < 1:
        parser.error("at least one pair is required")
    args.output.mkdir(parents=True, exist_ok=False)
    variants = [("baseline", args.baseline.resolve()), ("candidate", args.candidate.resolve())]
    with (args.output / "runs.csv").open("w", newline="") as file:
        writer = device = None
        for asset in args.cases:
            rows = []
            hashes = {}
            for i in range(args.pairs + 1):
                for label, binary in variants[::-1] if i % 2 else variants:
                    row = launch(binary, label, asset, args, i)
                    if writer is None:
                        writer = csv.DictWriter(file, list(row))
                        writer.writeheader()
                        device = row["device"]
                    writer.writerow(row)
                    file.flush()
                    if row["device"] != device:
                        raise RuntimeError("device changed during comparison")
                    if hashes.setdefault(label, row["sha256"]) != row["sha256"]:
                        raise RuntimeError(f"{asset} output changed on repeat for {label}")
                    if i:  # Pair zero warms both paths and the file cache.
                        rows.append(row)
            for label, _ in variants:
                sample = [row for row in rows if row["version"] == label]
                medians = [statistics.median(r[k] for r in sample)
                           for k in ("wall_s", "prepare_s", "bake_s")]
                print(asset, label, "wall, prepare, bake (s)", *medians, flush=True)

    if args.batch:
        measure_batch(args)


if __name__ == "__main__":
    main()

"""Check that the libraries work without Bevy and that every shader uses the same Nibe."""
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
LIBRARIES = ["lodlets_core", "meshlets", "voxlets", "lodlets"]
# A small library that computes tangents. It doesn't use Bevy itself.
ALLOWED = {"bevy_mikktspace"}


def dependencies(library):
    command = ["cargo", "tree", "--locked", "--all-features", "--prefix", "none"]
    command += ["--package", library, "--edges", "normal,build", "--format", "{p}"]
    tree = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    return {line.split()[0] for line in tree.stdout.splitlines() if line.strip()}


def main():
    for library in LIBRARIES:
        names = dependencies(library)
        if library not in names:
            raise SystemExit(f"cargo tree doesn't list {library} itself")
        bevy = {name for name in names if name.startswith("bevy")} - ALLOWED
        if bevy:
            raise SystemExit(f"{library} depends on {', '.join(sorted(bevy))}")
        print(f"{library} needs no Bevy crate, out of {len(names)}")

    # Pecania's shaders are linked with ours, so both have to use the same revision of Nibe.
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    nibe = [p["source"] for p in lock["package"] if p["name"] == "nibe_gpu"]
    if len(nibe) != 1:
        raise SystemExit(f"Expected one revision of Nibe, found {nibe}")
    print("Nibe:", nibe[0])


if __name__ == "__main__":
    main()

"""Check that the libraries build alone, without Bevy, and that shaders share one Nibe."""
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
        print(f"{library} needs no Bevy crate, out of {len(names)}", flush=True)

        # Build it alone, so that it can't rely on features that other crates turn on.
        for features in ([], ["--no-default-features"]):
            command = ["cargo", "check", "--locked", "--package", library, *features]
            subprocess.run(command, cwd=ROOT, check=True)

    # Pecania's shaders are linked with ours, so both have to use the same version of these.
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    for name in ("nibe_gpu", "workgroup"):
        found = [f"{p['version']} {p['source']}" for p in lock["package"] if p["name"] == name]
        if len(found) != 1:
            raise SystemExit(f"Expected one version of {name}, found {found}")
        print(name, found[0])


if __name__ == "__main__":
    main()

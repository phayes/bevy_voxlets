"""Enforce the dependency boundaries of each API, including build scripts."""
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
IMPORT = {"gltf", "yaml_serde", "bevy_mikktspace"}
BANNED = {
    "lodlets_wesl": IMPORT | {"lodlets", "lodlets_wgpu", "wgpu", "rayon", "image"},
    "lodlets": {"lodlets_wesl", "lodlets_wgpu", "nibe_gpu"},
    "lodlets_wgpu": IMPORT,
    "bevy_lodlets": {"gltf", "yaml_serde"},
}


def check(library, features):
    args = ["--locked", "--package", library, *features]
    # The Rust toolkit's examples and tests must also build without a GPU stack.
    edges = "normal,build,dev" if library == "lodlets" else "normal,build"
    command = [
        "cargo", "tree", *args, "--target", "all", "--prefix", "none",
        "--edges", edges, "--format", "{p}",
    ]
    tree = subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)
    names = {line.split()[0] for line in tree.stdout.splitlines() if line.strip()}
    if library not in names:
        raise SystemExit(f"cargo tree does not list {library} itself")
    banned = BANNED[library].copy()
    if library != "bevy_lodlets":
        banned.update(n for n in names if n.startswith("bevy") and n != "bevy_mikktspace")
    if library == "lodlets":
        # Include subcrates such as wgpu-types, wesl-core and naga_oil.
        families = {"wgpu", "wesl", "naga", "workgroup"}
        banned.update(n for n in names if n.replace("_", "-").split("-", 1)[0] in families)
        if not features:
            banned.update(IMPORT | {"rayon"})
    if found := names & banned:
        raise SystemExit(f"{library} depends on {', '.join(sorted(found))}")
    print(f"{library} {features} passed ({len(names)} packages)", flush=True)
    subprocess.run(["cargo", "check", "--lib", *args], cwd=ROOT, check=True)


def main():
    for library in BANNED:
        check(library, [])
        manifest = ROOT / "crates" / library / "Cargo.toml"
        features = tomllib.loads(manifest.read_text(encoding="utf-8")).get("features", {})
        if features:
            check(library, ["--all-features"])

    # Pecania's shaders are linked with ours, so both have to use the same version of these.
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    for name in ("nibe_gpu", "workgroup"):
        found = [f"{p['version']} {p['source']}" for p in lock["package"] if p["name"] == name]
        if len(found) != 1:
            raise SystemExit(f"Expected one version of {name}, found {found}")
        print(name, found[0])


if __name__ == "__main__":
    main()

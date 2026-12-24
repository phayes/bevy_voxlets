"""Check the installation guide in an independent Bevy application."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def check(revision):
    section = (ROOT / "docs/implementation.md").read_text(encoding="utf-8").split(
        "## Add to a Bevy app\n", 1
    )[1].split("\n## ", 1)[0]
    deps = section.split("```toml\n", 1)[1].split("```", 1)[0]
    source = section.split("```rust\n", 1)[1].split("```", 1)[0]
    path = 'path = "../bevy_voxlets"'
    features = ', features = ["gpu-bake"]'
    if deps.count(path) != 1 or deps.count(features) != 1:
        raise ValueError("Update the installation check for the changed manifest snippet")
    location = f"path = {json.dumps(str(ROOT))}"
    if revision:
        location = f'git = "https://github.com/phayes/bevy_voxlets", rev = {json.dumps(revision)}'
    deps = deps.replace(path, location)
    header = """[package]
name = "lodlets_consumer"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

"""
    # No parent workspace, repository lockfile, test fixtures or dev-dependencies.
    with tempfile.TemporaryDirectory(prefix="lodlets-consumer-") as tmp:
        app = Path(tmp)
        (app / "src").mkdir()
        for gpu in (False, True):
            print("Checking", "gpu-bake" if gpu else "default plugin", flush=True)
            manifest = header + (deps if gpu else deps.replace(features, ""))
            extra = "\nconst _: usize = size_of::<bevy_lodlets::bake::GpuBaker>();\n" if gpu else ""
            (app / "Cargo.toml").write_text(manifest, encoding="utf-8")
            (app / "src/main.rs").write_text(source + extra, encoding="utf-8")
            subprocess.run(["cargo", "check"], cwd=app, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", help="Use a public Git commit or tag instead of this checkout")
    check(parser.parse_args().rev)

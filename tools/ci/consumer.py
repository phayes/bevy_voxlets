"""Build the four guides as standalone apps, including optional functions and shaders."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
GUIDES = {
    "shaders": ("choose",),
    "rust": (),
    "renderer": ("meshlets", "moving"),
    "implementation": (),
}


def snippets(page, language):
    heads = re.findall(rf"^[ \t]*```{language}[^\n]*", page, re.M)
    snippets = re.findall(rf"^```{language}\n(.*?)^```$", page, re.M | re.S)
    if len(heads) != len(snippets):
        raise ValueError(f"Use a bare {language} fence so CI can check every example")
    return snippets


def check(revision):
    with tempfile.TemporaryDirectory(prefix="lodlets-consumer-") as tmp:
        # Reuse build products but resolve each manifest outside the workspace.
        target = Path(os.environ.get("CARGO_TARGET_DIR", Path(tmp) / "target")).resolve()
        for guide, modules in GUIDES.items():
            print(f"Checking docs/{guide}.md", flush=True)
            app = Path(tmp) / guide
            (app / "src").mkdir(parents=True)
            (app / "shaders").mkdir()
            page = (ROOT / f"docs/{guide}.md").read_text(encoding="utf-8")
            manifests = snippets(page, "toml")
            sources = snippets(page, "rust")
            shaders = snippets(page, "wesl")
            if not sources or not manifests:
                raise ValueError(f"Missing or ignored snippets in {guide}")
            for name, source in zip(modules, shaders, strict=True):
                (app / f"shaders/{name}.wesl").write_text(source, encoding="utf-8")

            def location(match):
                if revision:
                    return f'git = "https://github.com/phayes/lodlets", rev = {json.dumps(revision)}'
                return f"path = {json.dumps(str(ROOT / 'crates' / match[1]))}"

            header = f"""[package]
name = "guide_{guide}"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

"""

            def build(deps, code, command="check"):
                manifest, count = re.subn(
                    r'path = "\.\./lodlets/crates/(\w+)"', location, deps
                )
                if count == 0:
                    raise ValueError(f"Missing local crate in {guide}")
                (app / "Cargo.toml").write_text(header + manifest, encoding="utf-8")
                (app / "src/main.rs").write_text(code, encoding="utf-8")
                subprocess.run(
                    ["cargo", command, "--target-dir", target], cwd=app, check=True,
                    stdout=subprocess.DEVNULL,
                )

            if len(manifests) > 1 or len(sources) > 1:
                build(manifests[0], sources[0])
            build(
                "\n".join(manifests),
                "\n".join(sources),
                "check" if guide == "implementation" else "run",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", help="Use a public Git commit or tag instead of this checkout")
    check(parser.parse_args().rev)

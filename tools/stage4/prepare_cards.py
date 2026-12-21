"""Extract three local cutout fixtures with Procgena's own mesher. Requires Pillow and zstandard."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from PIL import Image
import zstandard


def decode(src, out):
    data = src.read_bytes()
    fmt, _, w, h, _, _, _, levels, codec = struct.unpack_from("<9I", data, 12)
    assert fmt in (145, 146) and codec == 2 and levels >= 7
    for mip in (0, 3, 6):
        offset, length, size = struct.unpack_from("<3Q", data, 80 + 24 * mip)
        bc7 = zstandard.ZstdDecompressor().decompress(data[offset:offset + length], size)
        image = Image.frombytes("RGBA", (w >> mip, h >> mip), bc7, "bcn", 7)
        image.save(out / f"{src.stem}-{mip}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("procgena", type=Path)
    parser.add_argument("--out", type=Path, default=Path("assets/local/cards"))
    opts = parser.parse_args()
    tree = opts.procgena.resolve() / "tree"
    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        manifest = root / "Cargo.toml"
        manifest.write_text(f"""
[workspace]
[package]
name = "export_cards"
version = "0.1.0"
edition = "2024"
[[bin]]
name = "export_cards"
path = {json.dumps(str(Path(__file__).with_name("cards.rs").resolve()))}
[dependencies]
procgena_tree = {{path = {json.dumps(str(tree / 'crates/procgena_tree'))}}}
serde_json = "1"
""")
        subprocess.run(["cargo", "run", "--manifest-path", str(manifest)], cwd=out, check=True)
    for species in ("maple", "fir"):
        for channel in ("color", "normal"):
            decode(tree / f"assets/textures/leaves/{species}-{channel}-bc7.ktx2", out)


if __name__ == "__main__":
    main()

# Lit Bevy comparison

The recorded results used Bevy 0.20.1. This standalone experiment is separate from both the
CPU workspace and the earlier compute probe. Read the
[Stage 4 review](../../docs/stage4.md) for the results and limitations.
Run the commands below from the repository root.

## Inputs

Prepare the [two RAMI trees](../../docs/test-assets.md). This script reuses
completed Stage 0 observations and builds the missing levels. It takes
several GiB. The renderer verifies GLB and cell hashes, event counts per
axis and cell, and the grid spacing.

```sh
sh tools/stage4/bakes.sh
cargo run --locked --manifest-path tools/stage4/Cargo.toml -- --probe
```

Cards require a separate Procgena checkout with `tree/crates/procgena_tree`
and the BC7 textures under `tree/assets/textures/leaves`. This review used
Procgena `a3c5f445`. The generator compiles a temporary helper against that
checkout, writes the generated specimen meshes and decodes the authored
KTX2 mip levels locally. It needs Python 3, Pillow with BC7 support and
zstandard. NumPy and Pillow with WebP support are needed for the viewer.

```sh
python3 tools/stage4/prepare_cards.py /opt/procgena
cargo test --locked --release --workspace -- --include-ignored
cargo test --locked --manifest-path tools/stage4/Cargo.toml -- --include-ignored
```

The regular lab test checks Cholesky packing. The opt-in fixture test shoots
through a hole in a maple card from each side at every tested mip, then
poisons rejected RGB texels in all three specimens and compares both
packed fields byte for byte. Leave assets, bakes and the local gallery
outside source control.

## Interactive scene

```sh
cargo run --locked --manifest-path tools/stage4/Cargo.toml -- --specimen TICO5
cargo run --locked --manifest-path tools/stage4/Cargo.toml -- --specimen branch --suite directional
```

Use `TICO5`, `PISY5`, `single`, `cross` or `branch`. Select one, four or
nine copies with `--trees`. Use `--edge` in metres to select an existing
tree bake, or `--mip 0`, `3` or `6` to select a card source level. The
directional suite changes only the continuous and sampled fits. The pine
reference is expensive, particularly while fading or drawing nine copies.

| Key | Action |
| --- | --- |
| 1, 2, 3, 4 | Full geometry, continuous, sampled first hit, frozen occupancy |
| Arrow keys | Orbit the crown |
| W / S | Move toward or away from the crown, crossing the fade |
| A / D | Rotate the sun |
| Space | Hold to bend the canopy |
| P / T | Toggle the three depth poles or Bevy TAA |
| N | Cycle one visible SGGX normal, four integrated samples, fixed normal |
| L | Cycle matched lighting with shadows, native opaque PBR, matched lighting without shadows |

## Capture and review

The full experiment needs a GPU. Headless here means a Bevy camera
rendering into a texture. It still executes the render schedule. The
comparison uses one camera, MSAA off, HDR, one directional cascade and a
192 × 192 viewport. The raw matrix and follow-ups together use about 23 GiB.
Choose a fresh output folder to retain other measurements.

```sh
lab=tools/stage4/Cargo.toml
out=bakes/stage4
cargo run --locked --manifest-path "$lab" -- --suite matrix --out "$out/runs" --runs 31
cargo run --locked --manifest-path "$lab" -- --suite followups --out "$out/runs" --runs 21
python3 tools/stage4/review.py "$out/runs" --out "$out/results"
python3 tools/stage4/gallery.py "$out/runs" "$out/results" "$out/index.html"
```

Open `bakes/stage4/index.html` in a browser. The locally retained
`stage-4-captures.tar.zst` can restore the original `runs/` directory
with `zstd -dc bakes/stage4/stage-4-captures.tar.zst | tar -xf - -C bakes/stage4`
in a checkout containing that ignored archive. For a quick check on one
specimen, use `--suite check --specimen TICO5 --out bakes/smoke/TICO5`.
The CSV tool expects a folder containing one subdirectory per case.
The gallery requires both complete suites.

## File format and checks

Every case has `meta.json` with device, grid, allocation sizes, input bake
and upload measurements. `frames.json` records exact settings, and
`timings.json` retains all individual samples. In each frame name, suffixes
0–3 mean geometry, continuous, first hit and frozen. The camera prefix
contains twelve little-endian float32 values per pixel in row-major order.

| Channels | Values |
| --- | --- |
| 0–3 | Linear HDR RGB after optional TAA and raw current foliage mass |
| 4–7 | Diagnostic distance, UV velocity and reconstructed distance from Bevy’s copied depth |
| 8–11 | Actual prepass UV velocity, lighting pass ID and deferred flags |

The suffix is one float32×4 per shadow texel, with reverse depth in X.
The auxiliary values come from an RGBA16F attachment. Expect quantization
in distance and velocity. The post-lighting integral reports a conditional
mean position for measurement only. It leaves opaque depth and velocity
unchanged. A fractional contribution and the opaque surface behind it can
coexist.

`review.py` checks route, copied depth, pole clipping, complementary
selection, normal independence, empty-pixel colour, the sampling phase
after motion and a CPU reprojection check. It reports residuals and the
location and sign of the worst patch. Run Python without optimization so
the assertions execute.

`gpu.rs` uses public Core3d ordering and raw wgpu pipelines. The view uniform
prefixes, G-buffer layout, material flags and depth copies follow this
Bevy revision. Check those interfaces and rerun the assertions when
upgrading. `scene.wgsl` contains an independent WGSL implementation of
the visible-normal sampler for portability. It uses the same transformed
cosine distribution as `nibe_gpu::light::sggx`. No Nibe checkout is needed.

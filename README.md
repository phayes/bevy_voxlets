# bevy_voxlets

A standalone Bevy 0.20.1 plugin for distant foliage. Bake one sparse
voxel asset for a tree, then reuse it across moving instances. The
renderer samples opaque hits into Bevy's deferred prepass and shadow
maps. The CPU and WESL GPU bakers both support explicit leaves, needles
and alpha-masked cards.

**Status** · The first implementation runs on Metal. See the
[implementation guide and measurements](docs/implementation.md) for
limitations, timing results and reproduction commands. The render path
targets desktop deferred cameras with TAA. It has no meshlet dependency.

## Run the examples

Start with [`tree`](examples/tree/main.rs). It uses the production plugin
to switch between full geometry and voxels while keeping the trunk and
branches visible. On a fresh checkout, [bake the trees](#bake-the-trees)
first. The [GPU check](#gpu-check) works without external assets.

### Interactive tree viewer

Run from the repository root. The default is the RAMI linden.

```sh
cargo run --release --locked --example tree
```

Zoom out with **S** and back in with **W**. Use **1** for the source
geometry, **2** for voxels and **3** for automatic LOD. The coloured bar
shows the fraction of camera samples assigned to voxels.

| Controls | Action |
| --- | --- |
| Left drag or arrows · right drag | Orbit · pan |
| Wheel or W/S | Zoom |
| A/D · Q/E | Rotate the sun · change sun elevation |
| Space · B · G | Toggle wind · wood · ground |
| [ and ] · F | Adjust the transition size · toggle the fade |
| − and + · L | Change the projected voxel size limit · toggle blending between voxel levels |
| R · H · Esc | Reset · hide controls · exit |

```sh
cargo run --release --locked --example tree -- --midpoint --wind
cargo run --release --locked --example tree -- --specimen PISY5
cargo run --release --locked --example tree -- --specimen single --wind
cargo run --release --locked --example tree -- --midpoint --capture linden.png
```

The viewer fades at **one physical pixel per finest baked voxel**.
Use `--midpoint` to start at the crossover, `--voxel-switch 1.5` to
try a closer handoff or `--switch 240` to specify a projected diameter.
Use `--fade 0` for a hard switch with hysteresis.

The pine has 125 million needle triangles. Expect slow frames in mesh
and fade views. Use `--mode voxels` to inspect it from a distance.
The card fixtures `single`, `cross` and `branch` require the corresponding
[card bakes](docs/implementation.md#try-it). See the
[viewer guide](docs/implementation.md#interactive-viewer) for matching
captures, GPU timing and the transition settings.

### Compare the handoff

Run the same camera path with full geometry, a hard switch and a fade.
This headless replay writes PNG frames and CSV measurements into the
directory you supply.

```sh
cargo run --release --locked --example tree -- --specimen TICO5 \
  --review bakes/quality/voxel-linden --motion --frames 16
```

See the [visual quality report](docs/visual-quality.md) for the zoom
reversal, shadow gaps, smaller crowns and filtered cards. It includes
commands to build the offline comparison gallery. The fade softens
the largest brightness jumps. Shadow accuracy and moving brightness
still need work.

### Walk through the mixed forest

Use [`forest`](examples/forest/main.rs) to see mesh-to-voxel fades over
rolling terrain, with nearby rocks, understory and two shadow cascades.
Prepare the [RAMI assets](docs/test-assets.md) first. The bake step is
only needed once. The replay scripts check power on macOS.

```sh
cargo build --release --locked -p voxlets_cli
sh tools/quality/forest.sh bake
cargo run --release --locked --example forest -- --method depth
```

**Space** pauses the walk. **Left/Right** scrub the path. **D** toggles
camera depth clipping. Look for a change in cost while the hill hides the
valley. The two views should look the same. Only the lindens cross the
mesh threshold. The distant pine needles stay in voxels.

See the [forest results](docs/forest.md) for matched GPU replays, cluster
selection variants and the optional `--check-queries` device check.

### Voxel stands with `grove`

[`grove`](examples/grove/main.rs) shows animated voxel crowns with
directional shadows. The [Stage 4 comparison](#stage-4-comparison)
is still useful for comparing earlier reconstruction methods.

#### Linden and pine side by side

Compare the broad leaves of the linden (`TICO5`) with the needles of the
Scots pine (`PISY5`). This close view magnifies the voxels for inspection.

```sh
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets bakes/production/pine.voxlets \
  --count 2 --pixels 640 --spacing 0.8
```

#### Single linden

```sh
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets --count 1 --pixels 640
```

#### 64-tree stand

The defaults place 64 crowns at a nominal size of 108 pixels each.
Use `--pixels 43` for smaller crowns or `--spacing 0.42` for more overlap.
Append `--pairs 300` to run the
[headless GPU benchmark](docs/implementation.md#release-gpu-replay).

```sh
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets bakes/production/pine.voxlets
```

#### Maple cards

After [baking the Procgena maple card](docs/implementation.md#try-it),
view the same alpha-masked branch at three angles.

```sh
cargo run --release --locked --example grove -- \
  bakes/production/maple.voxlets --count 3 --pixels 546 --spacing 0.9
```

### Compare the rendering experiments

The [measurements and tradeoffs](docs/performance-experiments.md) cover
both the tree viewer and the 64-crown stand. `trace` is the default.
Use `--method depth` for opaque depth clipping, `tiles` for GPU tile
culling plus clipping, or `splat` for per-cell rasterization.

```sh
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets bakes/production/pine.voxlets --occluded --method depth
cargo run --release --locked --example tree -- --method splat --midpoint --wind
```

For error-based LOD, bake a matching `.clusters` companion. Each
8³ region chooses between its original cells and a coarser source-ray
bake. `--cluster-error 0` holds every region at its original resolution.
Compare `--method clusters` (one choice per step), `--method cached`
(one per region visited by a ray) and `--method table` (precomputed
for each instance and view). All three read the same companion bake.

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/rami/TICO5.glb \
  bakes/methods/linden.voxlets --edges 0.1,0.2,0.4 --gpu --clusters
cargo run --release --locked --example tree -- --bake bakes/methods/linden.voxlets \
  --method clusters --cluster-error 0.05 --midpoint --wind
```

### GPU check

[`check`](examples/check/main.rs) tests the renderer on a native GPU
without opening a window or loading external assets.

```sh
cargo run --release --locked --example check
```

### Bake the trees

Prepare the [RAMI models](docs/test-assets.md#rebuild-the-pair) once,
then bake the files used by `grove`. Omit `--gpu` for the CPU baker or
add `--compare` to check the WESL GPU bake against CPU results.

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/rami/TICO5.glb \
  bakes/production/linden.voxlets --gpu --edges 0.1,0.2,0.4
cargo run --release --locked -p voxlets_cli -- assets/local/rami/PISY5.glb \
  bakes/production/pine.voxlets --gpu --edges 0.05,0.1,0.2
```

By default the RAMI example keeps wood as geometry. To switch the entire
tree together, use the [whole-tree recipe](tools/bake/whole-tree.yaml)
and match it to the near subtree in the viewer.

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/rami/TICO5.glb \
  bakes/production/linden-whole.voxlets --gpu --config tools/bake/whole-tree.yaml
cargo run --release --locked --example tree -- --whole-tree \
  --bake bakes/production/linden-whole.voxlets --midpoint
```

The [baker API](docs/implementation.md#tagged-bake-options) accepts
project-defined tags, defaults and partial overrides for both backends.

## Roadmap

The [Stage 5 decisions](docs/stage5.md) select sampled camera and shadow
hits. The earlier comparisons and full-detail reference remain runnable.

- [Roadmap and experiment reviews](docs/roadmap.md)
- [Research notes and prior art](docs/ideas.md)
- [Voxel bake, coverage, storage and transition results](docs/experiments.md)
- [Stage 4 results and remaining options](docs/stage4.md)
- [Stage 5 production decisions and targets](docs/stage5.md)
- [Local LOD, GPU occlusion and splatting](docs/performance-experiments.md)
- [Lit Bevy lab, card fixtures and local viewer](tools/stage4/README.md)
- [Unlit Bevy GPU measurements](docs/gpu.md)
- [Interactive coverage example](docs/coverage.html) (open locally in a browser)

## Run the Stage 0 reference

```sh
cargo test --locked --workspace
cargo run --release --locked -p voxlets_reference -- analytic
```

The CPU renderer checks six scenes with known coverage. It writes images
and a quantitative report under `bakes/reference/analytic/`. The analytic
cases need no downloads. See the [reference results and commands](docs/reference.md)
for the rotating branch, [local tree models](docs/test-assets.md) and
sampling checks.

## Compare the voxel reconstructions

After [preparing the local models](docs/test-assets.md), run

```sh
sh tools/reference/captures.sh
sh tools/reference/bakes.sh
sh tools/reference/experiments.sh
python3 tools/reference/review.py
```

Open `bakes/experiments/index.html` to compare the same canopy in geometry
and voxels, examine errors under a common memory budget, and replay motion
and LOD transitions. The local captures use several GiB.

For the optional headless Bevy experiment, run

```sh
sh tools/bevy_lab/probes.sh
python3 tools/reference/review.py --gpu bakes/gpu
```

The lab plugin runs a compute visibility pass and compares its result with
CPU replay. The [lit scene](docs/stage4.md) adds deferred camera hits,
continuous compositing, SGGX, shadows, temporal replay and Procgena cards.

## Stage 4 comparison

Use this earlier experiment to compare full geometry and voxel methods
interactively. It uses separate [lab bakes](tools/stage4/README.md#inputs)
that take several GiB. With the RAMI models available, run

```sh
sh tools/stage4/bakes.sh
cargo run --locked --manifest-path tools/stage4/Cargo.toml -- --specimen TICO5
```

Use the arrow keys to orbit and W/S to move through the fade. Keys 1–4
select geometry, continuous integration, sampled hits and frozen occupancy.
See the [lab controls](tools/stage4/README.md#interactive-scene) for more.

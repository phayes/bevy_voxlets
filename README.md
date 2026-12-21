# bevy_voxlets

An experimental, standalone [Bevy](https://bevy.org/) plugin project for
volumetric level of detail (LOD) in foliage.

A tree can lose much of its silhouette when mesh simplification removes
individual leaves and needles. The goal is to preserve how much sky shows
through the crown and how the foliage responds to light as the camera moves
away.

## Roadmap

We compare continuous volume integration, stochastic first hits and
fixed binary occupancy against the same full-detail trees. Each experiment
gets a review before we choose a production implementation.

- [Roadmap and experiment reviews](docs/roadmap.md)
- [Research notes and prior art](docs/ideas.md)
- [Voxel bake, coverage, storage and transition results](docs/experiments.md)
- [Stage 4 results and remaining options](docs/stage4.md)
- [Stage 5 production decisions and targets](docs/stage5.md)
- [Lit Bevy lab, card fixtures and local viewer](tools/stage4/README.md)
- [Unlit Bevy GPU measurements](docs/gpu.md)
- [Interactive coverage example](docs/coverage.html) (open locally in a browser)

## Run the Stage 0 reference

```sh
cargo test --locked --workspace
cargo run --release --locked -- analytic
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

## Run the lit scene

With the RAMI assets available, start the interactive comparison with

```sh
sh tools/stage4/bakes.sh
cargo run --locked --manifest-path tools/stage4/Cargo.toml -- --specimen TICO5
```

Keys 1–4 select geometry, continuous integration, sampled hits and frozen
occupancy. See the [lab instructions](tools/stage4/README.md) for the full
controls, optional inputs and headless replay. The [Stage 5 decisions](docs/stage5.md)
set the implementation direction and validation targets.

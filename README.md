# bevy_voxlets

An experimental, standalone [Bevy](https://bevy.org/) plugin project for
volumetric level of detail (LOD) in foliage.

A tree can lose much of its silhouette when mesh simplification removes
individual leaves and needles. The goal is to preserve how much sky shows
through the crown and how the foliage responds to light as the camera moves
away.

## Roadmap

We will compare continuous volume integration, stochastic first hits and
fixed binary occupancy against the same full-detail trees. Each experiment
gets a review before we choose a production implementation.

- [Roadmap and experiment reviews](docs/roadmap.md)
- [Research notes and prior art](docs/ideas.md)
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

## First voxel experiment

Render a tree at full detail and compare it with a voxel approximation from
several angles and distances. Measure the difference in canopy coverage,
then change the light direction to see which details matter for shading.

The starting idea is to bake opacity and colour from the original geometry
and capture the distribution of leaf and needle normals in each voxel.
The representation, storage format, and integration with Bevy's renderer
are open questions.

This project is in the research stage. There is no runnable plugin yet.

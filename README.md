# Voxlets for Bevy

`bevy_voxlets` is a general-purpose level of detail (LOD) plugin for Bevy.
It turns ordinary meshes into **voxlets**, 3D models made of voxels.
The plugin switches to voxlets at a distance so Bevy has fewer triangles to draw.
At longer range, the [far LOD](docs/proxy-meshes.md) groups resident voxlets
into a textured mesh on the GPU. The Wooded Ridge viewer enables this path.

It excels at foliage. Up close, you can see the individually modelled
leaves on a tree. Distant trees still look natural without Bevy having
to draw every leaf.

![A trail through trees and rocks overlooking a forested valley in Wooded Ridge](docs/ridge.webp)

*At full detail, Wooded Ridge’s 4,219 trees, undergrowth, rocks and terrain
add up to **63.2 billion triangles**. This view uses voxlets for the entire
landscape. [Tree models adapted from the JRC's RAMI data.](docs/test-assets.md#source-and-reuse)*

## Voxlets or meshlets?

**Voxlets** work well when the gaps matter as much as the shape. Think
of a wire fence or a tree canopy. Long after individual leaves disappear
from view, you can still see patches of sky between the branches.

**Meshlets** let Bevy draw a model in small groups of triangles. They're
a good choice for solid objects like a carved statue or a stone arch,
where you want to keep a crisp outline.

## Getting started

[Add Voxlets to your Bevy 0.20.1 project](docs/implementation.md#add-to-a-bevy-app)
or try the demos below. For both demos, [download and convert the example
trees](docs/test-assets.md#rebuild-the-pair) once, then run the commands
from the project root.

### Wooded Ridge

```sh
cargo run --release --locked --features gpu-bake --example wooded_ridge
```

Follow the trail through the forest. To recreate the screenshot, press
**O** for the overlook, **V** for voxlets everywhere and **H** to hide
the controls. Press **F** to orbit the entire ridge, **L** for the low
angle or **T** for a view straight down. Use the wheel to zoom.

The [far LOD viewer](docs/wooded-ridge.md) bakes projection-painted Surface
Nets directly from each group's coarsest voxlets. It uses a sibling Pecania
checkout. Try the 2 m grid with 2×2 charts and all seven projections.

```sh
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --far --pitch 2 --chart-side 2
```

Press **1** for individual trees, **2** for automatic handoff or **3** for
the far mesh. These keys apply in the far orbit. Append `--schedule progressive`
to publish a three-view preview before refinement, or `--schedule sliced` for
one projection per submission. See the [timings and tradeoffs](docs/wooded-ridge.md#faster-projection-baking).

### Interactive tree viewer

[Prepare the foliage for the viewer](docs/implementation.md#bake-the-trees),
then start with a single linden.

```sh
cargo run --release --locked --example tree -- --midpoint
```

Zoom out with **S** and back in with **W**. Press **1** for the original
leaves, **2** for voxlets or **3** to switch automatically.

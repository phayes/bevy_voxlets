<p align="center">
  <img src="assets/logo/logo.png" width="373" alt="Three smiling tree creatures with triangle-mesh trunks and voxel crowns">
</p>
<p align="center">
  <img src="assets/logo/wordmarks/leafy.png" width="293" alt="LODlets">
</p>

LODlets is a hybrid level of detail (LOD) system that combines the best of both meshlets and voxlets.  

 - Close up, all geometry is rendered using full meshes 
 - At middle distances, it splits:
    - solid objects are rendered using meshlets
    - sparse objects are rendered using voxlets (hierarchical voxels trees)
 - At very far distances, voxlets are baked back into meshlets at runtime.

This project is both a [WESL](https://wesl-lang.dev/) and rust toolkit for building your own LOD system using meshlets, voxlets, or the hybrid lodlet system. It also ships with a ready-to-use `bevy_lodlets` crate for using LODlets in [Bevy](https://bevy.org/).

 --- snip: old readme ----

`bevy_lodlets` is a volumetric level of detail (LOD) plugin for **Bevy**.
It currently needs [forks of Bevy and wgpu](docs/implementation.md#add-to-a-bevy-app),
based on Bevy's development version after 0.20.
Bake a mesh once, then share the result across many instances. Nearby objects
use the original mesh. At a distance, the plugin can fade each one into
a sparse voxel field that writes depth, material, normals and motion vectors.

An opaque rock and an alpha-masked leaf use the same handoff. Voxlets
are particularly useful for foliage because gaps between branches and
light passing through a canopy still matter after the leaves become subpixel.

**Pre-alpha.** The current target is a single desktop deferred camera,
MSAA off and directional shadows. TAA helps smooth stochastic coverage.
See the [alpha checklist and API migration](docs/early-alpha.md) for
tested configurations, material limits and the separate far mesh viewer.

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

**One model can use both.** Tag its parts, and the trunk of a tree stays
meshlets while its leaves turn into voxlets. Far away, the voxlets of many
trees can become a single mesh. See [combined models](docs/models.md).

## Getting started

### Try a combined model

```sh
cargo run --release --features models --example model
```

This makes a small bush and a rock, bakes them and draws them. Zoom out with **S**
and press **C** to see where meshlets change to voxlets. Add `-- --grow` for a tree
made by a compute shader, whose triangles never leave the GPU. To use your own models, [bake a
tagged glTF file](docs/models.md#bake-a-tagged-model) or
[geometry already on the GPU](docs/models.md#bake-a-model-already-on-the-gpu).

### Try a rock and a leafy sprig

From a fresh checkout, run the [handoff example](examples/handoff.rs).
It generates the [two meshes and their bakes](examples/common/objects.rs)
in memory. No model downloads, private dependencies or prior bakes are needed.

```sh
cargo run --locked --features bake --example handoff
```

Press **S** to zoom out and **W** to zoom in. Compare **1** for the original
meshes, **2** for voxlets and **3** for an automatic fade. The demo enlarges
the transition so you can inspect coverage and shadows.

[Add the plugin to an app](docs/implementation.md#add-to-a-bevy-app) or
[bake your own meshes](docs/implementation.md#bake-from-application-data).
The larger scenes below use [two downloaded trees](docs/test-assets.md#rebuild-the-pair).

### Wooded Ridge

```sh
cargo run --release --locked --features gpu-bake --example wooded_ridge
```

Follow the trail through the forest. To recreate the screenshot, press
**O** for the overlook, **V** for voxlets everywhere and **H** to hide
the controls. Press **F** to orbit the entire ridge, **L** for the low
angle or **T** for a view straight down. Use the wheel to zoom.

### Far mesh preview

The separate [far LOD viewer](docs/wooded-ridge.md) bakes projection-painted Surface
Nets directly from each group's coarsest voxlets. Try the 2 m grid with 2×2 charts
and all seven projections.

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

## License

You may use the code in this repository under either the [MIT License](LICENSE-MIT)
or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

Third-party assets retain their own terms. See the [test asset credits and reuse terms](docs/test-assets.md#source-and-reuse).

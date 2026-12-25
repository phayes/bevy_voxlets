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

**LODlets is pre-alpha.** It needs [forks of Bevy and wgpu](docs/implementation.md#add-to-a-bevy-app),
and its API and file formats still change. See [what works so far](docs/early-alpha.md).

![A trail through trees and rocks overlooking a forested valley in Wooded Ridge](docs/ridge.webp)

*At full detail, Wooded Ridge’s 4,219 trees, undergrowth, rocks and terrain
add up to **63.2 billion triangles**. This view uses voxlets for the entire
landscape. [Tree models adapted from the JRC's RAMI data.](docs/test-assets.md#source-and-reuse)*

## Voxlets or meshlets?

**Voxlets** work well when the gaps matter as much as the shape. Think
of a wire fence or a tree canopy. Long after individual leaves disappear
from view, you can still see patches of sky between the branches.

**Meshlets** are small groups of triangles that get simpler with distance.
They're a good choice for solid objects like a carved statue or a stone arch,
where you want to keep a crisp outline.

**One model can use both.** Tag its parts, and the trunk of a tree stays
meshlets while its leaves turn into voxlets. Far away, the voxlets of many
trees can become a single mesh. See [combined models](docs/models.md).

## Getting started

### Try a small model

```sh
cargo run --release --example model
```

This makes a small bush and a rock, bakes them and draws them. Zoom out with **S**
and press **C** to see where meshlets change to voxlets. Add `-- --grow` for a tree
made by a compute shader, whose triangles never leave the GPU. To use your own models, [bake a
tagged glTF file](docs/models.md#bake-a-tagged-model) or
[geometry already on the GPU](docs/models.md#bake-a-model-already-on-the-gpu).

### Wooded Ridge

First [download the two trees](docs/test-assets.md#rebuild-the-pair). Then walk through a small wood,
or fill the whole valley with more than 4,000 trees:

```sh
cargo run --release --locked --example ridge
cargo run --release --locked --example ridge -- --wooded --view overlook
```

The first start bakes the models. **Space** stops the walk, and **WASD** and the mouse let you fly.
**O** jumps to the overlook, **F** to a view from far away and **R** back to the trail. **C** shows
meshlets in orange, voxlets in blue and far meshes in pink.

### Use it in your own project

- **With Bevy:** [add the plugin to your app](docs/implementation.md#add-to-a-bevy-app), then
  [bake and draw your models](docs/models.md).
- **With your own renderer:** [build it with the libraries](docs/renderer.md) `meshlets`, `voxlets`
  or `lodlets`. They only need [wgpu](https://wgpu.rs).

## License

You may use the code in this repository under either the [MIT License](LICENSE-MIT)
or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

Third-party assets retain their own terms. See the [test asset credits and reuse terms](docs/test-assets.md#source-and-reuse).

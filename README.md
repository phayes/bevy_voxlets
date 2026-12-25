<p align="center">
  <img src="assets/logo/logo.png" width="373" alt="Three smiling tree creatures with triangle-mesh trunks and voxel crowns">
</p>
<p align="center">
  <img src="assets/logo/wordmarks/leafy.png" width="293" alt="LODlets">
</p>

LODlets is a hybrid level of detail (LOD) system. As a model gets smaller on screen,
LODlets draws it with less detail. That way you can see individual leaves up close
and still see gaps in the canopy across a valley.

- Up close, LODlets draws the full mesh (all the triangles in the model).
- At middle distances, you can choose how LODlets draws each part of a model.
  - Solid parts like a tree trunk use **meshlets**, small groups of triangles that
    LODlets can simplify independently.
  - Sparse parts like leaves use **voxlets**, a hierarchy of voxels at different
    sizes. A voxel is like a pixel in 3D.
- Far away, LODlets can turn the voxlets of many models back into meshlets at
  runtime, drawing a whole group as one **far mesh**.

LODlets has four levels of APIs:

1. A [WESL](https://wesl-lang.dev/) shader toolkit for building your own LOD system with meshlets, voxlets and lodlets.
2. A general purpose Rust toolkit for building meshlets, voxlets and lodlets. 
3. A more specialized wgpu crate specialized to wgpu.
4. `bevy_lodlets`, a ready-to-use plugin for [Bevy](https://bevy.org/).

**LODlets is pre-alpha.** It needs a [fork of wgpu](docs/renderer.md#add-it-to-your-app), and the
plugin also needs a [fork of Bevy](docs/implementation.md#add-to-a-bevy-app).
The API and file formats can change. See [what works so far](docs/early-alpha.md).

![A trail through trees and rocks overlooking a forested valley in Wooded Ridge](docs/ridge.webp)

*An earlier renderer drew this view of Wooded Ridge using voxels everywhere.
[Tree models adapted from the JRC's RAMI data.](docs/test-assets.md#source-and-reuse)*

## Try it

Run this from the repository root. The example makes its own bush and rock.

```sh
cargo run --release --example model
```

Press **C** to colour the meshlets orange and the voxels blue. Hold **S** to
zoom out. Watch the leaves turn blue while the rock stays orange. Hold **W**
to zoom back in.

### Wooded Ridge

First [download and convert the two tree models](docs/test-assets.md#rebuild-the-pair).
On the first run, Ridge prepares the models for drawing and saves them for later.
This step, called baking, takes under a minute on an M1 Max.

The first command starts you on the trail. The second starts you at the overlook
with more than 4,000 trees across the valley.

```sh
cargo run --release --locked --example ridge
cargo run --release --locked --example ridge -- --wooded --view overlook
```

Press **Space** to pause the walk. Use **WASD** to fly and drag with the left
mouse button to look around. Press **F** for a distant view and **C** to see
far meshes in pink. Press **R** to return to the trail.

## Use your own models

- **Bevy** — [Add the plugin and set up a deferred camera](docs/implementation.md#add-to-a-bevy-app).
  Then [tag and bake a glTF model](docs/models.md#bake-a-tagged-model) or
  [bake triangles already on the GPU](docs/models.md#bake-a-model-already-on-the-gpu).
- **wgpu** — [Build your own renderer](docs/renderer.md#choose-a-library) with
  `meshlets`, `voxlets` or the combined `lodlets` library.

## License

You may use the code in this repository under either the [MIT License](LICENSE-MIT)
or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

Third-party assets retain their own terms. See the [test asset credits and reuse terms](docs/test-assets.md#source-and-reuse).

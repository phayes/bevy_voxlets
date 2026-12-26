<p align="center">
  <img src="assets/logo/logo.png" width="373" alt="Three smiling tree creatures with triangle-mesh trunks and voxel crowns">
</p>
<p align="center">
  <img src="assets/logo/wordmarks/leafy.png" width="293" alt="LODlets">
</p>

LODlets draws detailed models at a range of distances. Close to a tree you see
triangles. Farther away, sparse parts such as leaves turn into voxels while the
trunk keeps its triangles. In the distance one mesh can stand in for a grove.

## Choose an API

| What do you want to control? | Start here | Try it |
| --- | --- | --- |
| Your own shaders, buffers, selection and draw calls | [WESL package `lodlets`](docs/shaders.md) | `cargo run -p lodlets_wesl --example custom_pipeline -- tree.png` |
| Model planning, CPU baking, `.lodlets` files and LOD decisions without a device | [Rust crate `lodlets`](docs/rust.md) | `cargo run -p lodlets --example plan` |
| GPU baking, streaming and rendering in your own frame | [`lodlets_wgpu`](docs/renderer.md) | `cargo run -p lodlets_wgpu --example lodlets_renderer -- forest.png` |
| Assets, cameras and materials in a [Bevy](https://bevy.org/) app | [`bevy_lodlets`](docs/implementation.md) | `cargo run -p bevy_lodlets --example model` |

The shader and Rust toolkits work independently. The wgpu renderer uses both
and the plugin integrates that renderer with Bevy. All three model policies
use the same `.lodlets` file, whether they draw triangles, voxels or both.

**LODlets is pre-alpha.** The GPU APIs require a [fork of wgpu](docs/renderer.md#add-it-to-your-app),
and the plugin requires a [fork of Bevy](docs/implementation.md#add-to-a-bevy-app).
The API and format can change. See [what works so far](docs/early-alpha.md).

![A trail through trees and rocks overlooking a forested valley in Wooded Ridge](docs/ridge.webp)

*An earlier renderer drew this view of Wooded Ridge using voxels everywhere.
[Tree models adapted from the JRC's RAMI data.](docs/test-assets.md#source-and-reuse)*

## Try it

Run this from the repository root. The example makes its own bush and rock.

```sh
cargo run --release -p bevy_lodlets --example model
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
cargo run --release --locked -p bevy_lodlets --example ridge
cargo run --release --locked -p bevy_lodlets --example ridge -- --wooded --view overlook
```

Press **Space** to pause the walk. Use **WASD** to fly and drag with the left
mouse button to look around. Press **F** for a distant view and **C** to see
far meshes in pink. Press **R** to return to the trail.

## Use your own models

[Tag and bake a glTF model](docs/models.md#bake-a-tagged-model) or
[bake triangles already on the GPU](docs/models.md#bake-a-model-already-on-the-gpu).
Then use the same model in [Bevy](docs/implementation.md#add-to-a-bevy-app)
or [your wgpu renderer](docs/renderer.md#load-a-model).

## License

You may use the code in this repository under either the [MIT License](LICENSE-MIT)
or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

Third-party assets retain their own terms. See the [test asset credits and reuse terms](docs/test-assets.md#source-and-reuse).

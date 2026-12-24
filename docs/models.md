# Combined models

A combined model draws triangles near the camera and voxels further away, from one asset.
You choose how each part behaves with a tag. The trunk of a tree can stay triangles at
every distance while its leaves turn into voxels.

```text
          near            middle          far               further
leaves    triangles   →   voxels      →   far mesh      →   simpler, then gone
trunk     triangles   →   simpler     →   simpler still →   gone
```

Triangles are drawn as *meshlets*, small groups that are left out or simplified separately.
The far mesh is optional. It draws the voxels of many models, such as the trees in one part
of a forest, as a single mesh.

There are two ways to make a combined model. Both use the same settings and give the same
result.

| | Input | Result |
| --- | --- | --- |
| [Bake a tagged model](#bake-a-tagged-model) | A glTF file | A `.voxmodel` file, loaded like any other asset |
| [Bake a model already on the GPU](#bake-a-model-already-on-the-gpu) | Triangles in GPU buffers | Buffers ready to draw. No files, and no triangles on the CPU. |

## Try it

The example makes its own models, so there is nothing to download.

```sh
cargo run --release --features models --example model
cargo run --release --features models --example model -- --grow
```

The first bakes a small bush and a rock from a glTF file made in memory. The second grows a
tree with a compute shader, then bakes and draws it without copying it to the CPU.

Press **S** to zoom out and **W** to zoom in. Press **C** to show meshlets in orange, voxels
in blue and far meshes in pink. For parts that have both, **1** always shows triangles, **2**
always shows voxels, and **3** goes back to choosing by distance.

To see a far mesh, draw many copies:

```sh
cargo run --release --features models --example model -- --grow --copies 16 --far 0.3
```

## Bake a tagged model

### 1. Tag the parts

Give each part of the model a tag in one of these ways. The first one found wins.

1. A custom property named `bake_tag`, on the node, then the primitive (the triangles of a
   mesh that share a material), then the mesh, then the material. In Blender,
   add it under **Custom Properties** and turn on **Include › Custom Properties** when exporting
   glTF.
2. A name. A node, mesh or material with the same name as a tag in your settings gets that
   tag, so a model with materials named `Wood` and `Foliage` often needs no changes.

Anything without a tag uses the settings under `defaults`.

### 2. Write the settings

Put them beside the model. `pine.glb` uses `pine.bake.yaml`. If that doesn't exist, it uses
`bake.yaml` in the same folder, which every model there can share.

```yaml
voxlets:
  edges: [0.05, 0.10, 0.20]    # voxel sizes, in the model's units
tags:
  Wood:    { use: meshlets }
  Foliage: { use: both }
```

`use` is the setting that matters most:

| `use` | Near the camera | Further away | Good for |
| --- | --- | --- | --- |
| `meshlets` (default) | Triangles | Simpler triangles, then nothing | Trunks, rocks and other solid things |
| `both` | Triangles | Voxels | Leaves, grass, fences and anything with gaps |
| `voxlets` | Voxels | Voxels | Things that are never seen up close |

**Bare trees need `both` on their branches.** Leaves normally hide thin branches as those
simplify and fade out. Without leaves, distant twigs would visibly disappear.

The other settings have defaults that suit most models:

| Setting for a tag | What it does | Default |
| --- | --- | --- |
| `switch` | How wide the finest voxel looks, in pixels, halfway through the change to voxels. Larger numbers change sooner. | `1` |
| `keep_area` | The share of its surface that a part must keep as its triangles get simpler, from 0 to 1. | `0.8` for `both`, otherwise `0` |
| `fade_out` | How small something drawn only as triangles can look, in pixels, before it fades out. `0` never fades. | `1` |
| `split` | The most mesh placements in one part, such as twigs on a tree. Larger parts are divided by position, and the pieces change separately. | not divided |
| `fit` | `scalar`, or `directional` for flat cards that look different from each side. | `scalar` |
| `normal_weight`, `uv_weight` | How strongly to protect shading and textures while simplifying. | `0.5`, `1` |
| `far` | Whether the voxels join a far mesh. | `true` |

A misspelled setting stops the bake with an error. So does a `bake_tag` that isn't listed. For the
settings under `voxlets` and `meshlets`, see `VoxletSettings` and `MeshletSettings` in
`bevy_voxlets::models`.

### 3. Choose the voxel sizes

List the finest size first. Each one must be twice the one before.

**The finest size decides how soon a part can turn into voxels.** In an image 1080 pixels
high with a 45° view, the change is halfway at about 1,300 times that size:

| Finest voxel | Halfway to voxels at |
| ---: | ---: |
| 2.5 cm | 33 m |
| 5 cm | 65 m |
| 10 cm | 130 m |

Many small triangles are slow to draw at a middle distance. If a model is slow there, add a
finer size. Drawing one pine at three times its height took 5.6 ms with voxels from 2.5 cm
and 20 ms with voxels from 5 cm, on an M1 Max at 1920×1080. Each finer size needs roughly
four times the space of the one before.

End with a size of about a tenth of the model's height. Far meshes are made from the
largest voxels.

### 4. Bake it

First check that every part has the tag you expect:

```sh
cargo run --release -p voxlets_model_cli -- bake pine.glb --dry-run
```

Then bake one model, or a folder of them:

```sh
cargo run --release -p voxlets_model_cli -- bake models/
```

This writes `pine.voxmodel` beside `pine.glb`. Models that haven't changed are skipped. To
try this without a model of your own, save the example's:

```sh
cargo run --release --features models --example model -- --save bakes/bush
```

### 5. Draw it

Turn on the `models` feature, and [set up the camera](implementation.md#add-to-a-bevy-app)
as for any voxlet.

```rust
use bevy::prelude::*;
use bevy_voxlets::VoxletModel;

fn setup(mut commands: Commands, assets: Res<AssetServer>) {
    let pine = assets.load("pine.voxmodel");
    for x in 0..10 {
        commands.spawn((
            VoxletModel::new(pine.clone()),
            Transform::from_xyz(8. * x as f32, 0., 0.),
        ));
    }
}
```

## Bake a model already on the GPU

Use this for geometry that a compute shader makes. The [tree in the
example](../examples/model/grow.rs) is a complete version of the steps below.

**1. Write the triangles.** Each vertex takes 48 bytes, all of them `f32`: position (3),
texture position (2), normal (3) and tangent (4). `Vertex` has the same layout in Rust. Every
three vertices form a triangle unless you also supply indices. A triangle whose
three normals are zero looks flat.

The shader can write its triangle count to a buffer, so your code doesn't have to know it.
The buffers can be larger than what the shader uses.

**2. Describe them.** `GeneratedModel` lists the buffers, materials and copies. Give each
material a tag, and describe the tags in a `ModelConfig`. It holds the same settings as the
YAML file.

**3. Bake on a background thread.** Baking waits for the GPU many times, so it would freeze
an app that called it from a system.

```rust
use bevy::{
    prelude::*,
    render::renderer::{RenderDevice, RenderQueue},
};
use bevy_voxlets::{
    VoxletModelAsset,
    models::{GeneratedModel, ModelBaker, ModelConfig, ModelPlan},
};

/// Call this on a thread of its own.
fn bake(
    device: RenderDevice,
    queue: RenderQueue,
    model: GeneratedModel,
    config: ModelConfig,
) -> Result<VoxletModelAsset> {
    let baker = ModelBaker::new(device.wgpu_device(), &queue)?;
    let source = baker.importer().start(model)?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    Ok(baker.bake(&source, &plan, &config)?.into())
}
```

Keep the `ModelBaker` if you bake more than one model, because making it compiles shaders.

**4. Draw it.** Add the result to `Assets<VoxletModelAsset>` and spawn a `VoxletModel` with
that handle.

To keep a generated model, pass the result of `bake` to `ModelBaker::read` before you turn it
into an asset, and `save` the `ModelFile` that it returns. `read` also takes a fingerprint,
which tells whether a saved model is still up to date. Get one from `ModelConfig::fingerprint`
with something that identifies the model, such as its recipe and seed.

**What still uses the CPU.** Unless you save the model, its triangles, textures and voxels stay
on the GPU. A few numbers
come back, such as totals and error reports. Building meshlets also copies its tables of
meshlets and groups to the CPU and back.

## Draw many models as one mesh

From far enough away, even voxels cost more than they need to if there are thousands of
objects. Put nearby models in a group to draw their voxels as one mesh there.

```rust
use bevy::prelude::*;
use bevy_voxlets::{VoxletFarGroup, VoxletFarMember, VoxletModel};

fn plant(mut commands: Commands, assets: Res<AssetServer>) {
    let pine = assets.load("pine.voxmodel");
    let group = commands.spawn(VoxletFarGroup::new(1.5)).id();
    for i in 0..64 {
        commands.spawn((
            VoxletModel::new(pine.clone()),
            VoxletFarMember(group),
            Transform::from_xyz(8. * (i % 8) as f32, 0., 8. * (i / 8) as f32),
        ));
    }
}
```

The number is the width of the mesh's cells. About a tenth of an object's height is a good
start. In an image 1080 pixels high with a 45° view, the mesh is halfway through taking over
at about 750 times that width.

- **Group things that don't move.** The mesh is made again when a member moves or changes.
  Until it is ready, the group draws its members separately. Apps that shift the whole world to
  keep the camera near the origin move every member at once.
- **Keep groups compact.** A group changes as a whole, once its nearest corner is far enough
  away.
- **Meshes take time to appear.** They are made in the background once a camera gets almost
  far enough away. With 1,024 pines in 16 groups, the last mesh was ready after 8 seconds on an
  M1 Max. The models draw themselves until then.
- **Memory is limited.** `VoxletModelSettings::far_bytes` is 512 MiB by default. If it runs
  out, some groups keep drawing their members.
- **Shadows come from the models**, not from the mesh.
- **Direct3D 12 needs [the DXC compiler](implementation.md#graphics-backends)** to make far
  meshes.

Very distant landscapes are up to your app. Far meshes fade out once they are tiny, so you
can show a landscape texture there instead.

## Limits

- **Models can't be animated.** Skinning and shape keys (morph targets) stop the bake with
  an error. Animations are ignored with a warning.
- **Materials are opaque or masked.** Blended transparency is an error. Every surface gets
  the same roughness. Metal, glow, occlusion maps and vertex colours are ignored with a
  warning. Voxels can't show any of these, so parts would change as they switched.
- **Your app needs forks of Bevy and wgpu.** Copy [these lines](implementation.md#add-to-a-bevy-app)
  to its manifest, as for any other use of Voxlets.
- **Parts change as a whole.** Use `split` for a model that is large compared with its
  distance, such as a hedge along a road.

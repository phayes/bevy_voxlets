# Combined models

A combined model draws triangles near the camera and voxels further away, from one asset.
You choose how each part behaves with a tag. The trunk of a tree can stay triangles at
every distance while its leaves turn into voxels.

```text
          near            middle          far               further
leaves    triangles   →   voxels      →   far mesh      →   simpler, then gone
trunk     triangles   →   simpler     →   simpler still →   gone
```

The trunk can also turn into voxels far away, [together with the leaves](#draw-whole-trees-as-voxels).

Triangles are drawn as *meshlets*, small groups that are left out or simplified separately.
The far mesh is optional. It draws the voxels of many models, such as the trees in one part
of a forest, as a single mesh.

This guide uses Bevy. To draw the same models without it, see
[build your own renderer](renderer.md).

There are two ways to make a combined model. Both use the same settings and give the same
result.

| | Input | Result |
| --- | --- | --- |
| [Bake a tagged model](#bake-a-tagged-model) | A glTF file | A `.lodlets` file, loaded like any other asset |
| [Bake a model already on the GPU](#bake-a-model-already-on-the-gpu) | Triangles in GPU buffers | Buffers ready to draw. No files, and no triangles on the CPU. |

## Try it

The example makes its own models, so there is nothing to download.

```sh
cargo run --release --example model
cargo run --release --example model -- --grow
```

The first bakes a small bush and a rock from a glTF file made in memory. The second grows a
tree with a compute shader, then bakes and draws it without copying it to the CPU.

Press **S** to zoom out and **W** to zoom in. Press **C** to show meshlets in orange, voxels
in blue and far meshes in pink. For parts that have both, **1** always shows triangles, **2**
always shows voxels, and **3** goes back to choosing by distance. Press **Q** to change the
[quality](#choose-a-quality). Add `--wind` to let the triangles sway.

To see a far mesh, draw many copies:

```sh
cargo run --release --example model -- --grow --copies 16 --far 0.3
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

#### Vary the colours

Copies of one mesh can have different colours and still share their triangles. The leaves of a
tree can be darker inside its crown, for example.

| Colour | Where to put it in glTF | Where to put it in GPU buffers |
| --- | --- | --- |
| For each vertex | The first set of vertex colours, `COLOR_0`. Their opacity isn't used. | `GeneratedMesh::colors` |
| For each copy | A custom property named `bake_color` on the node, such as `[1.2, 0.8, 0.3]` | `GeneratedPlacement::color` |

The final colour is the texture × the material's colour × the vertex colour × the copy's colour.
All are linear, not sRGB. Single values can exceed 1, because only the final colour is limited
to 1. Voxels and far meshes have the final colour baked in, so they match the triangles.

In a copy's colour, avoid a channel that is hundreds of times smaller than the others. It can be
rounded to zero.

**A copy's colour applies to its whole mesh.** If the wood and leaves of a twig need different
colours, make them separate nodes with a mesh each. `bake_color` doesn't affect child nodes.

### 2. Write the settings

Put them beside the model. `pine.glb` uses `pine.bake.yaml`. If that doesn't exist, it uses
`bake.yaml` in the same folder, which every model there can share.

```yaml
voxlets:
  edges: [0.05, 0.10, 0.20]    # voxel sizes, in the model's units
tags:
  Wood:    { lod: [meshlets] }
  Foliage: { lod: [meshlets, voxlets], keep_area: 0.8 }
```

`lod` is the setting that matters most. It lists what a part is drawn as, from near to far:

| `lod` | Near the camera | Further away | Good for |
| --- | --- | --- | --- |
| `[meshlets]` (default) | Triangles | Simpler triangles, then nothing | Trunks, rocks and other solid things |
| `[meshlets, voxlets]` | Triangles | Voxels | Leaves, grass, fences and anything with gaps |
| `[voxlets]` | Voxels | Voxels | Things that are never seen up close |

**Bare trees need `[meshlets, voxlets]` on their branches.** Leaves normally hide thin branches as
those simplify and fade out. Without leaves, distant twigs would visibly disappear.

#### Draw whole trees as voxels

A tree whose leaves are voxels still has a trunk made of triangles, which adds up in a large forest.
In the distance, one set of voxels can replace both:

```yaml
voxlets:
  edges: [0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56]
shared:
  tree: { finest: 0.16 }
tags:
  Trunk:  { lod: [meshlets, tree] }
  Leaves: { lod: [meshlets, voxlets, tree], keep_area: 0.8 }
  Stone:  {}
```

Here, the leaves turn into their own voxels at about 26 m. At about 208 m, the whole tree turns into
the `tree` voxels. Stones stay triangles.

- **Choose any name** except `meshlets` and `voxlets`, list it under `shared`, and put it at the end of
  each tag's `lod`. The set contains every part of the model with one of those tags.
- **`finest` decides when the change happens,** in the same way as the
  [finest size of a part](#3-choose-the-voxel-sizes). It must be one of `edges`. If a tag lists
  `meshlets`, `voxlets` and the set, it must be at least twice the finest of all `edges`. If you
  set `switch` for the tag or the set, divide each of the two sizes by its `switch` first.
- **Don't change too close to the camera.** Voxels are a slow way to draw a trunk that covers many
  pixels.
- **`switch`, `fit`, `solid`, `keep_filled`, `compact` and `far`** work as they do for a tag, and
  are set separately for each shared set. Set `solid: false` if thin branches have to stay visible.
- **The set needs memory of its own,** on top of the voxels that the leaves already have. Baking also
  takes more GPU memory, because all of the set's parts are baked at once, even with `split`.

The other settings have defaults that suit most models:

| Setting for a tag | What it does | Default |
| --- | --- | --- |
| `switch` | How soon to change to voxels, compared with other parts. `2` changes at half the distance, where the voxels look twice as large. | `1` |
| `keep_area` | The share of its surface that a part must keep as its triangles get simpler, from 0 to 1. Use about `0.8` for leaves, so that they don't look bare before they turn into voxels. | `0` (off) |
| `grow` | Enlarges the leaves or needles that remain as triangles get simpler, so that a tree doesn't look bare. This is the share of the surface to aim for. Try `0.9`, but only for a tag without trunks or branches, because those can swell too. It should be higher than `keep_area`. | `0` (off) |
| `fade_out` | How soon something drawn only as triangles fades out once it is tiny. `2` starts when it looks twice as large, and `0` never fades. | `1` |
| `split` | The most mesh placements in one part, such as twigs on a tree. Larger parts are divided by position so that the pieces switch separately, which draws fewer triangles close to large trees. Every piece takes CPU time in each frame, so start with about `1024`. | not divided |
| `merge` | Whether to also save the voxels of a divided part as one set, used once all of its pieces have changed to voxels. This draws much faster from afar, but takes about as much memory again. A part that is very spread out, such as shrubs across a field, is never merged. Set it to `false` if you divide a model because it's too large for the GPU to bake at once. | `true` |
| `fit` | `scalar`, or `directional` for flat cards that look different from each side. | `scalar` |
| `solid` | Whether to make every voxel opaque, and leave out some of the thin ones so that light still gets through. They draw faster, take less space and flicker less. Set it to `false` if things thinner than a voxel disappear. | `true` |
| `keep_filled` | Which opaque voxels always stay, so that rocks and trunks have no holes. The numbers say how much of a voxel must be covered when seen from one side. Lower numbers close more gaps, but can make leaves look too dense. Rocks and trunks are usually one-sided, and leaves two-sided. Use one number, such as `0.5`, for both. With `off`, any voxel can be left out. It makes no difference with `solid: false`, which leaves nothing out. | `{ one_sided: 0.5, two_sided: 0.9 }` |
| `compact` | Whether to save the voxels in a smaller format. They then usually need half to two thirds of the memory, but their shading and density are rounded a little. | `false` |
| `normal_weight`, `uv_weight` | How strongly to protect shading and textures while simplifying. | `0.5`, `1` |
| `color_weight` | The same for vertex colours. With `0`, a pattern painted on a flat surface disappears. It makes no difference to leaves that each have a single colour. | `0.5` |
| `far` | Whether the voxels join a far mesh. Parts that end in a shared set use that set's own `far`. | `true` |

A misspelled setting stops the bake with an error. So does a `bake_tag` that isn't listed. For the
settings under `voxlets` and `meshlets`, see `VoxletSettings` and `MeshletSettings` in
the [`lodlets` crate](rust.md).

### 3. Choose the voxel sizes

List the finest size first. Each one must be twice the one before.

**The finest size decides how soon a part can turn into voxels.** In an image 1080 pixels
high with a 45° view and high [quality](#choose-a-quality), the change is halfway at about
1,300 times that size:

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
cargo run --release -p lodlets_cli -- bake pine.glb --dry-run
```

Then bake one model, or a folder of them:

```sh
cargo run --release -p lodlets_cli -- bake models/
```

This writes `pine.lodlets` beside `pine.glb`. Models that haven't changed are skipped. To
try this without a model of your own, save the example's:

```sh
cargo run --release --example model -- --save bakes/bush
```

### 5. Draw it

[Add the plugin and set up the camera](implementation.md#add-to-a-bevy-app), then spawn as many
copies as you like:

```rust
use bevy::prelude::*;
use bevy_lodlets::LodModel;

fn setup(mut commands: Commands, assets: Res<AssetServer>) {
    let pine = assets.load("pine.lodlets");
    for x in 0..10 {
        commands.spawn((
            LodModel::new(pine.clone()),
            Transform::from_xyz(8. * x as f32, 0., 0.),
        ));
    }
}
```

### 6. Use your own materials

Triangles use Bevy's `StandardMaterial`, made from each glTF material with its colour,
roughness, metal, glow, occlusion and normal map. To replace one, give its name and any
Bevy material:

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModel, LodModelMaterials};

fn plant(
    mut commands: Commands,
    mut materials: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
) {
    let wet = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.15, 0.1),
        perceptual_roughness: 0.3,
        ..default()
    });
    commands.spawn((
        LodModel::new(assets.load("pine.lodlets")),
        LodModelMaterials::default().with("Wood", wet),
    ));
}
```

- **Materials must use deferred rendering** and be opaque or masked. Inserting
  `DefaultOpaqueRendererMethod::deferred()` is enough for most. They can't have their own
  vertex shader, but [triangles can still move](#7-let-triangles-move). If a material can't be
  used, the model isn't drawn and the log says why.
- **For new textures or normal maps**, the model must keep its texture coordinates. It does
  if the original material has textures, and tangents too if it has a normal map. Otherwise,
  list the material in the bake settings, such as `keep_uvs: [Wood]`.
- **Parts that turn into voxels** need a material that shares its pixels with them.
  `StandardMaterial` does. A material with its own shaders calls one function to do the same.
  See `FadingMaterialPlugin`.
- **Voxels and far meshes keep their baked colours**, so a very different material will
  change at the switch. You can [change those colours too](#8-change-the-colours-of-voxels).

### 7. Let triangles move

To make trees sway in the wind, write a WGSL function that says how far each point moves, and
add a `LodMovement` to the model:

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModel, LodMovement};

const WIND: &str = "
    fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
        let height = max(world.y - root.y, 0.);
        return vec3f(0.02 * height * sin(2. * time + root.x), 0., 0.);
    }
";

fn plant(
    mut commands: Commands,
    mut shaders: ResMut<Assets<Shader>>,
    assets: Res<AssetServer>,
) {
    let wind = shaders.add(LodMovement::shader_from_wgsl(WIND));
    commands.spawn((
        LodModel::new(assets.load("pine.lodlets")),
        // The furthest that any point moves. This pine is 10 units tall.
        LodMovement::new(wind, 0.2),
    ));
}
```

- **`world` is where the point would be without wind**, `root` is the position of the entity,
  and `time` is in seconds and starts again from zero every hour. Use nothing else, or cracks
  can open between triangles.
- **Give the furthest distance that a point moves.** Points never move further than that. Don't
  make it much larger than you need, because the GPU then draws more triangles outside the
  view.
- **`LodMovement::strength`** makes the wind stronger or weaker at any time, from 0 to 1.
- **Voxels don't move.** The wind gets weaker with distance and stops before any part of the
  model starts to turn into voxels.
- **Shadows cost more.** Those of models that stand still are stored and reused, but moving
  ones are drawn again in every frame. This can cost far more than the movement itself:

  | GPU time per frame, close up | Calm | Calm, without stored shadows | Wind |
  | --- | ---: | ---: | ---: |
  | A detailed pine | 3.1 ms | 36.5 ms | 38.5 ms |
  | A linden | 3.3 ms | 4.6 ms | 4.9 ms |

  Measured on an Apple M1 Max with four shadow maps. To check your own model, compare `--wind`
  with `--fresh-shadows` in the [example](#try-it). A lower [quality](#choose-a-quality) makes
  the wind stop closer to the camera, but hardly helps close up.

### 8. Change the colours of voxels

If your material changes colour, such as for autumn or snow, voxels and far meshes must change
with it. Write the same change as a WGSL function, and add a plugin with it once:

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodColorPlugin, LodColorValues, LodletsPlugin};

const SNOW: &str = "
    fn recolor(
        color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
    ) -> vec3f {
        return mix(color, vec3f(0.9), values[0].x * smoothstep(0.4, 0.8, normal.y));
    }
";

fn snow(time: Res<Time>, mut values: ResMut<LodColorValues>) {
    values.0[0].x = (time.elapsed_secs() / 60.).min(1.);
}

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, LodletsPlugin, LodColorPlugin::new(SNOW)))
        .add_systems(Update, snow)
        .run();
}
```

- **Colours are linear**, not sRGB.
- **The function runs for every voxel and far mesh.** It can't tell materials apart. To change
  only leaves, check whether the colour is green.
- **`LodColorValues`** holds 16 numbers of your choice, which you can change at any time.
- **`custom` holds two numbers for each model**, from `LodModel::custom`. Use them to change the
  voxels of one model without baking it again, for example to highlight it. Triangles can't read
  them, because Bevy's materials have no place for them. Give the model
  [materials of its own](#6-use-your-own-materials) for the same change.
- **Far meshes always get zeros as `custom`**, because each joins many models. A change that
  depends on it disappears where a far mesh takes over. Colour differences that must last at any
  distance belong in [the colours that you bake](#vary-the-colours).

## Bake a model already on the GPU

Use this for geometry that a compute shader makes. The [tree in the
example](../crates/bevy_lodlets/examples/model/grow.rs) is a complete version of the steps below.

**1. Write the triangles.** Each vertex takes 48 bytes, all of them `f32`: position (3),
texture position (2), normal (3) and tangent (4). `Vertex` has the same layout in Rust. Every
three vertices form a triangle unless you also supply indices. A triangle whose
three normals are zero looks flat. [Vertex colours](#vary-the-colours) are optional and go in a
list of their own, with three `f32` values each.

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
use bevy_lodlets::LodModelAsset;
use lodlets::{ModelConfig, ModelPlan};
use lodlets_wgpu::{GeneratedModel, ModelBaker};

/// Call this on a thread of its own.
fn bake(
    device: RenderDevice,
    queue: RenderQueue,
    model: GeneratedModel,
    config: ModelConfig,
) -> Result<LodModelAsset> {
    let baker = ModelBaker::new(device.wgpu_device(), &queue)?;
    let source = baker.importer().start(model)?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    Ok(baker.bake(&source, &plan, &config)?.into())
}
```

Keep the `ModelBaker` if you bake more than one model, because making it compiles shaders.

**4. Draw it.** Add the result to `Assets<LodModelAsset>` and spawn a `LodModel` with
that handle.

To keep a generated model, pass the result of `bake` to `ModelBaker::read` before you turn it
into an asset, and `save` the [`lodlets::ModelFile`](rust.md#read-and-write-lodlets-files) that it returns. `read` also takes a fingerprint,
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
use bevy_lodlets::{LodFarGroup, LodFarMember, LodModel};

fn plant(mut commands: Commands, assets: Res<AssetServer>) {
    let pine = assets.load("pine.lodlets");
    let group = commands.spawn(LodFarGroup::new(1.5)).id();
    for i in 0..64 {
        commands.spawn((
            LodModel::new(pine.clone()),
            LodFarMember(group),
            Transform::from_xyz(8. * (i % 8) as f32, 0., 8. * (i / 8) as f32),
        ));
    }
}
```

The number is the width of the mesh's cells. About a tenth of an object's height is a good
start. In an image 1080 pixels high with a 45° view and high quality, the mesh is halfway
through taking over at about 750 times that width.

- **Group things that don't move.** The mesh is made again when a member moves or changes.
  Until it is ready, the group draws its members separately. Apps that shift the whole world to
  keep the camera near the origin move every member at once.
- **Keep groups compact.** A group changes as a whole, once the nearest point of the box
  around it is far enough away.
- **Meshes take time to appear.** They are made in the background once a camera gets almost
  far enough away. With 1,024 pines in 16 groups, the last mesh was ready after 8 seconds on an
  M1 Max. The models draw themselves until then.
- **Memory is limited.** `LodModelSettings::far_bytes` is 512 MiB by default. If it runs
  out, some groups keep drawing their members.
- **Shadows come from the models**, not from the mesh.
- **Direct3D 12 needs [the DXC compiler](implementation.md#graphics-backends)** to make far
  meshes.

Very distant landscapes are up to your app. Far meshes fade out once they are tiny, so you
can show a landscape texture there instead.

## Choose a quality

`LodQuality` sets how much detail every camera draws. Use a preset for the graphics options
of a game, for example. It works with the same `.lodlets` files and can change while the app
runs.

```rust
use bevy::prelude::*;
use bevy_lodlets::{CameraQuality, LodQuality, ViewQuality};

fn lower(mut quality: ResMut<LodQuality>) {
    *quality = LodQuality::MEDIUM;
}

/// Marks a second camera, for a small map in the corner of the screen.
#[derive(Component)]
struct MapCamera;

fn simplify_map(mut commands: Commands, map: Single<Entity, With<MapCamera>>) {
    commands.entity(*map).insert(CameraQuality(ViewQuality::LOW));
}
```

`HIGH` is the default. For faster drawing, try `MEDIUM`. It switches to voxels and far meshes
closer to the camera, draws fewer triangles, fades out small objects sooner and simplifies
shadows. `LOW` draws even fewer triangles and uses larger voxels, so nearby objects can look
blocky.

The presets save the most with opaque voxels, which are the default. Avoid
[`solid: false`](#2-write-the-settings) for leaves, needles and grass. In a test forest, opaque
voxels cut frame time by 37 to 65%. With translucent voxels, switching presets saved much less time
and sometimes none.

To improve speed with as little visible change as possible, try these adjustments in order.

1. Raise `voxel_switch` to 2 to switch trees to voxels sooner. This saves CPU time and helps
   most when many trees are at middle distances. Higher values make nearby leaves look blocky
   for little extra speed.
2. Raise `fade_out` to 5 to hide grass, stones and other small objects when they are only a few
   pixels wide.
3. Raise `triangle_error` to 3 to draw fewer triangles. This helps most near trees, where the
   difference is hard to see.
4. Raise `shadow_voxel_size` to 6 and `shadow_switch` to 4 to draw shadows with larger voxels
   and switch to them sooner. Shadows can look blockier.
5. Increase `voxel_size` last. Larger voxels have the most visible effect for the time saved.

Keep `shadow_triangle_error` low. Raising it saves little time and can make leaves stop casting
shadows.

- **`view`** applies in the next frame. A camera with a `CameraQuality` uses that instead.
- **`far`** sets the size of the cells in far meshes, which all cameras share. After a change,
  new meshes are made in the background, and the old ones stay until then. If there isn't
  enough memory for finer ones, some of the old ones stay longer.

Settings of a tag, a `LodModel` or a `LodFarGroup` multiply these. A part whose tag has
`switch: 2` changes sooner than others at every quality.

## Limit the memory for voxels

A model from a `.lodlets` file appears with its coarsest voxels, and finer ones load once a
camera or a shadow needs them. `LodModelSettings` limits how much memory they use:

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModelSettings, LodStreaming};

fn limit(mut settings: ResMut<LodModelSettings>) {
    settings.streaming = LodStreaming {
        memory_bytes: 128 << 20,
        ..default()
    };
}
```

- **With too little memory, voxels look coarser.** Nothing disappears, and parts still change
  from triangles to voxels at the same distance.
- **The coarsest voxels always stay loaded,** even over the limit. So do models baked on the
  GPU while the app runs, because they have no file to load from again.
- **Triangles and textures don't stream.** They load with the model and aren't part of the
  limit.
- **To see whether the limit is too low,** look at `LodModelStats::streaming` in the render
  world. `coarse_parts` counts the parts that are drawn with coarser voxels than wanted. It
  should return to zero soon after the camera stops.

## What to expect

GPU times in milliseconds on an M1 Max at 1920×1080, for one tree at different distances and
high quality. They are for the whole frame, with its ground, lighting and smoothing. The
shadows were redrawn in every frame, although models that stand still normally reuse them.

| Distance, in tree heights | 0.5 | 1.5 | 3 | 12 |
| --- | ---: | ---: | ---: | ---: |
| Pine, 125 million triangles | 36.8 | 44.7 | 3.4 | 2.8 |
| The same without its shadows | 2.5 | 19.4 | 1.9 | 1.8 |
| Linden, 2.6 million triangles | 4.6 | 6.6 | 3.8 | 2.8 |
| The same without its shadows | 2.6 | 3.3 | 2.1 | 1.8 |

Lower presets save the most time in views with many triangles. The table gives whole-frame GPU
times in milliseconds for the forest in `ridge`, averaged over two runs with shadows reused as
usual. To try Medium, run the example with `--wooded --quality medium`.

| | High | Medium | Low |
| --- | ---: | ---: | ---: |
| Above the trees (`--view overlook`) | 32.3 | 26.2 | 20.5 |
| The whole forest from far away (`--view far`) | 4.3 | 3.6 | 3.0 |
| Below the trees (`--view pines`) | 30.1 | 18.7 | 15.0 |
| On the path (`--view 0.61`) | 26.2 | 21.9 | 17.9 |

If a model stays slow close up, raise the `switch` of its tag instead.

| Baking a file | Pine | Linden |
| --- | ---: | ---: |
| Time in the baker | 1.5 s | 2.6 s |
| Time for the whole command | 7.5 s | 8.8 s |
| Size of the glTF file | 6.9 MB | 76 MB |
| Size of the `.lodlets` file | 13.4 MB | 120 MB |

The first bake after an update takes longer, because the GPU driver compiles the shaders.

**Baking in a running app makes some frames late.** In an empty scene whose longest frames
took about 10 ms, baking the example's tree took 0.3 s with frames of up to 50 ms. Baking the
pine took 1.7 s with frames of up to 64 ms. Bake while a loading screen is up if that matters.

## Limits

- **Models can't be animated.** Skinning and shape keys (morph targets) stop the bake with
  an error. Animations are ignored with a warning. For wind and similar effects, see
  [let triangles move](#7-let-triangles-move).
- **Materials are opaque or masked.** Blended transparency is an error. The
  opacity of vertex colours is ignored with a warning, or an error on a masked material.
- **Voxels and far meshes are always matte.** They have no metal and don't glow, so shiny
  parts change as they switch. The bake warns about them. Use `lod: [meshlets]` to keep such a
  part the same at every distance.
- **Set the metal value of every glTF material.** The format treats a missing
  `metallicFactor` as fully metal. If a model looks too dark or mirror-like, check this first.
- **Your app needs forks of Bevy and wgpu.** Copy [these lines](implementation.md#add-to-a-bevy-app)
  to its manifest, as for any other use of LODlets.
- **Parts change as a whole.** Use `split` for a model that is large compared with its
  distance, such as a hedge along a road.

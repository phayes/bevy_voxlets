# Build your own renderer

You can use LODlets in any renderer built on [wgpu](https://wgpu.rs), without Bevy. LODlets
chooses what to draw and records the draw calls. Your shaders decide how it looks, and your app
decides what else happens in a frame.

For Bevy, see [combined models](models.md) instead. The plugin does everything below for you.

## Draw a model

The [wgpu example](../crates/lodlets_wgpu/examples/lodlets_renderer) uses one renderer for
models made of triangles, voxels or both. It generates its own model and saves a picture.

```sh
cargo run --release -p lodlets_wgpu --example lodlets_renderer -- forest.png
```

Add `--paint` to see triangles in orange, voxels in blue and far meshes in pink. To draw a model
of your own, [bake it](models.md#bake-a-tagged-model) and add its path:

```sh
cargo run --release -p lodlets_wgpu --example lodlets_renderer -- forest.png pine.lodlets
```

## Add it to your app

Add these dependencies and patches to the root manifest of an app beside this
checkout. The patches keep your app and LODlets on the same wgpu fork.

```toml
[dependencies]
lodlets = { path = "../lodlets/crates/lodlets" }
lodlets_wgpu = { path = "../lodlets/crates/lodlets_wgpu" }
wesl = { version = "=0.6.0", features = ["naga-ext"] }
glam = "0.34"
wgpu = { version = "=31.0.0", default-features = false, features = ["std", "wgsl", "metal", "dx12", "vulkan"] }

[patch.crates-io]
naga = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
wgpu = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
wgpu-types = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
```

LODlets' functions take types from `glam` and `wgpu`, so your versions must match.

wgpu's default limits are enough. Request the adapter's `max_buffer_size` and
`max_storage_buffer_binding_size` as well, because large models need large buffers. If the adapter
has the feature `DEPTH_CLIP_CONTROL`, request that too. Shadow maps are then faster to draw,
because solid triangles need no pixel shader.

## Reverse your depth

**Depth must be 1 at the near plane and fall towards 0 with distance.** Clear it to 0, and draw
with `GreaterEqual`. Distant things keep far more precision this way.

`glam` has a matrix for this, `camera::rh::proj::directx::perspective_infinite_reverse`. For a
parallel projection, such as the shadow map of the sun, swap the near and far distances.

## Write the shaders

Shaders are written in [WESL](https://wesl-lang.dev), which is WGSL with imports. You write the
entry points, and import functions that do the difficult parts. This one draws triangles into a
G-buffer:

```wesl
import lodlets::draw::meshlets::{Corner, corner, given_away, is_hole, surface};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
}

@fragment
fn tested(in: Corner, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let own = surface(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    return vec4f(own.color, 1.);
}
```

`surface` returns the colour, normal, roughness and so on. The colour already includes
[those of the vertices and of each copy](models.md#vary-the-colours). Replace the return value with your own G-buffer outputs.

| You draw | Import from | Vertex shader calls | Pixel shader calls |
| --- | --- | --- | --- |
| Triangles | `lodlets::draw::meshlets` | `corner` | `surface` and `given_away` |
| Triangles in shadow maps | `lodlets::draw::meshlets` | `shadow_corner` | `casts_no_shadow` |
| Voxels | `lodlets::draw::voxlets` | `box_corner` | `camera_hit` |
| Voxels in shadow maps | `lodlets::draw::voxlets` | `box_corner` | `shadow_hit` |
| Far meshes | `lodlets::draw::far` | `far_corner` | `far_surface` |

The same modules have a few more functions that you may need:

| Function | What it's for |
| --- | --- |
| `is_hole` | Whether a masked material leaves out a pixel with this opacity |
| `motion`, `far_motion` | Motion vectors for triangles and far meshes. For voxels, `camera_hit` returns them. |
| `plain_normal` | The normal without the detail of a normal map, for example for ambient occlusion |
| `drawn_depth` | Where `camera_hit` can stop its rays, so that it doesn't search behind other things |
| `clamped_shadow_corner` | Replaces `shadow_corner` on devices without `DEPTH_CLIP_CONTROL`. The pixel shader must then write `depth`. |

Each draw module exposes `view_words(in)` for the two values in `Formats::words`.

**Call `given_away` in every pixel shader that can fade.** While a tree turns into voxels, both
are drawn, and each pixel belongs to one of them. Without the call, those pixels are drawn twice.
The functions for voxels and far meshes check this themselves.

Voxels and far meshes store only a colour and a normal. Their `Surface` always has the same
roughness and no metal.

For voxels, supply portable WGSL in `VoxelProgram::source`. You can also compile
a version with `@early_depth_test(less_equal)` and pass it as `early_depth`. The
renderer selects that version only with `Features::SHADER_EARLY_DEPTH_TEST`.
[The example](../crates/lodlets_wgpu/examples/lodlets_renderer) uses a WESL feature
to produce both and names the entry points in `Program`, `ShadowProgram` and
`VoxelProgram`. Leave `Programs::placements` at `None` for the normal layouts.

Save the triangle example above as `shaders/meshlets.wesl` and the [moving
vertex shader](#move-triangles) as `shaders/moving.wesl`. Run this host from
the app's root to compile both modules.

```rust
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    let mut resolver = StandardResolver::new("shaders");
    for package in lodlets_wgpu::lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    for name in ["meshlets", "moving"] {
        let module = format!("package::{name}").parse().unwrap();
        let wgsl = compiler.compile_module(&module).unwrap();
        std::fs::write(format!("{name}.wgsl"), wgsl.to_string()).unwrap();
    }
}
```

### Bindings for the standard draw modules

The renderer supplies these groups. Group 3 is yours. Your own material
pipelines use a separate layout described by `PipelineMaterial`.

| Pass | Group 0 | Group 1 | Group 2 | Override |
| --- | --- | --- | --- | --- |
| Triangles | Batch, placements, visible list and objects at 0–3 | Geometry and material at 0–7 | Current and previous views at 0 and 1 | ID 1 enables fading |
| Far meshes | Same frame inputs | Geometry and coverage at 0–4 | Same views | ID 1 enables fading |
| Voxels | Views at 0 and 1, instances at 2, depth at 4, lists at 18 and 19 | Field at 0 | Unused | ID 2 selects compact encoding |

Call `surface` before discarding to keep texture derivatives valid. Test
`given_away` in the camera and `casts_no_shadow` in shadow passes. The latter
uses a fixed phase. `camera_hit` and `shadow_hit` discard misses and samples
owned by triangles. `far_surface` discards samples outside its coverage.
For a fully custom layout, [use value functions and your own bindings](shaders.md).

### Use different shaders for different materials

Compile a `Program` into a `Shader`, and pass one `Material` for each of the model's meshes in
`Look::materials`. The example draws leaves this way, so that light shines through them.

Bind group 3 is yours. Put your own textures and buffers in `Program::resources`, and read them
in the shader with `@group(3)`. The example reads the same leaf settings in its shaders for
voxels and far meshes, so leaves keep their look when they change. Use a uniform buffer for data
that vertex shaders read, because LODlets already uses all eight storage buffers that wgpu allows
there by default.

A pipeline is compiled when something is first drawn with it, and that frame has to wait. Call
`pipelines.meshlets.warm` for each shader while your app loads to avoid this.

### Move triangles

Call `rest` instead of `corner` to get a vertex before it moves. Work out how far it moves, and pass
that to `moved_corner`. The example uses [time and wind uniforms](../crates/lodlets_wgpu/examples/lodlets_renderer/meshlets.wesl).
Here is a complete vertex module for `shaders/moving.wesl` with a fixed offset.

```wesl
import lodlets::draw::meshlets::{Corner, moved_corner, rest};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    let at = rest(instance, index);
    let now = at.world + vec3f(0.01, 0., 0.);
    // The same in the last frame, for motion vectors.
    let last = at.last_world + vec3f(0.01, 0., 0.);
    return moved_corner(at, now, last);
}
```

Shadow maps use `moved_shadow_corner`. Call `clamped` on its result on devices without
`DEPTH_CLIP_CONTROL`.

- **Set `Object::reach`** to the furthest that any vertex moves, in world units. LODlets uses it to
  keep everything that could move into view. Nothing moves without it, and never further.
- **Use only the position, the time and values for the whole object**, such as its `root`.
  Neighbouring triangles don't always share vertices, so anything else can open cracks.
- **Change `Object::strength`** to make the movement weaker or stronger, from 0 to 1.
- **Voxels don't move.** With `lodlets_wgpu`, movement gets weaker with distance and stops
  before any part of the object starts to turn into voxels.

### Change colours

`surface`, `camera_hit` and `far_surface` all return a colour that you can change before you store
it, for example for autumn or snow. Change all three in the same way, or things change colour at
the switch. Each also gives you the position in the world: `in.world` for triangles and far meshes,
and `world` in the result of `camera_hit`.

### Tell objects apart

Each `Object` has two numbers for your own shaders, `custom`. LODlets passes them on and never
uses them. They could be an ID, to find out which tree was clicked, or an index into a table of
yours with more data. You can change them in any frame.

| Shader | Where to read them |
| --- | --- |
| Pixel shader for triangles | `object_words(in)` in `lodlets::draw::meshlets`, for cameras |
| Vertex shader for triangles | `rest(instance, index).custom`, also for shadow maps |
| Voxels | `object_words(in)` in `lodlets::draw::voxlets` |
| Far meshes | Not available |

- **A far mesh can't tell its members apart,** because it joins many objects. Colour differences
  that must last at any distance belong in [the baked colours](models.md#vary-the-colours). To find
  the object that was clicked, compare the position in the world with your own list.
- **Stored shadows don't notice when the numbers change.** If your shaders use them to change the
  shape of a shadow, change `Look::version` too. This only matters with `store_shadows`.

## Load a model

The [Rust toolkit](rust.md#read-and-write-lodlets-files) reads and writes
`.lodlets` files. To stream a model from disk, open it on a worker thread
and give the resulting `Source` to the wgpu loader.

```rust
async fn open_model(
    path: &std::path::Path,
) -> Result<lodlets_wgpu::draw::Source, Box<dyn std::error::Error>> {
    use lodlets::{ModelFile, ranges::FileRanges};
    let source = std::sync::Arc::new(FileRanges::open(path)?);
    let model = ModelFile::open(source).await?;
    Ok(lodlets_wgpu::draw::Source::File(model))
}
```

Make one `Loader` for your app, and call `start` with a model on a background thread. Then call
`advance` once per frame until it returns the model. Nothing waits for the GPU in between.

A model comes from a `.lodlets` file, or from `ModelBaker` if your app makes its own triangles.

**A model from a file starts with its coarsest voxels.** Call `loader.update` once per frame to
load the finer ones that your cameras need. Pass it `renderer.wants`, where LODlets notes what
those are, and a `Streaming` with your limits for GPU memory and uploads. Open files with
`ModelFile::open`, because `ModelFile::from_bytes` keeps the whole file in memory. To load from an
archive or a network, implement `lodlets::ranges::RangeSource`.

## Draw a frame

1. **Describe the views.** Write a `ViewUniform` for the camera and one for each shadow map into
   a buffer, each at a multiple of 512 bytes. Write a `PreviousUniform` for last frame's camera
   into another.
2. **Update the far meshes** with `renderer.groups.update`. Skip this if you don't use them.
3. **Prepare** the frame. Keep your objects in a `Scene`, and pass on only what changed with
   `insert`, `edit` and `remove`. Call `scene.advance` once per frame, and then `renderer.prepare`
   for each camera. Pass the camera first and then its shadow maps, the scene, and your settings.
   This uploads lists, and draws nothing yet.
4. **Draw your own things**, such as the ground. Then copy the depth to a texture that shaders
   can read.
5. **Record** LODlets' draws with `renderer.record`.
6. **Light the picture**, and submit.
7. **Collect** the numbers from earlier frames with `renderer.collect`. This also frees buffers
   of cameras that are gone.
8. **Load and drop voxels** with `loader.update`, before you prepare the next frame.

Implement `Canvas::begin` to keep the existing attachments and set the viewport.
View zero is the camera. Shadow maps follow in order. `Canvas::copy_depth`
refreshes the camera texture in `Targets::depth`. See the [working canvas](../crates/lodlets_wgpu/examples/lodlets_renderer).

### Insert work between stages

Replace `record` with `record_staged` to run a callback after each stage.
Here the caller supplies a function that draws an opaque object into the same
attachments. Add this function alongside `main`.

```rust
use lodlets_wgpu::draw::{Bindings, Canvas, Frame, Pipelines, Renderer, Stage};

fn record_with_opaque(
    renderer: &mut Renderer,
    gpu: (&wgpu::Device, &Pipelines),
    encoder: &mut wgpu::CommandEncoder,
    frame: &mut Frame,
    bindings: Bindings<'_>,
    canvas: &impl Canvas,
    mut opaque: impl FnMut(&mut wgpu::CommandEncoder),
) {
    renderer.record_staged(gpu, encoder, frame, (bindings, true), canvas, |stage, encoder| {
        if stage == Stage::Meshlets {
            opaque(encoder);
        }
    });
}
```

| After | What is ready |
| --- | --- |
| `Selected` | Sample shares and voxel lists |
| `Meshlets` | Initial triangle draws. Insert opaque work here so the next depth copy includes it. |
| `DepthReady` | Refreshed camera depth before voxel clipping |
| `Voxels` | Voxel passes, before the last visibility retest |
| `Complete` | Visibility retests and feedback copies. Composite any stored shadow layers here. |

Callbacks run even for empty stages. Only change camera depth at `Meshlets`
during the frame. Use the same encoder and submit before preparing that camera again.

### Things to get right

- **Keep IDs stable.** An `ObjectId` or `ViewId` must mean the same thing in every frame. LODlets
  remembers earlier choices for each one.
- **Call `scene.advance` exactly once per frame**, before you prepare any camera. The scene
  remembers where objects were in the last frame, and motion vectors are wrong without this.
- **Prepare each camera once per submission.** Its next frame overwrites the same buffers.
- **Group far meshes by place.** A group turns into one mesh only when all of it is far away.
  The example puts trees on the same 32 by 32 units of ground in one group. LODlets sorts objects
  into tiles too, and the smallest have that size, counted from the origin. Where one of these has
  members of several groups, the CPU handles its objects one by one.
- **Give objects the same settings where you can.** The GPU lists distant objects of a tile
  together, but only if they have the same look, `mode`, `shadows`, `error_scale`, `voxel_scale` and
  `reach`. If each object has its own scale there, the CPU handles all of them one by one. Different
  transforms, seeds and custom values don't matter.
- **Objects can stand far apart.** Tiles get larger with distance, up to 4096 units wide, so the GPU
  can also list sparse landscapes with many models. Only the smallest tiles work for objects that
  belong to a far mesh.
- **Use one large, coarse shadow map for a landscape, and small, sharp ones near the camera.** In a
  map whose pixels are much larger than a model's finest voxels, still objects cast their shadows as
  voxels even next to the camera. That is [much faster](still-objects.md#coarse-shadow-maps) than
  triangles. It needs a parallel projection, such as the sun's.
- **Use `Pattern::Frame`** if you have temporal anti-aliasing. Fading pixels then change in every
  frame and average out. Otherwise keep the default, which stays still.

## Save time

| Setting | Effect |
| --- | --- |
| `quality` | How soon to use simpler triangles and voxels. Start with a preset of `ViewQuality`. |
| `crowds` | Lets the GPU list distant objects that are all drawn alike. Leave it on. The image stays the same, apart from rounding in single pixels. |
| `voxel_passes` | The most passes for the camera's voxels where many models overlap, up to 8. Later passes draw what is farther away, and rays stop at what earlier ones have drawn. Start with 4. [On Apple's GPUs](dense-crowds.md#how-many-passes), also try 1. With 0, voxels are drawn in no particular order. The image stays the same, apart from rounding in single pixels. `Counts::passes` tells how many passes there were. |
| `skip_hidden` | Leaves out triangles that are hidden behind others. Helps most in dense scenes. |
| `store_shadows` | Keeps the shadows of objects that stand still. Combine each of `Frame::layers` with its shadow map after `record`. Shadows of moving triangles go straight to the shadow map. This also works while the camera moves. A shadow map may move with it, but only by whole pixels, and it must not turn or change size. Layers then have a margin, and `Layer::shift` says where to read them. Kept shadows can be a little out of date where objects switch to voxels or fade out, by a few percent of their size on screen. The example shows how to combine the layers in `join` in `light.wgsl`, but it leaves this setting off. |

## Limits

- Rendering is deferred or opaque forward. There is no blending and no multisampling.
- Voxels and far meshes can't show roughness, metal or glow of their own.
- Only the functions and numbers named under "Write the shaders" are meant for your shaders. Others
  can change at any time.

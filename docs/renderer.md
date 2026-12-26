# Build your own renderer

You can use LODlets in any renderer built on [wgpu](https://wgpu.rs), without Bevy. LODlets
chooses what to draw and records the draw calls. Your shaders decide how it looks, and your app
decides what else happens in a frame.

For Bevy, see [combined models](models.md) instead. The plugin does everything below for you.

## Choose a library

| Library | Draws | Example |
| --- | --- | --- |
| `meshlets` | Triangles that get simpler with distance | [`meshlets_only`](../crates/meshlets/examples/meshlets_only) |
| `voxlets` | Voxels at every distance | [`voxlets_only`](../crates/voxlets/examples/voxlets_only) |
| `lodlets` | Triangles near the camera, voxels further away, and far meshes beyond that | [`lodlets_renderer`](../crates/lodlets/examples/lodlets_renderer) |

Each example is a small, complete renderer that you can copy. It makes its own model and saves
a picture:

```sh
cargo run --release -p lodlets --example lodlets_renderer -- forest.png
```

Add `--paint` to see triangles in orange, voxels in blue and far meshes in pink. To draw a model
of your own, [bake it](models.md#bake-a-tagged-model) and add its path:

```sh
cargo run --release -p lodlets --example lodlets_renderer -- forest.png pine.lodlets
```

The rest of this guide explains that example. The other two work in the same way, with fewer
parts.

## Add it to your app

LODlets needs forks of wgpu and a few related crates for now. Copy the `[patch.crates-io]`
section from this repository's [`Cargo.toml`](../Cargo.toml) into your own, next to these:

```toml
[dependencies]
lodlets = { git = "https://github.com/phayes/lodlets" }
wesl = { version = "=0.6.0", features = ["naga-ext"] }
glam = "0.34"
wgpu = "31"
```

LODlets' functions take types from `glam` and `wgpu`, so your versions must match. To split meshes
into meshlets with the `meshlets` library alone, use `meshlets::pecania`.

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

```wgsl
import meshlets::corner::{Corner, corner, given_away, is_hole, motion, surface};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
}

@fragment
fn tested(in: Corner, @builtin(front_facing) front: bool) -> MyGBuffer {
    let own = surface(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    return store(own, motion(in));
}
```

`surface` returns the colour, normal, roughness and so on. The colour already includes
[those of the vertices and of each copy](models.md#vary-the-colours). `store` and `MyGBuffer` are
yours.

| You draw | Import from | Vertex shader calls | Pixel shader calls |
| --- | --- | --- | --- |
| Triangles | `meshlets::corner` | `corner` | `surface` and `given_away` |
| Triangles in shadow maps | `meshlets::corner` | `shadow_corner` | `casts_no_shadow` |
| Voxels | `voxlets::hits` | `box_corner` | `camera_hit` |
| Voxels in shadow maps | `voxlets::hits` | `box_corner` | `shadow_hit` |
| Far meshes | `lodlets::far` | `far_corner` | `far_surface` |

The same modules have a few more functions that you may need:

| Function | What it's for |
| --- | --- |
| `is_hole` | Whether a masked material leaves out a pixel with this opacity |
| `motion`, `far_motion` | Motion vectors for triangles and far meshes. For voxels, `camera_hit` returns them. |
| `plain_normal` | The normal without the detail of a normal map, for example for ambient occlusion |
| `drawn_depth` | Where `camera_hit` can stop its rays, so that it doesn't search behind other things |
| `clamped_shadow_corner` | Replaces `shadow_corner` on devices without `DEPTH_CLIP_CONTROL`. The pixel shader must then write `depth`. |

Shaders for triangles and far meshes can also read `batch.words` from `meshlets::fetch`, and those
for voxels `items[in.item].words` from `voxlets::voxels`. Both hold the numbers that you put in
`Formats::words`.

**Call `given_away` in every pixel shader that can fade.** While a tree turns into voxels, both
are drawn, and each pixel belongs to one of them. Without the call, those pixels are drawn twice.
The functions for voxels and far meshes check this themselves.

Voxels and far meshes store only a colour and a normal. Their `Surface` always has the same
roughness and no metal.

**Add `@early_depth_test(less_equal)` to pixel shaders for voxels.** Then the GPU can skip voxels
behind other things, which helps in dense crowds. Turn on `Features::SHADER_EARLY_DEPTH_TEST` too,
if the device has it. LODlets removes the attribute if not. Write the attribute exactly like this,
because LODlets looks for that text.

Compile the shaders when your app starts, or in a build script:

```rust
let mut resolver = StandardResolver::new("shaders");
for package in lodlets::shader_packages() {
    resolver.add_package(package);
}
let compiler = Compiler::new(Default::default()).with_resolver(resolver);
let wgsl = compiler.compile_module(&"package::meshlets".parse()?)?.to_string();
```

Then list the names of your entry points in a `Programs`.

### Use different shaders for different materials

Compile a `Program` into a `Shader`, and pass one `Material` for each of the model's meshes in
`Look::materials`. The example draws leaves this way, so that light shines through them.

Bind group 3 is yours. Put your own textures and buffers in `Program::resources`, and read them
in the shader with `@group(3)`. The example reads the same leaf settings in its shaders for
voxels and far meshes, so leaves keep their look when they change. Use a uniform buffer for data
that vertex shaders read, because LODlets already uses all eight storage buffers that wgpu allows
there by default.

A pipeline is compiled when something is first drawn with it, and that frame has to wait. Call
`Pipelines::warm` for each shader while your app loads to avoid this.

### Move triangles

Call `rest` instead of `corner` to get a vertex before it moves. Work out how far it moves, and pass
that to `moved_corner`. The example makes trees sway in the wind this way:

```wgsl
import meshlets::corner::{Corner, moved_corner, rest};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    let at = rest(instance, index);
    let now = sway(at.world, at.root, wind.time);
    // The same in the last frame, for motion vectors.
    let last = sway(at.last_world, at.last_root, wind.last_time);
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
- **Voxels don't move.** With the `lodlets` library, movement gets weaker with distance and stops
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
| Pixel shader for triangles | `in.custom`, but not for shadow maps |
| Vertex shader for triangles | `rest(instance, index).custom`, also for shadow maps |
| Voxels | `items[in.item].custom`, from `voxlets::voxels` |
| Far meshes | Not available |

- **A far mesh can't tell its members apart,** because it joins many objects. Colour differences
  that must last at any distance belong in [the baked colours](models.md#vary-the-colours). To find
  the object that was clicked, compare the position in the world with your own list.
- **Stored shadows don't notice when the numbers change.** If your shaders use them to change the
  shape of a shadow, change `Look::version` too. This only matters with `store_shadows`.

## Load a model

Make one `Loader` for your app, and call `start` with a model on a background thread. Then call
`advance` once per frame until it returns the model. Nothing waits for the GPU in between.

A model comes from a `.lodlets` file, or from `ModelBaker` if your app makes its own triangles.

**A model from a file starts with its coarsest voxels.** Call `loader.update` once per frame to
load the finer ones that your cameras need. Pass it `renderer.wants`, where LODlets notes what
those are, and a `Streaming` with your limits for GPU memory and uploads. Open files with
`ModelFile::open`, because `ModelFile::from_bytes` keeps the whole file in memory. To load from an
archive or a network, implement `voxlets::ranges::RangeSource`.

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

`record` starts its own render passes, because it draws in several steps. Implement `Canvas` to
tell it how:

```rust
impl Canvas for Screen {
    fn begin<'e>(&self, encoder: &'e mut CommandEncoder, view: usize) -> RenderPass<'e> {
        // View 0 is the camera, and the others are shadow maps. Keep what is already there.
    }

    fn copy_depth(&self, encoder: &mut CommandEncoder) {
        // Copy the camera's depth to the texture in `Targets::depth`.
    }
}
```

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

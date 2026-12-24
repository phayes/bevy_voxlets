# Using LODlets in Bevy

The plugin for Bevy's development version draws independently transformed objects into a
deferred camera and directional shadow cascades. The CPU and WESL GPU
bakers produce the same versioned asset type. See [early alpha](early-alpha.md)
for the supported scope and [scene traversal](scene-traversal.md) for
the selectable methods and device requirements. The original 108 px
measurement exceeded the [Stage 5 target](stage5.md) on the test Mac.

## Try it

Both examples generate their own data. The first opens a window, or saves
images without one if you add `-- --capture <directory>`. The second checks the actual GPU attachments without a window.

```sh
cargo run --locked --features bake --example handoff
cargo run --release --locked --features bake --example check
```

The [sample objects](../examples/common/objects.rs) pair a faceted rock
and a two-sided leafy card with `VoxletHandoff`. Their source materials
use `AlphaMode::Opaque` and `AlphaMode::Mask(0.75)` respectively.
The GPU check compares the camera and cascade with Bevy's ordinary
materials, then checks the fade against both endpoints pixel by pixel.
Omit `--features bake` from `check` for just the synthetic field tests.

### Bake the trees

The [tree viewer](../README.md#interactive-tree-viewer) needs a separate
copy of the foliage for distant views. After [preparing the two RAMI
models](test-assets.md#source-and-reuse), run this once from the project root.

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/rami/TICO5.glb \
  bakes/production/linden.voxlets --gpu --edges 0.1,0.2,0.4 \
  --next assets/local/rami/PISY5.glb \
  bakes/production/pine.voxlets --gpu --edges 0.05,0.1,0.2
```

You can now [open the tree viewer](../README.md#interactive-tree-viewer).
To see both trees together, run

```sh
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets bakes/production/pine.voxlets
```

`--gpu` uses the high-performance GPU on a machine with more than one, and prints
its name. It uses the GPU's ray tracing hardware when wgpu offers ray queries, which
[makes crowded trees much faster to bake](baker-performance.md#ray-tracing-hardware).
Add `--no-ray-tracing` to turn that off.
`--next` lets the two jobs share one GPU device and its pipelines.
Omit both `--gpu` flags to bake on the CPU. Add `--compare` to a GPU job
to check each level against a CPU bake and verify the file round trip.

To include the trunk and branches, add `--include-wood` to the job for
that tree. Use a separate output file and pass `--whole-tree --bake PATH`
to the viewer.

### Procgena cards

For Procgena, prepare the [Stage 4 card fixtures](../tools/stage4/README.md)
first. The CLI understands the exported `single`, `cross` and `branch`
fixtures and their adjacent PNG maps. Match the cutoff to the source material.
Use `--mip` to select an authored mip. The default filter is nearest.

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/cards/single.json \
  bakes/production/maple.voxlets --gpu --compare --edges 0.025,0.05,0.1 \
  --cutoff 0.5 --bilinear
```

The CLI labels RAMI materials `foliage` and `wood`, and the Procgena
fixture `card`. Without a recipe, it bakes only the RAMI foliage with a
scalar fit or a card with a directional fit. Add `--include-wood` for the
whole RAMI tree. The colours match the viewer's fixed green and brown.
Use the [library](#tagged-bake-options) for other sources and tag names.

Substitute `cross.json` → `cross.voxlets` or `branch.json` → `branch.voxlets`
to bake the crossed maple or the fir branch. Use matching `--mip` arguments
for the baker and viewer.

## Interactive viewer

```sh
cargo run --release --locked --example tree -- --specimen TICO5
cargo run --release --locked --example tree -- --specimen PISY5 --mode voxels
cargo run --release --locked --example tree -- --specimen single --isolated
```

See the [controls](../README.md#interactive-tree-viewer). The HUD reports
the projected diameter and finest voxel size, the fraction of samples assigned
to each representation, the finest resident level actually drawn for the
camera and shadows, and total resident field bytes. The counters come from
the last completed render preparation. Pass `--timings` to display smoothed
GPU time for the whole 3D view on adapters with timestamp queries. It uses
asynchronous readback. Use the paired stand replay below to measure
incremental foliage cost.

The default framing fits the specimen to the window. `--pixels` sets the
starting diameter and `--midpoint` starts halfway through the fade.
The viewer defaults to `--voxel-switch 1 --fade 0.5`. Above 1.25 physical
pixels per finest baked cell the mesh owns every sample. Below 0.75 px
the voxels do. The 10 cm linden crown reaches the midpoint at a projected
diameter of 146 px, the whole linden at 220 px and the 2.5 cm maple
card at 62 px. A finer bake allows a closer handoff.

`--switch 240` selects the previous diameter policy with a 120 px fade.
`--fade` specifies the full width in the chosen metric, defaulting to
half the midpoint. Set it to zero for a hard switch with hysteresis.
`--cell-pixels` independently selects the level within the voxel asset.
Use **L** or `--blend-levels` to try a second fade between adjacent voxel
levels. **F** controls the mesh transition independently. The
[visual quality report](visual-quality.md) gives the tradeoffs and
replay commands.

For a repeatable inspection, set the angle, light and framing once. Run
these commands from the repository root. The images use the same 1440 × 900
camera. Add `--show-ui` to record the HUD. `--isolated` hides wood and
ground and centres the camera on the foliage. Use `--bake PATH` to try an
alternate bake of the same model.

```sh
for mode in mesh auto voxels; do
  cargo run --locked --release --example tree -- --specimen TICO5 \
    --midpoint --mode "$mode" --angle 18 --sun 53 --capture "$mode.png"
done
```

The near path shares the RAMI shoot meshes and preserves both transform
nodes for each pine shoot. By default wood remains in a separate Bevy
hierarchy. Use `--whole-tree --bake PATH` with a [matching whole-tree bake](#bake-the-trees)
to include wood in the fade. In this mode **B** is disabled and
`--isolated` hides only the ground. The file carries no tag names, so
the host must pair the correct near geometry with each bake.
Sway lives in [example code](../examples/common/sway.rs). Two transforms
compose to an affine shear around the base. The mesh, wood and voxel
entities inherit the same movement. The renderer simply consumes Bevy's
`GlobalTransform` and the previous matrix for motion vectors.

## Add to a Bevy app

For a local checkout alongside your application, add the following to
your app's manifest. Leave out `features` if you already have baked assets.

```toml
[dependencies]
bevy = { git = "https://github.com/phayes/bevy", rev = "61e62ea87cfcea4537450f8ba0a26e5814431a27" }
bevy_lodlets = { path = "../bevy_voxlets", features = ["gpu-bake"] }

[patch.crates-io]
naga = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
wgpu = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
wgpu-types = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
```

LODlets needs a fork of wgpu, and a fork of Bevy's development version that
works with it. Copy the whole `[patch.crates-io]` section. Cargo ignores the one in the LODlets
manifest when LODlets is a dependency, and Bevy and LODlets must share
the same copy of wgpu.

Install `LodletsPlugin` after `DefaultPlugins`. Enable the normal Bevy PBR
and anti-aliasing features in the host. Put a baked asset under the host's
asset root, for example `assets/trees/linden.voxlets`.

```rust
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::Hdr,
    core_pipeline::prepass::{
        DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass,
    },
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
};
use bevy_lodlets::{Voxlet, VoxletAsset, LodletsPlugin};

fn main() {
    App::new()
        .insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins((DefaultPlugins, LodletsPlugin))
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands, assets: Res<AssetServer>) {
    commands.spawn((
        Camera3d::default(), Hdr, Msaa::Off, DepthPrepass, DeferredPrepass,
        NormalPrepass, MotionVectorPrepass, TemporalAntiAliasing::default(),
        Transform::from_xyz(0., 12., 65.).looking_at(Vec3::Y * 13., Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { shadow_maps_enabled: true, ..default() },
        Transform::from_xyz(1., 2., 1.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let tree: Handle<VoxletAsset> = assets.load("trees/linden.voxlets");
    for x in [-4., 4.] {
        commands.spawn((Voxlet::new(tree.clone()), Transform::from_xyz(x, 0., 0.)));
    }
}
```

Each placement uses its own transform, shadow flag, pixel
error and random identity. The default seed comes from the entity. For
repeatable scenes set `Voxlet::seed` to a distinct stable value per copy.
Sharing a seed between overlapping copies biases their joint coverage.

For a single-camera near transition, add
`VoxletHandoff::for_camera(camera, near_entity)` to the voxel entity.
The plugin manages a **separate sibling** holding exactly the geometry
in the bake. Keep any persistent geometry outside both siblings.
Use a distinct near subtree for each pair. If a mesh leaves the subtree
or the handoff changes owners, the next handoff update restores visibility
and fade tags that it still controls. Removing `VoxletHandoff` leaves
two independent objects. Hide or remove whichever one you no longer need.

The default is a hard switch at one physical pixel with ±10% hysteresis.
Projection uses the finest **baked** cell at the grid centre and the
larger horizontal or vertical pixel scale in the camera viewport. Zoom,
resolution and inherited affine transforms affect it. Residency changes
and `Voxlet::pixel_error` never move the mesh boundary.

Adjust `switch_pixels` to change that threshold. For a fixed projected
bounding sphere diameter use `VoxletHandoff::new(camera, near_entity, 240.)`.
`projected_pixels()` still reports the diameter and `projected_voxel_pixels()`
reports the finest cell. A missing CPU asset or an encoded coarsest mip
that exceeds the device buffer or binding limit keeps the near draw even
in forced voxel mode. Ordinary upload and residency budgets are soft for
this pinned level. For multiple cameras or an existing LOD chain, let the
host manage the switch.

For a complementary fade, give **every** mesh in the near subtree a
`MeshMaterial3d<VoxletFadeMaterial>`. This extends Bevy's `StandardMaterial`
and supports opaque surfaces and alpha-masked cards. Put all parts
under the near entity. Keep both that entity and the voxlet under a common
animated parent. The plugin manages `MeshTag` for the fading meshes, so
reserve it for that purpose. Ordinary materials retain a hard switch.

```rust
let handle = materials.add(VoxletFadeMaterial {
    base: StandardMaterial {
        double_sided: true,
        cull_mode: None,
        ..default()
    },
    ..default()
});
let near = commands.spawn((Mesh3d(mesh), MeshMaterial3d(handle), ChildOf(parent))).id();
commands.spawn((
    Voxlet::new(bake),
    VoxletHandoff::for_camera(camera, near).with_fade(0.5),
    ChildOf(parent),
));
```

The mesh and volume evaluate the same integer test before writing depth,
including in the shadow pass. If the volume owns a sample and misses, it
leaves a real hole. `HandoffMode` can force either endpoint for comparison.
Both constructors use hysteresis until you opt into a fade.

`VoxletSettings::sampling` defaults to `VoxletSampling::Auto`. Cameras
with `TemporalJitter` advance the optical and SGGX sample every frame.
Other cameras anchor it to each placement's projected grid origin. This
preserves the pattern on integer pans. Rotation, zoom and subpixel
motion can still move a ray to another cell. Force `Temporal` for a
custom accumulator, `Instance` for anchoring, or `Screen` for a fixed
screen pattern. The existing `temporal_sampling = false` capture switch
overrides the camera choice with `Screen`.

Both sides of each near transition keep their complementary integer
screen mask. Only temporal cameras advance its phase. Light views keep
their phase fixed and anchor optical samples independently. The previous
matrix stays available even when the near mesh owned every sample.

`shadow_lod_bias` scales the light's projected error metric by
`2^(-bias)`. The default is zero. A bias of one favors a mip twice as
coarse where available. Camera detail, mesh handoff and the asset
remain unchanged. A coarser light mip can alter transmission and contact
shadows, so test it on your assets.

`ShadowCache::Auto` admits a private reverse-depth layer after two
consecutive identical light views. Subsequent hits skip instance uploads,
scene-index construction and tracing for that light. A depth-tested
fullscreen triangle merges the layer with Bevy's current caster depth.
Moving mesh casters therefore remain live. The match includes the light
projection, viewport size, codec, traversal policy, field allocation
identity, selected mips, caster transforms, seeds and both fade masks.
Changing or removing a caster invalidates the layer. Camera-dependent
cascades can change on every frame and see no reuse. The cache bypasses
offset viewports, cut-based lights and layers beyond
a total 64 MiB of depth storage. Inspect `VoxletStats::cached_shadow_views`
and `shadow_cache_bytes` or select `ShadowCache::Off` for a fresh draw.

Whole models (`LodModel`) store their meshlet and voxel shadows
together in the same way, with a separate 64 MiB limit shared by all
cameras. Where a part is changing between meshlets and voxels, its
shadow follows the camera, so the layer is drawn again whenever the
camera moves.

Set `Voxlet::blend_levels` to `true` for a second, independent choice
between two adjacent voxel levels. The blend spans up to ±20% around
the projected cell limit. Closely spaced transitions meet at the
geometric midpoint. A missing partner gives the resident level full
ownership. Blending can add a second draw to a camera or cascade, so
the default keeps single-level hysteresis.

## Bake from application data

The default plugin needs no baker at runtime. Enable the `bake` feature for
Bevy mesh and image adapters or `gpu-bake` for both backends. The standalone
`voxlets` crate also works without Bevy. Both paths accept `Source`,
a set of triangle meshes, materials and affine placements.

```rust
use bevy::prelude::*;
use bevy_lodlets::{bake, VoxletAsset};

fn prepare(mesh: &Mesh, albedo: &Image, normal: &Image)
    -> anyhow::Result<bake::Prepared>
{
    let card = bake::card(albedo, Some(normal), 0, 0.5, true, true)?;
    bake::Source {
        materials: vec![card],
        meshes: vec![bake::mesh(mesh, 0)?],
        placements: vec![bake::Placement { mesh: 0, transform: Mat4::IDENTITY }],
    }.prepare()
}

fn bake_card(source: &bake::Prepared, gpu: &bake::GpuBaker)
    -> anyhow::Result<VoxletAsset>
{
    let settings = bake::Settings { fit: bake::Fit::Directional, ..default() };
    let field = gpu.bake(source, &[0.025, 0.05, 0.1], settings)?;
    Ok(field.into())
}
```

Create `GpuBaker::new(render_device.wgpu_device(), &render_queue)` once
and reuse it. It uses ray tracing hardware if the device was created with
`EXPERIMENTAL_RAY_QUERY` and its limits. `uses_ray_tracing` tells you whether it can. For CPU baking call `source.bake(edges, settings)`. Add the
result to `Assets<VoxletAsset>` directly or use `Voxels::write` with a
buffered writer. `GpuBaker::bake` waits for the GPU and copies the voxels back.
Run it offline or on a worker, away from the render schedule.
Card maps are single-layer RGBA8, linear or sRGB for colour and linear for
normals. Supply UV0, normals and tangents for mapped cards. This pass supports
nearest and bilinear sampling at an explicit mip, with wrapping. Continuous mip
selection remains open. These Bevy adapters need the CPU data of their meshes
and images.

To bake while drawing, or to keep the voxels on the GPU, use a job instead.
`GpuBaker::upload` takes a `Prepared` model from the CPU, and `GpuBaker::scene`
takes triangles that are already in GPU buffers.

```rust,ignore
let scene = gpu.scene(&input)?;
let mut job = gpu.start(&scene, &[0.025, 0.05, 0.1], settings)?;
// Once per frame:
if let Some(field) = job.advance()? {
    // `field.levels` holds the voxels in GPU buffers.
}
```

`GpuVoxels::encode` converts them to a smaller format on the GPU, and
`GpuVoxels::read` copies them back to the CPU to save.

### Tagged bake options

Use `BakeOptions` to share one policy between CPU and WESL. Choose
project-specific names and bind them by index in the input `Source`.
For example, exclude the material at index 0 except for the mesh at
index 3, a masked primitive that gets a directional fit.

```rust
use bevy_lodlets::bake::{BakeOptions, BakeTags, Fit, TagOptions};

let mut tags = BakeTags::default();
tags.materials.insert(0, "frame".into());
tags.meshes.insert(3, "screen".into());

let mut options = BakeOptions {
    edges: vec![0.025, 0.05, 0.1],
    ..Default::default()
};
options.tags.insert("frame".into(), TagOptions {
    include: Some(false), ..Default::default()
});
options.tags.insert("screen".into(), TagOptions {
    fit: Some(Fit::Directional), ..Default::default()
});
let plan = options.prepare(&source, &tags)?;
let cpu = plan.bake()?;
let gpu = plan.bake_gpu(&gpu_baker)?; // gpu-bake feature
```

- The library includes all geometry and uses a scalar fit by default.
  An explicit mesh tag replaces the material tag. Each unset field
  inherits `options.defaults`. Unbound and unknown names use the defaults.
  Tags only affect the bake and are independent of Bevy's `MeshTag`.
- `edges` starts with any positive cell size in source units. Each next
  edge must be exactly twice the previous one. `samples_per_axis` and
  `seed` apply to the entire asset. The default 8 × 8 pattern on three axes gives 192 rays
  per candidate cell. Excluded primitives contribute nothing to bounds,
  acceleration structures, upload or cache identity.
- A cell has one fit. Any accepted nearest hit requesting a directional
  fit selects three axis rates for the combined geometry. Masked-out
  hits have no vote. A purely scalar asset uses 20 bytes per occupied
  cell. A directional or mixed asset uses 24, repeating the scalar rate
  in all three lanes where appropriate. The file format is unchanged.
  Automatic fit selection, gap adjustment and split channels remain open.

The CLI reads `--config` YAML via the optional `voxlets/serde`
feature. Start with [foliage only](../tools/bake/foliage-only.yaml) or
[whole tree](../tools/bake/whole-tree.yaml). Explicit `--edges`, `--samples`,
`--seed` and `--include-wood` override the recipe. `--fit scalar` or
`--fit directional` forces that fit for every included tag. Unrecognised
fields fail to load. For a pine use `--edges 0.05,0.1,0.2` with either recipe.

### Data flow

1. Build a search tree for each mesh and one for the placements, on the GPU
   or the CPU depending on the baker. Placements reference their mesh's tree
   through their inverse transforms, so the bake never duplicates repeated
   pine shoots. A conservative bounds pass selects candidate cells per grid.
   The GPU sorts triangles by position and joins neighbours. The CPU uses
   binned surface-area splits for placements and reused meshes, and cheaper
   median splits for meshes placed once.
2. For every requested edge, trace the original geometry again. A WESL
   overlap pass lists up to 32 candidate faces per cell. An overflow
   uses the full BVH. A workgroup of 64 threads processes one candidate
   cell using Nibe's triangle intersection. Each axis gets an
   8 × 8 jittered grid by default. Rejected texels leave the ray open.
   Accepted hits supply projected-area-corrected colour and normal moments.
   Geometry determines visibility independently of shading normals.
3. The GPU reduces the observations, fits scalar or three-axis extinction,
   factors the regularised SGGX moment and packs the cell. It then drops
   empty cells and builds the sparse block directory. Only totals and bounds
   come back to the CPU, unless you save the voxels. CPU baking uses Rayon and a separate intersection implementation. The
   two estimators can differ on edge hits and floating-point rounding.
4. Each level covers its predecessor with a shared lower corner and
   twice the cell edge. Round up to whole 4³ blocks on the upper faces.
   Both bakers compare adjacent levels against new oblique source rays,
   including alpha tests, and store one score per parent block. A bake that
   needs a larger GPU buffer than the device allows is an error. Use larger
   voxels, split the model or bake on the CPU. See [GPU baker performance](baker-performance.md) and the
   [shared-mip experiment](mip-cuts.md).
   A `.voxlets` file starts with `VOXLETS`, version byte 1, a 16-byte
   fingerprint of the source and settings (128-bit XXH3) and a
   little-endian level count. The fingerprint tells files apart but offers no
   protection against tampering. Each
   36-byte directory entry holds origin, edge, dimensions, fit and word
   count. The fields follow from finest to coarsest. Each 4³ block has
   two mask words and a base record offset. Active cells occupy 20 or
   24 bytes. The file ends with one `f32` error per parent block, in
   adjacent-pair order. The last level has no parent. The loader requires
   the full chain and validates its alignment and error counts.
5. Bevy loads the asset into CPU memory. The render world coalesces camera
   and light requests and uploads complete levels per unique asset. It
   pins the active coarse fallbacks and caches unused levels for up to
   120 frames. The default 4 MiB upload and 128 MiB field budgets are soft
   for coarse fallbacks. A single large refinement can progress on an
   otherwise idle frame. `VoxletStats` in the render world reports pinned
   excess, unavailable bindings, fallback draws, field and instance bytes.
   Cuts reuse the ordinary child and parent buffers. A separate table
   holds one word per parent block. Changing tolerance replaces only
   that table. The field budget includes `cut_table_bytes`. Check
   `missing_cut_parents` and `deferred_cut_tables` for draws that stayed
   on their selected mip. A zero tolerance requires no table. When no
   instance in a batch can substitute an occupied region, the ordinary
   shader handles that batch. `fine_only_instances` counts these draws
   and terminal or zero-tolerance draws. Scene indices report their own
   memory costs. Indexed views bind the same storage as direct draws.
   Set `VoxletSettings.encoding` to `VoxletEncoding::Compact` to reduce
   resident bytes, or keep `Original` for the existing precision and speed.
   The optional `sparse_directory` trades an extra lookup for empty brick
   savings. See [field budgets and peak memory](memory.md) and the
   [cut study](matched-cuts.md).
6. The renderer projects occupied cell faces for each selected mip.
   Cuts keep the full region so a parent cannot be clipped by a tighter
   child bound. Direct draws batch by view, handle and level. Busy views
   can [share candidates](scene-traversal.md) across these batches.
   Primary rays clip at the current opaque depth by default. Each
   placement contributes an independent optical sample along its local ray. Traversal skips empty blocks and uses exact segment lengths inside
   active blocks. The nearest surviving hit supplies reverse depth, native
   PBR material, normal and velocity. Cascades have their own projected
   cell sizes and light-space samples. The plugin updates the sampled depth
   copy before deferred lighting.

The Bevy deferred path writes one surface per pixel with `Msaa::Off`.
A forward MSAA host can import `voxel_view::packet` from the same WESL source.
It walks the centre ray once with four stratified optical thresholds.
Pass the farthest reverse-Z limit, then depth-test each lane separately.
Use `voxels::sample_normal` with the winning lane, seed and encoding flags
to stratify SGGX directions. `voxel_view::trace` is the scalar equivalent.
`tiles::insert_rect` and `tiles::candidate` share the buffer layout in
`voxlets::tiles`. A host clears the [header prefix](scene-traversal.md#tile-storage-per-view)
before binning, reads the lists in a separate pass and falls back to direct draws when `bins[0]`
is nonzero.

WESL compilation uses the pinned Nibe dependency in `voxlets_shaders`.
The camera uses Nibe's mask rank, orthonormal basis and cosine sampling
with the stored Cholesky factor. No sibling checkout is required.

## Evidence and limits

### Bevy integration

On the Apple M1 Max, `check` read back a 128 × 128 orthographic camera,
normalised motion, the deferred material, pass ID, depth snapshot and a
directional shadow. Identical 50%-transmitting layers have an analytic
sky fraction of `0.5^n` when sampled independently.

| Layers | Expected sky | Measured sky |
| ---: | ---: | ---: |
| 1 | 50% | 49.90% |
| 2 | 25% | 25.05% |
| 4 | 6.25% | 6.00% |
| 9 | 0.195% | 0.13% |

Reversing creation order preserved camera and shadow depth. Mirroring
and local depth scaling preserved the expected distribution. A 0.125
screen-width translation moved 7,183 foreground hits by the expected
amount. The foreground mesh retained depth and colour. The test also
covers near switching, missing assets, cold uploads, delayed refinement
and eviction under a reduced field budget. It checks complementary
ownership pixel by pixel through a reversal, including the shadow map.
It also checks parent motion on the first voxel frame after a mesh-only
frame and removes a level during a blend.

An early Metal capture showed unintended emissive values. The renderer
now passes both middle G-buffer words through the instance record. A
diagnostic readback verified zero emission and the intended material
properties across all 130,202 hits in one 64-tree frame. The headless
check tests the packed words on every covered pixel.

### Bake comparison

The CLI compares the three axis transmittances `exp(−k h)` across the
union of nonempty cells. These are CPU versus GPU implementation checks.
Agreement alone cannot establish that the field matches the original tree.

| Specimen | Edges in cm | Occupancy disagreements by level | Largest mean absolute difference across levels |
| --- | --- | --- | ---: |
| Linden | 10, 20, 40 | 0, 0, 0 | 0.0000030 |
| Pine | 5, 10, 20 | 3, 0, 0 | 0.0000857 |
| Whole linden, scalar | 10, 20, 40 | 0, 0, 0 | 0.0000078 |
| Whole linden, directional leaves and scalar wood | 10, 20, 40 | 0, 0, 0 | 0.0000078 |
| Whole pine, scalar | 5, 10, 20 | 1, 0, 0 | 0.0000572 |
| Maple card with bilinear filtering, mip 0 | 2.5, 5, 10 | 0, 0, 0 | < 0.0000001 |

The bilinear card sweep included the single maple, crossed pair and fir
branch at authored mips 0, 3 and 6. All 27 grid comparisons agreed on
occupancy. The largest mean absolute transmittance difference was
0.0000118 on the crossed pair. Its peak individual difference was 0.0155642.

For the whole pine the GPU alone accepted one ray of 192 in finest
cell `(47, 256, 31)`, giving 23,220 occupied cells versus 23,219 on CPU.
The peak absolute axis difference across that level was 0.0208333.

The foliage-only pine had 15,266 occupied GPU cells on its finest grid. Its largest individual
axis discrepancy was 0.0156251. Keep tolerances for edge hits and half
precision. The analytic tests also compare albedo and all six packed
Cholesky coefficients, including a mirrored, rotated card.

### Release GPU replay

```sh
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets bakes/production/pine.voxlets \
  --pairs 300 --capture bakes/production/grove.png
```

Metal on an Apple M1 Max, Bevy 0.20.1, 1920 × 1080, TAA and two
1024² directional cascades. The scene is a diagnostic array of 64 moving
crowns sharing two assets. Size denotes the nominal maximum projected
grid extent at the initial pose. Each empty and populated replay gets
48 warmup frames. The GPU interval starts before the Core3d prepass and shadows and
ends after postprocessing. The optional image capture uses an extra
frame. Values below are median / p95 milliseconds. Incremental values use
the 300 paired differences, with frames paired by trajectory position.

| Run | Empty view | With foliage | Incremental | Resident field bytes |
| --- | ---: | ---: | ---: | ---: |
| 150 px | 1.411 / 2.793 | 6.980 / 8.268 | **5.533 / 6.849** | 1,453,072 |
| 108 px | 1.384 / 2.561 | 4.352 / 5.840 | **2.941 / 4.535** | 1,453,072 |
| 108 px, `--spacing 0.42` | 1.346 / 2.416 | 4.549 / 6.007 | **3.153 / 4.593** | 1,453,072 |
| 108 px, `--no-shadows` | 1.341 / 2.161 | 3.383 / 4.598 | **2.018 / 3.305** | 1,164,504 |
| 108 px, `--cell-pixels 3` | 1.333 / 2.117 | 3.358 / 4.703 | **2.010 / 3.285** | 350,944 |
| 43 px | 1.395 / 3.919 | 1.688 / 2.959 | **0.286 / 1.600** | 167,520 |
| 16 px | 1.327 / 2.327 | 1.504 / 2.903 | **0.174 / 1.578** | 62,376 |

The **2 ms incremental p95 target remains open at 108 px**. The 43 and
16 px runs met it in this scene. Disabling foliage shadows still missed at
108 px. A coarser grid reduced cost, but needs a matched quality check
before changing the default. The empty view itself had variable tail
latency. Repeat on target hardware before adopting a switch threshold.

The 108 px run used 49,152 bytes of instance records in addition to its
six shared level buffers. The counters cover logical buffer sizes. They
exclude driver allocations, transient copies, common Bevy render targets
and pipeline storage. Neither peak memory nor the full application frame
budget has been certified. CPU work and a GPU wait for reading timestamps
are outside the GPU interval.

### Next checks

- Follow up the [production viewer measurements](visual-quality.md).
  Resolve light gap and moving brightness errors. Check unseen and mixed
  crowns against supersampled geometry, then compare the host's actual
  lower mesh or impostor. Assess live meshlet handoff on capable hardware.
- Profile primary traversal, shadow traversal and the refreshed depth copy.
  Test independent light quality settings and a larger variety of assets.
  Keep continuous integration in the lab for checking the expectation.
- Exercise real-world wind, camera cuts, multi-camera switching, streaming
  pressure and GPU-only procedural sources. The examples apply a shared
  transform per tree. The CPU loader reads all levels before GPU residency management.
- Qualify other graphics backends. The current compatibility code targets
  the deferred layout of the Bevy revision in `Cargo.toml`. Forward rendering, MSAA and direct meshlet
  visibility writes are outside this implementation.

## Asset replacement and streaming checks

Use `AssetServer::reload` to request a replacement at the same path.
Bevy retains the last successfully loaded asset if decoding a replacement
fails. Removing the asset from `Assets<VoxletAsset>` relinquishes all camera
and shadow samples to the matching near mesh until data arrives again.

`VoxletStats::unloaded_instances` counts visible placements with neither
a loaded CPU asset nor a near fallback, once per entity before view culling.
`missing_instances` counts view-instance pairs whose requested mips and
fallbacks exceed GPU binding limits. `fallback_instances` records draws
that still have a usable mip. A pinned mip may exceed the soft budget,
reported as `pinned_excess_bytes`.

Run `cargo test --locked --test lifecycle` for ownership and file-backed
reload tests. The native `check` example additionally compares camera and
cascade samples during reload, three cycles of eviction and recovery with
a shared asset, and the final release of field, index and cached shadow data.

## Validation commands

To check installation, run `python3 tools/ci/consumer.py` from a checkout.
It builds the [documented app](#add-to-a-bevy-app) in a temporary directory
with fresh dependency resolution, first with plugin defaults and then with
`gpu-bake`. No window, GPU or tree files are needed. The host uses Bevy's
default features, including audio and windowing. For the Linux packages see
the [downstream CI job](../.github/workflows/ci.yml). Pass `--rev` followed
by a public commit or release tag to verify that Git dependency. It must
contain the `bevy_lodlets` package, so `v0.0.1` and older ones don't work.

Run the following checks in the workspace.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
cargo test --locked --workspace --all-features --lib --bins --tests
cargo test --locked -p bevy_lodlets --all-features --examples
cargo test --locked --workspace --all-features --doc
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
```

Run the native GPU checks separately. The final reference test needs
both RAMI fixtures.

```sh
cargo run --release --locked --all-features --example check
cargo test --locked -p voxlets --features gpu --test contract -- --ignored
cargo test --locked -p meshlets -p voxlets -p lodlets --all-features --test example -- --ignored
cargo test --release --locked -p voxlets_reference --lib -- --ignored
```

The GPU regression uses a 64-thread workgroup and eight storage bindings.

On a machine with more than one GPU, set `WGPU_BACKEND` (`vulkan`, `dx12` or
`metal`) and `WGPU_ADAPTER_NAME` (part of the GPU's name). The baker tests and the
[far mesh tests](proxy-meshes.md#validation) stop if no GPU has that name. Bevy programs use the default GPU instead, so check the
`AdapterInfo` line they print.

## Graphics backends

Metal on the M1 Max is the reference. These are the results so far on Vulkan and
Direct3D 12, tracked in [issue 15](https://github.com/phayes/bevy_voxlets/issues/15).
They cover one GPU and one driver. The Vulkan and Direct3D 12 results were measured
with Bevy 0.20.1 and wgpu 30.0.2, before the move to wgpu 31, and haven't been
repeated since.

| | Metal | Vulkan | Direct3D 12, DXC | Direct3D 12, FXC |
| --- | --- | --- | --- | --- |
| GPU | Apple M1 Max | RTX 3050 Laptop | RTX 3050 Laptop | RTX 3050 Laptop |
| Headless `check` | Pass | Pass | Pass | Pass, without `RayQuery` |
| GPU baker tests | Pass | Pass | Pass | Pass, slow to start |
| `RayQuery` traversal | Pass | Pass | Pass | Unavailable |
| `forest --check-queries` | Pass | **Fails** | Pass | Unavailable |
| Method comparison images | Pass | Pass | Pass | Pass, without `RayQuery` |
| `handoff --capture` images | Pass | Pass | Pass | Pass |
| `streaming --check` | Pass | Pass | Pass | Pass |
| Streamed Ridge replay | Pass | Pass | Pass | Not run |
| Far mesh tests | Pass | Pass | 11 of 12 pass | Unsupported |
| Ridge far mesh capture | Pass | Pass | Pass | Unsupported |

The Windows results used Windows 11 (build 26300), NVIDIA driver 621.47, DXC
1.8.2502 and wgpu 30.0.2 on 22 December 2026, except that the streaming results
on Vulkan used driver 566.07. The headless check ran at commit `b7a0961` and the
baker tests at `5f0150b`. The Metal result for
`forest --check-queries` is from [an earlier run](forest.md#ray-query-check-and-reproduction).

| Limit | Metal | Vulkan | Direct3D 12 |
| --- | ---: | ---: | ---: |
| Largest buffer | 4 GiB | 4 GiB | 2 GiB |
| Largest storage binding | 4 GiB | 2 GiB | 2 GiB |

All three offer timestamp queries, and ray queries when Direct3D 12 uses DXC.

**Images.** On the RTX 3050, ray queries gave exactly the same pixels as direct
draws in the dense grove, the stacked gratings and 13 frames of the moving forest
walk. So did tile lists, except that up to 11 of 2 million pixels differed in five
walk frames on Vulkan and FXC. The same `.voxlets` files, baked on the Mac, loaded
on every backend. Between Metal and the RTX 3050, at most 0.09% of pixels in any
frame differed by more than 5 of 255. Between Vulkan and Direct3D 12 it was
0.011%, and between DXC and FXC 0.010%.

**Handoff demo.** With `--capture`, the demo saves the mesh, the voxlets, a
half-faded view and a distant view without opening a window. At most 0.008% of
pixels differed by more than 5 of 255 between any two backends compared. The demo
also opened and ran in a window on Vulkan and Direct3D 12 with DXC, without errors
in the log. Its controls were not tested there.

**Direct3D shader compilers.** Bevy uses the older FXC compiler unless it finds
`dxcompiler.dll`. FXC has no ray queries, so `RayQuery` falls back to direct
draws. The two baker tests took 77 seconds with FXC and 4 with DXC. To choose DXC,
set `WGPU_DX12_COMPILER` to the full path of `dxcompiler.dll`. Or put that file
beside the program or on the `PATH`, and set `WGPU_DX12_COMPILER=dxc`.

**Far mesh baking.** Direct3D 12 needs DXC. FXC cannot compile the painting
shaders. With DXC, one test failed because wgpu mistranslates shaders that
receive subgroup values inside a struct. wgpu 31 still has this bug. It affects only the optional
`Subgroups` and `ReduceSubgroups` ways of queueing rays, which the baker does not
use by default. The Ridge captures from Vulkan and Direct3D 12 differed by more
than 5 of 255 in 0.0001% of pixels, and those from Metal and Vulkan in 0.04%.

**Ray queries on Vulkan.** wgpu 30.0.2 has a bug that can reject a box hit
nearer than one already found ([gfx-rs/wgpu#10698](https://github.com/gfx-rs/wgpu/pull/10698)).
It is the likely cause of the failed query probe, where one ray stopped at 77.0
cells instead of 60.3. The `RayQuery` renderer keeps its own nearest hit, and its
images were correct. The wgpu 31 fork used now includes the fix, but the probe
hasn't been run again on Vulkan.

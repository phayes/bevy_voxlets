# Using LODlets in Bevy

This guide covers installation, the voxel baker, the checks and the graphics backends. To make
and draw models, start with [combined models](models.md). To use LODlets without Bevy, see
[build your own renderer](renderer.md).

## Add to a Bevy app

LODlets needs a fork of wgpu, and a fork of Bevy's development version that works with it. For a
checkout beside your application, add this to your app's manifest:

```toml
[dependencies]
bevy = { git = "https://github.com/phayes/bevy", rev = "61e62ea87cfcea4537450f8ba0a26e5814431a27" }
bevy_lodlets = { path = "../lodlets" }

[patch.crates-io]
naga = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
wgpu = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
wgpu-types = { git = "https://github.com/phayes/wgpu", rev = "ba116ff27b49ae2f2a50069fc5096b26d9cca651" }
```

Copy the whole `[patch.crates-io]` section. Cargo ignores the one in LODlets' own manifest when
LODlets is a dependency, and Bevy and LODlets must share one copy of wgpu.

Then add `LodletsPlugin` after `DefaultPlugins`, and put a [baked model](models.md#bake-a-tagged-model)
in your app's asset folder. This one is `assets/trees/linden.lodlets`.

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
use bevy_lodlets::{LodModel, LodModelAsset, LodletsPlugin};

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
    let tree: Handle<LodModelAsset> = assets.load("trees/linden.lodlets");
    for x in [-4., 4.] {
        commands.spawn((LodModel::new(tree.clone()), Transform::from_xyz(x, 0., 0.)));
    }
}
```

- **The camera needs all four prepasses and no MSAA.** Temporal anti-aliasing (TAA) is optional.
  It smooths the grain of voxels and of parts that are changing to voxels.
- **Directional lights can cast shadows** of models. Point and spot lights can't yet
  ([issue 6](https://github.com/phayes/lodlets/issues/6)).
- **Each copy gets its own random pattern,** so that overlapping voxels don't hide each other
  exactly. It comes from the entity. For the same image every time, set `LodModel::seed` to a
  different number for each copy.

`LodDrawSettings` has a few settings for all cameras: how the random pattern changes between
frames, whether shadows are stored for reuse, whether to skip voxels behind other objects, and how
many passes the voxels of dense crowds take. The defaults suit most apps. On Apple's GPUs, try
[`voxel_passes: 1`](dense-crowds.md#how-many-passes) in open landscapes.

### Voxels without triangles

`LodModel` also loads `.voxlets` files. These hold only voxels, for things that are never seen up
close. The [voxel baker](#bake-only-voxels) makes them.

```rust,ignore
commands.spawn(LodModel::new(assets.load("trees/linden.voxlets")));
```

## Try the examples

| Example | Shows | Needs |
| --- | --- | --- |
| [`model`](models.md#try-it) | A bush and a rock, or a tree grown on the GPU | Nothing |
| [`ridge`](../README.md#wooded-ridge) | A walk through a forest that loads voxels as you move | The [two trees](test-assets.md#rebuild-the-pair) |
| `grove` | A crowd of trees made only of voxels, for measuring speed | [Baked trees](#bake-the-trees) |
| `check` | Nothing on screen. It [compares images](#validation-commands) | Nothing |

## Bake only voxels

Most apps should [bake a combined model](models.md#bake-a-tagged-model) instead. Use the `voxlets`
library directly for voxels alone, or to add a baker to your own tools.

### Bake the trees

`voxlets_cli` is a small command for this project's test models. [Prepare the two
trees](test-assets.md#rebuild-the-pair), then bake their leaves and draw them:

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/rami/TICO5.glb \
  bakes/production/linden.voxlets --gpu --edges 0.1,0.2,0.4 \
  --next assets/local/rami/PISY5.glb \
  bakes/production/pine.voxlets --gpu --edges 0.05,0.1,0.2
cargo run --release --locked --example grove -- \
  bakes/production/linden.voxlets bakes/production/pine.voxlets
```

- `--edges` lists the voxel sizes, finest first. Each must be twice the one before.
- `--gpu` uses the high-performance GPU on a machine with more than one, and prints its name. It
  uses the GPU's ray tracing hardware if wgpu offers it, which
  [makes crowded trees much faster to bake](baker-performance.md#ray-tracing-hardware). Add
  `--no-ray-tracing` to turn that off. Without `--gpu`, the CPU bakes.
- `--next` starts another bake that shares the GPU device and its compiled shaders.
- `--include-wood` adds the trunk and branches.
- `--compare` also bakes on the CPU and prints how much the results differ.
- `--config` reads settings from a YAML file, such as [foliage only](../tools/bake/foliage-only.yaml)
  or [whole tree](../tools/bake/whole-tree.yaml). Other options replace the ones in the file.

It can also bake the [Procgena cards](../tools/stage4/README.md), which are flat leaves cut out by
a texture. Set `--cutoff` to match the source material.

```sh
cargo run --release --locked -p voxlets_cli -- assets/local/cards/single.json \
  bakes/production/maple.voxlets --gpu --compare --edges 0.025,0.05,0.1 \
  --cutoff 0.5 --bilinear
```

### Bake from application data

The baker takes a `Source`: triangle meshes, their materials and where to place them.
`bevy_lodlets::bake` converts Bevy's meshes and images, whose data must still be in main memory.

```rust
use bevy::prelude::*;
use bevy_lodlets::{Voxels, bake};

fn prepare(mesh: &Mesh, albedo: &Image, normal: &Image) -> anyhow::Result<bake::Prepared> {
    let card = bake::card(albedo, Some(normal), 0, 0.5, true, true)?;
    bake::Source {
        materials: vec![card],
        meshes: vec![bake::mesh(mesh, 0)?],
        placements: vec![bake::Placement { mesh: 0, transform: Mat4::IDENTITY }],
    }
    .prepare()
}

fn bake_card(source: &bake::Prepared, gpu: &bake::GpuBaker) -> anyhow::Result<Voxels> {
    let settings = bake::Settings { fit: bake::Fit::Directional, ..default() };
    gpu.bake(source, &[0.025, 0.05, 0.1], settings)
}
```

- **Make one `GpuBaker` and reuse it,** with `GpuBaker::new(render_device.wgpu_device(),
  &render_queue)`. It uses ray tracing hardware if the device was created with
  `EXPERIMENTAL_RAY_QUERY` and its limits. `uses_ray_tracing` tells you.
- **To bake on the CPU,** call `source.bake(edges, settings)`.
- **To save the voxels,** call `Voxels::write` with a buffered writer.
- **`GpuBaker::bake` waits for the GPU,** so call it on a thread of its own.
- **Textures are single-layer RGBA8.** Colour can be linear or sRGB, and normal maps must be
  linear. Meshes with a normal map need texture coordinates, normals and tangents.

To bake while drawing, or to keep the voxels on the GPU, use a job instead. `GpuBaker::upload`
takes a `Prepared` model, and `GpuBaker::scene` takes triangles that are already in GPU buffers.

```rust,ignore
let scene = gpu.scene(&input)?;
let mut job = gpu.start(&scene, &[0.025, 0.05, 0.1], settings)?;
// Once per frame:
if let Some(field) = job.advance()? {
    // `field.levels` holds the voxels in GPU buffers.
}
```

`GpuVoxels::encode` converts them to the [smaller format](memory.md#the-compact-format) on the GPU,
and `GpuVoxels::read` copies them to the CPU to save.

### Tagged bake options

`BakeOptions` can treat parts of a `Source` differently. Name them with tags. This leaves out
material 0, except on mesh 3:

```rust,ignore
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
let gpu = plan.bake_gpu(&gpu_baker)?;
```

- A mesh's tag replaces the tag of its material. Fields that a tag doesn't set come from
  `options.defaults`, which include everything with a scalar fit.
- `samples_per_axis`, `seed` and `solid` apply to the whole bake. By default, 192 rays measure
  each voxel, 64 along each axis.
- A voxel has one fit. It is directional if any surface that a ray hit in it asks for that.

## How a bake works

1. **Build a search tree** for each mesh and one for the placements, so that rays find triangles
   quickly. Repeated meshes, such as the twigs of a pine, share one tree.
2. **Trace rays through every voxel that might hold something,** separately for each voxel size.
   Where a texture has a hole, the ray goes on. The hits give the voxel's density, its average
   colour and the spread of its surface directions.
3. **Drop empty voxels** and store the rest in blocks of 4 × 4 × 4.

A bake that needs a larger buffer than the GPU allows is an error. Use larger voxels, bake on the CPU
or split the model. For a combined model, set `split` and `merge: false`, or the whole part is baked
at once as well. See [GPU baker performance](baker-performance.md).

The CPU and GPU bakers are separate implementations, and their results
[agree closely](baker-performance.md#agreement-with-the-cpu) but not exactly.

## Validation commands

Run these from a checkout. None of them needs a GPU or downloaded models.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
cargo test --locked --workspace --all-features --lib --bins --tests
cargo test --locked -p bevy_lodlets --all-features --examples
cargo test --locked --workspace --all-features --doc
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
python3 tools/ci/libraries.py
python3 tools/ci/consumer.py
```

`libraries.py` checks that the libraries don't depend on Bevy. `consumer.py` builds the
[app above](#add-to-a-bevy-app) in a temporary folder. Add `--rev` and a public commit to test that
version from GitHub instead. It must contain the `bevy_lodlets` package, so `v0.0.1` and older ones
don't work.

These need a GPU, but open no window:

```sh
cargo test --locked -p meshlets -p voxlets -p lodlets --all-features -- --ignored
cargo run --release --locked --example check
```

`check` draws scenes with the plugin and compares them with images from Bevy's own renderer, from a
tracer on the CPU, or from a second way to draw the same thing. To run only some parts, list them in
`CHECK_PARTS`, such as `CHECK_PARTS=moves,hidden`.

The CPU [visibility reference](reference.md) has a test that needs both trees:

```sh
cargo test --release --locked -p voxlets_reference --lib -- --ignored
```

On a machine with more than one GPU, set `WGPU_BACKEND` (`vulkan`, `dx12` or `metal`) and
`WGPU_ADAPTER_NAME` (part of the GPU's name). The library tests stop if no GPU has that name. Bevy
programs use the default GPU instead, so check the `AdapterInfo` line that they print.

## Graphics backends

LODlets is developed on Metal, on an Apple M1 Max. **The current renderer hasn't been fully tested
on Vulkan or Direct3D 12 yet.**

The table has older results, from 22 December 2026. The baker and the far mesh painter have changed
little since then, but the renderer in the first row has been [replaced](old-path.md).

| | Metal | Vulkan | Direct3D 12, DXC | Direct3D 12, FXC |
| --- | --- | --- | --- | --- |
| GPU | Apple M1 Max | RTX 3050 Laptop | RTX 3050 Laptop | RTX 3050 Laptop |
| Original renderer, `check` | Pass | Pass | Pass | Pass |
| GPU baker tests | Pass | Pass | Pass | Pass, slow to start |
| Far mesh tests | Pass | Pass | 11 of 12 pass | Unsupported |

The Windows results used Windows 11, NVIDIA driver 621.47, DXC 1.8.2502, Bevy 0.20.1 and wgpu
30.0.2.

| Limit | Metal | Vulkan | Direct3D 12 |
| --- | ---: | ---: | ---: |
| Largest buffer | 4 GiB | 4 GiB | 2 GiB |
| Largest storage binding | 4 GiB | 2 GiB | 2 GiB |

**Direct3D 12 needs the DXC shader compiler for far meshes.** Bevy uses the older FXC compiler unless
it finds `dxcompiler.dll`, and FXC can't compile the shaders that paint far meshes. It is also slow:
two baker tests took 77 seconds with FXC and 4 with DXC. To choose DXC, set `WGPU_DX12_COMPILER` to
the full path of `dxcompiler.dll`. Or put that file beside the program or on the `PATH`, and set
`WGPU_DX12_COMPILER=dxc`.

The far mesh test that failed uses subgroup values inside a struct, which wgpu translates wrongly
for Direct3D 12. wgpu 31 still has this bug. It affects only the optional `Subgroups` and
`ReduceSubgroups` ways of queueing rays, which aren't used by default.

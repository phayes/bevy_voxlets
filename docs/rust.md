# Plan, bake and save models on the CPU

`lodlets` needs no shader compiler, engine or GPU. With a checkout beside your
app, add these dependencies.

```toml
[dependencies]
lodlets = { path = "../lodlets/crates/lodlets" }
glam = "0.34"
anyhow = "1"
```

For a quick bake, supply an indexed triangle and two voxel sizes in model units.
This example encodes the result as a one-part `.lodlets` file and reads it back in memory.

```rust
use glam::Vec3;
use lodlets::{ModelFile, StoredVoxels};
use lodlets::bake::{Material, Settings, Source, Vertex};

fn main() -> anyhow::Result<()> {
    let triangle = Source::single(
        [Vec3::ZERO, Vec3::X, Vec3::Y].map(Vertex::at).to_vec(),
        vec![[0, 1, 2]],
        Material::opaque(Vec3::ONE),
    );
    let prepared = triangle.prepare()?;
    let voxels = prepared.bake(&[0.125, 0.25], Settings::default())?;
    assert_eq!(voxels.levels().len(), 2);
    println!("{} occupied cells", voxels.levels()[0].occupied());

    let model = ModelFile::from_voxels(StoredVoxels::new(&voxels, false))?;
    let bytes = model.to_bytes()?;
    assert_eq!(ModelFile::from_bytes(&bytes)?, model);
    Ok(())
}
```

## Read and write `.lodlets` files

Use `model.save(path)` and `ModelFile::read(path)` on disk, or `model.write(out)`
for any `std::io::Write` destination. Pass `true` to `StoredVoxels::new` to
compact the finer levels. The same reader handles triangle-only and mixed models.

Inspect `layout()`, `vertices()`, `colors()`, `lods()`, `voxels()` and `images()`
or assemble a model from baked data with `ModelFile::new`. Rust validates
the meshlet hierarchy, table and stream sizes. It preserves the compressed
triangle lists so you can rewrite the file without unpacking them.
Building and unpacking meshlets use [the wgpu toolkit](renderer.md).

For large files, [open a range source](renderer.md#load-a-model) with
`ModelFile::open`. It reads the meshlets and coarse voxels up front. Fetch a
finer level with `level.read().await?` and call `decode` on the result to
check the field and receive its bytes in order. Discard those bytes if decoding
fails. To save a complete copy, start with `read` or `from_bytes`.

## Plan a model and move the camera

Run the [complete example](../crates/lodlets/examples/plan.rs) with
`cargo run -p lodlets --example plan`. It builds a model, prints the plan,
bakes its voxel part and checks three views at 16, 32 and 64 units.

1. Put geometry in `SourceModel`. Its `ModelScene` describes surfaces, materials
   and placements. Resolve tags with `ModelPlan::new`. Each part uses triangles,
   voxels or both. `ModelLayout` describes the baked arrangement.
2. Use `Part::source` for parts that need voxels. A prepared source exposes a
   borrowed `view()` of its validated inputs. The `parallel` feature enables
   Rayon for CPU baking. Enable `import` for glTF, tangents and YAML.
3. Track placed objects with `Scene`. Keep object and view IDs stable, and call
   `advance` once per frame before evaluating any camera.
4. Supply `handoff::Resident` or implement `handoff::Levels`. A decision of
   zero gives triangles every sample. `rules::ALL` gives them all to voxels.
   Resolve `rules::UNDECIDED` with the [shader handoff](shaders.md#own-each-sample-once).
   The `selection` module also exposes meshlet limits and voxel budgeting.

# Far LOD with projection-painted Surface Nets

The selected chain is **original mesh → individual Voxlets → textured
mesh**. Each far mesh represents a caller-defined set of placements.
The GPU reads the coarsest resident Voxlets directly, generates a shared
vertex lattice with indexed faces, then paints a relightable material
atlas. Drawing the result uses rasterization and texture reads. There
is no intermediate 3D bake or meshlet requirement.

[Wooded Ridge](wooded-ridge.md) exercises this chain in Bevy. The
[projection study](projection-study.md) covers the image comparisons.
The far path is opt-in. The ordinary plugin keeps its rendering defaults.
The standalone GPU baker requires a sibling checkout of the private
Pecania repository. The main workspace builds independently.

## From resident fields to a draw

`tools/proxies` exposes the wgpu 30 renderer and baker. It links the
existing WESL field walker with the `voxlet_proxy` specialization. Create
a `Renderer` once per target, input encoding and simultaneous view. Supply
a world-space camera and light with `set_view` once per submission in the
diagnostic renderer. Use a physical viewport matching the render pass.
Reverse Z and reflected tile frames are supported.

The host chooses the membership, bounds, rigid tile frame, support
resolution and material resolution. Source placements can have general
invertible affine transforms. Choose a positive extent and a cell count
divisible by four in each dimension. Include every contributor to the
group and enclose it completely. The Ridge's 32-unit partition and
2-unit pitch are scene choices. Its groups can overlap in space, but
each placement belongs to one group. Changing camera scale changes
selection. It does not invalidate cached geometry or materials.

For a serial stream, reuse one `Painter::new(device, packed).serial()`.
Use a separate painter per concurrently encoded stream. The following
sketch shows a three-view preview and a seven-view refinement.

```rust
let settings = Settings { spacing, batch: 4, ..Default::default() };
let mut job = painter.unpainted(
    device, &renderer, &mut first, tile, quality, resident, Source::Queue, settings,
)?;
while job.completed_views() < 3 {
    job.advance_batch(&mut first, 3 - job.completed_views())?;
}
let preview = job.snapshot(&mut first, Fit::Axes, false)?;
queue.submit([first.finish()]);

// The caller can defer this work to a later frame.
while job.completed_views() < 7 {
    job.advance_batch(&mut second, 7 - job.completed_views())?;
}
let finished = job.snapshot(&mut second, Fit::Quadratic, false)?;
queue.submit([second.finish()]);
drop(job);
```

The mesh and its publication command stay immutable during refinement.
The two snapshots own different textures. Submit all commands for one
job before reusing its scratch, and call `painter.trim()` when the stream
is idle. Keep the previous valid mesh or individual fields until the
next result is ready. Drop the unfinished job to cancel it. Invalidate
a cached mesh when its membership, source contents or relative transforms
change. The Ridge viewer freezes sway during far views.

### Input buffers

Keep the three `Resident` storage buffers immutable while the job runs.

* `instances` contains the renderer's 256-byte instance records with
  affine matrix, inverse, base grid and seed. `Tile::first` and
  `Tile::count` select a contiguous range. Avoid duplicate fade partners.
* `blocks` holds shared field words in the encoding chosen for the
  renderer. Raw and packed sources work, including sparse directories,
  constant colours, compressed normals and half rates.
* `levels` contains pairs of u32 values. Each instance indexes a start
  and count describing a list in the same buffer. Each list entry gives
  a field offset in words and a mip shift from the base grid. Order the
  list from finest to coarsest resident. **Only its last entry is read.**
  Several placements can share one list. A single coarsest entry is
  sufficient. The source mips share their origin and include padding
  to whole 4³ blocks.

The caller is responsible for valid offsets. An overflowing support bin
rescans the supplied placement range. A full projection queue retries
the affected batch against the original bins. Both happen on the GPU.
The chart budget is capped at 65,535 quads per net. Missing source
lists, an empty net or an exceeded face budget leave the indirect
instance count at zero. Never hide the source for such a generation.

### Publication and Bevy handoff

`Mesh::geometry()` exposes positions, indices, chart descriptors and
the finished material for a later GPU pass. `Mesh::commands()` begins
with a single indexed indirect draw. Word 1 is the instance count,
word 5 the requested quads, word 6 the error mask (bit 0 overflow,
bit 1 missing input), and word 7 the accepted patch count. The indirect
dispatch begins at byte 32. `Mesh::bytes` reports reservations before
driver padding. The baker requires no count or payload readback.

The `far-mesh` feature exposes `bevy_voxlets::ProxyHandoff` independently
of the aggregate and cut studies. This resource coordinates single-camera
ownership. The viewer supplies the scheduler and deferred mesh pass.
During extraction clear the resource, then call `insert_group` for each
published mesh. Use the returned tag and matching camera phase in the
mesh shader. The mesh owns the complement of `fade::volume_pixel`.
A fully replaced group skips camera traversal. Shadow views continue to
use individual fields.

The viewer controls entity selection on the host. It checks one
four-byte publication flag asynchronously for each new mesh before
masking any entity. Later texture refinements need only a completion
callback. No geometry, charts, material samples or projection queues
pass through the CPU. A rejected group stays on individual fields.
The live viewer never waits for a result. The capture and measurement
tools deliberately synchronize for validation.

## Geometry and appearance

Three axis rays per support cell estimate mean blocked fraction.
Pecania's `pecania::field::binary_nets::binary_net` averages the sign-changing edge
midpoints of an eight-corner support mask. The inward fit uses
conditional first-hit distances where a run is thick enough. Shared
vertices preserve connectivity. Adjacent faces veto candidate folds.
Ambiguous masks can still connect separate components.

Rasterized mesh crossings define depth intervals in each source view.
The baker preserves an apron of material just outside the inward net.
It adds optical depths of overlapping children and combines four
competing first-hit samples per side. If all samples miss, the first
occupied material supplies colour and a normal distribution. Only
front-facing entries charge coverage at draw time.

Each face has a square chart. Preview texels use eight bytes with
RGB, three axial coverage terms and an axial normal moment.
The final sixteen-byte texels add signed cross terms for a quadratic
directional fit. The current deferred pass uses nearest chart samples.
Filtered chart mips, far mesh shadow casting, arbitrary multi-view
handoffs and streaming eviction remain open.

### Other mesh controls

`Renderer::start` retains the direct chart control. Its stages are
`Binned`, `Support`, `Charts`, `Nets` and `Simplified`. Only the last
two publish draws. `start_inward` stops at `Nets`. The projection-only
path uses the inward geometry and skips direct chart rays.

The optional patch simplifier considers complete 4×4 patches. A fan
keeps sixteen boundary edges and the centre. It rejects projected
folds and excessive coverage-weighted displacement, then compacts
accepted indices on the GPU. An accepted patch drops from 32 triangles
to 16 and keeps its texture. This local estimate cannot bound total
silhouette, lighting or depth error. The chosen Ridge mesh uses the
full net. Future meshlet work can cluster its charts and indices
independently of client bake boundaries.

`voxlets_bake::aggregate::proxy` provides a separate CPU reference
behind `aggregate-study`. `Scene::bake_nets` fits triangular charts
through the actual mesh exit. `proxy_reference` caches expected
first-hit images and fifteen intermediate depth planes.
`Reference::measure_fields` accepts a 3D aggregate as a control.
`optimize_proxy` considers endpoint collapses under a cumulative
projected loss limit. It refits material and checks topology and
tile seams. Evaluate on held-out views independently.

## Validation

```sh
cargo test --locked -p bevy_voxlets --features far-mesh --lib far::
cargo test --locked -p voxlets_bake --lib --no-default-features --features aggregate-study aggregate::
cargo test --locked --manifest-path tools/proxies/Cargo.toml --lib
cargo test --locked --manifest-path tools/proxies/Cargo.toml --lib -- --ignored --test-threads=1
```

The native tests include coarsest-only selection, forced overflows,
missing contributors, separated sheets, scaled overlap, mirrored
axes, reverse depth, coverage and progressive snapshots. The specimen
test requires local `bakes/forest/linden.voxlets` and `pine.voxlets`.
It compares GPU coverage against direct CPU observations of those
transformed fields. See the [matched Ridge comparisons](wooded-ridge.md#faster-projection-baking)
for timing and quality limits.

Set `WGPU_BACKEND` and `WGPU_ADAPTER_NAME` to choose the graphics API and GPU for
these tests. Direct3D 12 needs `WGPU_DX12_COMPILER=dxc`, and one test still fails
there because of [a wgpu bug](implementation.md#graphics-backends).

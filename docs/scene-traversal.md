# Scene traversal on a shared bake

> **A record of an experiment.** Its code was removed with the [original renderer](old-path.md). To
> run its commands, check out commit `05f78fc`. Models always draw one box per part, which was the
> fastest way in every scene on ray tracing hardware.

**`Auto` evaluates each camera and light separately.** It considers GPU
lists when at least 1,024 visible placements have clipped rectangles
whose combined area covers the viewport at least eight times.
These thresholds are a heuristic. A few large
objects or many small separated objects retain per-instance draws.
Explicit policies remain available on the same assets. Opaque depth
clipping is independent. Ray queries are available but slower than direct
draws, [even with ray tracing hardware](#dedicated-ray-tracing-hardware).

## Try the methods

```rust
use bevy_lodlets::{VoxletSettings, VoxletTraversal};

app.insert_resource(VoxletSettings {
    traversal: VoxletTraversal::TileLists,
    shadow_traversal: VoxletTraversal::Auto,
    opaque_depth_clipping: true,
    ..Default::default()
});
```

Change these settings between frames. Every method consumes the same
[aligned asset](mip-cuts.md) and ordinary Bevy transforms. No tree type,
vegetation tag, wind model or material-specific branch enters scene
traversal. The choice applies to the camera and shadow view classes
independently. `tree`, `grove` and `forest` accept the following flags.

| `--method` | `VoxletTraversal` | How the nearest sample is selected |
| --- | --- | --- |
| `auto` | `Auto` | Choose between direct draws and lists per view. |
| `instance` | `PerInstance` | Rasterize one bound per placement and resolve by depth. |
| `lists` | `TileLists` | Visit a GPU-built candidate list per 8×8 pixel tile. |
| `query` | `RayQuery` | Traverse procedural instance boxes using native ray queries. |
| `cuts` | `Cuts` | Traverse 8³ regions with a precomputed resolution and occupancy mask. |

Use `--no-depth-clip` to turn off clipping by current opaque geometry.
Use `--scene-shadows` to apply the chosen traversal to lights too.
In the forest, **T** cycles camera methods and **D** toggles clipping.
**Space** pauses and the arrow keys scrub. `lists` shares a nearest hit across objects.
The older per-object tile experiment has [retired](old-path.md#experiments-retired-earlier).

Dense full-target list cameras automatically [separate visibility and
shading](visibility-masks.md). The temporary attachment costs 8 bytes per
pixel up to 64 MiB per camera. Smaller workloads and oversized targets keep
the single pass. Split views can also skip empty space using projected
camera masks when the submitted grids have enough depth and a bounded
scan cost. Light masks remain a research control. Use `--baseline-passes`
to compare with both optimizations disabled.

`Cuts` keeps the original mip at the default `cut_tolerance = 0.0`.
Set `--cut-tolerance 0.05` to permit approximate replacements. The
error setting deliberately changes the representation. There is no
automatic relaxation when changing methods. See the [cut study](mip-cuts.md)
for the memory, quality and multi-level results.

## Using the shared walk from a forward renderer

`render::packet` traces four stratified thresholds on one centre ray.
For orthographic views, a host can transform the ray basis once per
instance and pass a local, unit-length `Ray` to `render::packet_ray`.
The `RayBounds` box encloses occupied cell faces relative to `item.lower`,
in local units. Its `stop` is a distance from the supplied ray origin.
Use the farthest surviving depth across the four samples, converted to
local distance, and test each returned event against its own depth.
The camera and light can keep independent clipping and mip policies.

`tiles::order_inline` takes one workgroup of `CAP` lanes per tile between
insertion and traversal. Each lane supplies its original ID and a depth
where smaller means nearer. Negate reverse Z for this comparison.
All lanes must participate in the barriers, even in a partial tile.

### Tile storage per view

Size the camera list with `voxlets::tiles::Layout`. Pass the actual
rendered width and height, and the smaller of the device's maximum
buffer and storage binding sizes. The result includes all headers and
IDs. The budget scales by pixel count from **128 MiB at 3840×2160**.
Round up to eight bytes and allow for partial tiles. Device limits can
reduce the pool. If the required headers cannot fit, use ordinary draws.

| Camera pixels | Total per camera | Contiguous IDs | Linked spill nodes beyond the inline 64 |
| --- | ---: | ---: | ---: |
| 1920×1080 | 32.00 MiB | 8,291,406 | 3,125,103 |
| 1600×1440 | 35.56 MiB | 9,212,674 | 3,472,337 |
| 2560×1440 | 56.89 MiB | 14,740,280 | 5,555,740 |
| 3840×2160 | 128.00 MiB | 33,165,630 | 12,500,415 |

Count each simultaneous indexed camera separately. Two UHD camera lists
can use 256 MiB in total, plus visibility, instances and masks. Linked
shadow cascades use up to 32 spill nodes per tile on average and retain
a separate 64 MiB cap per cascade. `VoxletStats::index_bytes` counts the
active index allocations across Bevy views.

The shared `Allocation` gives the total `bytes` and the `clear_bytes`
prefix to reset each frame. The linked prefix includes inline IDs.
Both formats overwrite all referenced entries in the shared pool.
At 1600×1440 this clears 9,504,008 bytes for linked lists or 432,008
for contiguous lists. The remaining storage costs no per-frame clear.

### Contiguous lists for forward renderers

Use `tiles::Layout::Contiguous.camera(width, height, limit)`. Each tile
has three header words for its count, the offset of its first ID and a
scatter cursor. Each candidate uses one word. A single busy tile can
use as much of the shared pool as it needs.

1. Clear `allocation.clear_bytes`, including the two global words.
   Call `count_rect` for each projected rectangle.
2. Dispatch `reserve_list` once per tile. Each occupied tile reserves
   its full range in one atomic operation.
3. In a separate dispatch, call `fill_rect` with the same rectangles
   and the original instance IDs. Exclude stale placements when reusing
   an allocation. If the overflow flag in `bins[0]` is set,
   use the direct fallback for the entire view.
4. At `k = list_header(tile, size)`, read the count from `bins[k]` and
   the first ID offset from `bins[k+1]`. An optional `order_range`
   dispatch orders the first `CAP` entries using the same lane and depth
   conventions as `order_inline`. Visit the remaining IDs too.
   A renderer can sort successive blocks of `CAP` entries independently.
   In that case a conservative depth bound can reject the rest of one
   block. Resume at the next block, which can contain nearer candidates.
   Preserve ties and synchronize lanes before reusing workgroup storage.

Studio uses this path for its four optical samples along a single
pixel-centre ray. It rounds each closed projected interval to the
half-open pixel interval `[ceil(low - 0.5), floor(high - 0.5) + 1)`
and skips empty intervals. That rounding assumes all samples share the
pixel centre. The native Bevy passes use the inline and linked layout.

### Regional forward replay

Studio tested a 2.56 km scene with 104,234 point instances on an Apple
M1 Max using Metal, 1600×1440 pixels, four samples and AC power. All
point instances used Voxlets. Terrain and ground cover remained in the
scene. Four paths rotated through the same camera poses in 12 blocks of
32 measured frames per path per view. The table compares medians for
the original linked path and the selected contiguous path.

| View | Voxel GPU passes (ms) | Offscreen frame (ms) |
| --- | ---: | ---: |
| Overview | 3.51 → 3.45 | 21.41 → 21.31 |
| Pan | 9.74 → 8.81 | 29.63 → 28.61 |
| Close | 15.01 → 11.02 | 33.87 → 29.96 |

GPU time includes binning, traversal, lighting and sample resolve.
The frame includes CPU submission and a GPU wait. Live loading and
editor UI were excluded. The overview frame difference was within
run-to-run variation. Pan and close medians improved in all 12 blocks.
Longer uninterrupted pan runs had clusters of slow frames, so the
effect on tail latency is less certain. Native Bevy throughput needs
separate measurement.

At overview, sorting the first 64 IDs was cheaper than sorting every
block. Studio switches to ordering all blocks when the region projects
to more than twice the shorter viewport dimension. Both paths use
8×8 tiles. The smaller 4×4 and 2×2 tiles increased GPU time. Raising
the mip thresholds from 16/8 to 32/16 px saved 0.08 ms in the repeat
and changed the hit status of 4.41% of the foreground union. Adding
a geometry-baked 4³ level saved only 0.3% of traversal steps. Neither
change justified coarser sampling. Chunk filtering retained all 248
chunks at overview and gave no consistent win in closer views.

A separate stress test translated nine copies of the same placements
across the original terrain. At close range the largest captured list
used 5.77 million IDs. A 64 MiB UHD-equivalent pool overflowed here,
raising median frame time to 606 ms. The 96, 128 and 256 MiB equivalents
kept tiled traversal active at 49–53 ms. The 128 MiB budget leaves
about 60% room above that measured demand and had no consistent
disadvantage in the single region. This stress test measures pool
exhaustion. It does not measure the cost of generating or streaming
additional regions.

## Where a shared hit helps

A box intersection is only a candidate. Apply the original fade ownership,
seed and local stochastic traversal to each candidate. A gap leaves the
previous limit intact. Only a sampled event can shorten the remaining
search. Compare distances in a common view, even for nonuniform transforms.
The winner supplies its original material, SGGX normal, velocity and
depth. No sampled hit persists as an occluder for the next frame.

- **Lists.** Collect visible bounds across assets and both LOD fade
  partners. Sort by nearest possible reverse depth. A compute pass
  scatters IDs into 8×8 tiles. Atomic insertion can scramble that order.
  With at least eight layers of projected overlap, a second dispatch
  orders each tile's first 64 IDs by their nearest possible depth,
  including with explicit `TileLists`. Every overflow node still takes
  part in the search. Original IDs decide ties and stochastic keys.
  The linked layout stores 64 inline IDs per tile and borrows
  two-word nodes from the shared pool as needed. If allocation fails
  on the GPU the whole view draws per instance in the same frame.
  No CPU readback is required. Each pixel checks the precise rectangle
  before tracing and shades only the nearest winner.
- **Queries.** A single reusable bottom-level acceleration structure
  (BLAS) contains a unit procedural box. The top-level structure (TLAS)
  transforms that box for each visible placement and level. Reuse the
  allocation and rebuild it for a moving view. The shader reports the
  distance of a real event. Candidate order does not change the seed.
- **Memory.** The original study used a packed copy of resident fields.
  It added 1,451,288 bytes in the dense stand and
  4,049,508 in the forest. Camera-only index buffers peaked at 20,564
  and 62,720 bytes for lists, 6,956 and 28,116 for queries. Driver BLAS,
  TLAS and scratch allocations are additional. They have not been sized.
- **Limits.** A missing ray-query feature, device limits or an oversized
  binding keeps the ordinary draws for the affected views. Today the
  [shared field allocation](memory.md) uses the device binding and
  residency limits. Instance and mask scratch retain their own 64 MiB
  limits separately from the camera tile budget. Inspect
  `VoxletStats::index_fallback_views`. Headless indexed replays reject
  a fallback. The normal plugin does not require ray support.

`index_fallback_views` counts host-side fallbacks. Shader-side overflow
keeps the indexed submission and uses its direct-draw branch.
`--no-shadow-cache` forces fresh shadow work when measuring traversal.

## Skipping empty regions

The ordered walk uses the selected mip's 64-bit occupancy mask for
each 4³ brick. Each 32-bit half holds two 4×4 slices. A shifted
`0x00330033` tests the 2³ octant containing the current cell. The
ray advances to the next brick face for an empty brick, the next
octant face for an empty octant and the next cell face otherwise.
It spends optical depth only in occupied cells. Coarse steps scale
the same three widths by the selected mip's cell size. No additional
bake data, lookup table or traversal setting is needed.

The headless `check` scene exercises all 64 bit positions from both Z
directions. It also compares inline, spilled and exhausted tile lists
against per-instance rendering.

## When GPU lists pay off

The original `grove` replay used the production linden at 1920×1080 on an M1 Max
on AC power. The camera moved and the instances swayed. Shadows were
disabled to isolate camera traversal. Each time is the median additional
GPU cost in milliseconds over an empty replay, including list construction
on the GPU. The first two rows used 18 paired frames each and the last
two used 24 each after 48 warmup frames. The final column comes from
a separate `auto` replay. Layers are the sum of clipped projected grid
areas divided by the viewport area on the final frame. The render-world
stat `max_projected_layers` takes the maximum across views.

| Copies | Pixels | Spacing | Layers | Direct ms | Lists ms | Auto |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,536 | 88 | 0.37 | 3.9 | 16.14 | 16.35 | Direct |
| 4,096 | 44 | 0.45 | 3.1 | 9.53 | 9.88 | Direct |
| 4,096 | 88 | 0.22 | 10.2 | 42.92 | 38.66 | Lists |
| 2,048 | 128 | 0.23 | 10.1 | 63.40 | 54.52 | Lists |

Run both methods and `auto` with the same arguments. Substitute the
count, pixels, spacing and number of pairs for the other cases.

```sh
cargo run --release --locked --all-features --example grove -- \
  bakes/production/linden.lodlets --count 4096 --pixels 88 --spacing 0.22 \
  --pairs 24 --no-shadows --method lists --profile /tmp/voxlet-lists.csv
```

These short runs motivate a conservative threshold. Hardware, coverage
and shading cost can move the crossover. Four-sample forward hosts also
amortize traversal across lanes, which changes that comparison.

### Ordering the inline candidates

In a separate M1 Max replay, the command above with `--method auto`
and `--pairs 32` selected lists for all four runs. The original renderer
(`d39620f`) took 43.23 and 42.41 ms at the median. The updated walk
and ordered lists took 31.21 and 29.71 ms. These are additional GPU
times over the empty replay. Run order was original, updated, updated,
original. This comparison includes the extra compute dispatch.

A separate control forced lists and changed only the ordering dispatch,
holding the improved occupancy lookup fixed. The two runs at each
setting showed a consistent gain in both dense stands. In the sparse
stand the ranges overlap. This is why the ordering dispatch follows the
existing projected overlap threshold.

| Layers | Unordered inline IDs, ms | Ordered inline IDs, ms |
| ---: | ---: | ---: |
| 3.1 | 10.94 and 9.16 | 10.26 and 10.49 |
| 10.2 | 39.53 and 42.29 | 30.44 and 29.70 |
| 10.1 | 53.95 and 50.99 | 48.89 and 44.31 |

The 10.2-layer control used 42 frame pairs per run. The other controls
used 32. The camera and clip policy matched the first replay.

The measurements above used a 32-ID prefix. A later replay of the
4,096-instance scene at 10.2 layers compared that implementation
(`db1bc73`) with a 64-ID prefix and empty-octant skipping. With
`--pairs 42 --method auto --no-shadows` on the same M1 Max, median
incremental GPU times were 29.30, 25.36, 27.22 and 27.67 ms in baseline,
updated, updated, baseline order. The four captures were identical.
The comparison includes binning and ordering and measures both changes
together.

### Counted work after opaque clipping

The following historical comparisons used CPU-built, depth-sorted 16×16
lists and fresh shadow draws. GPU list order, preparation cost and scratch
memory differ. Recheck current workloads before using those numbers.

The following untimed counts include empty-block jumps. Camera and light
views use the selected index in these runs. The paired panel control
changes only the arrangement of the same 64 instances of a grating.
The open and grating controls were recorded in the initial traversal
experiment. The dense stand, cards and forest use the shared-mip files.

| View | Direct steps | Tile lists | Ray query | Reduction with lists |
| --- | ---: | ---: | ---: | ---: |
| Gratings, side by side | 3,904,923 | 3,904,923 | 3,904,923 | 0% |
| Gratings, four deep | 4,147,253 | 2,726,841 | 2,726,841 | 34.2% |
| Open stand | 13,292,184 | 13,288,592 | 13,288,766 | 0.03% |
| Dense stand | 12,444,452 | 7,690,736 | 7,878,066 | 38.2% |
| Masked branch stand | 7,074,732 | 5,396,784 | 5,470,084 | 23.7% |
| Forest camera, 13 poses | 49,845,012 | 41,535,353 | 41,528,998 | 16.7% |
| Forest shadows, 13 poses | 81,882,083 | 79,599,046 | 79,552,290 | 2.8% |

The original [forest bound](forest.md) predicted a 16.82% camera saving.
The first implementation on those fields came within 0.05% of the
known-winner step count. Across the aligned forest, lists invoked the
local tracer 17.45 million times versus 13.00 million direct and
2.85 million with queries. Rounding coverage out to full tiles can add
many cheap rejections. Reduced step counts alone cannot predict time.

## GPU replay

Metal on AC power, release build, 1920 × 1080 with TAA and two directional
cascades. Each run warms up for 48 frames per pass. Hold shadow traversal
at `Auto`. Compare the same trajectory with only the voxel draws
suppressed, preserving terrain, near geometry and handoff. The two rounds
reverse method order. Values are per-frame incremental GPU milliseconds,
reported as **median / p95** for 180 paired dense frames or 120 forest
frames per round. Whole-view timestamps include the per-view TLAS build.
The camera pass timestamp alone excludes that build. Initial packing, cold
BLAS creation, CPU preparation and waits are outside the timed interval.

| Method | Dense 1 | Dense 2 | Forest 1 | Forest 2 |
| --- | ---: | ---: | ---: | ---: |
| Auto | 3.01 / 4.48 | 3.21 / 4.29 | 3.55 / 6.33 | 3.82 / 7.14 |
| Tile lists | 2.52 / 3.88 | 2.88 / 5.22 | 4.21 / 7.69 | 3.84 / 8.77 |
| Ray query | 4.65 / 6.09 | 4.85 / 6.47 | 6.17 / 9.25 | 5.84 / 9.93 |
| Cuts, exact | 5.79 / 8.19 | 5.79 / 7.66 | 5.25 / 8.84 | 3.93 / 9.62 |
| Cuts, 0.05 | 5.64 / 7.14 | 5.61 / 8.48 | 3.80 / 8.20 | 6.15 / 9.51 |

The dense list runs gained 10–16% at the median. Their p95 moved in
opposite directions. In the forest, direct had the lowest p95 in both
rounds. The median CPU time to prepare the forest camera index was
113–114 µs for lists and 96–108 µs for queries. None of the methods met
the 2 ms p95 goal on these workloads.

Earlier measurements with independent grids put the open stand at
3.12 and 2.98 ms median direct, 3.34 and 3.19 ms with lists and 4.71
and 4.49 ms with queries. In the dense stand those earlier list medians
were 3.85 and 3.00 ms versus 3.30 both times direct. The order-dependent
variation argues against a new universal default. Shared parent binding
also has a cost. The previous packed two-level control took 4.76 and
5.02 ms at zero tolerance and 4.75 and 4.79 ms with local substitutions
in the dense stand. The shared version took about 5.8 and 5.6 ms
respectively. Treat these as separate runs. Neither local path won.

### Image checks

The [native check](../crates/bevy_lodlets/examples/check/main.rs) compares nine layers with
shear and mirrors, mixed camera and light methods, and clipping both ways.
Coverage, material and motion matched. Maximum absolute reverse depth
differences were 1.20 × 10⁻⁷ for the camera and 2.99 × 10⁻⁸ for light.
The pole test covers foreground occlusion. The coloured two-sheet test
checks actual coarse payloads. Both two-level selection and the cluster
controls left 25.15% sky.

Final shaded frames show small numerical differences. Of 26,956,800 forest pixels,
95 in the query run, 100 with lists and 8 with exact cuts differed from
direct by more than five 8-bit levels in any channel. The maximum
differences were 64, 64 and 23. With tolerance 0.05 the count rose to
102,221. The masked branch stand showed a larger indexed difference
of 825 pixels above that threshold out of 2,073,600, with a maximum of
36. Exact cuts changed one such pixel. The two indexed runs changed
both camera and light, while cuts changed camera only. These tests cover selected poses. They cannot
establish temporal equivalence for every scene.

## Dedicated ray tracing hardware

**Direct draws were fastest in every scene on an RTX 3050 Laptop, so `Auto` still
never chooses ray queries.** These timings compare the existing methods with an
experimental one that gives the hardware a box per occupied 4³ block. All copies
of an asset share those boxes. Without that method, the hardware sees only one box
per placement.

The table shows the median GPU time that voxlets add to a frame, in milliseconds.
Lights use the same method as the camera, and shadow caching is off.

| Method | Open grove | Dense grove | Stacked gratings | Forest walk |
| --- | ---: | ---: | ---: | ---: |
| Direct draws | 1.60 | 1.46 | 0.66 | 2.62 |
| `Auto`, which chose direct draws | 1.59 | 1.46 | 0.61 | 2.32 |
| Tile lists | 2.78 | 2.30 | 1.09 | 4.54 |
| Ray query, box per placement | 2.88 | 2.28 | 1.06 | 4.78 |
| Ray query, box per block | 3.15 | 2.00 | 0.89 | 3.54 |

Timestamps around each pass varied less between rounds than whole frames did. This
table shows camera time, then shadow time.

| Method | Open grove | Dense grove | Stacked gratings | Forest walk |
| --- | ---: | ---: | ---: | ---: |
| Direct draws | 1.23 / 0.34 | 1.14 / 0.34 | 0.49 / 0.15 | 1.77 / 0.98 |
| Tile lists | 1.82 / 0.54 | 1.41 / 0.50 | 0.49 / 0.23 | 2.26 / 1.37 |
| Ray query, box per placement | 1.99 / 0.63 | 1.51 / 0.59 | 0.55 / 0.29 | 2.19 / 1.58 |
| Ray query, box per block | 2.23 / 0.67 | 1.13 / 0.52 | 0.46 / 0.28 | 1.82 / 1.64 |

Block boxes skip empty space inside a crown. In the dense grove they cut camera
voxel steps from 10.7 million to 2.7 million, against 6.6 million with a box per
placement. That was enough to match direct draws in the camera pass where objects
overlap, but not to beat them clearly. The method lost time in two other places:

- **Shadows** took 1.5 to 2 times as long as direct draws.
- **Work outside these passes** added 0.2 to 0.5 ms in most rounds. It includes
  rebuilding the ray tracing scene for each view, which was not timed separately.

The images matched a software walk with the same random samples. At most 667 of 2
million pixels differed in any frame, nearly all by one or two levels of 255.

**Conditions.** Direct3D 12 with DXC on Windows 11, NVIDIA driver 621.47, 22 December
2026, at 1080p. Each result is the median of four rounds of 120 frames, with the
method order reversed every other round. **A game was running on the same GPU**, so
small differences mean little, especially in the gratings and the forest. In the
first forest round the frames without voxlets also slowed by up to 30%. The forest
columns leave that round out. The memory and build time of the block boxes were not
measured.

Far mesh baking was not tried with block boxes, because they did not win here.
The block method is not part of this version.

## Reproduction and next comparison

After [preparing the two RAMI models](test-assets.md), run from the root
with external power connected.

```sh
cargo build --locked --release -p voxlets_cli
cargo build --locked --release --example forest --example grove --example check
sh tools/quality/forest.sh bake
./target/release/examples/check
./target/release/examples/forest --check-queries
SCENES="dense forest" GROVE_PAIRS=180 FOREST_PAIRS=120 \
  sh tools/quality/traversal.sh time bakes/traversal auto lists query cuts adaptive
SCENES="side stack open dense forest" \
  sh tools/quality/traversal.sh review bakes/traversal auto lists-shadows query-shadows cuts adaptive
```

The script uses `adaptive` as shorthand for `cuts --cut-tolerance 0.05`.
Add `cards` to `SCENES` after `sh tools/quality/methods.sh bake`.
On a device without queries, omit `--check-queries` and the query cases.
Each run logs the adapter and power state. CSVs include per-pass times,
index bytes, CPU index preparation and the number of TLAS instances.

**Next target test.** On ray tracing hardware, build one scene structure per
frame instead of one per view, and try boxes around 8³ and 16³ regions. Test
scenes with far more overlap, and use a GPU with nothing else running. Charge
updates, scratch, motion and disocclusion. Keep scene merging separate until the
workload justifies losing instance identity.

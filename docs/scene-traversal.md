# Scene traversal on a shared bake

**`Auto` evaluates each camera and light separately.** It considers GPU
lists when at least 1,024 visible placements have clipped rectangles
whose combined area covers the viewport at least eight times.
These thresholds are a heuristic. A few large
objects or many small separated objects retain per-instance draws.
Explicit policies remain available on the same assets. Opaque depth
clipping is independent. Metal ray queries work on the M1 Max used here.
Dedicated ray traversal hardware still needs separate measurements.

## Try the methods

```rust
use bevy_voxlets::{VoxletSettings, VoxletTraversal};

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
**Space** pauses and the arrow keys scrub. The older `tiles` control
compacts per-object rectangles. `lists` shares a nearest hit across objects.

Dense full-target list cameras automatically [separate visibility and
shading](visibility-masks.md). The temporary attachment costs 8 bytes per
pixel up to 64 MiB per camera. Smaller workloads and oversized targets keep
the single pass. Split views can also skip empty space using projected
camera masks when the submitted grids have enough depth and a bounded
scan cost. Light masks remain a research control. Use `--baseline-passes`
to compare with both optimizations disabled.

`Cuts` keeps the original mip at the default `cut_tolerance = 0.0`.
Set `--cluster-error 0.05` to permit approximate replacements. The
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
  Each tile borrows additional nodes from a shared pool sized
  for up to 32 extra IDs per tile on average. The 64 inline IDs
  and 32 two-word spill nodes use the same 128 words as the previous
  32 inline IDs and 48 nodes. This gives depth ordering a longer
  prefix, with less shared capacity for very concentrated overlap.
  Including tile headers, the index costs about 16 MiB at 1080p.
  A large viewport can have a smaller pool. If allocation fails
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
  residency limits. Index scratch retains a 64 MiB limit. Inspect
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
  bakes/production/linden.voxlets --count 4096 --pixels 88 --spacing 0.22 \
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

The [native check](../examples/check/main.rs) compares nine layers with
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

The script uses `adaptive` as shorthand for `cuts --cluster-error 0.05`.
Add `cards` to `SCENES` after `sh tools/quality/methods.sh bake`.
On a device without queries, omit `--check-queries` and the query cases.
Each run logs the adapter and power state. CSVs include per-pass times,
index bytes, CPU index preparation and the number of TLAS instances.

**Next target test.** Repeat on dedicated hardware, separating camera
and shadow costs. Compare one box per instance with a shared occupied
4³-block BLAS per fixed mip before trying mixed-resolution indices.
Charge updates, scratch, motion and disocclusion. Keep scene merging
separate until the workload justifies losing instance identity.

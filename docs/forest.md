# Depth clipping, local LOD and scene traversal

> **A record of an experiment.** Its code was removed with the [original renderer](old-path.md),
> except for depth clipping, which models still use. To run its commands, check out commit `05f78fc`.

**Use current opaque depth as the next software baseline.** In the mixed
forest it reduced the median additional GPU cost by 42–46%. Reusing local
LOD choices eliminated most of the decisions, but ordinary traversal still
won. The next scene query to measure on dedicated ray hardware is one
procedural box per instance with the existing local tracer.

The [follow-up](scene-traversal.md) implements scene traversal and
precomputed cuts. `Auto` now uses the clipped baseline. In this earlier
study a known nearest hit gives an upper bound on avoidable steps. It
cannot predict GPU time on a different architecture.

## Walk the ridge

Prepare the two [RAMI fixtures](test-assets.md), then run from the project
root on AC power. The script bakes the two 5 cm fields, a 10 cm control
with aligned local LOD data inside each asset. Reuse the files across runs.

```sh
cargo build --release --locked -p voxlets_cli
cargo build --release --locked --example forest --example grove --example check
sh tools/quality/forest.sh bake
cargo run --release --locked --example forest -- --method instance
```

The [interactive example](https://github.com/phayes/lodlets/blob/05f78fc/examples/forest/main.rs) follows a 29 m
path up to a ridge and back. Space pauses, Left and Right scrub, and D
toggles opaque depth clipping. T cycles camera traversal. The clipping
change should be invisible. The terrain, boulders, shrubs, grass, trunks
and nearby leaf meshes write real foreground depth.

- **92 lindens** use 262,650 leaf triangles each at close range. The
  near mesh and voxel field share a moving parent and complementary
  coverage. Individual placements vary in heading, height and width.
- **63 Scots pines** stay on the distant slope. Their needles use voxels
  throughout. This avoids drawing 125 million needle triangles per pine.
  Both species keep source trunk and main branch geometry. The example
  omits leaf stalks and individual pine shoot twigs.
- The 13 sampled views contained 19–30 mesh, 12–30 fading and 91–105
  fully voxelized crowns inside the camera frustum before occlusion.
  Motion comes from the example's Bevy transform hierarchy.

## What depth clipping bought

Apple M1 Max, Metal, Bevy 0.20.1, 1920 × 1080, TAA, two 1024² directional
cascades, release build. AC power was checked before and after each timed
process. Both replays warm up for 48 frames, then traverse the same 240
poses. The baseline suppresses only volume draws. Mesh fades, near geometry,
terrain, shadows and postprocessing remain active. The replay checks that
the mesh, fade and voxel populations match for every pair.

Each entry is **median / p95 GPU milliseconds**, nearest rank. Incremental
cost is the populated view minus its baseline at each pose. The first pass
records additional timestamps. The repeat reverses the order within each
comparison and keeps only the frame timer.

| Method | Incremental, profiled | Incremental, repeat | Full view, repeat |
| --- | ---: | ---: | ---: |
| `trace` | 5.883 / 9.306 | 5.996 / 10.199 | 35.088 / 38.793 |
| `depth` | **3.161 / 5.358** | **3.451 / 6.337** | **32.327 / 34.342** |
| `clusters` | 7.838 / 10.855 | 7.407 / 10.569 | 37.090 / 40.335 |
| `cached` | 7.306 / 13.034 | 8.508 / 11.964 | 39.196 / 42.714 |
| `table` | 7.496 / 10.568 | 7.243 / 11.583 | 37.471 / 41.665 |

The full-view median fell 7.9% in the repeat. The near scene alone cost
about 29 ms. The [Stage 5](stage5.md) 2 ms p95 target applies to the
fixed 64-crown control. Both that control and this heavier mixed replay
remain over budget.

The camera reconstructs the opaque surface from this frame's prepass and
shortens each local ray, leaving a small margin for depth precision. The
hardware depth test still resolves ties. Across 13 untimed poses, camera
steps including empty jumps fell from 239,752,933 to 50,101,409, a 79.1%
reduction. The first pose saved 99.5% and the last saved 65.5%. Both
methods performed exactly 83,108,646 shadow steps and found 967,211
candidate shadow hits. Camera depth never rejects a light ray.

| Third of the walk | Trace camera median | Clipped camera median |
| --- | ---: | ---: |
| Approach | 7.170 ms | 2.545 ms |
| Crest | 6.750 ms | 4.377 ms |
| Valley | 5.974 ms | 4.447 ms |

These are profiled intervals over 80 poses each. GPU intervals may overlap.
Use the paired view costs above for decisions.

**Image checks.** The first comparison changed 60 of 26,956,800 pixels
across 13 images. Thirteen differed by more than one code value and five
by more than five, with a maximum channel difference of 23. The same
variation appeared between two ordinary traces. The repeated trace and
clipped images matched byte for byte, as did a final replay in the project
checkout. The headless check also compares foreground and shadow samples.
This tests the clipping change. Existing [quality issues](visual-quality.md)
with motion and shadow gaps still apply.

## Amortizing local decisions

These three variants use the same aligned local LOD data at tolerance
0.05. They run independently of the depth experiment. Compare them to
each other and `trace` to isolate selection cost.

| Variant | How often a choice is made | Camera choices | Shadow choices |
| --- | --- | ---: | ---: |
| `clusters` | Every traversal step | 200,476,351 | 70,527,153 |
| `cached` | On entering a new 8³ region along a ray | 72,060,915 | 23,079,462 |
| `table` | Once per instance and region per view | 1,673,208 | 440,069 |

The [archived table pass](https://github.com/phayes/bevy_voxlets/blob/3674bb2/src/cluster_table.rs) writes a 32-bit header choice
even for regions that no ray visits. Camera and light views choose
independently. Dispatches and table writes count toward frame time, outside
the camera draw interval. The largest sampled sum of table payloads across
three views was 866,648 bytes. Batches that exceed device limits or the
remaining 64 MiB per-view scratch allowance use the per-ray cache.
Resident field bytes rose from 4,049,072 to 5,168,676 for adaptive LOD.
These figures exclude driver allocations and other scene resources.

All three adaptive modes took 200,476,351 camera steps, including 92,505,646
coarse steps, with 2,618,749 candidate hits. Their shadow work also matched.
The cache and table produced identical forest images. The per-step run
showed the same 60-pixel variation seen in the trace repeats. The two-sheet
regression matched all sampled channels, with 25.15% sky. The work probe
now appends a `selections` counter as the eighth word of each view.

### Open control

The [grove](../crates/bevy_lodlets/examples/grove/main.rs) has 64 moving crowns at 108 px
nominal extent, with a 10 cm linden and 5 cm pine. Both runs include pass
markers over 300 paired poses. The decision column is one untimed camera
frame. All three adaptive images matched exactly.

| Method | Decisions | Incremental run 1, median / p95 | Incremental run 2, median / p95 |
| --- | ---: | ---: | ---: |
| Trace | 0 | 2.623 / 3.900 ms | 3.151 / 4.044 ms |
| Per step | 11,175,623 | 3.808 / 4.965 ms | 3.787 / 4.444 ms |
| Per ray region | 4,126,733 | 3.817 / 4.637 ms | 3.926 / 4.612 ms |
| Shared table | 46,848 | 3.392 / 5.170 ms | 3.470 / 4.179 ms |

The table reduced median cost by 8–11% versus per-step selection in the
open control and 2–4% in the mixed forest. Tail latency was inconsistent.
Eliminating 99.2% of camera decisions in the forest still left a lookup,
mixed-grid addressing and variable step lengths. The measurements do not
separate these costs. The open stand averaged only 2.7 steps per region
visit, which leaves little work over which to spread cache bookkeeping.
Keep the variants as controls. Avoid further tuning of the selector alone.

## How much could one scene-wide query skip?

**A perfect nearest-hit limit removed a further 16.82% of camera steps in
the forest.** The strongest opportunities were dense instances and layered
industrial gratings. A shared scene index should work on arbitrary Voxlets
instances. Choose by overlap, bounds, error, transform and residency in
each view. No species tag or grouping component is needed.

In a separate untimed diagnostic, snapshot the opaque depth, run ordinary
depth-clipped tracing and snapshot the winning depth. Replay the same draws
immediately with that second limit, preserving transforms, LOD choices,
ownership, random seeds, temporal phase and the tie margin. A miss leaves
the opaque limit in place. Repeat independently per cascade. Counters
cover rays after ownership, unique pixels touched, box entries after
clipping, pixels entering multiple boxes and remaining traversal steps.

This assumes perfect foreknowledge and charges nothing for building,
ordering or traversing an index. It bounds the step reduction from earlier
termination for this tracer. An index could separately reduce rectangle
rasterization, ray setup or shading costs. It can also introduce overhead.

| Camera view | Rays per touched pixel | Entries per entered pixel | Pixels with multiple entries¹ | Entries skipped | Steps saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open stand | 1.07 | 1.03 | 2.9% | 0.11% | 0.03% |
| Dense stand | 4.97 | 4.63 | 89.0% | 38.70% | **38.36%** |
| Ridge walk | 2.76 | 2.39 | 60.8% | 17.33% | **16.82%** |
| Gratings side by side | 1.00 | 1.00 | 0% | 0% | 0% |
| Gratings four deep | 4.00 | 4.00 | 100% | 33.66% | **34.25%** |

¹ Fraction of pixels with at least one actual box entry. The stand and
grating controls each use one fixed pose. The walk sums 13 poses. The
dense stand changes spacing from 1.0 to 0.32. Both grating views use the
same 64 sparse 64 × 64 × 8 panels at 108 px nominal extent. Their summed
candidate ray counts differ by less than 1%. Holes remain transparent.

The forest camera entered 2,566,822 boxes across 1,074,427 pixels.
Knowing the winner eliminated 444,837 entries and 8,429,025 steps.
Candidate hits fell from 527,339 to 430,084 across 430,083 hit pixels.
The one extra candidate is consistent with the conservative tie margin.
The 13 diagnostic images matched the ordinary clipped replay exactly.

| View | After opaque depth | With known winner | Steps saved |
| --- | ---: | ---: | ---: |
| Approach, frames 0–30 | 641,947 | 580,477 | 9.58% |
| Crest, frames 40–70 | 15,865,138 | 13,271,224 | 16.35% |
| Valley, frames 80–120 | 33,594,324 | 27,820,683 | 17.19% |
| Camera total | 50,101,409 | 41,672,384 | **16.82%** |
| Light cascade 0 | 69,221,732 | 67,578,339 | 2.37% |
| Light cascade 1 | 8,650,159 | 8,461,292 | 2.18% |

The timed `depth` variant clips only the camera. This diagnostic additionally
used opaque shadow depth, reducing both cascades from 83.11M to 77.87M
steps before testing the nearest sampled hit. The latter saved only
**2.35%** more in the light views and **8.02%** across all three views
combined, weighting every step equally. Up to six requested voxel casters
were absent from the camera's request set. Keep independent light queries.

View direction matters. With the panels side by side, the angled light
could save 25.29% of its steps while the camera saved zero. Stacking the
panels along the camera direction reduced the light opportunity to 4.54%.
A global switch based on scene type would miss this reversal.

## What to test next

1. **On a target GPU, try one procedural box per instance first.** Put
   transformed instances in a top-level acceleration structure (TLAS)
   referencing shared bottom-level structures (BLAS). Clip to the current
   opaque depth, check exact local bounds, apply the same fade ownership
   and use the existing stochastic tracer. Report the actual accepted event
   in a common world-ray parameter. Preserve instance and cell identity
   for motion and shading. A box alone cannot occlude anything. Candidate
   order may vary, so seed by sample and instance and keep the closest hit.
   Include builds, refits, synchronization, memory and changing LODs.
2. **Use shared 8×8 or 16×16 tile lists as the software comparison.**
   Start with the dense stand and stacked panels, then check the open
   control and hill. The [previous tile pass](performance-experiments.md)
   still drew each instance independently. Here one sample shares its best
   distance across all candidates. Use conservative entry bounds, exact
   interval tests and a fallback for overflow. Time binning, sorting,
   compaction and traversal together. Keep direct clipped drawing available
   for sparse views. Never reuse a sampled hit as opaque depth next frame.
3. **Measure precomputed cuts.** Deduplicate a few projected-size
   bands of aligned fine and coarse bricks, select one conservative cut
   per instance and view, then traverse uniform regions. Try hierarchical
   grid traversal before adding many proxy draws. Compare against the
   existing cluster shader for gaps, scale, shear, transitions and the
   resident parent fallback. If the per-instance ray query spends most
   time inside boxes, test occupied-region BLASes sharing those cuts.
   Independent, stable per-region draws require distribution and temporal
   tests because individual samples change.
4. **Defer world-space merging** to distant static groups where instance
   motion and identity can be retired. It trades sharing and update costs
   for fewer searches. Test seams, dirty rebuilds, overlapping materials
   and directional extinction in common world units. Recalibrate against
   combined source rays, including alpha-tested cards. Simple averaging
   can lose gaps.

Compare each change against depth-clipped ordinary traversal on the same
device. Judge the full view and incremental p95 with moving instances,
including sparse views, off-camera casters and zoom reversals.

## Ray-query check and reproduction

`--check-queries` is a correctness check for the active Bevy device.
This M1 Max exposed and enabled `EXPERIMENTAL_RAY_QUERY` on Metal.
The [probe](https://github.com/phayes/lodlets/blob/05f78fc/examples/forest/regions.rs) builds one procedural AABB per
occupied 4³ block in each fine scalar field. It sends a full and a halfway
clipped orthographic ray through each XY cell centre. The [query shader](https://github.com/phayes/lodlets/blob/05f78fc/examples/forest/regions.wgsl)
uses independent per-cell draws. A CPU scan of the packed rates checks
each hit, miss and distance with a 0.001-cell limit.

| Field | Occupied blocks | Rays | Full hits | Clipped hits | Largest error in cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linden | 9,296 | 51,200 | 9,344 | 5,381 | 0.00001145 |
| Pine | 1,350 | 11,424 | 1,324 | 618 | 0.00000763 |

All 62,624 rays passed. Each field used a single identity instance. This
leaves oblique rays, arbitrary affine transforms, a moving TLAS, SGGX
shading and dedicated-hardware timing open. The regular examples require
no ray-query support. All GPU times in this report used shader traversal.

```sh
target/release/examples/check
target/release/examples/forest --check-queries
sh tools/quality/forest.sh review
sh tools/quality/forest.sh time
```

The [script](https://github.com/phayes/lodlets/blob/05f78fc/tools/quality/forest.sh) writes to `bakes/forest` by default.
`review` writes PNGs and separate work counters. `time` writes paired CSVs,
logs and power checks. Both compare `--method instance` with and without
`--no-depth-clip`. Use `--review DIR` or `--pairs 240 --csv FILE` for one
replay. The [pre-cleanup revision](https://github.com/phayes/bevy_voxlets/tree/3674bb2)
also contains the retired cluster experiments. The separate perfect-knowledge diagnostic uses a temporary
instrumented build. Its patch, commands and per-view CSVs accompany the
measurement archive. The regular plugin performs no second traversal.

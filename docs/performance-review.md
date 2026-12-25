# Voxlets performance review

> **A record of the [original renderer](old-path.md),** which has been removed. To run its commands,
> check out commit `05f78fc`.

**Profile the camera, shadow cascades and depth copy first.** Of the
proposals in `docs/further-ideas.md`, local level selection by measured error
is the most promising experiment for visible trees. Test occlusion on a separate
scene with solid foreground geometry. Defer changes to the asset format
and paging until those experiments have a measured payoff.

This review records the control through `6deb1e4`. The [follow-up
experiments](performance-experiments.md) measure cluster selection,
occlusion and splatting against stochastic first-hit traversal.

## How much time do we need to save?

The target is **2 ms p95 incremental GPU time** at 108 px. The two
baseline runs took **4.21 and 3.62 ms**. Meeting the target requires
roughly **45–53%** less incremental time at the 95th percentile.

The release `grove` example renders 64 moving crowns sharing two assets
on an Apple M1 Max with Metal, 1920 × 1080, TAA and two 1024² cascades.
Size is the nominal maximum screen extent of the grid. Each run warms
both the empty and populated view for 48 frames, then pairs 300 frames
by trajectory position. The table shows median / p95 of those incremental
GPU times in milliseconds. AC power was checked before and after each
run. The second set of comparison cases ran in reverse order.

| Configuration | Run 1 | Run 2 | Resident field bytes |
| --- | ---: | ---: | ---: |
| 108 px, default | 2.660 / 4.213 | 2.885 / 3.616 | 1,453,072 |
| 108 px, spacing 0.42 | 3.101 / 3.771 | 2.615 / 3.279 | 1,453,072 |
| 108 px, no foliage shadows | 1.919 / 2.762 | 1.721 / 5.846 | 1,164,504 |
| 108 px, 3 px limit | 1.646 / 2.512 | 1.626 / 4.866 | 350,944 |
| 108 px, 3 px limit and no foliage shadows | 0.833 / 2.361 | 0.796 / 3.090 | 350,944 |
| 43 px, default | 0.519 / 3.065 | 0.449 / 2.970 | 167,520 |


**What we can infer.** At 108 px a coarser cell limit cut median
incremental cost from 2.66–2.89 ms to 1.63–1.65 ms. That makes selective
coarsening worth investigating. Its p95 varied from 2.51 to 4.87 ms.
The 43 px runs had medians below 0.52 ms but p95 near 3 ms, compared
with 1.60 ms p95 in the original implementation report. The 43 px result
needs another check under controlled load before treating it as a safe
crossover.

Disabling foliage shadows helped the median both times, but p95 varied
from 2.76 to 5.85 ms. Even combining the two shortcuts missed 2 ms.
Heavier overlap changed the median in opposite directions across runs.
This test puts foliage in front of other foliage. Solid terrain and
buildings could offer much more occlusion.

The empty view also varied. Independent runs cannot isolate the exact
cost of a pass by subtracting their percentiles. Capture per-pass timings
and keep paired frame data for the next test, including the slow frames.
The byte counts describe resident field buffers only. They exclude
instance data, staging buffers, driver allocations and other targets.

## What a coarser grid costs visually

In a separate viewer replay I held the **diameter** at 108 px and changed
the maximum projected cell edge from 1.5 to 3 px. Each row compares the
voxel endpoint against full geometry at the same pose. These are patch
errors in percentage points (pp). Negative sky bias means too little sky.
The camera uses a 1440 × 900 viewport. The stand benchmark uses a different
size convention and multiple moving trees, so this comparison isolates the effect of
the setting on each individual specimen.

| Specimen | Cell limit | Camera level | Sky bias | Mean sky error | Mean light error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linden | 1.5 px | 1 | −2.70 | 3.41 | 2.34 |
| Linden | 3 px | 2 | −3.16 | 3.63 | 2.34 |
| Scots pine | 1.5 px | 0 | −1.57 | 2.11 | 5.75 |
| Scots pine | 3 px | 1 | −1.20 | 2.29 | 5.40 |

The Stage 5 guides are 2.5 pp absolute bias, 5 pp mean sky error and
3 pp mean light error. **Keep 1.5 px for the control.** Doubling the
limit increases sky error on both species. The linden already blocks
too much sky and the pine still misses the light target. Choose camera
and cascade settings separately before trading quality for speed.

### What changed at the mesh boundary

The viewer's new default sets the midpoint at one physical pixel per
finest baked voxel. This controls the mesh fade independently of the
cell limit above. With the original grid sizes, the linden crown,
whole linden and maple card reached 50% voxel ownership at projected
diameters of 146, 220 and 62 px respectively. The explicit 240 px
linden motion replay still reproduced every saved image and CSV.

At the new linden midpoint the fade reduced peak luminance change error
from 0.00338 to 0.00288 on the zoom reversal, while moving error rose
from 0.00360 to 0.00408. The moving target is 0.002. Both whole-tree
replays also reached 50% at their respective midpoints. At those poses
the fully voxelised trees had 3.66 pp and 4.17 pp light error for linden
and pine respectively. Separate foliage and trunk masks are needed to
judge bark leakage. The combined image can hide errors in either part.

## Recommendations for the proposals

### 1. Profile camera rays and shadow rays separately

Time the camera pass, each cascade and the depth refresh individually.
Count rectangle fragments, grid misses, empty 4³ block skips, cell visits
and accepted hits per view in a separate diagnostic build. The current
renderer already clips instance rectangles to the viewport and skips
empty blocks. It traces the surviving ray to its first hit or the grid
exit, then competes with existing depth. A tighter projected bound or
a shorter ray may be enough to avoid much of the work.

Use three controls. Keep the present unobstructed stand, add a hill and
solid foreground meshes, and run a stand with actual near geometry and
fades. The current voxel-only benchmark cannot tell us how often the
125-million-triangle pine draws or what the overlap band costs. Compare
the host's lower-detail mesh and impostor at equal screen coverage.
Report the near, transitioning and far instance counts alongside GPU time.

### 2. Try error-based selection within the voxel field

First estimate the opportunity offline. For aligned regions spanning
several blocks, measure transmittance and depth error against held-out
source rays, including oblique and light directions. Count the cell
visits saved if each region can use the coarsest level that passes.
Dense regions are candidates, but holes and silhouettes need protection
from every viewing direction. Test masked cards alongside real leaves.

There is a layout constraint. `Grid::covering` currently subtracts half
a cell from the lower bound *at each level*, and the API accepts
non-dyadic edges. A coarse block need not correspond to eight finer ones.
Use shared region boundaries for the experiment. Clip every ray segment
to exactly one owner and carry the same optical-depth budget across
boundaries. Reject cracks, double attenuation and pops during eviction.
Keep the current format until a prototype wins after indirection and
divergence costs.

### 3. Separate culling from streaming

**Culling.** Test clipping camera rays against the current opaque prepass
depth in the occluded control. If many complete regions can be skipped,
try conservative tile culling and then a depth pyramid. Previous-frame
depth needs a current-frame retest on moving boundaries and camera cuts.
A stochastic leaf hit cannot serve as a persistent opaque occluder.
Keep shadow visibility independent so off-camera casters survive.

**Streaming.** Keep the current shared whole-level buffers with pinned
coarse fallbacks. The repeated two-asset stand uses about 1.4 MiB of
field data at 108 px. This tells us little about peak allocations for a
diverse forest. Test many unique bakes, fast camera travel and enforced
upload limits first. Invest in error-ranked page requests and resident
parents if upload spikes, fallback duration or peak memory justify them.
Preserve a separate source-ray bake per level to keep canopy gaps.

### 4. Compare splats only if traversal dominates

Benchmark a near-one-pixel band against the same fields, seeds, shadows
and camera paths. Include projection, binning and overdraw. Centre-depth
splats lose within-cell depth and can put a fragment on the wrong side of
an embedded branch. Try splats as conservative candidate generation with
an exact ray segment test at the pixel. Require matching sky fractions,
depth order, moving silhouettes and motion vectors. Retain traversal for
large cells and as the reference.

### 5. Keep the other ideas independent

| Proposal | Recommendation |
| --- | --- |
| Ordinary meshes near and voxels far | Keep this as the baseline. Sweep the one-pixel threshold and fade width in a realistic forest. If whole-tree bark leaks or gets thick, compare a simplified persistent trunk against finer wood cells. |
| Combined triangle and voxel clusters | Defer until a supported meshlet path exposes comparable cluster error and can relinquish depth before material shading. Keep the ordinary masked-card path available. |
| Cage deformation and merged skeletons | Keep animation in the host. Measure the error of the current affine hierarchy at the handoff first. Reduce or stop distant animation by projected displacement. Consider an optional cage only for visible joint errors, with previous-frame motion and light rays tested. |
| Pixel-scaled hash | Treat this as a stability experiment for projects without TAA. The initial optical-depth draw happens before the hit position is known. Use a stable ray anchor, independent instance seeds and a uniform threshold distribution when mixing scales. Check two 50% layers leave 25% sky and replay zoom and reversal. |
| Automatic extinction, gap control and mixed channels | Tackle residual coverage errors as bake experiments. Use held-out rays and geometric orientation for fit selection. Measure mixed block frequency, extra reads, divergence and branch silhouettes before paying for second-channel data. |

### 6. Test Procgena specimens and grass in their host scenes

Start with a known specimen replacing its individual impostor. Compare
against the actual mesh and impostor cost before expanding to tile
impostors. For grass, profile near-blade shading and try simplified
blades with the existing dither to address speed.

For far cover, compare painted terrain, a directional density profile by
height, and a shallow voxel tile on a hill viewed at grazing angles.
The profile is the cheapest experiment that could restore visible height.
At grazing angles a thin vertical layer can still require many steps.
Measure the added cost and edge stability before trying half resolution.

If full tiles win visually, bake per plant mix on a worker and cache
by source and recipe. Prewarm before the handoff because the current GPU
baker waits for readback. Apply terrain height, mowing and density masks
in the host. Test rotated variants and low-frequency world-space noise
only if repetition is visible. Include ferns and bushes once their
silhouettes and gaps survive the same tests.


## Reproduce the comparisons

Use the two standard foliage-only bakes from the README and a release
build. Check power before timing and leave the GPU idle between runs.
Each call below starts fresh. The second default run starts the reverse sweep.

```sh
cargo build --release --locked --example grove --example tree
measure_voxlet_stand() {
    ./target/release/examples/grove bakes/production/linden.voxlets \
        bakes/production/pine.voxlets --pairs 300 "$@"
}
measure_voxlet_stand --pixels 108
measure_voxlet_stand --pixels 108 --spacing 0.42
measure_voxlet_stand --pixels 108 --no-shadows
measure_voxlet_stand --pixels 108 --cell-pixels 3
measure_voxlet_stand --pixels 108 --cell-pixels 3 --no-shadows
measure_voxlet_stand --pixels 43
measure_voxlet_stand --pixels 108
measure_voxlet_stand --pixels 43
measure_voxlet_stand --pixels 108 --cell-pixels 3 --no-shadows
measure_voxlet_stand --pixels 108 --cell-pixels 3
measure_voxlet_stand --pixels 108 --no-shadows
measure_voxlet_stand --pixels 108 --spacing 0.42
```

For the independent image controls, use the same camera and vary only
the cell limit. The final command tests motion at the new default.

```sh
for limit in 1.5 3; do
    ./target/release/examples/tree --specimen TICO5 --switch 108 \
        --cell-pixels "$limit" --frames 16 --review "bakes/performance/linden-$limit"
    ./target/release/examples/tree --specimen PISY5 --switch 108 \
        --cell-pixels "$limit" --frames 8 --review "bakes/performance/pine-$limit"
done
./target/release/examples/tree --specimen TICO5 --motion --frames 16 \
    --review bakes/performance/linden-motion
```

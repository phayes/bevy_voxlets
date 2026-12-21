# Local voxel LOD, GPU occlusion and splatting

**Keep stochastic traversal as the default.** See the [mixed forest
follow-up](forest.md) for the depth test with near geometry and fades,
and the two attempts to amortize cluster selection.

In the original stand, depth clipping preserved the two diagnostic
frames exactly and cut median incremental GPU time by about 40% behind
opaque barriers. The 108 px stand still missed the [Stage 5](stage5.md)
2 ms p95 target in every configuration.

| Experiment | Recommendation | Evidence on Apple M1 Max |
| --- | --- | --- |
| Clip against current opaque depth | Advance to a mixed scene | 3.09 → 1.84 ms median behind barriers in the repeat. Little change in the open. |
| Compact camera tiles on the GPU | Keep as a comparison | 2.11 ms behind barriers. The cheaper camera pass did not recover the cost of the whole path relative to clipping. |
| Pick resolution per 8³ region | Rework before adopting | At tolerance 0.05, 16% fewer camera steps cost 16–24% more median time and 25% more field bytes. At 0.10 the linden thickened without a repeatable win. |
| Rasterize individual occupied cells | Set this implementation aside | Exact in-cell hits worked. Timing exceeded tracing by over 3× at 108 px and about 3–4× at 43 px. |

The [original review](performance-review.md) describes the proposals and
earlier controls. All methods remain available in `tree` and `grove`.
The default `.voxlets` file, near rendering and transform contract are unchanged.

## Paired GPU measurements

Metal on AC power, release build, 1920 × 1080, TAA, 64 independently moving
crowns sharing linden and Scots pine bakes, two 1024² shadow cascades and
the default 1.5 px whole-level cell limit. Each process warms up for 48
frames per scene, then measures 300 positions in an empty replay and the
same 300 positions with voxlets. Each delta is populated minus empty GPU
time at the **same position**. The barriers remain in both replays. Frames
include the camera, shadows, depth refresh and any added GPU culling.
The stand has no near meshes or fades. Its size is nominal grid extent.

**Median / p95 incremental GPU milliseconds**, nearest rank. The first
sweep adds pass timestamps and depth markers. The second runs in reverse
order with only the frame timer. Treat small differences as inconclusive.
Power was checked before and after every timed process.

| Scene | Method | Profiled | Repeat |
| --- | --- | ---: | ---: |
| Open, 108 px | Trace | 2.833 / 4.239 | 3.087 / 3.806 |
| | Clusters 0.05 | 3.517 / 4.495 | 3.594 / 4.528 |
| | Clusters 0.10 | 3.029 / 3.570 | 3.024 / 3.858 |
| | Depth clip | 2.749 / 3.712 | 3.027 / 3.559 |
| | Tiles + clip | 3.714 / 4.920 | 3.685 / 4.437 |
| | Splat | 9.734 / 12.218 | 10.115 / 12.282 |
| Barriers, 108 px | Trace | 3.157 / 4.040 | 3.090 / 4.042 |
| | Depth clip | 1.863 / 2.746 | 1.841 / 2.679 |
| | Tiles + clip | 2.192 / 3.068 | 2.110 / 2.871 |

Both **43 px** sweeps used only the frame timer. Trace gave 0.400 / 2.737
and 0.544 / 1.995, clusters 0.05 gave 0.468 / 0.912 and 0.552 / 3.040,
and splats gave 1.697 / 2.459 and 1.625 / 2.535. The tail varied enough
to preclude choosing a switch distance from this sample.

### Where the GPU spent time

Median pass intervals in ms from the first sweep. Metal can overlap
passes. **Do not sum these columns** or subtract them from the frame
delta. The copy column measures the gap between dependent compute
markers on either side of the depth refresh. It includes synchronization.
The cascade columns follow Bevy draw order.

| Scene and method | Camera | Cascade 0 | Cascade 1 | Copy interval | Tile compute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open trace | 3.022 | 0.850 | 1.100 | 0.066 | — |
| Open clusters 0.05 | 3.551 | 0.987 | 1.258 | 0.072 | — |
| Open clusters 0.10 | 2.938 | 0.808 | 1.021 | 0.067 | — |
| Open depth | 3.021 | 0.844 | 1.057 | 0.069 | — |
| Open tiles | 2.616 | 0.862 | 1.125 | 0.069 | 0.723 |
| Open splat | 9.517 | 3.867 | 4.515 | 0.076 | — |
| Barriers trace | 3.097 | 0.846 | 1.084 | 0.068 | — |
| Barriers depth | 1.898 | 0.848 | 1.108 | 0.066 | — |
| Barriers tiles | 1.002 | 0.851 | 1.089 | 0.067 | 0.112 |

### How much work disappeared?

A separate diagnostic shader counts one frame after warmup. It never
runs during timing. Steps include empty-block jumps. Hits count first
events before the final hardware depth test. The barriers occlude a
large portion of this particular view.

| Camera | Rectangle fragments | Rays entering grid | Steps | Empty jumps | Hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trace, either scene | 680,759 | 602,300 | 13,292,184 | 6,062,640 | 130,203 |
| Open clusters 0.05 | 680,759 | 602,300 | 11,175,623 | 2,763,840 | 130,154 |
| Open depth | 680,759 | 602,300 | 13,292,184 | 6,062,640 | 130,203 |
| Open tiles | 786,752 | 602,300 | 13,292,184 | 6,062,640 | 130,203 |
| Barriers depth | 680,759 | 167,258 | 3,773,624 | 1,790,288 | 33,024 |
| Barriers tiles | 224,192 | 167,258 | 3,773,624 | 1,790,288 | 33,024 |

Depth clipping cut camera traversal 71.6% in the occluded frame. Tile
compaction then removed much of the remaining rectangle work, with no
further reduction in steps. In the open, rounding out to tile boundaries
actually increased rectangle coverage. The two cascades retained 3,095,470
steps in both occlusion modes, including off-camera casters.

Resident field buffers used 1,453,072 bytes for trace and both occlusion
modes, 1,822,044 for clusters and 1,713,888 for splats. These counts
exclude instances, transient memory, targets and driver allocations.
Tile mode also builds a 132,600-byte depth hierarchy at 1080p plus an
eight-byte entry per reserved tile and indirect arguments per batch.
Peak GPU memory and diverse-asset streaming remain open measurements.

## What each experiment does

### Error-based cluster LOD

`voxlets_cli --clusters` writes a separate `.clusters` file. Each regular
level gets a new grid with the same lower bound, twice the cell edge and
padding only at the upper faces. It is rebaked from the original source.
This works with non-dyadic input levels and odd numbers of 4³ blocks.
One coarse block covers up to 8³ fine cells. Source key, fit, layout,
counts and error values are checked when loading.

For each occupied candidate, cast 64 oblique test rays in each of six
directions through the source, including the original alpha test. Compare
fine and coarse predictions of transmittance at the midpoint and exit
with the binary source visibility there. For each direction take the
positive part of the increase in mean squared prediction error and add
one quarter of the mean absolute change in predicted transmittance.
Average the mean and worst direction scores. This is a heuristic for
coverage and first-event depth. It does not bound colour or lighting error.
An occupancy disagreement at the whole-region level forces fine cells.

The camera and each cascade make their own selection. Use coarse cells
when score × projected coarse edge at the region centre is at most the
tolerance, with a 3 px coarse-edge cap. Zero tolerance forces fine.
The shader uses one optical-depth budget across region boundaries and
clips to the original bounds. The regular whole-level residency policy
admits or evicts both grids together. This prototype tests two local
resolutions per selected level. It has no local hysteresis or separate
page streamer.

At 0.05 the open frame took 5,825,454 coarse steps. Extra header reads,
per-step selection and divergent work are plausible costs. The counters
do not isolate their individual contributions. A useful next test would
select once on entry to a region and amortize that decision across its
cells. Keep the current file format while testing it.

### Current-frame occlusion

`depth` caps each primary ray at the opaque prepass surface plus a small
safety margin. Normal depth testing still resolves ties and intersecting
branches. `tiles` also reduces current reverse-Z depth over 8 × 8 children
and 64 × 64 parents. It rejects a tile only when its furthest covered
depth is nearer than a conservative instance bound. Visible tiles go
to an indirect draw. Oversized lists fall back to clipping. The
hierarchy uses no stale depth, no stochastic leaf history and no
camera-dependent shadow rejection.

The two occlusion paths reproduced the control PNG exactly in both stands.
Each also matched all 78 saved PNGs and four CSVs from the linden motion
replay byte for byte, including the 25 frames of the automatic fade.
The native `check` moves a foreground pole across the volume and
compares all captured channels including shadow samples. A mixed scene
with terrain, moving near geometry and a measured fade population is
the next test. Solid barriers give an optimistic case for that workload.

### Occupied-cell splats

Each occupied record generates a conservative quad. A fragment intersects
its actual cell in specimen space, samples an independent exponential
free path in that segment and writes the event depth. The closest accepted
fragment wins. Independent survival probabilities multiply, preserving
the same expected sky fraction. SGGX shading, motion vectors, the near
fade and both shadow views use the existing contracts. Random draws
differ from traversal, so compare distributions and depth order.

The open camera rasterized 2,895,270 candidate fragments for 2,225,147
cell intersections and 210,275 accepted events before depth testing.
The cost includes projecting six vertices per cell and handling overdraw.
This rules out this exact, direct rasterizer for the measured stand.
A front-to-back binned visibility buffer with early rejection would be
a different experiment.

## Image checks

The `check` example puts two independent 50% sheets behind one another.
A colour change identifies which half of the front sheet went coarse.
The mixed path left **25.15%** sky with 4,137 fine and 4,072 coarse front
hits. Splats left **24.84%** sky. The expected result is 25%. Depth was
checked against the accepted cell at each hit.

The viewer compares the voxel endpoint to full geometry at 1440 × 900
using the [same patches](visual-quality.md) for each method. Both trees
use 108 px projected **diameter**. The maple at 76° and the fir branch use
their one-pixel midpoint poses. Each row reports **sky bias / mean absolute
sky error / mean absolute light gap error** in percentage points.
Negative bias means too little sky. Sixteen settled camera samples per pose,
eight for Scots pine. Light gaps include the stationary shadow sampling noise.

| Specimen | Trace | Clusters 0.05 | Clusters 0.10 | Splat |
| --- | ---: | ---: | ---: | ---: |
| Linden | −2.70 / 3.41 / 2.34 | −2.85 / 3.47 / 2.34 | −3.11 / 3.58 / 2.34 | −2.37 / 2.91 / 3.91 |
| Scots pine | −1.57 / 2.11 / 5.75 | −1.27 / 2.20 / 6.18 | −0.99 / 2.35 / 5.33 | −1.74 / 2.30 / 4.47 |
| Grazing maple | −5.51 / 5.51 / 3.91 | −5.57 / 5.57 / 5.47 | — | −5.34 / 5.40 / 3.91 |
| Fir branch | +0.86 / 3.50 / 5.86 | +0.60 / 3.63 / 5.86 | — | +1.61 / 3.69 / 2.34 |

Both tree control summaries matched the previous 108 px replay. All
methods met the tree mean sky guide of 5 pp. No method met both tree
bias (2.5 pp) and light (3 pp) guides across both species. The two masked
card views stayed under 6 pp mean sky error, with a persistent excess of
coverage at grazing incidence. Filtered mip and angle sweeps remain
necessary before generalizing about cards.

On the linden zoom reversal with automatic fading, moving luminance error
and peak change error were 0.00408 / 0.00288 for trace, 0.00418 / 0.00300
for clusters 0.05, and 0.00413 / 0.00315 for splats. All exceed the 0.002
moving-error guide. These are frames 0–24 of the default one-pixel path.

## Run the experiments

Prepare the [RAMI trees](test-assets.md) and [Procgena card fixtures](visual-quality.md).
From the repository root, connect to AC power and leave other GPU work idle.
The script checks power via `pmset` on macOS. Supply an optional second
argument to change the output directory from `bakes/methods`.

```sh
cargo build --release --locked -p voxlets_cli
cargo build --release --locked --example check --example tree --example grove
./target/release/examples/check
sh tools/quality/methods.sh bake
sh tools/quality/methods.sh time
sh tools/quality/methods.sh work
sh tools/quality/methods.sh review
```

The [replay script](../tools/quality/methods.sh) writes the first sweep's
per-frame CSVs, timing logs, diagnostic PNGs and image-quality folders.
`a-` means open, `b-` means barriers, `wide` means 0.10 and `repeat-` marks
the reverse run. Use `--profile file.csv` with `--pairs` for pass timestamps
and `--work` for counters in a separate frame.

For a Bevy host, insert one `VoxletExperiment` resource at a time.
`Trace` needs no setup. `Depth` and `Tiles` use the current camera prepass.
`Splat` builds the occupied-cell list on upload. For `Clusters { tolerance }`,
construct the asset with `VoxletAsset::with_clusters` after
`ClusterData::decode`, or obtain the companion directly from
`BakePlan::clusters` or `BakePlan::clusters_gpu`. The latter bakes aligned
levels on the GPU and scores the independent rays on the CPU.
The ordinary asset loader leaves assets without companions on regular
traversal. Both examples require the sibling file in cluster mode to
avoid timing an accidental fallback.

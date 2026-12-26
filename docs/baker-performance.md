# GPU baker performance

**Reuse the device across assets.** Keep a `GpuBaker` in the host application
or chain CLI jobs with [`--next`](implementation.md#bake-the-trees). A batch
shares the device and pipelines. Each job gets its own source, recipe,
buffers and output file. The CPU and GPU produce the same layout.

> **Bakes no longer compute error scores.** They estimated how much detail each coarser level loses,
> and were removed with the [original renderer](old-path.md). All times on this page include them, so
> bakes should now be a little faster than shown. That has not been measured.

## What changed

- Decode RAMI geometry directly into the baker. Building the reference
  viewer's separate BVH and importing excluded wood cost more than the
  entire linden bake. The reference renderer still uses its own CPU BVH.
- For CPU bakes, build the placement hierarchy and the triangle trees of
  reused meshes with 12-bin surface area splits. Keep median splits on singly placed
  meshes. Reserve enough levels for a balanced finish so both the CPU
  traversal stack and pathological input depth stay bounded.
- On the GPU, query an expanded cell box once. Transform it into mesh
  space for each candidate placement. A short list of up to 32 pairs of
  placement and face IDs serves all 3N² rays in that cell. Overflow goes
  through the complete stackless BVH. Both paths test the exact triangles,
  sidedness and alpha. Only an accepted hit shortens the remaining ray.
  The placement and face IDs break ties at equal depth.
- At the default 8 × 8 samples, group forward and reverse rays into
  separate sets of 32 lanes. Restore their original order before
  reduction. Other sample counts retain their normal lane order. Every
  mip still samples the original geometry.
- Allow up to 4,194,304 rays per submission, subject to the device's
  dispatch and buffer limits. At the default sample count that is 21,845
  cells. The compute shader search [gets a quarter of that](#limiting-each-submission). The list uses 264 bytes per cell, up to 5.5 MiB per default
  batch. At very low sample counts the per-axis dispatch limit can allow
  a larger list. For 65,535 cells this is 16.5 MiB. The lists are temporary.
- Compute the error scores on the GPU, which the CPU did before. This step
  has since been removed.

## End-to-end measurements

Apple M1 Max, Metal, release builds on AC power. Compare the previous
baker at `45dd3f7` against this change. Run one warmup pair per fixture
and six measured pairs, alternating the order. Each process includes
asset loading and a fresh device. Check that each binary repeats its own
output exactly. Every job decodes its written asset and checks equality.

The **prepare** interval covers import and the host acceleration structures.
**Bake** starts after device and pipeline creation. It includes upload,
candidate selection, GPU work, waits, sparse packing and score generation.
Both intervals use the millisecond-resolution CLI output. Wall time runs
from process start through output verification and exit. Report medians
for each interval independently.

| Fixture | Prepare ms, old → new | Bake ms, old → new | Bake speedup | Old wall s | New wall s | Faster bakes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linden | 899 → 116.5 | 401.5 → 145 | 2.77× | 6.440 | 5.842 | 6/6 |
| Scots pine | 45 → 32 | 503 → 246.5 | 2.04× | 5.663 | 5.837 | 6/6 |
| Maple card | 128 → 128 | 107.5 → 69.5 | 1.55× | 5.365 | 5.780 | 6/6 |
| Fir branch | 127 → 127 | 23.5 → 19.5 | 1.21× | 5.266 | 5.702 | 5/6 |

One process for all four jobs took **6.35 seconds** at the median.
Separate launches took 22.77 s with the original CLI and 23.17 s
with the revised one, summing each repetition and then taking the
median. The batch was 3.65× faster than separate launches of the
same binary. Each of the four outputs matched its single-job file byte
for byte on every repeat. Batch runs followed the paired sweep and
used a separate warmup.

The revised baker was faster on 23 of the 24 measured pairs. The last
fir branch pair tied at 23 ms. For separate launches, only linden saved
wall time. Pine and the cards took 0.17–0.44 s longer end to end in this
sample. For applications baking many inputs the important distinction
is whether they reuse the device. Reuse amortizes initialization and
makes the per-asset reductions useful.

The device setup cost was unusually large on this host. In a timed
startup probe, requesting the device took about five seconds even at
portable buffer limits. Reducing the limits and disabling indirect-call
validation in a diagnostic build gave no consistent total benefit.
Production keeps validation and support for the adapter's larger buffers.
These wall times describe this test machine and driver session.

## Ray tracing hardware

**On an RTX 3050 Laptop, ray tracing hardware bakes the pine 8.7 times as fast and
the linden about 9% faster.** The GPU baker uses it whenever the device has ray
queries. Pass `--no-ray-tracing` to compare against the compute shader search.

The table shows median bake times in milliseconds.

| Tree | RTX 3050, off | RTX 3050, on | M1 Max, off | M1 Max, on |
| --- | ---: | ---: | ---: | ---: |
| Linden | 224 | 204 | 142 | 150 |
| Scots pine | 474 | 54 | 236 | 113 |

The hardware replaces the full search of the tree. The baker needs that search for cells
with more than 32 candidate triangles. When this was measured, it also needed it for the
error scores.
In the pine, 74–97% of cells at each level are that crowded. In the linden's finest
level it is 0.2%, so most of its rays still use the short lists.

The hardware only proposes triangles. The baker's own code still decides whether a
cutout, a one-sided surface or an edge counts as a hit. Meshes that are solid and
two-sided skip those proposals, and only their final hit is checked. The compute
shader search takes over if that check disagrees, or if the source has more than
16.7 million triangles or placements.

**Results can differ slightly.** Turning the hardware on changed these files:

| Fixture | Changed voxels | Appear or vanish | Peak transmittance change |
| --- | ---: | ---: | ---: |
| Linden, maple card, fir branch | 0 | 0 | 0 |
| Linden with bark | 6 of 50,632 | 0 | less than 0.00001 |
| Scots pine, RTX 3050 | 434 of 21,151 | 4 | 0.036 |
| Scots pine, M1 Max | 400 of 21,151 | 4 | 0.047 |
| Pine with bark, M1 Max | 357 of 31,649 | 2 | 0.021 |

A ray that grazes an edge can pass the hardware test but fail the baker's, or the
reverse. The baker catches the first case and not the second, so every difference made
the pine slightly more transparent. The mean change was at most 0.00009, about the
same as between the CPU and the compute shader. In the pine with bark, where leaves
and wood can swap places in a voxel, colours changed by up to 22 of 255. Some of the pine's placements are
nearly flat, which makes rounding matter more there. Expect different bytes from GPUs
with and without ray queries.

**Conditions.** Vulkan on Windows 11, NVIDIA driver 621.47, and Metal on macOS, 22
December 2026. Each process baked one tree six times, and the first bake was not
counted. The RTX 3050 results are medians of four rounds and the M1 Max results of
two, reversing the order every round. **A game and a browser were open on the RTX 3050**,
using about a third of the GPU before each round, so treat the linden's 9% as
approximate. The M1 Max has no ray tracing hardware, so its results show Metal's own
search. The first bake in a process can take up to half a second longer there.

## Limiting each submission

**Without ray queries, one submission used to keep the GPU busy for up to 291 ms on the pine
with bark.** That freezes an app that draws while it bakes.

The compute shader search now traces at most 1,048,576 rays per submission. The table shows
median bake times for both trees with bark, and their longest submission, in milliseconds.

| Tree and GPU | Bake at 4M rays | At 1M | At 262k | Longest at 4M | At 1M | At 262k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pine, M1 Max | 868 | 915 | 1,120 | 291 | 117 | 49 |
| Linden, M1 Max | 906 | 977 | 1,247 | 87 | 38 | 13 |
| Pine, RTX 3050 | 559 | 568 | 614 | 177 | 72 | 26 |
| Linden, RTX 3050 | 684 | 696 | 763 | 55 | 24 | 8 |

With ray queries the longest submission is 46 ms on the M1 Max and 13 ms on the RTX 3050, so
they keep the higher limit.

**A model can still exceed these times** if many triangles overlap in the same place, because
every ray has to test them all. In one GPU test, 300 copies of one triangle cover half the
model. At 4M rays its longest submission took 569 ms, and 28 ms with a single copy.

**macOS can stop a submission partway when the GPU is busy,** and wgpu doesn't report it. The lower
limit doesn't prevent that. The baker notices voxels that were never traced and traces them again. If
some are still missing after eight more tries, the bake returns an error. Work other than tracing
rays isn't checked. See [issue 23](https://github.com/phayes/lodlets/issues/23).

**Conditions.** 24 December 2026, voxels of 5, 10 and 20 cm, Metal on macOS and Vulkan on
Windows 11 with NVIDIA driver 621.47. The first bake in each process was not counted. The
results are medians of five bakes on the M1 Max and eight on the RTX 3050. The longest
submissions come from one separate run that waited for each submission to finish.

## Preparing and uploading the model

**Later on 22 December 2026, changes to preparation and upload cut the whole linden
bake from 353 to 176 ms on the RTX 3050 Laptop, and the Scots pine from 91 to 57 ms.**
In the timed runs the files were byte-identical to the ones from before.

These are median times in milliseconds with ray tracing on. Preparation includes
reading the source file.

| Tree | Preparation, before | Preparation, now | GPU bake, before | GPU bake, now |
| --- | ---: | ---: | ---: | ---: |
| Linden | 108 | 43 | 245 | 134 |
| Scots pine | 37 | 14 | 54 | 43 |

This table was measured before the fingerprint change described below. The earlier
tables cover the GPU bake only, and were measured before all of these changes.

- **Search tree on the GPU.** The baker needs its own search tree even with ray tracing
  hardware, to list the triangles near each voxel. The GPU now builds it for any mesh
  with at least 65,536 triangles that is placed once, such as the linden. That takes
  about 5 ms and avoids uploading 17 MB, which saved 29 ms. It sorts triangles by
  position and uses Nibe's tree functions. Searching this tree took as long as
  searching the CPU's. The first bake after a shader change took about 95 ms longer,
  until the driver had cached the compiled shaders. The 65,536 limit was not tuned.
- **Search tree on the CPU.** Smaller and reused meshes, including all of the pine's,
  still get their trees from the CPU, which now uses several threads. The CPU also
  builds any tree the GPU can't, and every tree for CPU bakes.
- **Upload.** Creating a buffer together with its contents clears it first, so every
  byte was written twice. Writing to an empty buffer cut the linden's upload from
  about 115 to 59 ms. Sharing the copy between threads did not help further.
- **Other preparation.** Several threads now copy and check triangles and find the
  voxels they might touch. The input's fingerprint is computed at the same time as
  the trees.
- **Fingerprint.** The fingerprint only identifies the input and settings, so it
  now uses 128-bit XXH3 instead of SHA-256, which is built for security and much
  slower. On the M1 Max this took the linden's preparation from 72 to 19 ms and the
  pine's from 13 to 10 ms.

Together, on the M1 Max, preparation went from 114 to 19 ms for the linden and from
32 to 10 ms for the pine. GPU bake times there improved by about 10% for the linden
and did not change for the pine.

**Ray tracing results are not always repeatable on Metal.** Two bakes of the same
80,000-triangle test sheet differed very slightly in 1 of 7,717 voxels at one level.
The compute shader search gave identical results every time.

**Conditions.** The table used Vulkan with nothing else running, and four rounds of old
and new builds in alternating order. Each process baked one tree six times, and the
first bake was not counted. The times for single steps, and all M1 Max times, come
from one or two processes each, so treat them as approximate. The linden's GPU bake
before these changes is slower here than in the earlier table, for reasons not
investigated.

## Keeping the whole bake on the GPU

**Since 23 December 2026, the GPU baker no longer sends triangles, textures or voxels
back to the CPU until you save them.** It builds every search tree, finds the voxels to
fill and packs them by itself. In the timed runs the files were
byte-identical to the ones from the version before.

These are median times in milliseconds for the GPU bake on an RTX 3050 Laptop, with
voxels of 5, 10 and 20 cm.

| Tree | Ray tracing | Before | Now | Change |
| --- | --- | ---: | ---: | ---: |
| Linden | On | 127 | 107 | 16% faster |
| Linden | Off | 144 | 128 | 11% faster |
| Scots pine | On | 40 | 33 | 18% faster |
| Scots pine | Off | 274 | 294 | 7% slower |

Without ray tracing hardware, the pine is slower because its trees are now built on the
GPU. They take less time to build but more time to search than the ones from the CPU.

This replaces some of what the previous section describes. The CPU now builds search
trees only for CPU bakes, and a model too large for the GPU is an error instead of
moving some of the work to the CPU.

**Conditions.** Vulkan with nothing else running, and four rounds of old and new builds
in alternating order. Each process baked one tree five times, and the first bake was not
counted.

## Experiment: Pecania's box trees

**Not adopted. With Pecania's box trees, listing the triangles near each voxel took 42%
less time, but building the trees took much longer than that saved.** The files were
byte-identical.

A box tree finds everything that overlaps a box. It can't trace rays, so it would be an
extra tree. The baker still needs its own for finding which voxels to fill, and for rays,
even with ray tracing hardware. The experiment used box trees only to list the triangles
near each voxel of the Scots pine. The linden's 262,650 triangles are more than the 65,536
that a box tree can hold.

These are GPU times in milliseconds on an M1 Max for the whole pine, which bakes in 10
parts. Each part builds a tree of the same 50,160 triangles.

| Work | Baker's own trees | With box trees |
| --- | ---: | ---: |
| Build the baker's own trees | about 11 | about 11 |
| Build the box trees | | 97–110 |
| List the triangles near each voxel | 33.3 | 19.4 |
| Whole bake, with ray queries | 1,060 | 1,180 |
| Whole bake, without | 1,590 | 1,680 |

The whole bake is measured on the CPU's clock and includes the meshlets. Pecania builds a
box tree in one workgroup, including the sort. The baker's own trees are built by many
workgroups at once.

**Faster building wouldn't change much.** Listing triangles is about 3% of the pine's bake
or less, so saving 14 of 33 ms would make it about 1% faster. For the linden, building
trees and listing triangles take about 10 ms of 2.4 s.

Some ideas came up and were not tried:

- **Share one tree between the pine's parts**, which all use the same mesh. The baker's own
  trees would take up to 10 ms less. A single box tree would take about 10 ms to build and
  save 14 ms of searching, so it would come out slightly ahead.
- **Use the baker's own sort for the box tree.** Only joining the sorted boxes needs a single
  workgroup.
- **Give the baker's trees four branches at each level** instead of two. That might keep some
  of the faster search without an extra tree.

**Conditions.** Metal on macOS, 23 December 2026, with voxels of 5, 10 and 20 cm. The
times for listing and for whole bakes are medians of three rounds that alternated between
the two versions, each from the second bake in a process. The step that finds
which voxels to fill was not switched. It takes 12–15 ms for the pine. **Nothing was
measured on the RTX 3050.**

## Why these choices

Temporary pass timestamps and host timers separated the bottlenecks.
The exploratory numbers below are median milliseconds across three
bakes reusing one prepared source and device. They include instrumentation
and vary with the hardware. Camera and renderer tests ran separately.

| Change | Linden | Pine |
| --- | ---: | ---: |
| Original bake | 410.7 | 518.4 |
| Import change alone | 400.6 | 488.9 |
| Reorder lanes and shorten accepted rays | 393.8 | 339.6 |
| Add lists with 16 pairs | 271.7 | 325.3 |
| Add GPU scoring | 177.7 | 334.6 |
| Add surface area splits for reused geometry | n/a | 250.5 |
| Raise batch limit to 4M rays | 158.2 | 230.8 |
| Use 32 pairs and Nibe's accepted-hit update | 130.6 | 230.3 |

The placement count makes the difference. The linden is a single
262,650-triangle mesh. Its original pair calibration alone took 114 ms.
The optimized GPU took about 14 ms. The pine reuses 50,160 triangles
across 2,499 placements. At first GPU calibration cost more there than
CPU calibration. Better traversal of the shared BVH brought scoring
back to about 27 ms. The extra build work amortizes across the placements.

The list sweep at 32, 64 and 128 pairs gave 130.6, 128.4 and 133.3 ms
for linden and 230.3, 236.9 and 253.0 ms for pine. The 32-pair setting
keeps half the list memory of 64 for similar performance. With eight
pairs, linden took 197.7 ms in the earlier batch trial.

## Output checks

These checks compared the old and new bakers while files still held error scores.

Compare matching version, digest, grid and fit. Decode the union of
occupied cells. For each record compare albedo, six half-precision SGGX
Cholesky terms and three axis transmittances. For adjacent scores check
forbidden substitutions separately and count changes to the six projected
bands at the default 0.05 px cut experiment setting.

| Fixture | Occupied union | Changed records | Occupancy changes | Max RGB byte delta | Max SGGX delta | Max transmission delta | Max score delta | Changed band choices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linden | 150854 | 0 | 0 | 0 | 0 | 0 | 0.000226274 | 0 / 34560 |
| Scots pine | 21151 | 0 | 0 | 0 | 0 | 0 | 0.000276612 | 0 / 5472 |
| Maple card | 89185 | 931 | 0 | 0 | 0.000488281 | 0 | 0.00648879 | 0 / 20676 |
| Fir branch | 903 | 6 | 0 | 0 | 3.05176e-05 | 0 | 1.63913e-07 | 0 / 336 |
| Pine, 2.5 cm | 74968 | 0 | 0 | 0 | 0 | 0 | 0.00691357 | 0 / 39744 |
| Linden with bark | 50632 | 0 | 0 | 0 | 0 | 0 | 6.10948e-07 | 0 / 7488 |
| Pine with bark | 31649 | 0 | 0 | 0 | 0 | 0 | 0.000469409 | 0 / 21954 |
| Linden, mixed fit | 50632 | 0 | 0 | 0 | 0 | 0 | 6.70552e-07 | 0 / 7488 |

In the four timed fixtures, both tree field payloads stayed byte-identical. Some card SGGX
terms rounded differently in half precision. The largest score change
was 0.00649 in one maple block. Floating-point differences in GPU
integration and source intersections can matter at threshold boundaries.
No forbidden decision or band choice changed in these 61,044 comparisons.
Other tolerances can make different choices. The final four rows
are additional accuracy checks, outside the paired timing study.

All four additional cases preserved every voxel record and every tested
band choice. The fine pine had the largest change in one score, 0.00691.
Keep a tolerance when comparing backends near silhouettes and alpha
cutoffs. A repeat on the same backend and device should remain exact.

### Agreement with the CPU

Independently compare the revised GPU path to the CPU reference with
`--compare`. The mean includes the three axis transmittances over cells
present on either backend. The last two columns give the worst level in
each job. The mixed fit uses directional foliage and scalar wood.

| Fixture | Occupancy differences, finest first | Max level MAE | Peak cell delta |
| --- | --- | ---: | ---: |
| Linden | 3, 1, 0, 0 | 5.6e-06 | 0.0052084 |
| Scots pine | 3, 1, 1 | 8.57e-05 | 0.0156251 |
| Maple card | 0, 0, 0, 0 | 1.1e-06 | 0.0157161 |
| Fir branch | 0, 0, 0 | 0.0 | 0.0 |
| Pine, 2.5 cm | 9, 4, 0, 0 | 0.000106 | 0.0260416 |
| Linden with bark | 0, 0, 0 | 7.4e-06 | 0.0104167 |
| Pine with bark | 1, 1, 0 | 5.72e-05 | 0.0208333 |
| Linden, mixed fit | 0, 0, 0 | 7.4e-06 | 0.0157749 |

These checks cover estimator agreement. They do not establish image
quality against the original geometry. See the [matched traversal
study](matched-cuts.md) for the separate rendered comparison.

## Reproduction

Build `voxlets_cli` in release mode at the two revisions, saving the
executables under separate paths. Prepare the [local test assets](test-assets.md)
and use a fresh output folder. The script checks power, adapter identity,
repeatability and batched output. It retains raw CSV, logs and local bakes.

```sh
cargo build --release --locked -p voxlets_cli
python3 tools/quality/baker.py /path/to/previous/voxlets_cli \
  target/release/voxlets_cli bakes/baker-comparison --pairs 6 \
  --cases linden pine maple branch --batch
cargo test --release --locked -p voxlets --features gpu \
  --test contract gpu_ -- --ignored
```

The two trees use a 5 cm finest edge, ending at 40 cm for linden and
20 cm for pine. The bilinear maple and fir branch start at 2.5 mm and
2.5 cm. Extra fixture names include `pinefine`, `pinewood` and `lindenwood`.
The native tests cover even and odd strata, transparent layers overflowing
the list, a solid hit behind them, transformed cards, both extinction fits,
upper padding, and a partial last submission.

# GPU baker performance

**Reuse the device across assets.** Keep a `GpuBaker` in the host application
or chain CLI jobs with [`--next`](implementation.md#bake-the-trees). A batch
shares the device and pipelines. Each job gets its own source, recipe,
buffers and output file. The CPU and GPU produce the same v3 layout.
The runtime and traversal methods still consume the same asset.

## What changed

- Decode RAMI geometry directly into the baker. Building the reference
  viewer's separate BVH and importing excluded wood cost more than the
  entire linden bake. The reference renderer still uses its own CPU BVH.
- Build the placement hierarchy and the triangle trees of reused meshes
  with 12-bin surface area splits. Keep median splits on singly placed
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
  cells. The list uses 264 bytes per cell, up to 5.5 MiB per default
  batch. At very low sample counts the per-axis dispatch limit can allow
  a larger list. For 65,535 cells this is 16.5 MiB. The lists are temporary.
- Calibrate each adjacent pair on the GPU with the same six directions
  and 64 rays per direction as the CPU reference. Integrate both predicted
  transmittances at the midpoint and end of each chord. Check the original
  source for the first accepted hit. Preserve empty and forbidden
  substitutions explicitly. Return one score per parent to the host.
  The two fields are uploaded after sparse compaction. Reuse the end of
  the parent binding for the scores to stay within eight storage buffers.
  Pairs exceeding the binding or workgroup limit use CPU scoring.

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
cargo test --release --locked -p voxlets_bake --features gpu \
  --test contract gpu_ -- --ignored
```

The two trees use a 5 cm finest edge, ending at 40 cm for linden and
20 cm for pine. The bilinear maple and fir branch start at 2.5 mm and
2.5 cm. Extra fixture names include `pinefine`, `pinewood` and `lindenwood`.
The native tests cover even and odd strata, transparent layers overflowing
the list, a solid hit behind them, transformed cards, both extinction fits,
upper padding, and a partial last submission.

# What survives a voxel bake?

**Keep measured probabilities through the bake.** A packed field of
extinction coefficients gave lower sky error than a finer binary mask on
both crown patches at the same memory limit. It can supply either a smooth
integral or one opaque hit. The [lit Bevy comparison](stage4.md)
evaluates both in motion.

These are flat-colour experiments on **one linden and one pine**. They
measure visibility. They do not establish a production format, a frame
budget or how forest lighting will look.

## Reproduce the review

From the repository root, prepare the [two local RAMI models](test-assets.md)
and the [reference captures](reference.md). Skip the first script if those
captures already exist. The other scripts replace their matching local
outputs. Allow several GiB for the observations and images.

```sh
cargo test --locked --release --workspace -- --include-ignored
sh tools/reference/captures.sh
sh tools/reference/bakes.sh
sh tools/reference/experiments.sh
python3 tools/reference/review.py
```

Open `bakes/experiments/index.html` locally. Select a method in the table,
then point to a pixel in any of the three panels. **Memory budget** compares
different grid sizes. **First hits** isolates sampling error. **Motion**
shows what happens when a foreground strip moves out of the way.
**Zoom reversal** compares the transition policies. The viewer
embeds its data and only uses Python's standard library to build.

To reproduce one comparison using an existing geometry capture, run

```sh
cargo run --release --locked -p voxlets_reference -- bake assets/local/rami/PISY5.glb \
  --edge 0.05 --samples 8 --out bakes/example
cargo run --release --locked -p voxlets_reference -- compare bakes/example \
  --reference bakes/reference/PISY5/patch-40 --bin 10 --samples 16 \
  --out bakes/example/patch --sparse
cargo run --release --locked -p voxlets_reference -- temporal bakes/example \
  --reference bakes/reference/PISY5/patch-40 --bin 5 --out bakes/example/temporal
```

The CPU review used an Apple M1 Max on 20 December 2026. The geometry
renderer was checkpointed in `71a69d2`, probes in `343eb0e`, integration in
`d519d9f`, first hits in `488555b` and the full comparison in `6d93f32`.
The geometry captures predate that first checkpoint. Their manifests retain
the original binary digests and working-tree state. The optional
[Bevy GPU checks](gpu.md) use a separate executable.

## Reading the numbers

- **Patch** covers 1.5 × 1 m at 30 × 20 output pixels, so each pixel
  covers 5 × 5 cm. We average 10 × 10 recorded pixels, each with 40 × 40
  geometry rays. Each candidate gets 16 × 16 rays per output pixel.
- **Front and side** use frames 0 and 4 of the orbit, separated by 40°.
  **Oblique and overhead** are visibility maps from the light. Each output
  is 96 × 96 pixels with 8 × 8 candidate rays and either 8 × 8 camera or
  12 × 12 light reference rays per pixel. Whole-crown means include open
  sky around the tree. A good whole-crown number can hide a poor patch.
- **Bias** is candidate sky minus reference sky in percentage points (pp).
  Positive values mean a thinner crown. **MAE** averages absolute pixel
  differences. The viewer's common error scale can be adjusted. Each
  individual `comparison.png` still saturates at ±2 pp.
- **Depth** is conditional on a hit. The depth error weights each pixel by
  the smaller of the two hit fractions. The report also records that overlap
  and disagreement at a 50% sky threshold. Depth can look accurate when
  almost all foliage is missing, so inspect coverage alongside it.
- **Controls** use 10 cm linden cells and 5 cm pine cells, centred grids,
  8 × 8 probes per face, bake seed 1 and reconstruction seed 17 unless
  otherwise stated. Different seeds affect the geometry probes, the
  first-hit draws or the mask separately. Wood is excluded. A single flat
  foliage material holds shading constant.

## 0. Shared observations

For each axis, trace stratified lines from the positive face of the padded
grid in the negative direction. The same line visits an entire column.
Record the first accepted intersection **in each cell**, including those
behind other leaves. A needle's entry and exit in one cell count once. A
shared acceptance step leaves room for the [card tests](roadmap.md#foliage-card-validation).
Only explicitly opaque, two-sided geometry is admitted today.

A line with no hits contributes to the denominator. Its identity is also
what distinguishes a sightline through an aligned gap from two unrelated
misses. We can now compare the true fraction of clear lines with the product
of the per-cell miss fractions using the **same finite set of probes**.

| Front projection | Probes per face | Actual sky | Product sky | Column MAE | Worst column |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linden | 64 | 66.95% | 67.08% | 2.37 pp | 32.12 pp |
| Linden | 1,024 | 66.94% | 67.09% | 2.22 pp | 31.34 pp |
| Pine | 64 | 78.48% | 77.54% | 1.69 pp | 30.19 pp |
| Pine | 1,024 | 78.50% | 77.54% | 1.51 pp | 25.99 pp |

These percentages refer to each grid's padded face. Its extent differs
from the camera crop. The product here uses the measured front axis alone.
The scalar fit in experiment 1 also pools the other two axes.

**Review.** Shared lines recover 50%, 25% and 0% visible sky for the
aligned, independent and complementary half layers. Their individual miss
fractions alone give 25% every time. Large discrepancies survive a 16-fold
increase in the number of real tree probes. A factorized cell model has
lost information before any rendering noise enters the picture. Keep the
original line log available for testing alternative fits.

### Bake files

- `bake.json` records the grid, input digest, seed, sampling, per-axis
  diagnostics and nonempty layers of the worst column. The baker replays
  that column with the camera's clipped DDA traversal.
- `cells.u32le` stores four little-endian words per cell, X fastest. Three
  count accepted lines for X, Y and Z. The last counts rear-layer events
  across axes for the paired controls. Each axis has `samples²` trials.
- `hits.u32le` stores eight little-endian words per event. The first four
  are cell index, ray ID, axis and material index (0 foliage, 1 rear).
  The other four hold f32 bits for the hit distance from the entering cell
  face in metres and the world geometric normal XYZ. Axial segments have
  length equal to the cell edge. `Spec::probe(axis, id)` reconstructs the
  direction and origin, including every implicit miss. Ray IDs are local
  to an axis. Events are ordered by axis, line and increasing distance.
- Each grid is baked from the original geometry. No averaged mip or
  interpolated material enters these measurements. The scripts also sample
  half-cell translations of all three axes and a second probe seed.

The local sweep produced 26 bakes with 44,875,273 event records. Checks
reconstructed per-cell counts, column ordering, sky fractions and depths
from the logs. Input hashes and dimensions are checked on comparison.
The geometry, observations and resulting images remain local.

## 1. Continuous integration

The scalar estimate pools three equally sampled faces. With hit fraction
`p` through an edge of length `h`, use `k = −log(1 − p) / h` in inverse
metres. A fully covered face has an unbounded estimate. Only in this case
reserve half a miss over the trial count. Empty cells stay zero. The
diagnostic **three axes** fit uses one rate per axis and evaluates the
length of the elementwise product of those rates and a unit ray direction.
This ellipsoid is aligned with the grid. It does not use SGGX normals.

For an interval of length `l`, optical depth is `τ = k l`. Its hit mass is
`T × (1 − exp(−τ))` with incoming transmission `T`. The conditional mean
distance from entry is `l × (1/τ − 1/expm1(τ))`, evaluated by series for
thin intervals. Depth averages weight by hit mass. The DDA clips to the
ray limit and advances all tied axes. Slab tests verify oblique path
lengths, clipping and subdivision. An opaque surface receives the residual
transmission.

| Tree | Edge | Patch MAE | Shifted patch MAE | Front MAE | Side MAE | Oblique MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linden | 40 cm | 21.16 | 21.81 | 2.42 | 2.34 | 1.86 |
| Linden | 20 cm | 20.38 | 20.58 | 1.80 | 1.79 | 1.39 |
| Linden | 10 cm | 17.91 | 18.08 | 1.44 | 1.43 | 1.15 |
| Linden | 5 cm | 13.12 | 14.09 | 1.14 | 1.18 | 1.02 |
| Pine | 20 cm | 18.11 | 17.23 | 4.10 | 4.00 | 3.71 |
| Pine | 10 cm | 14.54 | 14.71 | 3.09 | 3.05 | 2.73 |
| Pine | 5 cm | 10.02 | 7.87 | 1.83 | 1.87 | 1.69 |
| Pine | 2.5 cm | 3.37 | 4.70 | 1.06 | 1.27 | 1.15 |

All MAEs are in pp. At the control spacings, the worst linden pixel
(10, 10) showed 96.81% sky in geometry and 8.89% in the scalar field.
The worst pine pixel (15, 4) went from 71.98% to 27.78%. Coordinates
are zero-based from the upper left.

**Uncertainty.** Raising the geometry reference from 20 to 40 rays per
original pixel axis changed binned pixels by 0.009 pp on linden and
0.040 pp on pine on average. Raising candidate quadrature from 16 to 64
per axis changed scalar pixels by 0.19 and 0.73 pp. Changing the bake
seed changed them by 0.80 and 1.32 pp. The latter two checks matter when
interpreting small wins. These sensitivity checks do not bound the error.

**Review.** Finer levels preserved more gaps. On the linden the three-axis
fit reduced patch bias from −6.63 to +0.02 pp, yet patch MAE remained
16.70 pp. Oblique MAE rose from 1.15 to 1.29 pp. On the pine, patch MAE
changed from 10.02 to 9.87 pp, below the sensitivity of this test. Retain
scalar extinction as the control. Separate axis response from correlation
before investing in extra coefficients. Continuous rays crossed 48 and 68
intervals per patch sample respectively. Overlapping crowns will require
combining intervals in depth order. That cost is unmeasured.

### Inspect a ray

Each `comparison.json` lists scene hashes, camera, grid, bytes, visited
intervals, seed, per-method errors and the integrated centre ray at the
worst pixel. Its bins contain entry and exit depth, rate, probability and
rear fraction. Run `compare --distributions` to save all integrated subpixel
rays as `rays.jsonl`. Each line is `[x, y, i, j, miss, bins]`. Within
a bin of length `l`, the fraction of its mass before offset `s` is
`(1 − exp(−k s)) / (1 − exp(−k l))`. The `density` captures in the
script save 38,400 distributions at 4 × 4 rays per pixel across both
trees and both fits. They are outside render timing.

## 2. Stochastic first hits

Draw one budget `−log(1 − u)`. Subtract the optical depth of each interval
until the remaining budget falls inside one. Return the entry distance
plus the remainder divided by the local rate, or leave the sky untouched
if the budget survives. Sample the layer with a separate draw. The paired
control checks the visible contribution of both materials over 131,072
samples. The camera and shadow experiments use the same unlit colours.

For the convergence check, keep one centred ray at each of 60 × 40 pixels
and vary only the draw over 256 frames. The exact target is the integral
of those rays. Geometry remains the external accuracy reference.

| Measurement | Linden | Pine |
| --- | ---: | ---: |
| Integrated sky | 24.344% | 45.250% |
| Sampled mean sky | 24.311% | 45.235% |
| Difference in standard errors | −0.66 | −0.31 |
| Mean hit depth error | +1.93 mm | −0.71 mm |
| Depth difference in standard errors | +1.80 | −0.93 |
| Single-frame sky RMS | 38.82 pp | 42.38 pp |
| 256-frame sky RMS | 2.40 pp | 2.60 pp |
| Predicted 256-frame RMS | 2.44 pp | 2.64 pp |

With unit linear foliage radiance and zero sky, the mean colour error is
the negative of the sky error. The predicted RMS comes from the average
Bernoulli variance divided by the number of frames, then square-rooted.
The standard errors above use the variation across independently seeded
frames. Depth is tested via the centred sum over hits.

### Motion and history

Reproject exact integer pixel translations. Hold still, pan one pixel
per frame while a foreground strip is present, remove the strip at frame
16, reverse the pan and hold still again. The filter weights the current
sample by ⅛. It resets history on visibility changes and at image borders.
A second version deliberately reuses stale foreground history.

| Mean absolute change after reprojection | Linden | Pine |
| --- | ---: | ---: |
| Object-space key, raw or filtered | 0.00 pp | 0.00 pp |
| New draw per frame | 30.38 pp | 34.97 pp |
| New draw with history | 3.80 pp | 4.39 pp |

The table averages the 39 frame-pair means over jointly visible pixels.
Stale history changed the first uncovered frame by 8.51 pp on linden
and 12.18 pp on pine across visible pixels, reaching 87.5 pp locally.
The diagnostic keeps two 32-byte CPU history records per pixel across
ping-pong buffers, including both filters and raw state.

**Review.** The estimator passed the fixed-ray checks. It saved traversal
work by stopping at the first hit, averaging 25.3 and 50.4 intervals on
the two patches. Stable hashing froze noise as well as appearance. On
the final frame its filtered error against the integral was 30.60 and
35.67 pp, versus 7.90 and 8.62 pp for fresh draws. This synthetic filter
uses known visibility and exact translations. It leaves subpixel motion,
wind, specular lighting and Bevy's temporal reconstruction open.

## 3. Fixed binary occupancy

Use the scalar hit fraction directly. Keep a cell if `p ≥ 0.5` or freeze
one uniform threshold per cell and keep it when `u < p`. An occupied
cell blocks on entry, including at grazing incidence. It receives no
second opacity test. Each padded 4³ block uses a 64-bit mask and a
32-bit offset. A population count indexes one 32-bit material per set
bit. The sparse continuous control uses the same block layout with two
f32 values per nonempty cell, extinction and rear fraction. Every dense
and sparse replay of the same field matched pixel for pixel, including depth.

### Equal spacing

| Tree | Method | Patch bias | Patch MAE | Oblique MAE | Overhead MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Linden | Continuous | −6.63 | 17.91 | 1.15 | 2.54 |
| Linden | First hit | −6.58 | 17.87 | 1.31 | 2.60 |
| Linden | 50% cutoff | +63.94 | 64.52 | 7.64 | 19.37 |
| Linden | Frozen random | −4.27 | 30.44 | 2.86 | 4.57 |
| Pine | Continuous | −1.64 | 10.02 | 1.69 | 0.81 |
| Pine | First hit | −1.66 | 10.10 | 1.86 | 0.94 |
| Pine | 50% cutoff | +47.72 | 48.03 | 6.95 | 4.68 |
| Pine | Frozen random | −0.88 | 25.28 | 5.44 | 2.28 |

Values are pp. First hits here are supersampled. At 10 cm the centred
pine grid has **zero** cells above or at the 50% cutoff. The frozen mask
retains foliage but whole voxels can block even very short ray segments.
The oblique light sees 3.70 pp less sky than geometry at the 5 cm control.

### Common memory ceilings

The ceiling is the size of an 8-byte dense scalar cell grid at 20 cm on
linden and 10 cm on pine. Reinvest savings in a finer grid, including the
padding, block headers and actual material arrays in the byte count.
The grids are discrete. The unspent bytes remain visible in the table.
Neither layout includes shading normals, streaming or engine allocations.

| Tree | Method | Edge | Bytes used | Patch MAE | Oblique MAE | Patch depth MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linden | Dense scalar | 20 cm | 426,496 | 20.38 pp | 1.39 pp | 42.2 cm |
| Linden | Packed scalar | 9 cm | 411,696 | 17.35 pp | 1.13 pp | 33.8 cm |
| Linden | Frozen random | 5.55 cm | 410,708 | 23.31 pp | 2.18 pp | 42.2 cm |
| Linden | 50% cutoff | 5.55 cm | 368,024 | 39.15 pp | 3.47 pp | 43.0 cm |
| Pine | Dense scalar | 10 cm | 456,192 | 14.54 pp | 2.73 pp | 17.0 cm |
| Pine | Packed scalar | 3.5 cm | 434,128 | 6.15 pp | 1.36 pp | 6.3 cm |
| Pine | Frozen random | 2.75 cm | 448,952 | 14.17 pp | 3.89 pp | 12.0 cm |
| Pine | 50% cutoff | 2.75 cm | 432,404 | 23.84 pp | 2.37 pp | 13.8 cm |

**Stability.** Changing only the frozen threshold seed from 17 through 21
gave 23.31–24.13 pp linden and 13.80–14.39 pp pine patch MAE at the finer
mask spacings. At the original control spacing, a half-cell translation
changed individual pixels by 35.15 and 30.03 pp on average for the frozen
mask, versus 8.92 and 8.62 pp for continuous. Switching to the next coarser
grid in a fixed view changed the masks by 38.44 and 37.82 pp, versus 7.30
and 7.78 pp for continuous. These are hard changes before transition
filtering. They measure sensitivity to placement and LOD.

**Review.** Retain the packed layout as an experimental control for both
integrated and sampled rays. The frozen mask keeps an advantage in bytes
per cell but lost at these memory ceilings. A different occupancy fit,
especially one preserving local gaps or accounting for ray length, could
change the outcome. Test the three paths in [Bevy](gpu.md) before deciding
how to shade, transition or stream them.

## 4. Zoom reversal control

Commit `16e2187` adds a CPU check of LOD selection using the original
geometry zoom. Run `transition` with the bake directory, `--reference`
pointing to the tree's `zoom` directory and `--out` set to the destination.
The experiment script runs it for both controls.

Replay the 33 recorded views in order and then backwards, visiting the
turnaround once. The view height decreases from 6 to 1.5 m and then
increases again. Each candidate and the full-detail reference use the
same 8 × 8 spatial samples per output pixel at 96 × 96 pixels. Reuse the
same first-hit draws at a given subpixel on the return journey. Two
selectors operate after averaging.

- **Hard switch with hysteresis** moves to geometry at or below 2.7 m
  and back to voxels at or above 3.3 m. Those crossings occur on frames
  19 and 51.
- **Complementary dither** increases geometry weight linearly as view
  height drops from 3.6 to 2.4 m. One fixed screen-space threshold
  selects either representation for the whole pixel. A near-view miss
  therefore leaves the sky visible. Every pixel switches once each way.

To isolate the change caused by switching, apply the previous and current
selectors to the **same current camera**. Measure the mean absolute sky
difference over all pixels. The following table gives the largest such
change across the 65 frames.

| Tree | Distant representation | Hard switch | Complementary dither |
| --- | --- | ---: | ---: |
| Linden | Integrated | 24.59 pp | 2.62 pp |
| Linden | First hit | 24.77 pp | 2.64 pp |
| Linden | Frozen random | 34.14 pp | 3.81 pp |
| Pine | Integrated | 11.74 pp | 1.25 pp |
| Pine | First hit | 12.06 pp | 1.29 pp |
| Pine | Frozen random | 21.71 pp | 2.24 pp |

**Review.** The fade spread the switch over more frames. It also kept
some voxels in views where the hard switch already showed full geometry.
For integrated linden the mean frame MAE against geometry rose from
7.73 to 7.86 pp, and pine rose from 2.51 to 2.57 pp. All 65 dithered
frames matched their corresponding reverse-path images exactly. These
are static crowns, fixed thresholds and saved near images. The [lit Bevy replay](stage4.md#motion-and-transition)
adds depth competition, simultaneous draws, jitter and TAA history.

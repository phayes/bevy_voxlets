# Bake of bakes · One static generation

> **A record of an experiment.** Its code was removed with the [original renderer](old-path.md). To
> run its commands, check out commit `05f78fc`.

**Keep it experimental.** One parent can halve camera time for hundreds of
distant instances. It can also use over 100 times as much field storage
when the children share a few assets. A group of 64 sometimes beats 256
in the smallest views. The evidence favours testing a single large jump
for static groups with low asset reuse, with ordinary per-instance LOD as
the fallback. There is no automatic switch in the plugin.

## What changed

Enable `aggregate-study` to use `bevy_lodlets::bake::aggregate` and the
`groups` example. The offline CPU prototype accepts child `Level` references
and invertible affine transforms. It uses no source geometry or vegetation
tags. The caller chooses a grid, one or three extinction rates, and the
number of strata along each side of a face. The supplied grid clips the
scene. `asset` produces a normal content-addressed, single-level asset.
The existing renderer, compression settings and traversal methods need no
special handling.

The baker clips each ray to one proposed parent cell. A local grid walk
keeps the ray parameter in the parent's units, including under shear and
nonuniform scaling. At each interval between sorted entry and exit events,
the active child rates add. First-hit mass is incoming transmittance times
`1 − exp(−Σk × length)`. Simultaneous children share this mass in proportion
to their rates. Opposite faces sample both orders.

Fit the negative log of **mean ray transmittance** per unit distance.
A pair of half-covered aligned masks blocks 50% of the rays. Complementary
masks block 100% before the finite-rate cap. Averaging the masks first
would predict 75% for both. The tests also check overlapping half-opacity
volumes, depth order, rotation of directional rates, anisotropic scale and
SGGX orientation. A directional record whose three FP16 rates all round
to zero becomes empty.

Linear RGB and normal moments use first-hit weights. Transform each
Cholesky factor by the inverse transpose, normalize the resulting second
moment by its trace, then mix and factor again. This is an affine
approximation to shading. The original distribution of normals, depth
and materials inside a child cell cannot be recovered.

## Separate spatial grouping from detail

The regular test places the same 64 or 256 models on a plane or four
deep. Two RAMI crowns, a pipe and grating pair, and two directional card
bakes are separate fixtures. The tree inputs are linden level 2 and pine
level 1 from the forest bakes. Normalize the selected base edges to one
unit. A slot is 64 × 64 × 32 units. **Pixel pitch** means the projected
64-unit spacing at the centre of the stand. Smaller assets occupy less.
Projection varies across depth. The camera moves over a loop.

- Match the input voxel size first by translating the records directly.
  For native 2×, use the next geometry-baked mip when present.
- For ray 2×, 4× and 8×, fit each resolution directly from the selected
  input levels with 2², 4² or 8² rays per face. Reuse the calibrated
  fields for individual draws and every group size.
- Parent cell planes coincide with every slot boundary. Each slot can be
  calibrated once and the sparse records concatenated without filtering.
  A test compares this optimization with a joint bake. A second check
  compares sampled parent rays against independent child integration.
  Deduplicate identical groups by content. The separate overlapping test
  below runs the general joint baker with no slot shortcut.

The CPU screen compares expected first hits with the original selected
child fields. It integrates one column per input cell, using deterministic
subcell jitter for oblique projections, and pools 4 × 4 projected pixel
patches on the union of active footprints. For each pitch, reject a mean
absolute front error above 5 percentage points, absolute bias above 2.5
or mean light error above 3. These are **incremental** screens. Existing
mesh-to-field error is additional. The light direction matches the demo
sun at the same nominal pitch. Actual shadow cascades have their own
texel sizes. Inspect grazing error, premultiplied colour, worst patches
and the common-opacity-weighted conditional depth shift separately.

## Results

Release, Apple M1 Max, Metal, AC power, 1920 × 1080, deferred TAA and
two 1024² shadow cascades. The initial sweep uses 16 frames after eight
settling frames per case, then reverses order. The longer Auto replay
uses 64 frames per order after 32 settling frames. Camera and lights use
the same fixed representation. All rows below compare equal resolution
and identical underlying fields. Timings are GPU ms. The full view
includes other work. Its intervals can overlap individual passes.

**256 trees, four deep.** Each row shows individual draws → one parent.
The 64 px row uses the existing geometry-baked coarse level. Ray 2× had
a similar median of 1.602 → 1.394 ms there.

| Pitch and level | Camera median | Camera p95 | Shadow medians before → after | Whole view median | Whole view p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 px · native 2× | 1.607 → 1.403 | 2.146 → 1.786 | 0.446 / 1.135 → 0.367 / 0.702 | 2.970 → 2.804 | 3.960 → 3.673 |
| 16 px · ray 4× | 0.626 → 0.309 | 1.055 → 0.855 | 0.390 / 0.552 → 0.183 / 0.218 | 1.801 → 1.467 | 2.521 → 2.988 |
| 4 px · ray 8× | 0.246 → 0.120 | 0.881 → 0.399 | 0.187 / 0.228 → 0.115 / 0.121 | 1.646 → 1.652 | 4.201 → 4.045 |

At 16 px, per-order camera medians were 0.620 → 0.315 and 0.628 → 0.298.
Four parents of 64 took 0.358 ms. Starting from individual native mips
at 0.895 ms, ordinary coarsening alone saved 0.269 ms. Grouping at the
new resolution saved another 0.317 ms. Application update wall time
fell from 2.45 to 2.02 ms in this setup, including render submission.
It includes work beyond selection. At 4 px, four parents
of 64 had the best camera median at 0.100 ms and a full-view median of
1.573 ms. Higher p95 values in some views argue against a blanket switch.

| Pitch and level | Front MAE / bias, pp | Light / grazing MAE, pp | Projected front depth shift, px |
| --- | ---: | ---: | ---: |
| 64 px · native 2× | 1.22 / +0.72 | 1.94 / 1.73 | 0.78 |
| 16 px · ray 4× | 1.91 / +1.91 | 1.47 / 2.35 | 0.28 |
| 4 px · ray 8× | 2.42 / +2.42 | 1.85 / 2.80 | 0.14 |

At 16 px, ray 8× failed with +3.72 pp front bias and 3.33 pp light
error. At 64 px, ray 4× failed with +2.71 pp bias and 4.39 pp light error.
The 4 px result is close to the front bias limit. Ray 8× also exceeded
2.5 pp bias at grazing incidence. A conservative switch would keep a
finer level in this direction.

**Other paths at 16 px, ray 4×.** Separate paired replays. The partial
view also puts an opaque barrier in front of the group. Its quality screen
uses the unobstructed fields. Lists and queries also index both lights.

| Variation | Camera median | Camera p95 | Full median | Full p95 |
| --- | ---: | ---: | ---: | ---: |
| Partial, occluded | 1.098 → 0.511 | 1.145 → 1.469 | 2.420 → 1.972 | 3.036 → 3.667 |
| Compact records | 0.682 → 0.394 | 0.915 → 1.181 | 1.854 → 1.650 | 2.383 → 3.284 |
| Tile lists | 0.998 → 0.381 | 1.188 → 0.710 | 2.251 → 1.668 | 2.780 → 2.259 |
| Metal ray query | 1.158 → 0.504 | 1.392 → 0.815 | 2.483 → 1.887 | 2.924 → 2.393 |

### Memory and time to build

With two shared source fields, each new parent replicates many records.
The following are actual field bytes for the same 256-tree configurations.
Count instance buffers separately. Across the three full views those fell
from 196,608 to 768 bytes. Summing children and parent gives a lower bound
for coexistence if both have to be resident during a fade.

| Level | Individual → parent fields | Compact individual → parent | Original coexistence | Parent build, ms |
| --- | ---: | ---: | ---: | ---: |
| Native 2× | 61,772 → 8,262,496 | 26,296 → 3,762,128 | 8,324,268 | 55.1 |
| Ray 4× | 13,128 → 1,723,584 | 5,528 → 748,432 | 1,736,712 | 2.1 + 11.2 |
| Ray 8× | 2,872 → 370,496 | 1,224 → 156,048 | 373,368 | 6.8 + 2.0 |

With compact 8× and three full views, fields plus instance buffers fell
from 197,832 to 156,816 bytes. A camera alone would yield a different
tradeoff. The individual models use just two small allocations. At the
original resolution a single parent grew from 287,208 to 39,886,656
field bytes. Calibration and assembly times are single CPU observations
for these reusable slots. The table separates the two when rays are
needed. File sizes here include 80 bytes per one-level asset, now 64.

### Density alone misses the empty-space cost

The 64-tree central orthographic view had one intersected bound per
nonempty ray side by side and 2.83 stacked. Empty screen area inside
the lattice was 59% and 42%. The industrial control had densities of
1.00 and 3.64 with only 12.5% and 3.9% empty area. The separate GPU
counter replay includes perspective and jitter. These are average primary
counts in thousands at 64 px pitch with unchanged cell size.

| 64 models | Intersections, individual → parent | Grid steps, individual → parent |
| --- | ---: | ---: |
| Trees side by side | 120 → 257 | 1,654 → 3,110 |
| Trees stacked | 113 → 66 | 1,540 → 2,228 |
| Industry side by side | 237 → 262 | 1,186 → 1,332 |
| Industry stacked | 233 → 70 | 1,112 → 1,074 |

A parent can reduce setup and still walk more empty cells. A rule based
solely on density or instance count cannot price the increased steps,
memory and lost culling. The pitch screen alone can reject bad images
but gives no reliable timing prediction.

## General overlapping placements

Each fixture places eight fields at different rotations, nonuniform
scales and shears. Cells from multiple children can overlap in all three
axes. The reference integrates the transformed child fields directly.
The table gives incremental mean absolute error in percentage points at
16 px pitch for a 4× parent. The sample grid was 4² per face.

| Sources | Scalar front / light / grazing | Directional front / light / grazing | File bytes scalar → directional |
| --- | ---: | ---: | ---: |
| Trees | 1.52 / 1.51 / 1.05 | 0.93 / 1.56 / 0.96 | 60,264 → 71,072 |
| Cards | 8.74 / 4.93 / 7.83 | 1.04 / 2.76 / 2.13 | 19,124 → 21,584 |
| Pipes and gratings | 5.48 / 3.83 / 5.30 | 5.29 / 5.11 / 6.48 | 73,584 → 87,056 |

**Keep directional rates for cards.** Scalar fitting lost 7.76 pp of
front coverage on the rotated set. Both 4× industrial variants failed.
The scalar 2× industrial parent also missed the bias limit at +2.72 pp.
Keep individuals where all candidates fail. The full joint CPU fits at
4× took 4–16 ms per eight-child group on this host. All 18 exported
one-level files reloaded. The ordinary viewer rendered a mixture of
trees, cards and industrial parents with Compact and tile lists.

## Boundaries and next decision

This tests static groups and one generation. A rigidly moving parent is
valid. Independent changes to children require invalidation. Translation
of disjoint records is a special case. The general baker is a reference
implementation, with a linear scan of child bounds per block and explicit
interval sorting. No GPU group baker or live handoff is installed.

Before promotion, try a real static region with many unique assets, compare
against original meshes, and measure moving lighting and fade stability.
Keep both representations resident until the handoff completes. Give the
whole group one complementary sample choice to avoid doubled extinction.
Measure selection cost and peak allocations with more frames in flight,
including dedicated RT hardware. Choose camera and shadow policies
independently. Add another generation only if the single jump leaves a
repeatable gap.

## Reproduce

The full matrix needs the forest and production bakes. The industrial
fixture runs without external assets. The timing commands require AC
power and a timestamp-capable adapter.

```sh
cargo run --release --locked --features aggregate-study --example groups -- \
  --kind industry --stack --quality --out bakes/group-check
cargo run --release --locked --features aggregate-study --example groups -- \
  --kind industry --irregular --out bakes/group-overlap
cargo run --release --locked --example grove -- bakes/group-overlap/Scalar-4.voxlets
sh tools/quality/groups.sh bakes/groups
```

`summary.csv` includes all timing comparisons, per-order medians, p95,
screen results, fields, instance and index sizes. The subdirectories
contain timing samples, counts, calibration and assembly costs, projected
density histograms and independent field comparisons. The overlapping
fixtures emit `irregular.csv` and ordinary `.voxlets` files.

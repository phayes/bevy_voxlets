# Sharing mip levels and choosing cuts

> **A record of an experiment.** Bakes still share voxel sizes in this way, but cuts were removed
> with the [original renderer](old-path.md), and files no longer hold error scores. To run its
> commands, check out commit `05f78fc`.

**Use shared mips in production.** Sharing removed about a fifth of the
bytes in the tree files. Whole mips remain the default. Two-level cuts
are selectable. The [matched-quality study](matched-cuts.md) tests
independent coarsest-first cuts on the GPU with the `cut-study` feature.

## One bake for every traversal

Each successive edge in `BakeOptions::edges` doubles. The first edge can be any
valid size in source units. The smallest cells establish the lower corner
of all grids. Each following dimension is `4 × ceil(previous / 8)` cells.
Only the upper faces gain padding. Every 4³ parent block owns up to eight
child blocks, even for a single sheet or odd block counts. Each level
still traces the original source, including alpha-tested materials.

The file contains each field once. After the fields, one float per parent
block measures the cost of substituting that block for the corresponding
child region. See [calibration](performance-experiments.md#error-based-cluster-lod).
There is no level beyond the final mip. Regular rendering ignores these
scores. A switch between [traversals](scene-traversal.md) uses the same handle.

### Storage measured on the baked files

| Asset | Independent grids only | With duplicate aligned candidates | Shared grids only | Pair scores | Shared file |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linden, 5 cm | 3,543,332 | 4,524,048 | 3,547,188 | 23,040 | 3,570,228 |
| Scots pine, 5 cm | 506,080 | 644,996 | 502,660 | 3,648 | 506,308 |
| Total bytes | 4,049,412 | 5,169,044 | 4,049,848 | 26,688 | 4,076,536 |

For the pair, sharing saves **1,092,508 bytes (21.1%)** versus the
duplicate candidate format. Scores cost 0.66% of the aligned files before
scores. Changed padding and occupancy add a net 436 bytes. The original
duplicate layout also scored a candidate beyond the last mip. All 23
local test bakes retained identical finest-level payloads. The coarser
grids now have a different sample phase.

### Quality tradeoff

The control individually centred the lower margin at half a cell on every
level. The shared layout uses the finest margin throughout. Compare both
with full geometry at identical poses, texture filtering, lighting,
projected diameter and random phase. Fourteen views used eight frames each.
Eleven selected a coarser camera mip. In those eleven, the equal-weight
mean of absolute sky-coverage errors was **4.58 → 4.72 percentage points**
for voxels, and **2.76 → 2.87** during the half fade. Voxel luminance
error was 0.0346 → 0.0349. Both layouts still need work on shadows.

The camera tests covered linden at 108 and 43 px, a 72 px backlight,
pine at 43 px and an oblique 90 px view, a grazing maple at 240 px,
single and crossed cards at 52 px, and a fir branch at 56 px with
authored texture mips 0 and 3. The last four ran again at an intentionally
loose 5 px cell limit. Three of the ordinary card views kept mip zero
and had identical camera coverage. Light views can choose a different mip.

Repeating four sensitive views with **64 frames** gave the following
absolute sky errors in percentage points for voxels alone.

| Case | Camera mip | Independent origin | Shared origin |
| --- | ---: | ---: | ---: |
| Linden, 108 px, 1.5 px limit | 1 | 3.31 | 3.33 |
| Crossed cards, 52 px, 5 px limit | 2 | 4.06 | 4.44 |
| Single maple, 52 px, 5 px limit | 2 | 6.17 | 6.64 |
| Fir branch, texture mip 3, 56 px, 5 px limit | 1 | 5.58 | 6.43 |

The filtered branch's worst patch grew from 16.70 to 24.90 points.
Keep the 1.5 px limit for cards until the host's actual mips and distances
are checked. The 5 px rows are stress cases. The small sample limits how well these results generalize. A future bake could search for a better
common origin if card errors persist at normal settings.

### Runtime and residency

For local LOD, upload one decision word per parent block with each child.
Its bits encode coarse eligibility and occupancy for six projected-size
bands and an all-fine choice. An instance uses the nearest extent of
its transformed grid to bound the projection. The bands end at 0.25,
0.50, 0.75, 1, 1.25 and 1.5 px. Refine immediately. Require a 10% margin
to return to a coarser band. A zero tolerance skips the table. For each
batch, compare the instance bands to the union of eligible bands in
regions occupied on either level. If the intersection is empty, issue an
ordinary draw. Otherwise cache the choice on entering each 8³ region and
walk the chosen cells with one optical budget. Skip fully empty regions
in one jump, clipped to the child bounds. A hit retains its mip when looking up colour, extinction and SGGX.

The original forest run used 4,049,508 bytes for direct traversal and
4,076,196 for two-level cuts, down from 5,168,676 with duplicate candidates.
Those numbers include the earlier layout with tables appended to each mip.

Production keeps one ordinary GPU buffer per resident asset level. Switching
to cuts can request a missing parent. Switching back or adjusting the tolerance
reuses all common fields. A separate decision table costs four bytes per
parent block for each child using cuts. The last mip, requested levels and
dither partners take priority over optional parents and decision tables.
If either is unavailable the draw stays on its selected level.
`VoxletStats::missing_cut_parents` and `deferred_cut_tables` distinguish
the causes. `resident_bytes` includes `cut_table_bytes`. Per-view band
masks belong to `instance_bytes`.

The GPU check uses three 32-byte levels. At 64 bytes the requested and last
mips fit. At 96 bytes the parent fits too. At 100 bytes the table fits.
Changing a positive tolerance uploads only the four-byte table. Reducing
the budget to 64 evicts the parent without changing foreground depth.
Selecting the last mip never requests a parent. A separate coloured
two-sheet check verifies actual coarse substitutions and retained gaps.

## Can a single cut span three or four levels?

Yes. The [offline study](https://github.com/phayes/lodlets/blob/05f78fc/crates/voxlets/src/bake/options/study.rs)
assigns every finest 4³ block one owner. It visits the coarsest blocks
first and descends wherever a block fails the test. It checks for
overlap and holes including partial upper faces. A unit test traverses
three resolutions on a reverse ray and checks the complete optical depth.
All cuts reference the same baked fields.

There are two distinct ways to ask about efficiency.

1. **After ordinary selection**, what extra work can a deeper cut save?
   A 4× cell must project to at most 3 px, so the starting band must be
   at most 0.75 px. Of 1,555 visible camera placements over 13 forest
   poses, the four larger bands contained 436, 552, 372 and 195.
   **Zero** qualified for a third level. All 64 placements in the dense
   stand also exceeded the threshold. Hysteresis, other quality settings
   or a different size cap could change this result.
2. **Starting at the finest level**, is there a better quality and work
   tradeoff than selecting a whole mip? Test multiple fixed scales,
   including those at which ordinary selection would already have switched.

### Held-out ray study

Each of five assets uses 38,400 matched rays through six oblique views
with different directions from the calibration rays. At the midpoint
and exit of each chord compare integrated visibility with binary source
visibility. Average squared error gives the Brier score, lower is better.
Count cell visits and empty-block jumps until the same sampled optical
threshold. Integration continues for quality only. These counts exclude
map construction, lookups, register pressure, shading and driver cost.
They are CPU work estimates. No GPU speedup follows from them alone.

With a 0.5 px finest cell, tolerance 0.05 and a 3 px coarse cap, the
5 cm linden produced these results.

| Policy | Occupied blocks by mip, fine first | Steps | Brier | Referenced field bytes |
| --- | --- | ---: | ---: | ---: |
| Fine | 9,296 | 1,986,351 | 0.08364 | 2,596,000 |
| Whole mip, 1.5 px budget | 0 / 1,774 | 1,241,427 | 0.10445 | 730,664 |
| Whole mip then local parent | 0 / 1,338 / 145 | 1,087,693 | 0.10689 | 915,608 |
| Finest and parent only | 4,104 / 1,229 | 1,450,711 | 0.09375 | 3,326,664 |
| Deeper, adjacent scores | 3,872 / 827 / 145 | 1,281,555 | 0.09726 | 3,511,608 |
| Deeper, direct scores | 4,074 / 1,024 / 94 | 1,328,985 | 0.09491 | 3,511,608 |

The direct test recalibrates each larger candidate against the finest
field and original geometry. **51 of 145** linden and **19 of 48** pine
blocks chosen two levels up by adjacent scores failed it. With a 0.25 px
starting cell, one direct linden cut used 16 / 1,312 / 104 / 25 blocks,
spanning all four levels. The prototype's owner map costs one byte per
base block per cut, or 38,400 bytes for this linden. Field bytes above
count each referenced whole grid once. They exclude the map, scores,
pinned fallbacks and any acceleration structures.

At 0.5 px, direct checks saved **8.4%** of steps versus the finest and
parent pair on linden, 5.6% on pine, 0.5% on the 10 cm linden, 2.0% on
a detailed maple card and 5.4% on the branch. All five visited more steps
than ordinary whole-level selection at that size. For the 5 cm linden
the deeper cut improves the whole-mip Brier score at a cost of 7.1% more
steps and 4.8× the referenced fields. Keep it as a possible quality
option. The 1,555-placement result only applies when whole-mip selection
happens first. The [GPU study](matched-cuts.md) removes this constraint
and measures shaded views, residency and GPU time. Test a fixed-mip
occupied-block BLAS first on dedicated ray hardware.

## Reproduce

Run the [forest setup](forest.md#walk-the-ridge), then on AC power run

```sh
cargo build --release --locked -p voxlets_cli
sh tools/quality/cuts.sh
```

The script reads the three existing forest files. It includes card tests
when the [quality fixtures](https://github.com/phayes/lodlets/blob/05f78fc/tools/quality/replay.sh) are present.
`--study-cuts` checks the source and recipe digest and reads the existing
file without writing it. The CSVs contain every band and policy. Use
`--review` on `tree` for the actual shaded comparisons. For example

```sh
cargo run --release --locked --example tree -- --specimen branch --mip 3 \
  --bake bakes/quality/assets/branch-3.voxlets --switch 56 --frames 64 \
  --cell-pixels 5 --review bakes/cuts/filtered-coarse
```

# Comparing cuts at the same quality target

> **A record of an experiment.** Its code was removed with the [original renderer](old-path.md). To
> run its commands, check out commit `05f78fc`.

**Keep whole-mip selection in Auto. Ship the faster two-level walk behind
`VoxletTraversal::Cuts`.** The independent hierarchy remains available for
measurement under `cut-study`. It can save many steps. A step in that
shader costs more, and keeping all touched levels resident is expensive.

## Results on Apple M1 Max, Metal, AC power

Two sweeps covered 308 case and candidate combinations each. Each sweep
used 39,424 timed stand frames in addition to the quality and work passes.
The table reports the repeat with the revised two-level shader. Each
group targets Auto. Include only the fastest fitting choice per family
that then passed the held-out pose. Times are for the **camera pass**.
Work is in millions of steps per frame. Field and total sizes are KiB
for the entire 64-placement stand. Instances share one asset.

| Case, px | Selection | Median ms | p95 ms | Camera M | Shadow M | Fields | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linden-108 | `auto` | 1.190 | 1.383 | 3.86 | 1.11 | 215.2 | 263.2 |
| linden-108 | `capped` | 1.278 | 1.495 | 3.86 | 1.09 | 215.5 | 263.6 |
| linden-108 | `whole-0` | 3.386 | 3.797 | 9.26 | 2.93 | 2569.7 | 2617.7 |
| linden-108 | `pair-0-0.12` | 3.881 | 4.142 | 6.30 | 1.98 | 3302.8 | 3351.5 |
| linden-108 | `hierarchy-0.08` | 3.422 | 3.922 | 6.27 | 1.94 | 3613.9 | 3661.9 |
| linden-43 | `auto` | 0.356 | 1.181 | 0.47 | 0.16 | 34.6 | 82.6 |
| linden-43 | `capped` | 0.233 | 0.739 | 0.47 | 0.16 | 34.6 | 82.6 |
| linden-43 | `whole-3` | 0.237 | 0.865 | 0.47 | 0.16 | 34.6 | 82.6 |
| linden-43 | `pair-2-0.32` | 0.370 | 0.833 | 0.47 | 0.16 | 215.5 | 264.3 |
| linden-43 | `hierarchy-0.24` | 0.648 | 1.623 | 0.73 | 0.24 | 3613.9 | 3661.9 |
| pine-108 | `auto` | 2.108 | 2.377 | 8.53 | 1.89 | 490.7 | 538.7 |
| pine-108 | `capped` | 2.873 | 3.218 | 7.03 | 1.70 | 494.3 | 542.7 |
| pine-108 | `whole-1` | 1.688 | 1.844 | 6.17 | 2.04 | 125.6 | 173.6 |
| pine-108 | `pair-1-0.08` | 2.410 | 2.753 | 5.51 | 1.82 | 126.1 | 174.8 |
| pine-108 | `hierarchy-0.16` | 2.197 | 3.889 | 5.42 | 1.79 | 513.0 | 561.0 |
| pine-43 | `auto` | 0.317 | 0.959 | 0.71 | 0.25 | 25.8 | 73.8 |
| pine-43 | `capped` | 0.319 | 1.114 | 0.71 | 0.25 | 25.8 | 73.8 |
| pine-43 | `whole-2` | 0.313 | 1.313 | 0.71 | 0.25 | 25.8 | 73.8 |
| pine-43 | `pair-1-0.16` | 0.530 | 1.122 | 0.68 | 0.24 | 126.1 | 174.8 |
| pine-43 | `hierarchy-0.32` | 0.443 | 1.270 | 0.65 | 0.23 | 513.0 | 561.0 |
| branch-108 | `auto` | 0.839 | 1.153 | 2.99 | 1.01 | 24.7 | 72.7 |
| branch-43 | `auto` | 0.202 | 0.840 | 0.44 | 0.15 | 24.7 | 72.7 |
| maple-108 | `auto` | 0.472 | 0.717 | 1.09 | 0.42 | 149.6 | 197.6 |
| maple-108 | `capped` | 0.615 | 1.110 | 1.04 | 0.42 | 150.3 | 198.5 |
| maple-43 | `auto` | 0.192 | 0.611 | 0.19 | 0.07 | 31.7 | 79.7 |
| maple-43 | `capped` | 0.146 | 0.538 | 0.19 | 0.07 | 31.7 | 79.7 |
| maple-43 | `whole-3` | 0.140 | 0.603 | 0.19 | 0.07 | 31.7 | 79.7 |
| maple-43 | `hierarchy-0.48` | 0.270 | 1.101 | 0.08 | 0.02 | 2290.0 | 2338.0 |

- **Pine at 108 px** gives the strongest case for deeper cuts among the
  trees. The hierarchy saved 36.5% of camera steps relative to Auto, with
  median time 0.7% lower in the first sweep and 4.2% higher in the repeat.
  Holding mip 1 across the stand passed these three poses, took 20% less
  camera time and used 68% fewer bytes than Auto. That is a useful case
  for improving whole-level selection. Three poses do not justify a
  universal change to the screen-space limit.
- **Linden** used 13.9× and 44.4× the Auto bytes for the independent
  hierarchy. A separate high-detail target, `whole-0` at 108 px, gave it
  more room to help. Camera steps fell from 9.26 M to 6.61 M while
  time rose from 3.386 to 3.862 ms and residency grew by 40%. The matched
  pair used 7.33 M steps, 4.589 ms and 3,352 KiB.
- **Cards** exposed shadow sensitivity. At 108 px on maple the fastest
  fixed mip, pair and hierarchy all missed the held-out shadow limit.
  At 43 px the pair missed. The branch had no three-resolution cut and
  none of the other alternatives passed both fitting views against Auto.
  The fixed mip 0 target did admit a branch pair at 108 px, with
  2.69 M vs 2.99 M steps and 1.259 vs 0.848 ms.
- **Across 36 targets** (Auto and every fixed mip at both sizes), the
  time-selected hierarchy passed 19, beat the target median twice and
  used fewer bytes zero times. The two wins were 108 px maple against
  fixed mips 1 and 2, saving 17% and 28% for 4.5× and 11.8× total memory.
  Smaller timings are noisy. At 43 px even equivalent linden traversals
  returned 0.23–0.36 ms. Avoid ranking those by small median differences.

### Overlap and opaque barriers

With the 108 px placements packed more tightly behind opaque barriers,
linden medians were 0.921 ms for Auto, 2.415 for the matching fixed
mip, 2.827 for the pair and 2.478 for the hierarchy. Pine gave 1.342,
1.368, 1.939 and 1.514 ms respectively. The hierarchy saved 39% of
pine steps while taking 13% longer than Auto. The fixed pine mip lost
its timing advantage. Memory was unchanged. This control reuses the
isolated quality measurements and varies traversal load only.

### Changes supported by the measurements

The revised pair shader caches the decision within each 8³ region and
uses the regular traversal loop for empty jumps and both cell sizes.
A union of eligible bands across nonempty regions lets batches that
cannot change use the ordinary shader. Tolerance zero needs neither a
decision table nor a local parent.

All 172 fixed pairs were faster in the second sweep than the first.
The median reduction in camera time was 34.8%. These sweeps were run in
sequence. A separate 108 px linden replay interleaved Auto, previous cuts,
revised cuts, revised cuts, previous cuts and Auto. Camera medians were
1.196, 2.383, 1.284, 1.292, 2.385 and 1.194 ms. The bypass covered 166 of
192 instance draws. Sampled camera and shadow hit counts agreed between
cut versions in that control.

Over the full sweeps, reorganizing the walk changed floating-point boundary
decisions occasionally. The largest isolated coverage shift was 0.019
percentage points rounded up, with no shadow metric change. The largest
luminance shift was 0.00065. The separate stand counts differed by up to
seven camera hits and one shadow hit per frame. These are small changes,
so the comparison uses the same quality checks on both runs.

Further work on the hierarchy needs a cheaper way to address the selected
blocks and finer residency granularity. Test occupied-block traversal on
dedicated RT hardware starting with whole mips. This experiment measures
software traversal only.

## What is being compared

The two production controls run normal selection, starting from a cold cache
and resetting the random sequence for each replay. `auto` selects a whole
mip for each view and placement with the ordinary 1.5 px cell budget.
`capped` adds the shipped two-level cut in the camera and both light
views, with a 0.05 px error limit. The two may choose identical geometry.
Both clip against opaque camera depth.

The other rows isolate representation from the selector. Each candidate
uses one cut across all placements, the camera and both light views.
The first two use the production shaders. These fixed choices measure
a quality and cost envelope, separate from the automatic controls.

- `whole-k` draws mip k everywhere.
- `pair-k-e` starts at mip k and allows individual 8³ regions to switch
  to k+1. Try every adjacent starting pair. The ordinary decision table
  uses its 0.5 px band with tolerance scaled to implement the threshold below.
- `hierarchy-e` starts at the coarsest 4³ blocks of the entire asset.
  Keep a parent if its direct error passes. Otherwise descend to its
  children, stopping at mip zero. This selector has no initial whole-mip
  decision and no 3 px ceiling. Direct error compares against the original
  geometry and finest field. Repeated adjacent errors can hide drift.
- `shallow-e` runs the same independent selector and shader but ends up
  using just two occupied resolutions. These cases are reported separately.
  One-resolution results and duplicate owner maps within a family and
  starting level are excluded from the cut sweep.

Here `e` is the error budget in finest-cell units. A mip k block passes
when its score times 2ᵏ is at most `e`. At a fixed projected diameter,
multiplying both sides by the projected finest cell size yields the
screen-space test. Thresholds run from 0.005 to 4. The hierarchy supports
up to four levels in this experiment. Its WESL walk clips to the fine
bounds, caches an owner until leaving its block, and carries one optical
depth through all cells, empty jumps and scale changes. The CPU constructor
checks for overlap, holes and high-face padding. An untimed GPU test checks
camera and light endpoints and three-level ownership on two stacked sheets.

## Measurement and selection

Use 5 cm linden and Scots pine, a 2.5 cm fir branch made from alpha cards
and a 2.5 mm single maple card. The viewer and stand scale the same bounding
sphere to 108 and 43 px. These are static, fully voxelized endpoints.
Mesh fades, moving thresholds and mixed-distance streaming need separate
tests. The stand reuses a single asset with 64 rotations at different
depths. The single-specimen comparison tests a small sample of viewing
directions and lighting, so its error limits are a proxy for stand quality.

Quality uses the original mesh, including alpha tests. Warm up for eight
frames, use 24 frames of the same jitter and random sequence, and verify
a repeated mesh reference. The 16² camera patches include the whole
silhouette. Charge differences in empty patches too, dividing by the
number of patches touched by the reference. Combine both 128² grids of
8² shadow texel patches in the same way. Small objects have few shadow
samples and a single changed texel can exceed the limit. Flicker is the
mean absolute change between successive patch luminances over the
candidate's visible support.

Each operating point has its own target, either `auto` or a fixed mip.
A candidate must satisfy **every** limit below in **each** fitting pose.
Improvements are allowed. A gain on one metric cannot offset a miss elsewhere.
The margins are engineering tolerances, without a claim of perceptual equivalence.

| Error against the same source mesh | Allowed increase over target |
| --- | ---: |
| Camera coverage MAE | 0.25 percentage points |
| Absolute signed coverage bias | 0.25 percentage points |
| Shadow coverage MAE | 0.50 percentage points |
| Mean absolute linear luminance error | 0.002 |
| Frame-to-frame luminance change | 0.002 |

Fit at camera azimuths 18° and 76° with different elevations and sun
directions. Select the fastest qualifying candidate by first-round median
camera time. Separately choose the lowest total residency. Freeze each
choice and check at 157° under a third sun direction. Report a miss
without picking a replacement. `no-fit` means no qualifying choice in
the sweep. `no-cut` means no nondegenerate cut in that family.

The stand uses a 1920 × 1080 camera and two 1024² shadow cascades.
After 32 warmup frames per candidate, measure 64 frames with pass
timestamps. Report the second round in reverse order. Median and p95
are per pass. Tile-based GPUs may overlap intervals, so do not add them.
Counter instrumentation runs separately for eight jitter phases. Count
DDA steps to sampled first hits, including empty jumps. A step has
different instruction and bandwidth costs across methods.

Count actual allocated storage buffer lengths. Resident field bytes
include all referenced mip levels once, the coarsest fallback if absent,
and the decision tables. The hierarchy packs whole referenced levels
in a single binding with relocated payload offsets and one 32-bit owner
per finest block. A partially selected level still costs its full size.
The pair binds ordinary levels with one word per parent block.
Total bytes add per-view instance records and any per-instance band words.
The measurement excludes the offline CPU scores, driver overhead, staging,
Bevy targets and acceleration structures. Residency here describes one
warm cut, with no hypothetical savings for finer-grained streaming.

## Reproduction

Use the [existing bakes](mip-cuts.md) and source fixtures. `--cut-scores`
checks the recipe hash and reads the existing field. It never rewrites the
asset. Direct scores are research inputs only. The plugin's normal build
has no dependency on them. The scripts check AC power around each replay.

```sh
cargo build --release --locked -p voxlets_cli
cargo build --release --locked --features cut-study --example tree --example grove --example check
target/release/examples/check
sh tools/quality/matched.sh bakes/matched
python3 tools/quality/matched.py bakes/matched
python3 -B tools/quality/test_matched.py
```

To repeat one phase, pass `scores`, `quality`, `cost` or `overlap` after
the directory. `ASSETS` and `SIZES` accept space-separated subsets.
`FRAMES` and `PAIRS` accept multiples of eight. Pass the same `--pairs`
to the analyzer. The overlap control uses 0.42 spacing and opaque
barriers. Analyze with `--scene overlap --cases` followed by the matching
case folder names. Its purpose is to check timing sensitivity to nearer
occluders. Quality still comes from the isolated viewer.

`stand-detail.csv` retains individual quality values, occupied block
counts, timestamps, residency and shader counters for each candidate.
`stand-matches.csv` includes misses and reports relative changes only for
confirmed matches. Negative changes mean lower time, work or memory.

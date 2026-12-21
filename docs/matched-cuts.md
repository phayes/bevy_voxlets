# Comparing cuts at the same quality target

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

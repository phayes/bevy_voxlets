# Wooded Ridge at a distance

> **A record of an experiment.** The viewer and this version of the scene were removed with the
> [original renderer](old-path.md). To run its commands, check out commit `05f78fc`. The
> [`ridge` example](../README.md#wooded-ridge) draws the same valley with far meshes today.

Wooded Ridge contains 3,796 lindens, 423 Scots pines and 599 groups of other
scenery. The ordinary example includes the walk, the overlook and a repeatable
far orbit. The far LOD viewer uses the same scene and adds
projection-painted Surface Nets for distant trees. The ordinary plugin keeps
its existing rendering policy.

## Run the demo

[Prepare the two RAMI trees](test-assets.md#rebuild-the-pair) once. Run from
the repository root. The first launch caches whole trees, rocks and ground
cover under `bakes/ridge`.

```sh
cargo run --release --locked --features gpu-bake --example wooded_ridge -- --far
```

To see far meshes, run the separate viewer below. On Direct3D 12, it needs the
[DXC shader compiler](implementation.md#graphics-backends), which Bevy does not
use unless it finds `dxcompiler.dll`.

```sh
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --far --pitch 2 --chart-side 2
```

Omit the pitch and chart flags for the original ⅔ m grid with 1×1 charts.
Start with the 2 m grid and 2×2 charts. The [bake measurements](#faster-projection-baking)
compare the default `whole` schedule with `progressive` and `sliced`. These
dimensions belong to this scene. The generic baker has no metre scale.

| Input | Action |
| --- | --- |
| F | Enter the far orbit or reset to the supplied camera |
| Left drag, A/D, Q/E | Orbit, turn or tilt |
| Wheel, W/S | Zoom with the focus fixed |
| T, L, G | Look down, look across at 7°, or inspect at 2.5 px/m |
| 1, 2, 3 | In the research orbit, use individual trees, automatic handoff or forced proxies |
| V | Bypass proxies and near meshes. Press again to restore the selected mode |
| O, P, R | Leave orbit for the overlook, pine clearing or trail |
| H, Esc | Hide the panel or quit |

The camera starts at 0.6 physical pixels per metre at the ridge centre, 48°
above the horizon at −53° azimuth. Set `--ppm`, `--elevation` and `--azimuth`
to revisit another view. The scale at each group centre is perspective
correct. Try `--far --ppm 0.85 --elevation 7` to inspect the handoff. Use
`--trees individual|auto|proxy` to set the start mode and
`--source queue|trace|cells|bricks` for the projection producer. Queued
tracing is the default. Direct tracing is the comparison control. Use `--no-hud --capture filename.png` for a still.

## What changes in the orbit

* The camera sees the full 320 × 224 m site. Sway stops at the rest pose.
  Terrain, rocks, grass and shrubs use individual Voxlets in all modes.
  Real meshes and sway return on the walk. The HUD counts placements whose
  bounds intersect the camera frustum, including those behind other objects.
* Each tree belongs to exactly one of 70 groups by root position. The shared
  support grid extends past each 32 m square to include its full crowns.
  The viewer uploads one copy of each coarsest source field and the
  placement records. This is a separate study binding on the Bevy device.
  It currently duplicates some data already present in the streaming cache.
* The GPU builds an inward net, traces seven orthographic projections at
  0.5 m spacing by default and fits six quadratic coverage coefficients. Chart side and
  geometric pitch vary independently. No intermediate aggregate, fine mip,
  direct chart prior or meshlet simplification is involved. See the
  [projection study](projection-study.md) for the source experiments.
* One group can be in flight at a time. Its individual trees stay visible
  until the GPU signals completion. The viewer then brings in that mesh
  over eight frames. Cached groups stay available until exit. Orbiting and
  zooming only affect selection. The interactive viewer never maps mesh
  or texture data back to the CPU.
* In auto mode, each group transitions from individual at 1.05 px/m to
  fully proxy by 0.72 px/m. These provisional limits are for inspection.
  The single-camera trial shares a screen mask across all the group's trees
  and uses its complement for the mesh. The indirect mesh pass writes depth,
  normals, motion and deferred material before Bevy lights the scene.
  Light views retain individual fields and the walk's 144 m shadow range.
  The distant camera therefore tests deferred lighting without distant cast
  shadows. The study does not address proxy shadow casting.
* The diagnostic capture waits for publication and checks the indexed draw
  counts. A missing or partial mesh fails the capture. The live viewer
  checks one four-byte indirect instance count asynchronously per new
  mesh. If inputs are missing, the net is empty or the face budget is
  exceeded, the group stays on its individual fields. It cannot block
  the remaining groups. Refinements share the validated geometry.

## Matched pictures

The commands below write an untimed, tree-only comparison and a self-contained
HTML viewer. The report uses Python with NumPy. All six images at a given
angle have the same orthographic scale, light and coarsest tree inputs.
There is no terrain in this diagnostic, so the ground cannot hide gaps.
The magnified views enlarge those same pixels.

```sh
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --sweep tools/proxies/frames/ridge
python3 tools/proxies/ridge/report.py tools/proxies/frames/ridge
```

Open `tools/proxies/frames/ridge/compare.html`. To include the perspective
scene, take the following three stills and pass their directory to the report.

```sh
cd tools/proxies
cargo run --release --locked --manifest-path ridge/Cargo.toml -- --root ../.. --far --no-hud --trees individual --capture frames/ridge/baseline.png
cargo run --release --locked --manifest-path ridge/Cargo.toml -- --root ../.. --far --no-hud --trees proxy --capture frames/ridge/proxy.png
cargo run --release --locked --manifest-path ridge/Cargo.toml -- --root ../.. --far --no-hud --trees proxy --pitch 2 --chart-side 2 --capture frames/ridge/two.png
python3 ridge/report.py frames/ridge --bevy frames/ridge
```

### Metal observations at 0.6 px/m

All five runs successfully published all 70 nets. Each row
uses the traced producer. The error columns compare with individual fields.
They sum absolute per-pixel coverage differences and divide by total
reference coverage. Each image averages eight phases at four samples per
pixel. Storage is the sum of reserved display buffers and texture payload
sizes, including unused capacity and the former safety stream. It excludes
source fields, scratch and driver overhead.

| Grid and chart | Triangles | Active texels | Display MiB | 48° error | 7° error | Top error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ⅔ m, 1×1 | 4,211,432 | 2,105,716 | 522.3 | 9.27% | 6.59% | 14.27% |
| 1.5 m, 2×2 | 719,428 | 1,438,856 | 215.9 | 10.11% | 7.36% | 15.04% |
| 2 m, 2×2 | 372,808 | 745,616 | 120.5 | 11.10% | 8.04% | 15.99% |
| 2 m, 3×3 | 372,808 | 1,677,636 | 199.2 | 11.03% | 7.94% | 15.36% |
| 3 m, 3×3 | 140,076 | 630,342 | 87.3 | 12.82% | 9.51% | 15.97% |

The 2 m, 2×2 candidate removes 91.1% of the control triangles. Its total
coverage bias was −1.31% oblique, +1.63% low and +0.06% overhead. The
near-zero overhead bias masks local differences in gaps. At 7°, the
shared-coverage-weighted mean absolute first-hit depth error rose from
4.04 m for the control to 4.69 m for this candidate and 5.66 m for the 3 m
grid. Occlusion changes can move the first visible hit between trees.

The 2 m, 3×3 chart improved overhead coverage error by 0.63 percentage
points. The low-sun foreground RGB error changed from 1.14% to 1.13%.
The change in coverage residual over two half-pixel pan steps was 12.96%
with 2×2 and 12.82% with 3×3, against 11.51% for the control. These short
steps include sampling noise. They do not establish long-run temporal
stability. In the 2×2 overhead view, the mean absolute blocked-fraction
difference was 10.52 percentage points within one pixel of internal root
partition lines and 10.78 points elsewhere inside the ridge. This checks
for concentrated errors along those lines. Actual crowns cross them freely.

For a separate scale check the sweep doubles scene and camera dimensions.
It derives grid and projection spacing from a trial 1.2 px cell and 0.3 px
source spacing at 0.3 px per world unit, with a nominal 0.6 px material
texel. The 2×2 result kept the same triangle count and matched all six
original colour, coverage and normalized depth arrays exactly on this
device. This is one test of a possible parameterization. The API is open.

## Faster projection baking

**Use all seven directions for the finished mesh.** At 2 m and 2×2 the
queue reduced the median GPU cost of baking 70 groups from 620.66 to
166.04 ms. The geometry and fitted material resolution stayed fixed.
For interactive refinement try the three-view preview. For a tighter
memory budget, limit how many directions are in flight together.

```sh
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --far --pitch 2 --chart-side 2 --schedule progressive
```

The Ridge viewer uses `--source queue --schedule whole` by default.
`--source trace` keeps the original traversal for comparisons.
`--spacing 0.75` is an optional lower-resolution projection setting.

### Mesh-only verification

The separate height and thickness experiments and the backup grid are
retired. The finished 2 m, 2×2 Ridge mesh now reserves 124,257,280 bytes
(118.50 MiB) across all 70 groups, down from 126,303,520 bytes (120.45 MiB).
This saves 1.95 MiB of display data. It also removes two compute passes
and the second draw stream. No timing gain is assumed for that change.
All 4,219 placements switched to 372,808 triangles. The final deferred
image at the supplied 48° view matched across whole and progressive
schedules, before and after the removal.

If a group cannot publish, its individual Voxlets remain visible. The
Bevy viewer checks a four-byte ready flag once per new mesh. All
geometry, appearance samples and material textures stay on the GPU.

### Scheduling and memory

These are matched **pre-removal** measurements on an Apple M1 Max, Metal,
AC power, release build. They include the old safety draw's construction
and predate the four-byte handoff check. Treat them as a comparison
between algorithms. The cleaned-up mesh-only pipeline still needs fresh
timing on an idle GPU.

All cases use the same 4,219 placements, two resident coarsest fields,
372,808 triangles, 745,616 fitted texels and seven 0.5 m projections.
The harness rotated the cases at each group and ran three rounds.
Ridge time is the median of the three sums of GPU timestamps. The two
submission columns summarize individual GPU submissions across all
rounds. Scratch shows the largest temporary painting allocation in one
serial stream. It excludes mesh construction, input fields, displayed
geometry, materials, uniforms and driver overhead.

| Schedule | Submissions per group | Ridge GPU ms | Median ms | p95 ms | Scratch MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original direct tracing | 1 | 620.66 | 8.695 | 10.494 | 21.6 |
| Queue with fresh allocations | 1 | 168.47 | 2.232 | 3.892 | 177.8 |
| Whole with reuse | 1 | **166.04** | 2.233 | 3.752 | 177.8 |
| Progressive, 3 + 4 | 2 | 198.78 | 1.413 | 2.801 | 133.2 |
| Sliced, one at a time | 7 | 362.03 | **0.636** | **1.103** | **36.8** |

The preview took a median 1.505 ms and the four-view refinement took
1.191 ms. The final material reuses the geometry and the first three
views. A new texture allows the old preview to remain visible until
publication. Each group finishes before the next starts. This makes
progressive work useful for reducing the size of an individual submission,
at a 20% increase in total GPU work. There were no queue overflows or
incomplete nets in the scheduling run.

The CSV case `whole` measures fresh allocations. `reuse` is the viewer's
whole schedule. Recycling scratch cut the median sum of serialized
completion times from 621.75 to 314.79 ms. That diagnostic includes host
work, submission, waiting and query readback. In live use there is one
scratch pool per serial painter. The viewer releases its high-water
allocation when all groups have finished. Multiple simultaneous painters
would each need their own workspace.

The static Bevy replay started on individual fields and published one
group or refinement at a time. During active submissions, synchronized
frame times at 1600×900 and 48° were 24.91 / 29.01 ms for direct tracing,
23.64 / 28.52 ms for whole, 19.99 / 29.62 ms for progressive, and
19.78 / 28.48 ms for sliced (median / p95). This replay waits on a GPU
query each update and excludes presentation. The median improved with
smaller submissions. **Frame p95 showed no clear improvement.** Moving
camera performance remains open.

### Where the speedup came from

The original shader serialized the work for one projection pixel. The
queue pairs mesh crossings, clips candidate instances to each interval
and distributes the intersections across GPU lanes. A merge pass combines
optical depths and resolves the four nearest sampled hits for each side.
It reuses crossing storage and packs front and back normal shapes into
one word. When the queue is full the GPU discards partial results and
retraces that batch from the instance bins. A deliberately one-entry
queue exercises this path on both raw and packed fields.

Batching directions amortizes the small dispatches. In a separate paired
study, single-direction batches cost 299.48 ms per ridge, four-direction
batches 187.91 ms, and a seven-direction batch 165.31 ms. These all use
one submission per group. The device's storage and dispatch limits can
shrink the batch while preserving the client tile, camera and sample keys.

The WESL `workgroup` package supplies 64-lane configuration and context.
Nibe's `collectives::allocate::allocate_ranges` supplies offsets and totals
for queue slots and merge entries. The two builds select Nibe's portable
or subgroup implementation. The reduction variants also combine the
diagnostic counts before updating global counters. There are no custom
subgroup operations. The main scratch allocations hold data across GPU
passes, so workgroup storage cannot replace them.

| Queue allocation | Ridge GPU ms | Median group ms |
| --- | ---: | ---: |
| Direct atomics | 165.31 | 2.210 |
| Nibe workgroup | 163.68 | 2.196 |
| Nibe workgroup with counter reduction | 164.97 | 2.190 |
| Nibe subgroups | 170.83 | 2.234 |
| Nibe subgroups with counter reduction | 162.40 | 2.200 |

The order changed across runs. Keep direct atomics in the viewer and
the collectives in the comparison harness. On devices without subgroup
support the harness omits the last two rows.

### Source quality

The same paired study varied projection count and spacing. The table uses
the sum of absolute per-pixel coverage differences divided by total
individual-field coverage at 0.6 px/m. Smaller values indicate closer
agreement. The camera, geometry, lighting, sampling and final chart side
were fixed. The first three views use an axial fit. Four and five use
regularized partial fits. Seven use the full quadratic fit.

| Source | Ridge GPU ms | Scratch MiB | 48° error | 7° error | Top error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct reference | 632.25 | 21.6 | 11.10% | 8.04% | 15.99% |
| Queue, seven | 165.31 | 177.8 | 11.10% | 8.04% | 15.99% |
| Three axes | 108.05 | 101.1 | 17.34% | 9.44% | 13.71% |
| Four | 125.53 | 133.2 | 17.18% | 8.74% | 14.27% |
| Five | 135.48 | 149.9 | 17.26% | 8.75% | 14.64% |
| Seven, 0.75 m diagonals | 151.78 | 107.4 | 11.23% | 8.09% | 15.66% |
| Seven, 0.75 m all | 131.12 | 83.3 | 11.19% | 8.07% | 16.73% |
| Seven, 1 m all | 120.61 | 49.3 | 11.44% | 8.35% | 17.79% |

The queued and direct captures differed on three of 491,520 coverage
pixels by one of 32 samples. Across all six views, 28 RGB channel values
changed by at most 8 of 255. The finished whole and progressive deferred
captures matched byte for byte. Cutting directions hurt the oblique view.
The 0.75 m variant saved about 21% versus the queued 0.5 m bake and more
than halved scratch. Its extra overhead error is worth inspecting before
using it for a different scene.

### Other trials and open questions

* A single walk with a four-interval history and a recovery walk for
  longer rays cost 361.85 ms against a matched 351.41 ms two-walk
  baseline. Early termination with recovery cost 380.31 ms. A larger
  temporary array was much slower. These earlier trials predate batching.
  Keep independent front and back walks.
* All 4,219 pairs of asset ID and linear transform were distinct. Reusing
  individual asset projections would require a different cache key or
  reprojection. Test its error on a scene with repeated orientations.
* The mixed spacing trial varied resolution by direction. Spatially
  adaptive sampling and dedicated hardware ray tracing remain untested.
  A hardware experiment could share a BLAS of occupied bricks per asset
  and a TLAS per client group.
* Future meshlet clustering can consume the indexed net and chart
  addresses directly. A larger LOD could reuse several finished meshes.
  Neither step changes the caller's bake membership or invalidation unit.

### Reproduce the comparisons

Use an idle GPU on AC power for the first two commands. The last pair
generates an untimed HTML comparison. Keep the three directories separate.

```sh
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --timings tools/proxies/frames/tracers --trace-study
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --timings tools/proxies/frames/live --schedule-study
python3 -B tools/proxies/ridge/speed.py tools/proxies/frames/tracers tools/proxies/frames/live
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --sweep tools/proxies/frames/budgets --trace-study
python3 tools/proxies/ridge/report.py tools/proxies/frames/budgets
```

## Original Wooded Ridge benchmarks

These earlier runs used the direct tracer and included the former
safety stream. The current default uses the queue. Only compare rows
within a matched run.

**The 2 m grid with 2×2 charts was the best starting point.**
At 48° it reduced median GPU time for the full view by 32.8% compared with
individual trees. Moving to 3×3 on the same mesh improved overhead coverage
error by 0.63 percentage points. It added 78.75 MiB of display capacity
and 20.3 ms of GPU work across the ridge. The median draw times differ by
at most 0.08 ms and the order changes with the camera angle.

### Cost to generate 70 groups

Apple M1 Max, Metal, AC power, release build. All 4,219 trees use the two
resident coarsest Voxlet fields. Each group uses seven 0.5 m projections.
The table uses direct tracing. Times are in milliseconds. Group values
show the median and p95 GPU cost of a single group. Scratch is the largest
single group's temporary allocation for painting. Display includes reserved
capacity for all 70 nets and their former safety streams. These columns exclude
the raw input fields, other transient buffers and driver allocations.

| Grid and chart | Triangles | GPU total | Group median / p95 | Serial wall | Display MiB | Scratch MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ⅔ m, 1×1 | 4,211,432 | 874.6 | 12.43 / 13.61 | 1,137.6 | 522.3 | 25.7 |
| 1.5 m, 2×2 | 719,428 | 665.6 | 9.58 / 10.25 | 906.0 | 215.9 | 32.6 |
| 2 m, 2×2 | 372,808 | 591.7 | 8.47 / 9.15 | 815.7 | 120.5 | 31.7 |
| 2 m, 3×3 | 372,808 | 612.0 | 8.72 / 9.62 | 838.6 | 199.2 | 37.2 |
| 3 m, 3×3 | 140,076 | 499.0 | 7.07 / 7.80 | 719.7 | 87.3 | 33.6 |

Each recipe ran on every group in rotating order. The GPU column takes
the median of three complete sums of first-to-last compute timestamps
from child binning through final fitting. It excludes initial clears.
The serial wall column uses three separate uninstrumented runs, including
temporary allocation, encoding, submission and waiting for each group.
Neither includes creating the input Voxlets, uploading them or compiling
pipelines. The demo can spread these jobs over frames. The serial numbers
do not predict time to full publication during play.

The 3×3 chart raised GPU cost by 3.4% and serial cost by 2.8% over 2×2.
It cost more GPU time in 207 of 210 matched group pairs. It fits 1,677,636
texels instead of 745,616. In two separate instrumented rounds, gathering
and fitting took 33.91 ms versus 21.55 ms, only 5.6% and 3.6% of their
respective instrumented totals. The mesh and source projections are shared
work in both recipes.

A separate three-round diagnostic measured source tracing at 431.4 ms of
620.2 ms with 2×2 and 437.2 ms of 658.7 ms with 3×3. Extra timestamp writes
change the totals. Metal can overlap work, so the individual intervals
should not be summed to infer a bake time. In the raw logs, `before_pair_ms`
measures elapsed time from the previous compute boundary to hit pairing
and includes clears, raster work and synchronization.

| Projection producer, 2 m grid | 2×2 GPU ms | 3×3 GPU ms |
| --- | ---: | ---: |
| Direct tracing | 591.7 | 612.0 |
| Projected brick lists | 1,857.2 | 1,852.2 |
| Cell splats | 2,750.1 | 2,764.2 |

These are complete bakes. Only direct tracing went on to the matched
drawing comparison. The other producers need substantially less work
per projection to compete on this device.

### Steady drawing

Each cell gives median / p95 milliseconds for the full Bevy 3D view,
from before the prepass and early shadows through post-processing.
The static perspective camera renders 1600 × 900 at 0.6 px/m at the
ridge centre. Ground and other scenery stay in the view. Each proxy
case forces all 70 completed meshes. The individual case draws zero
proxy triangles. The camera is beyond the scene's cast-shadow range.

| Grid and chart | Oblique 48° | Low 7° | Overhead 90° |
| --- | ---: | ---: | ---: |
| Individual Voxlets | 6.38 / 11.57 | 7.23 / 16.11 | 5.48 / 11.44 |
| ⅔ m, 1×1 | 6.05 / 10.78 | 5.85 / 11.65 | 5.48 / 10.40 |
| 1.5 m, 2×2 | 4.57 / 8.08 | 6.35 / 9.73 | 4.28 / 8.09 |
| 2 m, 2×2 | 4.28 / 7.81 | 6.15 / 10.20 | 3.93 / 5.24 |
| 2 m, 3×3 | 4.34 / 7.46 | 6.07 / 10.17 | 3.92 / 6.51 |
| 3 m, 3×3 | 4.12 / 4.79 | 5.94 / 9.81 | 3.69 / 4.20 |

Six rotating blocks each discard eight settling frames and retain sixteen,
giving 96 samples per recipe and angle. The harness checks for missing
placements, uploads and partial substitution. These GPU intervals exclude
window presentation, frame pacing, camera movement and concurrent baking.
The low view has considerable variance. The finest mesh won that view
on median time and gave the best coverage match, at a high memory cost.

At 48° the 2×2 mesh saved 2.09 ms per frame. A 591.7 ms GPU bake therefore
pays for itself in roughly 283 frames, or 4.7 seconds at 60 fps, if the
camera keeps using the full ridge. This is a GPU work estimate for a
stable view. See the [scheduling study](#faster-projection-baking) for a faster
bake of the same geometry. Recheck the crossover on a moving camera.

### Reproduce the measurements

Start from the repository root with the tree assets ready, AC power and an
idle GPU with timestamp queries. Use a fresh output directory for each run.
The second command adds only the detailed projection measurements.

```sh
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --timings tools/proxies/frames/timings
cargo run --release --locked --manifest-path tools/proxies/ridge/Cargo.toml -- --timings tools/proxies/frames/timings --projection-passes
python3 tools/proxies/ridge/times.py tools/proxies/frames/timings
```

In the CSV files, `control`, `moderate`, `two`, `detail` and `coarse` follow
the five rows of the bake table in order. The suffixes `-bricks` and
`-cells` select the alternative producers. In `bakes.csv`, the `probe`
column distinguishes the whole GPU run, pass breakdown and serial wall
measurement. A zero in an unmeasured column is a placeholder.

# Bevy visibility probe

The first Stage 4 check runs all three voxel paths on a Bevy render device.
**The packed scalar field is worth carrying into a lit scene.** Its integrated
and sampled versions used identical field data. Both gave lower sky
error than the finer frozen mask at each tree's memory ceiling. Both also
had lower median pass times in the two oblique views. The time distributions overlap. This experiment
leaves the production renderer open.

## Run it

Use the [CPU experiments](experiments.md) first. Then run these commands
from the repository root with a GPU adapter available. The last command adds
the **Bevy GPU** tab to `bakes/experiments/index.html`.

```sh
cargo test --locked --manifest-path tools/bevy_lab/Cargo.toml
sh tools/bevy_lab/probes.sh
python3 tools/reference/review.py --gpu bakes/gpu
```

The GPU tool has a separate Cargo workspace so CPU calibration needs no Bevy
build. The script creates an extra geometry view from 28° below the horizon
at 67° azimuth. It writes GPU captures in `bakes/gpu/`. For a single run,

```sh
cargo run --locked --manifest-path tools/bevy_lab/Cargo.toml -- \
  bakes/experiments/TICO5/h0.1-offset0-n8-seed1 \
  --reference bakes/reference/TICO5/oblique --scale 4 \
  --out bakes/gpu/example
```

The lab creates a headless Bevy `App`, initializes the renderer and installs
`VoxletsProbePlugin`. A startup system builds the visibility pipeline on
`RenderDevice`. The driver submits compute passes through `RenderQueue`,
reads back sky fraction, foreground contribution, rear contribution and
conditional depth, then checks every ray against the CPU implementation.
The Rust lab uses Bevy 0.20.1 and wgpu 30. The WGSL shader runs without
a local Nibe dependency. No window or meshlet support is required.

### What was timed

Measurements on 20 December 2026 used an Apple M1 Max with Metal,
code `b66985f` and capture revision `8efed43`. The foreground test was
revised and rerun in `141e411`. The main dispatch is 768 × 768
with one ray per invocation. After five warmups, take 32 pairs of GPU
timestamps around the compute pass. The median and 95th percentile below
are from that run. All pairs returned positive durations. On devices
without timestamp queries both times are left null.

The pass includes traversal, packed record lookup, reconstruction and
a four-float output write. It currently visits empty cells individually.
It excludes pipeline creation, upload, readback, near geometry, lighting,
shadows, history and compositing. The separately measured CPU upload
and queue wait ranged from 0.63 to 6.32 ms, including synchronization.
These are diagnostic timings for a single tree. Sky around the tree
reduces the amount of work, and the two species have different framing.

Each 4 × 4 group of GPU results becomes one pixel for comparison to the
original 192 × 192 geometry capture. The [CPU tables](experiments.md)
use a wider pixel footprint and more rays per output pixel. Compare
methods **within** each table.

## Matched grids

Linden uses 10 cm cells and pine uses 5 cm cells. Both integrated and
stochastic runs use the same sparse coefficients, with one frozen mask
built from the same probes for the third run. Each entry lists median /
p95 GPU milliseconds followed by mean absolute sky error in pp.

| Tree and view | Integrated | First hit | Frozen random |
| --- | ---: | ---: | ---: |
| Linden, front | 0.35 / 1.15 · 2.51 | 0.56 / 1.27 · 2.79 | 0.59 / 0.81 · 4.85 |
| Linden, oblique light | 0.59 / 0.98 · 1.90 | 0.57 / 1.48 · 2.15 | 0.60 / 1.22 · 3.47 |
| Linden, below | 0.56 / 0.93 · 2.34 | 0.54 / 1.07 · 2.65 | 0.45 / 1.47 · 4.34 |
| Pine, front | 0.57 / 1.36 · 3.55 | 0.75 / 0.95 · 3.87 | 0.54 / 1.78 · 6.30 |
| Pine, oblique light | 0.97 / 1.41 · 3.04 | 0.96 / 1.60 · 3.35 | 0.87 / 2.44 · 6.52 |
| Pine, below | 0.92 / 1.57 · 2.97 | 0.91 / 2.94 · 3.31 | 0.83 / 1.58 · 6.27 |

The held-out below-crown view preserved the error ordering on both trees.
The binary mask was often fastest at equal spacing. Running a much finer
grid to spend its spare bytes changed the cost.

## Matched ceilings

These are the oblique light views with the same byte limits as the CPU
[budget test](experiments.md#common-memory-ceilings). The time columns
are GPU milliseconds. The last column is sky MAE in pp.

| Tree | Method | Cell width | Bytes | Median | p95 | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linden | Integrated | 9 cm | 411,696 | 0.68 | 1.14 | 1.85 |
| Linden | First hit | 9 cm | 411,696 | 0.65 | 1.18 | 2.09 |
| Linden | Frozen random | 5.55 cm | 410,708 | 0.80 | 1.07 | 2.69 |
| Pine | Integrated | 3.5 cm | 434,128 | 1.25 | 1.65 | 2.24 |
| Pine | First hit | 3.5 cm | 434,128 | 1.24 | 2.47 | 2.62 |
| Pine | Frozen random | 2.75 cm | 448,952 | 1.46 | 1.94 | 4.63 |

## Numerical checks

The CPU independently walks the saved f32 field in double precision.
The lab uses matching 23-bit draws on both devices. The CPU-only temporal
experiment uses a separate random stream. `--poles` adds three opaque
screen-space strips in front of, inside and behind the volume. Clip the
ray at the strip and send any residual transmission there. A strip test
reports agreement with a clipped CPU replay. It omits a geometry error
score because the original capture lacks the strips.

For each strip test the lab also renders a GPU control without strips.
It rejects any strip that misses all foliage, and checks that the middle
strip leaves some foliage visible while occluding the rest. All three
methods passed on both trees. In the integrated run, the front strip
removed all foliage in its area, the middle retained 66.8% on linden
and 64.7% on pine, and the rear left all foliage visible. Uncovered
pixels matched exactly. These controls are outside the timing samples.

There were 39 method captures and 21,676,032 ray comparisons, including
repeated views with and without strips. Depth presence agreed throughout.
The largest absolute channel difference was 0.00001293 in fractional
coverage. The highest per-capture p95 depth difference was 0.0123 mm.
The lab checks average total variation across channels, depth presence
and p95 depth error. These tolerances check implementation agreement
and have no bearing on whether a tree looks right.

**The tail matters.** A first hit can move across an empty interval
when a floating-point change moves the sampled interaction just beyond
a cell face. The shader measures positions around the grid centre, forms
pixel offsets before dividing by image dimensions and recomputes crossings
from integer cell planes. This reduced the largest error on the 384 × 384
linden precision case from 25 cm to 0.052 mm. Three comparisons in the
larger runs still exceeded 1 cm.

| Capture and zero-based ray index | CPU depth | GPU depth | CPU budget at cell exit |
| --- | ---: | ---: | ---: |
| Linden oblique and strips, 252349 | 47.99722 m | 48.31045 m | −0.00000144 |
| Pine fine mask grid, first-hit mode, 412770 | 51.64176 m | 51.74622 m | −0.00000032 |

The linden ray occurs twice. The signed budget is what would remain
after consuming the entire interval. A tiny negative value places the
CPU hit just inside the exiting face. Inspect `parity.worst_depth` in
`gpu.json` for coordinates and the sequence of cell budgets in the
unclipped stochastic case. Avoid moving the sampling threshold to make
a particular reference depth pass.

## Review

All three paths are runnable on the same render device. The best measured
sky accuracy belongs to integrated extinction at both selected memory
ceilings. A first hit gives a single surface and nearly the same median
dispatch time. A frozen mask can cost less at a fixed cell width, with
substantial bias in oblique views.

The screen-space strips check the clipping arithmetic only. They bypass
Bevy's depth texture. The next [Stage 4 tests](roadmap.md#4-side-by-side-bevy-evaluation)
need ordinary near meshes, real depth and material attachments, camera
reversals with [real draws in both LODs](experiments.md#4-zoom-reversal-control), SGGX lighting, overlapping crowns and end-to-end timing.
Compare integrated compositing with first-hit deferred shading at equal
total cost. Keep the frozen mask as a control.

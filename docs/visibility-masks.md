# Split camera shading and projected occupancy

> **A record of an experiment.** Its code was removed with the [original renderer](old-path.md). To
> run its commands, check out commit `05f78fc`.

**Dense list cameras automatically separate visibility from shading.**
The [tile-list renderer](scene-traversal.md) uses the existing overlap
test of eight viewport areas of clipped rectangles. Splitting also needs
at least 1,024 submitted entries, a full-target viewport and a visibility
texture that fits within 64 MiB. This applies to both `Auto` and explicit
`TileLists`. Lights, direct draws, ray queries and cuts keep their usual
paths. The camera and lights select traversal independently.

**Split views also use projected camera masks selectively.** More than
half the submitted mip entries must have at least 16 cells along every
axis. The mask build must scan at most 16 brick headers per viewport
pixel across the view. Count the actual resident mip once per submitted
instance, including blend partners. These heuristics avoid thin grids and
limit work on unusually fine fields. Grid costs are summed once per batch
and tested once per view.
If a mask buffer or dispatch exceeds device limits, the camera keeps
split shading without masks. Lights still use ordinary depth rendering.

Both optimizations use the selected resident fields, with no rebake or
asset-specific logic. The production policy requires no settings changes.
Use explicit overrides to reproduce the trials below.

## Controlled comparisons

| Trial | Additional arguments after `--method lists --scene-shadows --no-shadow-cache` |
| --- | --- |
| Single-pass lists | `--baseline-passes` |
| Split camera pass | `--split-visibility` |
| Camera occupancy | `--projected-masks camera` |
| Light occupancy | `--projected-masks shadows` |
| Both occupancies | `--projected-masks both` |
| All three switches | `--split-visibility --projected-masks both` |

The flags specify the full combination. For example, using only
`--projected-masks camera` keeps a single camera pass. Force lists to try a split or
a mask, and include `--scene-shadows` to force light masks. Remove
`--no-shadow-cache` to measure normal shadow reuse. Opaque depth clipping
remains independent. Compare `--method auto --baseline-passes` with
`--method auto` to isolate the production change.

In Bevy, insert the optional `VoxletPassExperiment` resource to pin
`split_visibility`, `camera_masks` and `shadow_masks`. Inserting its
default value disables all three for the baseline. Removing the resource
restores automatic selection. `VoxletSettings` still chooses traversal.

## Split camera pass

Ordinary lists already shade only the nearest accepted hit per pixel
when the tile pool fits. Splitting may reduce register pressure in the
traversal shader. It also introduces a render pass, a full viewport read
and reconstruction of the local ray. The timings below include all three.

The visibility pass writes reverse Z and motion directly to Bevy's
attachments. Its RG32Uint target holds the instance index plus one and
the record address. Zero in the first word means no hit. The live depth
test also chooses a winner on the per-instance tile-overflow path. The
resolve reconstructs the incident direction and seed, uses the same SGGX
and material code, and writes only the G-buffer, routing and normals.
Lights keep their existing depth-only pass.

The texture follows the full physical target, including offset viewports.
It is reused while the dimensions match and costs 8 bytes per pixel,
about 15.8 MiB at 1920×1080 or 63.3 MiB at 3840×2160. Automatic selection
skips partial viewports to avoid paying for the entire target. An explicit
split can exercise offsets, subject to the same 64 MiB limit.

## Projected occupancy

One compute workgroup per submitted instance and mip builds a 16×16
binary mask relative to its clipped projected rectangle. For each
nonempty 4³ brick, fold its 64 occupancy bits into three axis ranges
and project the enclosing box. Bound clip-space numerator and denominator
independently, pad by half a pixel and set every touched mask bit. A box
touching the eye plane makes the mask fully occupied. This can retain
empty rays, which the normal walker resolves.

The list checks the bit after the nearest-depth and rectangle tests,
before sampling or tracing. Each light projects the selected shadow mip
through its own matrix. Grouped directories, compact encodings, blended
levels, nonuniform scale and shear use the same code. Rebuilding costs
a scan of the brick grid, including empty headers. Small projected
instances and dense fields may recover little of that cost.

The eight words per submitted instance add 32 bytes to the view index.
`camera_mask_bytes` and `shadow_mask_bytes` are included in `index_bytes`.
`visibility_bytes` is separate. `pass_fallback_views` reports experiments
that exceed limits on a list view. The replays reject unexpected fallbacks.

## Verification and measurement

The headless regression compares raw attachments bit for bit with ordinary lists,
including the entire deferred word set, normals, motion, routing, camera
and shadow depth. It also checks that sparse empty regions reject rays.
The optional file arguments add a small overlapping scene to the synthetic
fixtures. Omit them to run without external assets.

```sh
cargo run --locked --all-features --example check -- \
  bakes/forest/linden-10cm.voxlets bakes/forest/pine.voxlets bakes/methods/branch.voxlets
```

The local Metal check matched ordinary lists for the linden, pine and branch
card together, in both original and compact layouts. The synthetic cases
exercise overflow, mirrored and sheared transforms, sparse directory lookup,
an offset viewport, eye-plane crossing, opaque clipping and the mesh handoff.
An earlier implementation reconstructed the position from the winning
ray distance during resolve. That changed small motion vectors by up to
5.96 × 10⁻⁸ in normalized coordinates. Direct motion output removed the
difference and halved the temporary storage. The dense regression also
checks that `Auto` splits at 1,024 placements, chooses masks according to
the grid dimensions, matches the complete single-pass attachments in both
cases and returns to direct draws at 1,023.

Preview the run order without launching the renderer or creating output.

```sh
sh tools/quality/traversal.sh plan bakes/passes passes
```

Build the release examples and run on AC power. Use separate
directories for profiling and uninstrumented timing. The script runs the
six cases in both orders with identical poses and checks power before and
after each run. `SCENES` can restrict the scenes to a space-separated list
of `open deep occluded side stack forest`. The deep and occluded cases use
4,096 placements. The grating controls vary overlap without foliage.

```sh
cargo build --release --locked --all-features --example grove --example forest
sh tools/quality/traversal.sh time bakes/passes/profile passes
sh tools/quality/traversal.sh plain bakes/passes/plain passes
```

The script uses separate processes and forces fresh shadows for these
controls. For a quick comparison of production defaults with normal shadow
reuse, run the same camera path with and without the baseline override.

```sh
set -- bakes/forest/linden-10cm.voxlets bakes/forest/pine.voxlets \
  --count 4096 --pixels 88 --spacing 0.22 --method auto --pairs 64
target/release/examples/grove "$@" --baseline-passes
target/release/examples/grove "$@"
```

Judge the change by paired whole-frame deltas, especially the median
and p95, with the same clipping and shadow settings. Profiled CSVs label
the final camera pass `camera_ms` (resolve only when split), the first
pass `visibility_ms` and the builds `camera_mask_ms`, `shadow0_mask_ms`
and `shadow1_mask_ms`. Only the first two lights have individual intervals.
Intervals can overlap on tile GPUs. The full-frame measurement includes
list construction, sorting, mask builds, visibility, resolve and copies.
Keep instrumentation out of the final timing comparison.

## GPU results

Release build on an Apple M1 Max using Metal on AC power. Native Bevy
at 1920×1080 with TAA, two 1024² cascades and current opaque clipping.
Numbers are **whole-frame GPU milliseconds, median / p95**. Each trial
has 48 warmup frames. Whole-frame queries include index construction,
shadows, extra passes and attachment traffic. CPU preparation, compilation
and readback waits are excluded. These results apply to the native
single-sample renderer. Procgena uses a separate forward renderer.

### Isolating the passes

The primary comparison forces lists for camera and lights. It keeps the
normal shadow cache. Each row pools two 96-frame runs per variant with
opposite ordering. Each scene runs in a single process. The driver resets
frame number and TAA history, replays the same poses and verifies residency,
uploads, instance counts and selected levels. It captures a separate
untimed image after each first-round trial.

| Scene | Single pass | Split | Camera mask | Light mask | Both masks | Split + both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open, 64 | 4.57 / 5.56 | 4.37 / 5.29 | 4.48 / 5.41 | 4.64 / 5.46 | 4.51 / 5.39 | 4.42 / 5.18 |
| Dense, 4,096 | 68.42 / 77.32 | 63.77 / 71.25 | 66.33 / 74.90 | 71.35 / 79.30 | 66.11 / 75.05 | 66.44 / 74.11 |
| Dense + barriers | 45.40 / 52.78 | 42.52 / 49.84 | 44.73 / 51.67 | 45.12 / 51.86 | 43.88 / 49.28 | 41.33 / 47.18 |
| Side panels | 2.54 / 3.05 | 2.53 / 4.88 | 2.58 / 3.34 | 2.56 / 3.24 | 2.52 / 2.95 | 2.50 / 4.39 |
| Stacked panels | 2.33 / 2.84 | 2.38 / 3.30 | 2.34 / 2.83 | 2.35 / 3.57 | 2.42 / 4.63 | 2.46 / 3.40 |
| Forest trail | 33.24 / 38.53 | 32.81 / 35.81 | 32.92 / 37.77 | 33.23 / 35.94 | 33.78 / 36.73 | 33.30 / 36.60 |

The dense scenes have about 15 layers of projected bounds. Split shading
saved 5.67 and 4.33 ms on the median matched pose in the two dense rounds,
and 3.25 and 2.63 ms with barriers. The trail has 155 placements, terrain
and near mesh transitions. Its median moved by 0.43 ms. The static panel
cases reused both shadow views in the measured frames, so their light mask
columns measure cache reuse. All four smaller scenes stay on direct draws
under `Auto`. A separate 2,400-frame profiling suite forced fresh lights
and checked each requested pass and its allocated bytes.

### Automatic traversal and separate pass controls

The following runs let `Auto` choose traversal and use the normal shadow
cache. Each variant has two 80-frame runs with reversed order. Every case
uses 4,096 placements at 88 nominal pixels with 0.22 spacing. The mixed
stand and branch cards use lists for the camera and one light. Only the
camera uses lists for lindens, so the last two columns repeat the same work.

| Scene | Single pass | Split | Split + camera mask | Split + all list masks |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 69.82 / 82.40 | 59.93 / 69.33 | 57.27 / 64.01 | 58.12 / 67.55 |
| Mixed + barriers | 46.21 / 55.23 | 44.08 / 51.25 | 42.27 / 48.59 | 41.65 / 48.37 |
| Lindens | 39.43 / 44.83 | 36.91 / 42.63 | 35.56 / 41.87 | 35.30 / 42.25 |
| Branch cards | 37.41 / 42.35 | 35.50 / 39.77 | 30.64 / 34.93 | 30.06 / 34.53 |

Compare within each suite. The mixed baseline medians were 74.94 and
64.67 ms in opposite orders. Split shading beat both matched baselines,
but the size of the win varied. All 52 endpoint captures across these two
suites were byte-identical to the corresponding baseline for that scene.

### Mask cost with split shading active

To reduce sensitivity to slow changes in GPU throughput, alternate the
camera mask in four-frame blocks, first off/on/on/off and then its
complement at the same poses. Reverse replay order in the second round.
Each replay uses 32 warmup frames, followed by 80 timed frames. Each
16-pose block gives both methods equal time first. A win means the
median difference over those matched poses favored the mask.

| 4,096 placements | Split | Split + camera mask | Median paired change | Blocks won |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 65.83 / 74.54 | 64.72 / 71.44 | −1.71 ms | 9/10 |
| Mixed + barriers | 43.70 / 51.92 | 43.69 / 52.24 | −0.15 ms | 6/10 |
| Lindens | 36.43 / 42.01 | 35.53 / 40.28 | −0.87 ms | 10/10 |
| Pines | 90.54 / 104.58 | 89.06 / 101.95 | −1.99 ms | 8/10 |
| Branch cards | 34.08 / 38.83 | 31.29 / 36.79 | −2.35 ms | 10/10 |
| Dense panels | 9.83 / 11.50 | 10.22 / 11.77 | +0.41 ms | 0/10 |

The paired change takes the median after subtracting times at each pose.
It can differ from the difference between the two pooled medians.
With barriers the extra mask was effectively neutral. For the dense
64×64×8 gratings, a short walk and broad projected coverage left little
work to skip. The automatic policy keeps these on split shading alone.
At 4,096 entries the camera mask costs 128 KiB in addition to the 15.8 MiB
visibility texture. Median CPU index preparation increased by 24–36 µs
when enabling masks in these runs.

Two further continuous comparisons used automatic traversal for 80 frames
per round. With 2,048 larger 128-pixel trees, the single pass took
80.84 / 92.16 ms, split took 72.36 / 85.21 and split plus camera masks
took 67.65 / 79.48. For the dense panels those were 11.35 / 13.47,
10.28 / 11.90 and 10.49 / 12.13.

These results support splitting dense camera views and adding a camera
mask for sufficiently deep grids. The 16-cell heuristic separates the
measured thin and volumetric cases. The header budget allows the heaviest
measured scan (about 11.3 headers per screen pixel in the pine stand)
with headroom. Both thresholds need validation on other GPUs. Light masks
regressed the dense list median by 4.3% alone and their incremental
benefit with split shading varied by scene. Keep them opt-in.

### Production replay

The last comparison keeps automatic traversal and caching in both cases.
The baseline disables the two camera optimizations. The production case
uses the plugin defaults with no experiment resource. Each variant ran
twice with 48 warmup frames and 64 measured frames per run. The counters
confirmed the expected passes on each frame.

| Scene | Chosen passes | Baseline | Production | Median change | p95 change |
| --- | --- | ---: | ---: | ---: | ---: |
| Mixed | Split + camera mask | 69.10 / 77.72 | 59.96 / 65.79 | -13.2% | -15.4% |
| Mixed + barriers | Split + camera mask | 45.34 / 53.11 | 42.98 / 50.05 | -5.2% | -5.8% |
| Branch cards | Split + camera mask | 36.88 / 40.42 | 30.00 / 33.11 | -18.6% | -18.1% |
| Dense panels | Split | 10.78 / 12.00 | 9.86 / 10.91 | -8.5% | -9.1% |
| Open stand | Direct draws | 3.63 / 3.89 | 3.72 / 4.10 | +2.4% | +5.4% |

The open stand uses the same direct draws in both runs. Its variation
illustrates timing noise. All endpoint captures matched their respective
baselines. Compare these totals to each other within a row. The controlled
list study above forces a different light traversal policy.

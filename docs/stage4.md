# Stage 4 · Foliage in a moving Bevy scene

**Advance sampled first hits and continuous integration to the production
decision.** Keep the same measured extinction field for both. First hits
are the leading camera choice when other objects need a surface. Continuous
integration preserved gaps better and flickered less. A separate light
algorithm remains worth testing. The frozen binary mask lost too much
coverage accuracy to justify its memory savings.

On cards, the choice of **what to bake** mattered more than the choice of
camera algorithm. Axis-dependent extinction restored most of the missing
coverage on a face-on maple card. It made both tree crowns worse from
some other directions. Preserve the underlying observations until we
know which cells need a directional fit.

Stage 4 review, 20 December 2026. Baseline `9837239` plus the
[Bevy lab](../tools/stage4/README.md) in this revision. The measurements
cover this device and these specimens. Stage 5 is still open.

## Options

| Option | Assessment | Adapting it to cards |
| --- | --- | --- |
| Stochastic opaque first hit | **Lead for a deferred camera.** Full depth, lighting ID, velocity and G-buffer integration. A single frame has speckle. History and sample placement matter. | Accept alpha before counting a hit. Sample optical depth from measured rates and shade from accepted attributes. Keep the near mesh alpha-tested. Never let a transparent texel take depth. |
| Continuous integration | **Keep.** Best single-frame gap reconstruction here. It clips correctly against opaque depth. Its composite has several potential depths per pixel and currently inherits background motion. | Integrate directional rates on thin sheets. Use only accepted colour and shading moments. Test a separate history with its own motion estimate at overlaps. |
| Sampled camera with continuous self-shadow | **Promising variant.** Both tree tests improved under backlight at extra cost. External surfaces still use the ordinary binary shadow map. | The light needs the same hole test at bake time. Evaluate extinction along the light ray using its own direction. Avoid counting both planes of a crossed pair as two fully opaque leaves. |
| Frozen random occupancy | **Drop for general camera and shadow use.** Stable in object space and compact, but persistently fills gaps, even after spending the saved bytes on finer cells. | Correct input acceptance still leaves only one bit per cell for all directions. A subcell alpha mask or directional coverage would be a different candidate. |
| Fixed 50% occupancy | **Rejected in Stage 3.** It erased the pine at 10 cm. | The same cutoff would erase many legitimate low-coverage texels. The material’s cutoff belongs on individual rays before aggregation. |

## What we compared

The lab replayed the full-detail RAMI linden (262,650 foliage triangles)
and Scots pine (125,349,840 instanced triangles). It retained the original
affine shoot transforms. The reference is ordinary indexed rasterization
with a custom material in the same scene. It includes all leaves or needles.
It excludes trunks and branches made of wood. The pole test adds ordinary
Bevy meshes. Branch motion is a controlled height-dependent bend. Independent
leaf flutter, differently moving overlapping trees and streaming remain open.

The 192 × 192 perspective camera used 36° vertical FOV, MSAA off and one
256 × 256 directional cascade. The views were front, below (67°, −28°)
and oblique (40°, 35°). The GPU comparison uses a single raster sample per
pixel for current visibility. Consult the [CPU comparisons](experiments.md)
for supersampled coverage. Raw coverage, linear HDR after optional Bevy TAA,
prepass data and the actual shadow map were captured separately from timing.

The run produced **8,839 captures and 2,020 timed frames** on an Apple M1 Max
using Metal, Bevy 0.20.1 and wgpu 30. A repeat check of 332 still frames
matched byte for byte. The final checkout reproduced all 974 frames of
the full linden sequence byte for byte, including the velocity channels.
The [lab instructions](../tools/stage4/README.md)
describe the assets, commands, controls, raw buffers and local gallery.
The public results below contain measurements only.

## Where the gaps went

Divide each camera image into 16 × 16 patches of 12 × 12 pixels. Average
the absolute difference in sky fraction over patches containing reference
foliage. Average the three views equally. Negative signed error means the
candidate closes gaps. The worst patch searches the entire frame. Depth
differences use pixels where both reconstructions have at least 50% coverage.
The integral reports a conditional mean depth for analysis.

| Specimen and grid | Path | Signed sky, pp | Absolute sky, pp | Worst patch, pp | Silhouette disagreement | Depth error p50 / p95, m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linden 10 cm | Continuous | −1.64 | 3.34 | −12.19 | 3.59% | 0.37 / 1.43 |
| | First hit | −2.13 | 4.23 | −13.89 | 4.63% | 0.31 / 2.16 |
| | Frozen | −7.77 | 8.28 | −26.39 | 4.57% | 0.35 / 2.19 |
| Pine 5 cm | Continuous | −1.99 | 2.58 | −10.37 | 6.73% | 0.19 / 0.81 |
| | First hit | −2.16 | 3.47 | −12.50 | 9.32% | 0.07 / 1.26 |
| | Frozen | −8.51 | 9.54 | −35.42 | 9.76% | 0.09 / 1.26 |

Silhouette disagreement thresholds both images at 50% across all pixels.
Depth entries average the per-view quantiles. A lower median error on pine
coincides with a larger tail for first hits. The [per-view results](stage4/views.csv)
include whole-frame errors, light gaps and patch coordinates.

### Matching cost

The memory comparison gives all three methods the same allocation ceiling.
The frozen mask spends 97.2% of that allowance on linden and 99.5% on pine.
The time comparison independently searches the five measured levels for
the triplet with the smallest ratio of maximum to minimum median GPU time.
Quality plays no part in selecting a triplet. The medians differ by up to
5.3%. These are discrete matches, and their timing distributions overlap.

| Constraint | Tree | Continuous | First hit | Frozen |
| --- | --- | ---: | ---: | ---: |
| 730,696 bytes | Linden | 3.34 pp | 4.23 pp | 7.22 pp |
| 383,396 bytes | Pine | 2.58 pp | 3.47 pp | 9.55 pp |
| Comparable medians | Linden | 3.50 pp at 1.76 ms | 3.56 pp at 1.85 ms | 6.99 pp at 1.77 ms |
| Comparable medians | Pine | 2.72 pp at 2.32 ms | 3.38 pp at 2.31 ms | 8.54 pp at 2.20 ms |

On linden the two surviving paths nearly tie at comparable time. The
sampled grid there consumes 2.48 MB versus 0.19 MB for the integral.
On pine all three time matches used 2.5 cm. See the [budget selections](stage4/budgets.csv)
for resolution, actual bytes, tail timings and error coordinates.

## Why the camera choice is still open

All paths use the same packed 4³ blocks. Each block has a 64-bit mask and
32-bit offset. An occupied cell uses 4 bytes of linear colour and 12 bytes
for a half-precision Cholesky factor. The scalar field adds 4 bytes of
extinction. The directional variant spends 8 bytes on three half rates
including padding. A frozen cell carries only the 16 shading bytes.
This is a measurement layout. A production format could spend far less.

The two opaque paths write the deferred material, pass ID 1, world normal,
velocity and reverse depth after the Core3d prepass and before the lighting
ID copy. They refresh Bevy’s sampled depth. For tagged hits the observed
pass IDs and material flags matched, and distance agreed with the FP16
diagnostic within 0.1%. Front, middle and rear poles competed with the
canopy. All paths preserved the front pole. The continuous path clips
each ray to the opaque surface and blends premultiplied radiance before TAA.

An independent CPU projection of the bend and previous camera gave a worst
p95 velocity error below 0.008 px in the diagnostic channel. The opaque
prepass also had those velocities. For continuous foliage Bevy read the
underlying surface or sky instead. The p95 discrepancy was **4.33 px on
linden and 3.98 px on pine**. This matters when designing history rejection.

### Motion and transition

We zoomed out, orbited six degrees, reversed, bent the crown and stopped.
Each paired replay resets history and uses the same jitter phase and random
streams. Flicker is the mean absolute linear luminance difference after
bilinear reprojection with the velocity Bevy actually read. Brightness
error is the mean absolute difference of patch luminance against moving
geometry over the first 25 frames. Both columns use 0.001 linear luminance
as one unit. Low flicker alone can reward excessive smoothing.

| Tree | Path | Flicker | Moving brightness error | Frames to settle |
| --- | --- | ---: | ---: | ---: |
| Linden | Continuous | 3.14 | 2.47 | 14 |
| | First hit | 3.43 | 1.64 | 26 |
| | Frozen | 4.05 | 2.07 | ≥64 |
| Pine | Continuous | 4.82 | 3.81 | 27 |
| | First hit | 6.63 | 1.65 | 31 |
| | Frozen | 8.90 | 4.15 | 61 |

“Settle” means the summed absolute difference from a stationary replay
falls below 5% of that replay’s luminance and stays there through the
64-frame observation window. This is a history sensitivity measure. It
does not establish a perceptual limit. Even full geometry exceeded the
threshold at frame 64 on both trees.

At a half fade every recorded coverage and depth pair came from exactly
one of the two sources. The largest extra frame-to-frame brightness jump
relative to geometry fell from 1.44 to 0.43 on pine for continuous rendering
with complementary dither versus hysteresis. First hits on pine went from
0.20 to 0.29. Keep hysteresis for that comparison. The [motion records](stage4/motion.csv)
include raw jumps, errors at reversal, stationary flicker and residuals.

### Meshlet handoff

The M1 Max adapter lacks `TEXTURE_INT64_ATOMIC` required by this Bevy
meshlet plugin. **Live meshlet interoperability remains unverified.**
The installed 0.20.1 source schedules `meshlet_deferred_gbuffer_prepass`
inside `Core3dSystems::Prepass`. The lab runs after that set. The meshlet
`resolve_depth` shader takes the winning depth from the visibility texture
before material shading. Discarding material later cannot recover a
previously hidden surface.

In a controlled failure test the near mesh kept writing depth during
the far half of the fade. This filled an extra 1.13 percentage points of
the linden frame and 2.10 points of pine. Use ordinary alpha-tested near
draws for cards. On a compatible GPU, verify an actual meshlet can yield
visibility early enough before relying on a meshlet fade. Keep this
separate from the voxel representation. See [handoff and pole checks](stage4/checks.csv).

## Lighting and shadows

To compare radiance fairly, the controlled run gives every path the same
two-sided response with 0.16 ambient, diffuse front lighting and 0.4 back
transmission. Opaque results use the deferred unlit colour route for this
control. Separate PBR captures and the opaque performance runs exercise
native Bevy deferred lighting. The integral shades locally. Its current
shadow lookup uses one representative depth. Native PBR and that custom
response should not be compared as identical materials.

The fit uses geometric normals for projected-area weighting and separate
shading moments for accepted hits. It is a regularized second-moment
approximation to SGGX. Sampling applies the Cholesky factor to a cosine
draw around the transformed eye direction. Changing only its seed changed
radiance while preserving depth and coverage exactly.

Across five sun azimuths from 0° to 180° at 32° elevation, mean absolute
patch luminance error with shadows disabled changed as follows.

| Tree | Fixed → SGGX, continuous | Fixed → SGGX, sampled | Four normals per integrated interval |
| --- | ---: | ---: | ---: |
| Linden | 0.02445 → 0.00578 | 0.02532 → 0.00709 | 0.00571 |
| Pine | 0.01842 → 0.00371 | 0.01929 → 0.00551 | 0.00361 |

The first sample earned most of the improvement. The [light sweep](stage4/lighting.csv)
also separates reflection, transmission and self-shadowing.

Continuous and sampled cameras normally cast the same sampled binary
shadow, with a separate random stream from the camera. Light-view gap
errors were 2.37 pp on linden and 2.10 pp on pine versus 5.75 and 6.09 pp
for frozen occupancy. The hybrid adds a continuous light ray for foliage
self-shadowing, retaining the binary map for other receivers. For sampled
camera hits this reduced backlit patch error from 0.00384 to 0.00327 on
linden and 0.00345 to 0.00300 on pine. In matched shader controls the
median rose from 1.45 to 1.71 ms and 1.81 to 2.36 ms respectively. This
supports further evaluation of [continuous self-shadow](stage4/hybrid.csv).
It leaves the benefit of replacing the entire shadow map unresolved.

## The card result changes the bake

The near renderer and baker use matching two-sided UV lookup, nearest
sampling at explicit authored mips 0, 3 and 6 and a 0.5 alpha cutoff.
They reject a transparent texel before updating depth. An actual second
maple leaf remained visible through a hole from each side in both ray
queries. Replacing all rejected RGB with magenta left both packed fields
byte-identical. Rounded vertex normals and tangent-space normal maps
changed lighting while leaving coverage, gaps and depth intact. No
uncovered pixels leaked colour in the stills. Bilinear, trilinear and
anisotropic filtering still need coverage-preserving validation.

Scalar fitting averages probabilities from three axes, including directions
parallel to a flat card. Even an opaque region can look one-third covered.
The follow-up fits three measured rates and evaluates `length(k * d)`.
It uses the same rays, textures and geometry. The frozen control is unchanged.

| Procgena specimen, mip 0 | Reference frame coverage | Scalar integral → directional | Scalar first hit → directional | Frozen |
| --- | ---: | ---: | ---: | ---: |
| Single maple card | 22.77% | 7.60 → 22.03% | 7.81 → 22.15% | 8.62% |
| Crossed maple pair | 22.77% | 8.91 → 22.60% | 9.14 → 22.71% | 10.16% |
| Fir branch, two crossed pairs | 14.19% | 9.67 → 13.97% | 9.75 → 14.05% | 10.37% |

Front-view patch errors for the single card dropped from 37.01 to 3.28 pp
for continuous and 36.50 to 3.70 pp for sampled. Light gap error fell from
21.39 to 1.98 pp. At 82° grazing the camera errors still reached 9.10 and
9.49 pp. Crossed-card grazing errors dropped from 31.32 to 2.92 pp and
30.67 to 3.54 pp. At mip 6 the single card’s masked reference covered 24.09%
and scalar integration covered 8.14%. The directional follow-up used mip 0.

For single-card sampled fades the maximum excess jump fell from 0.00795
to 0.00215. With the volume alone, reprojected flicker rose from 0.00588
to 0.00965 as more of the leaf became visible. Near-to-far colour and
sampling stability still need work.

A universal three-axis fit also has a cost. The linden’s front continuous
error fell from 3.52 to 2.15 pp, but its oblique error rose from 3.18 to
4.35 pp. Pine’s oblique error rose from 2.78 to 3.62 pp. Prefer retaining
directional observations for sheets and testing a local choice of fit
before fixing a format.

## What it costs

The lab uses timestamps on custom passes and ordered dependencies on the
render targets around Bevy work. Total time spans the Core3d prepass
through postprocessing. It includes diagnostic attachments, markers and
depth copies. Pass intervals can overlap on Metal. Readback, presentation
and main-world extraction are outside this GPU interval. Separate wall
times include an app update and synchronous GPU wait in a development
build. Treat these as small-viewport comparisons. They cannot predict
1080p production frame rates.

| Stand | Geometry | Continuous | First hit | Frozen |
| --- | ---: | ---: | ---: | ---: |
| Linden ×1 | 1.36 / 2.25 | 1.97 / 3.94 | 1.42 / 2.52 | 1.36 / 3.56 |
| Linden ×4 | 2.33 / 2.60 | 2.88 / 3.66 | 2.36 / 4.17 | 2.03 / 3.89 |
| Linden ×9 | 3.13 / 5.56 | 2.67 / 4.61 | 2.10 / 3.24 | 2.02 / 3.21 |
| Pine ×1 | 37.27 / 38.15 | 2.08 / 3.11 | 1.96 / 2.92 | 1.79 / 3.79 |
| Pine ×4 | 144.80 / 146.11 | 2.79 / 3.42 | 2.33 / 3.00 | 1.98 / 3.62 |
| Pine ×9 | 323.61 / 328.06 | 3.08 / 5.37 | 2.75 / 5.29 | 2.54 / 5.08 |

Entries are GPU median / p95 in milliseconds with TAA. The main sweep
uses 31 samples after warmup, except the four- and nine-pine triangle
controls use five each. The latter tail estimates are especially weak.
Follow-up controls use 21 samples. One linden gave no compelling reason
to switch at this distance. Dense pine is where the draw cost dominates.
The enormous pine reference uses full procedural triangle detail without
meshlet culling.

Tree copies share the raster buffers. For the voxel experiment their
translated, grid-aligned fields are merged into a single stand before
upload. Extinction adds and shading moments are rate-weighted. This
prevents order-dependent overlap but costs 5.84 MB for nine lindens and
2.98 MB for nine pines in the scalar field. Every byte count includes
rounded grid extents, block headers and payload padding. It excludes
common view targets, allocator overhead and other candidates held for
instant switching. A production stand should test shared per-tree data.

The 10 cm linden and 5 cm pine probe bakes took 0.605 and 0.677 s.
Fitting and packing both paths took another 0.017 and 0.013 s. Single
allocation, upload and wait measurements for the scalar fields were
1.51 and 0.43 ms. The [timing records](stage4/timings.csv) contain
per-pass p50/p95, wall time, bytes, bake, fit and upload costs. Lighting
codes 1, 2 and 3 denote matched binary shadows, native opaque PBR and
matched continuous self-shadow respectively.

## Stage 5 decision to make

Choose thresholds for gap error, motion trails and GPU cost at a target
screen size. Compare the two finalists there using a moving stand with
independent instances. The camera decision could change if a separate
history solves the integral’s missing motion, or if better sample
placement reduces first-hit noise. Keep real card fixtures in that test
and verify live meshlet depth handoff on a supported GPU before depending
on it. The atlas format, compression, residency and production API are
still open.

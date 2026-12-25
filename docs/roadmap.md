# LODlets roadmap

**Goal.** Preserve gaps, silhouette, lighting and shadows as detail
becomes subpixel. Draw original meshes nearby, individual Voxlets at
intermediate distances and [projection-painted Surface Nets](proxy-meshes.md)
at long range. The far mesh bakes directly from coarsest resident fields.
It needs no intermediate 3D aggregate. Applications own group boundaries.

[Combined models](models.md) join all three. One tagged model bakes into
meshlets and voxlets, and groups of models get a far mesh. They replaced the
[original voxel renderer](old-path.md) on 24 December 2026.

**Next up** · Make [dense crowds faster](https://github.com/phayes/lodlets/issues/24).
Repeat the checks and timings on Vulkan and Direct3D 12. Then go through the
[release checklist](early-alpha.md).

The stages below are the history of the voxel renderer. They mention code and
settings that no longer exist.

| Stage | Status | Review and evidence |
| --- | --- | --- |
| [0. Reference scenes and bake](#0-reference-scenes-and-bake) | Reviewed | [Calibration](reference.md) · [Trees](test-assets.md) · [Bake](experiments.md#0-shared-observations) |
| [1. Continuous volume integration](#1-continuous-volume-integration) | CPU review | [Continuous integration](experiments.md#1-continuous-integration) |
| [2. Stochastic first hits](#2-stochastic-first-hits) | CPU review | [First hits and motion](experiments.md#2-stochastic-first-hits) |
| [3. Fixed binary occupancy](#3-fixed-binary-occupancy) | CPU review | [Masks and storage](experiments.md#3-fixed-binary-occupancy) |
| [4. Side-by-side Bevy evaluation](#4-side-by-side-bevy-evaluation) | Reviewed on Metal | [Lit comparison](stage4.md) · [GPU probe](gpu.md) · [Zoom reversal](experiments.md#4-zoom-reversal-control) |
| [5. Production decision](#5-production-decision) | Implementing | [Decisions](stage5.md) · [First results](old-path.md#recorded-results) · [Visual quality](visual-quality.md) |

After each experiment, pause for review. Use the [review template](#review-template)
to record the result, link it in the table, and update **Next up**. An
experiment is complete when its strengths and failure cases are documented.
Keep measured results and link an archived revision for retired code.

See the [research notes](ideas.md) for derivations, Nanite sources and
implementation references. The [two-voxel example](coverage.html) illustrates
the difference between sampling noise and missing visibility information.

## Foliage inputs

Start with individually modelled leaves and needles. **Every design must
also accommodate [alpha-masked foliage cards](#foliage-card-validation).**
A single card can contain a whole branch,
and one leaf can use a crossed pair of cards, as in Procgena. Avoid
assuming that a triangle or a mesh corresponds to one leaf.

Treat a ray–triangle intersection as a possible hit. Let the source material
decide whether it counts, with the same rules in the reference renderer
and the baker. Opaque foliage accepts the hit. A card uses its UVs, texture
filtering, sidedness and alpha cutoff. When the mask rejects a hit, continue
the ray. A leaf behind the hole may still block the sky.

Only accepted samples contribute depth, colour and normals. Estimate coverage
as a fraction of all rays, including misses. Keep geometric normals separate
from shading normals, which can vary across a card or be shared by crossed
cards. All three experiments can then consume the same observations without
requiring the runtime voxels to store card textures or UVs.

## 0. Reference scenes and bake

**Question.** Can we tell when a change improves the canopy?

- [x] Check an empty scene, a uniform slab, a slanted leaf and two
  half-covered layers. Aligned, independently overlapping and complementary
  layers should reveal 50%, 25% and 0% sky respectively in the geometry
  reference. Each layer covers half the pixel in all three cases.
- [x] Collect [a broadleaf tree and a conifer](test-assets.md) with individual
  leaves and needles. Record provenance, licensing caveats, hashes, units and
  material assignments. Keep wood separate so a trunk cannot hide missing
  foliage. Keep source assets in `assets/local/` and bake output in `bakes/`.
- [x] Capture [supersampled geometry](reference.md) at fixed view scales
  and light directions. Include a camera orbit, an orthographic zoom and a
  rotating test branch. Hold back an off-axis view from below the crown and
  a zoom reversal for evaluation.
- [x] Bake small, uncompressed voxel levels from the original geometry.
  Run the empty grid and slab through the same traversal. Save hit counts,
  ray lengths and directions, first-hit depths, materials and normals.
  Preserve shared ray identities across cells for a sample of difficult
  patches. Derive all three baselines from these observations.
- [x] Make a repeatable comparison that shows the reference, candidate and
  error image together. Record the scene, camera, seed, grid, renderer
  revision, device and settings with each run.

The [calibration results](reference.md#tree-checks) show why we need both
patch averages and pixel errors. Raising the pine reference from 400 to
1,600 rays per pixel changed the sky average by 0.0023 percentage points
but changed individual pixels by up to 5.56 points. Check convergence again
on close comparisons.

**Review.** Reproduce the analytic cases and check that increasing reference
samples changes the answer less than the differences we want to detect.
Record the intended hardware, resolution, frame-time and memory budgets
before ranking results. Where budgets are unknown, report curves.

## 1. Continuous volume integration

**Question.** How accurately can a smooth extinction field reproduce canopy
visibility when we remove first-hit sampling noise?

- [x] Fit scalar extinction from the measured ray lengths and hit rates.
  Integrate transmittance front to back using the actual distance travelled
  inside each voxel. Clip at the nearest opaque surface.
- [x] Start with flat colours. Save sky fraction, layer contributions and
  the distribution of first-hit depth along each ray. Verify that splitting
  a constant segment preserves transmittance.
- [x] Compare several voxel sizes and a half-cell shift of the bake origin.
  Save the largest errors against the original tree, including aligned gaps,
  grazing views and dense clumps.

**Review.** Identify which gaps close or widen and whether the effect varies
with angle. Record traversal cost and any extra work for overlapping crowns.
Keep this pass as the expectation for experiment 2. Full-detail geometry
remains the accuracy reference for all three experiments.

## 2. Stochastic first hits

**Question.** Can we retain that expected appearance while giving Bevy one
opaque depth and material per sample?

- [x] Reuse experiment 1’s extinction field, ray intervals and flat colours.
  Draw one optical-depth budget per ray. Return the first hit at its
  sampled depth, or leave the background untouched on a miss.
- [x] Compare many independent samples with experiment 1 for hit frequency,
  depth and mean linear colour. Inspect single frames separately.
- [x] Compare a stable object-space hash with temporally varying samples.
  Run still, moving and disoccluded views with temporal accumulation off,
  then on. Keep the normal fixed during this test.

**Review.** Separate error against geometry from variation around the
integrated result. If the sample mean disagrees with experiment 1 beyond
sampling uncertainty, investigate the estimator. If both miss the same
gaps, revisit the voxel data. Record the cost of history and the worst
visible flicker or ghosting.

## 3. Fixed binary occupancy

**Question.** Can persistent occupied cells give stable, convincing foliage
at lower cost?

- [x] Build one mask with a fixed threshold and another with a reproducible
  per-cell threshold. Freeze each mask at bake time. Keep material and
  normal choices matched to the earlier experiments.
- [x] Traverse to the nearest occupied cell. Compare depth, coverage and
  shadow silhouettes against geometry. Repeat across grid offsets, LOD
  changes and bake seeds to distinguish persistent errors from unlucky masks.
- [x] Test a packed 4³ mask with attributes stored only for occupied cells.
  Spend the measured memory savings on finer resolution and repeat the
  comparison under a common byte ceiling. Report actual bytes and slack.

**Review.** Inspect permanent holes, thickened silhouettes and popping between
levels. Record whether stability survives motion and whether finer masks
recover enough detail to justify the storage and traversal cost.

## 4. Side-by-side Bevy evaluation

**Question.** Which tradeoffs survive a moving camera, dynamic lighting and
a forest of overlapping trees?

The [lit review](stage4.md) follows the [headless probe](gpu.md) and
[recorded-image zoom](experiments.md#4-zoom-reversal-control). The
[replay lab](../tools/stage4/README.md) includes all three candidates,
full-detail geometry, two switches, multiple budgets and card fixtures.

- [x] Compare equal grids, equal byte ceilings and nearby GPU times.
- [x] Test ordinary near geometry yielding depth during a complementary fade.
- [x] Audit the meshlet schedule, query the adapter and reproduce the
  failure when the near path keeps depth.
- [ ] Verify the real meshlet handoff on hardware with `TEXTURE_INT64_ATOMIC`.
  This M1 Max lacks it. The ordinary mesh path runs independently.

| Test | What to record |
| --- | --- |
| Canopy gaps and depth | Signed and absolute sky-fraction error per patch in percentage points, silhouette disagreement and depth quantiles for hits. Show the worst patches as well as the mean. |
| Directional lighting | Sweep the sun through backlight. Compare linear radiance with fixed normals, then with SGGX. Vary the normal sampler independently of visibility. |
| Motion and LOD | Track flicker after reprojection, ghost duration and the largest brightness jump during a slow zoom, camera reversal and branch motion. |
| Scene interaction | Put a pole in front of, inside and behind the crown. Overlap trees. Check depth, motion vectors and shadows from the light’s viewpoint. |
| Cost at scale | One tree, a grove and dense overlapping crowns. Record median and p95 GPU time by pass, total frame time, resident bytes including padding, bake time and upload cost. |

Include the work each path actually needs. For continuous rendering, count
lighting and compositing. For opaque hits, check the G-buffer, lighting pass
ID and depth snapshot. Count temporal reconstruction and shadow work for
every path that uses them. Verify the [Bevy integration assumptions](ideas.md#bevy-and-nibe)
against the selected engine revision.

### Follow-ups driven by the results

| Observed failure | Next controlled comparison |
| --- | --- |
| Coverage changes incorrectly with angle | Scalar extinction versus measured directional rates or SGGX projected area. |
| Rays through the same voxel lose distinct gaps | A small internal occupancy grid versus finer cells at equal bytes. |
| Coverage matches but backlighting changes | Visible-normal sampling versus integrated shading. Isolate self-shadowing and leaf transmission. |
| A method works for the camera but fails in shadow maps | Choose the light’s voxel level independently and compare integrated transmission with binary shadow casting. |
| Memory or traversal dominates | Compare masked bricks, a filtered atlas including borders and a dense coarse level. Measure the actual occupancy of both species. |

Change one variable per follow-up. When a shared input changes, rerun the
affected baselines and keep the previous results for comparison.

**Review.** Put the three methods side by side for each species, view and
budget. Highlight the cases where the ranking changes. Agree on any
remaining test that could change the decision before selecting a design.

### Foliage card validation

The [card test](stage4.md#the-card-result-changes-the-bake) covers a single
card, a crossed pair and a textured branch. The near view and reference use the
original alpha-masked mesh. This path stays independent of
[meshlet material restrictions](ideas.md#one-opaque-result-per-pixel).

- [x] Put a second leaf behind a transparent hole. Verify camera and shadow
  rays reach it from either side. Check that transparent texels contribute
  no colour and that authored vertex normals and normal maps affect shading
  without filling holes.
- [x] Compare the voxel result with the masked reference at grazing angles,
  across texture mip levels and through the near-to-far transition. Record
  changes in sky fraction, depth, shadow gaps and backlighting. Check for
  colour fringes and flicker as the camera moves.

## 5. Production decision

- [x] All three experiment reviews are linked above, including reproducible
  failures and unresolved questions.
- [x] All candidates have comparable held-out captures and cost measurements.
  Separate measured results from projections and mark missing data explicitly.
- [x] Explain how the candidate accepts masked foliage through the same
  bake inputs. Flag assumptions that every triangle is opaque or that the
  near renderer requires meshlets. Resolve these before fixing the format.
- [x] Lay out the [production choices and recommendations](stage5.md),
  including tradeoffs and tests that could change the decision.
- [x] Agree on the target renderer, reference scene, quality limits,
  frame-time allocation and memory budget.
- [x] Check independent hits against analytic transmittance for 1, 2, 4
  and 9 layers, including mirrored and scaled placements.
- [x] Compare CPU and WESL GPU bakes on both RAMI specimens and a masked card.
- [x] [Optimize the WESL baker](baker-performance.md) and verify CPU
  agreement, throughput, isolated startup and batched baking.
- [x] Exercise the 1080p camera and two cascades on independent instances.
- [x] Inspect the mesh and volume in one viewer with a shared transform
  hierarchy. Compare a hard switch and a complementary fade.
- [x] Replay both RAMI trees at 240, 108 and 43 px. Check rotated and
  filtered cards, a zoom reversal with sway and a voxel level sweep.
- [x] Add [project-defined bake tags and partial overrides](implementation.md#tagged-bake-options)
  to both bakers. Exercise whole trees and mixed fits with one fit per cell.
- [x] Switch using the projected finest baked voxel size. Keep explicit
  diameter settings for repeatable comparisons and test residency changes.
- [x] Profile camera, cascades and depth refresh. Compare [error-based
  cluster LOD, GPU occlusion and splats](performance-experiments.md) with
  the same traversal control. [Archive the losing paths](old-path.md#experiments-retired-earlier).
- [x] Replay a [mixed forest](forest.md) with terrain, mesh fades and
  independent shadow views. Compare a per-ray region cache and a shared
  selection table against recalculating the cluster choice at every step.
- [x] Check procedural block queries against a CPU reference. Estimate
  the remaining opportunity for one nearest-hit query after depth clipping.
- [x] Compare one procedural box per instance, scene-wide tile lists and
  projected-size cuts on a common bake. Include a non-vegetation control
  and measure how much work remains after opaque clipping.
- [x] Make traversal selectable per camera and shadow policy, with `Auto`
  as the default and camera depth clipping as an independent switch.
- [x] Compare [shared mips and multi-level cuts](mip-cuts.md) against
  duplicate fields, two-level cuts and ordinary whole-level selection.
- [x] [Match visual quality](matched-cuts.md) for independent coarsest-first
  traversal, two-level cuts and whole mips. Check a held-out view, GPU time,
  steps and warm residency on trees and masked cards.
- [x] Share storage between indexed and direct draws. Measure [GPU
  compression](memory.md), moving image errors and streaming peaks.
- [x] Compare [one level of static aggregates](aggregation.md) with
  ordinary instances at equal pitch and across calibrated resolutions.
- [x] Choose a far representation. [Wooded Ridge](wooded-ridge.md)
  demonstrates the direct GPU mesh bake, deferred handoff, seven-view
  projection painting, progressive refinement and workgroup comparisons.
- [x] Keep source fields visible when a far mesh is empty, incomplete
  or over its face budget. Remove the separate height and thickness paths.
- [x] Generalize the public handoff and verify opaque and masked meshes
  against native Bevy materials in camera and directional shadow passes.
- [ ] Repeat the [scheduling measurements](wooded-ridge.md#faster-projection-baking)
  after removing the extra draw, including residency and moving cameras.
  Test invalidation and reuse across client groups and overlapping views.
- [x] Evaluate meshlet clustering of the finished far meshes for longer ranges.
  [Combined models](models.md#draw-many-models-as-one-mesh) keep colours on the
  vertices instead of in textures, so meshlets can simplify with distance.
- [ ] Measure full peak memory with in-flight uploads and acceleration
  structures. Recheck aggregate decisions on irregular, low-reuse scenes.
- [ ] Retest coarse alpha cards at the host's actual projected sizes and
  texture mips. Keep the five-pixel filtered branch as a stress case.
- [ ] Test shared traversal on dedicated ray hardware, including instance
  updates, scratch memory, motion, disocclusion and off-camera casters.
- [ ] Repeat the camera and shadow comparison at target resolution with
  overlapping trees, rotated cards, filtered mips and the host's near LODs.
- [ ] Validate sampled camera and shadow hits against the agreed targets.
  Revisit continuous self-shadow if the benefit survives the combined cost.
- [x] Write down the chosen representation, camera and shadow algorithms,
  alternatives rejected, remaining risks and evidence that would reopen the
  decision. Retain the reference scenes as regression tests.

Keep the reference and lit lab runnable while implementing the standalone plugin.

## Review template

Copy this section into a short review for each stage and link it from the
status table. Keep large raw captures in the ignored `bakes/` directory.

- **Stage, date and revision** —
- **Question and change tested** —
- **Reproduction command, inputs, device and settings** —
- **Reference, candidate and difference captures** —
- **Measured quality, cost and uncertainty** —
- **Best result and worst failure** —
- **Assessment and open questions** —
- **Next experiment or decision** —

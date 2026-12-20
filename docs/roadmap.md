# Voxlets roadmap

**Goal.** Preserve the gaps, silhouette, lighting and shadows of a tree as
leaves and needles become subpixel detail. Use voxels for distant foliage
in a standalone Bevy plugin.

**Next up.** Build the shared visibility benchmark. The production design is
open. We will implement and assess all three approaches before choosing it.

| Stage | Status | Review and evidence |
| --- | --- | --- |
| [0. Reference scenes and bake](#0-reference-scenes-and-bake) | Next | — |
| [1. Continuous volume integration](#1-continuous-volume-integration) | Planned | — |
| [2. Stochastic first hits](#2-stochastic-first-hits) | Planned | — |
| [3. Fixed binary occupancy](#3-fixed-binary-occupancy) | Planned | — |
| [4. Side-by-side Bevy evaluation](#4-side-by-side-bevy-evaluation) | Planned | — |
| [5. Production decision](#5-production-decision) | Open | — |

After each experiment, pause for review. Use the [review template](#review-template)
to record the result, link it in the table, and update **Next up**. An
experiment is complete when its strengths and failure cases are documented.
A poor result is useful evidence. Keep the implementation runnable for
later comparisons.

See the [research notes](ideas.md) for derivations, Nanite sources and
implementation references. The [two-voxel example](coverage.html) illustrates
the difference between sampling noise and missing visibility information.

## 0. Reference scenes and bake

**Question.** Can we tell when a change improves the canopy?

- [ ] Start with an empty grid, a uniform slab, a slanted leaf and two
  half-covered layers. Aligned, independently overlapping and complementary
  layers should reveal 50%, 25% and 0% sky respectively in the geometry
  reference. Each layer covers half the pixel in all three cases.
- [ ] Collect a broadleaf tree and a conifer with individually modelled
  foliage. Record source, license, file hash, units and material assignments.
  Keep wood separate so a trunk cannot hide missing foliage. Store local
  assets in `assets/local/` and generated data in `bakes/`.
- [ ] Capture supersampled full-detail geometry from fixed viewpoints,
  distances and light directions. Include a camera orbit, a slow zoom and
  a moving branch. Reserve additional views and motion for evaluation.
- [ ] Bake small, uncompressed voxel levels from the original geometry.
  Save hit counts, ray lengths and directions, first-hit depths, materials
  and normals. Preserve shared ray identities across cells for a sample of
  difficult patches. Derive all three baselines from these observations.
- [ ] Make a repeatable comparison that shows the reference, candidate and
  error image together. Record the scene, camera, seed, grid, renderer
  revision, device and settings with each run.

**Review.** Reproduce the analytic cases and check that increasing reference
samples changes the answer less than the differences we want to detect.
Record the intended hardware, resolution, frame-time and memory budgets
before ranking results. Where budgets are unknown, report curves.

## 1. Continuous volume integration

**Question.** How accurately can a smooth extinction field reproduce canopy
visibility when we remove first-hit sampling noise?

- [ ] Fit scalar extinction from the measured ray lengths and hit rates.
  Integrate transmittance front to back using the actual distance travelled
  inside each voxel. Clip at the nearest opaque surface.
- [ ] Start with flat colours. Save sky fraction, layer contributions and
  the distribution of first-hit depth along each ray. Verify that splitting
  a constant segment preserves transmittance.
- [ ] Compare several voxel sizes and a half-cell shift of the bake origin.
  Save the largest errors against the original tree, including aligned gaps,
  grazing views and dense clumps.

**Review.** Identify which gaps close or widen and whether the effect varies
with angle. Record traversal cost and any extra work for overlapping crowns.
Keep this pass as the expectation for experiment 2. Full-detail geometry
remains the accuracy reference for all three experiments.

## 2. Stochastic first hits

**Question.** Can we retain that expected appearance while giving Bevy one
opaque depth and material per sample?

- [ ] Reuse experiment 1’s extinction field, ray intervals and flat colours.
  Draw one optical-depth budget per ray. Return the first hit at its
  sampled depth, or leave the background untouched on a miss.
- [ ] Compare many independent samples with experiment 1 for hit frequency,
  depth and mean linear colour. Inspect single frames separately.
- [ ] Compare a stable object-space hash with temporally varying samples.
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

- [ ] Build one mask with a fixed threshold and another with a reproducible
  per-cell threshold. Freeze each mask at bake time. Keep material and
  normal choices matched to the earlier experiments.
- [ ] Traverse to the nearest occupied cell. Compare depth, coverage and
  shadow silhouettes against geometry. Repeat across grid offsets, LOD
  changes and bake seeds to distinguish persistent errors from unlucky masks.
- [ ] Test a packed 4³ mask with attributes stored only for occupied cells.
  Spend the measured memory savings on finer resolution and repeat the
  comparison at equal resident bytes.

**Review.** Inspect permanent holes, thickened silhouettes and popping between
levels. Record whether stability survives motion and whether finer masks
recover enough detail to justify the storage and traversal cost.

## 4. Side-by-side Bevy evaluation

**Question.** Which tradeoffs survive a moving camera, dynamic lighting and
a forest of overlapping trees?

Replay all three implementations on the same scenes and held-out views.
First match grid resolution to isolate reconstruction differences. Then
compare quality at equal memory and at equal GPU time. Include full-detail
geometry as the common reference in every capture.

Use a small Bevy scene with an ordinary near mesh so each voxel path can run
standalone. Test a hard switch with hysteresis and a complementary dither
transition. Test meshlet interoperability separately, including whether the
near path can yield depth to the voxel path during a fade.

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

## 5. Production decision

- [ ] All three experiment reviews are linked above, including reproducible
  failures and unresolved questions.
- [ ] All candidates have comparable held-out captures and cost measurements.
  Separate measured results from projections and mark missing data explicitly.
- [ ] Choose the simplest approach meeting the agreed visual and performance
  targets. A different shadow path is worth considering if its benefit
  survives the combined cost. If none qualifies, record the next experiment
  and keep the decision open.
- [ ] Write down the chosen representation, camera and shadow algorithms,
  alternatives rejected, remaining risks and evidence that would reopen the
  decision. Retain the reference scenes as regression tests.

After the decision, plan the production bake format, compression, brick
layout, streaming, mesh-to-voxel transitions and long-term Bevy integration.
These choices stay open during prototyping.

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

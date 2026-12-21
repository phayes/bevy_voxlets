# Stage 5 · Choosing a production renderer

**Accepted direction.** Build one shared voxel asset per specimen. Sample an
opaque first hit for the deferred camera and another from the light. Keep
continuous integration as the reference for visibility and the first
alternative to test for self-shadowing. Start the production trial with
independently moving trees.

The [Stage 4 measurements](stage4.md) favour this combination when depth,
motion and ordinary Bevy lighting matter. They leave a real tradeoff for
projects without temporal antialiasing (TAA). The lab used a 192 × 192
camera, one shadow cascade and a field merged in advance for each stand.
Use the targets below for validation. They are not measured production results.

Start with deferred rendering and TAA, ordinary meshes and masked cards.
**Defer** the final file layout, atlas and paging decisions
until the trial shows how much data the renderer actually touches.

## 1. What should the first release promise?

| Decision | Recommendation | What would change it |
| --- | --- | --- |
| Renderer | Target Bevy 0.20.1 desktop deferred, single-sample depth and TAA first. Support ordinary meshes and alpha-tested cards up close. Keep wood in the host renderer. | If forward, MSAA or clean stills without history are launch requirements, test those paths before selecting the camera algorithm. |
| Device and frame | Start with 1920 × 1080 at 60 Hz on the M1 Max for continuity. Repeat on a meshlet-capable desktop GPU before claiming meshlet support. | Change the performance target to match the first shipping scene. Publish cost versus screen coverage and overlap at each resolution. |
| Workload | Time a fixed scene of 64 visible crowns at about 108 px projected diameter, with two directional cascades. Include mixed stands and heavy overlap. Sweep 150, 108, 43 and 16 px to locate the crossover for each specimen. | A narrow grove and a horizon full of small trees stress different parts of the renderer. Report both, including the cost of the cheapest acceptable host LOD. |
| Budget | Try **2 ms p95 incremental GPU cost** for foliage and **128 MiB peak additional GPU memory** in the fixed scene. Count shadows, copies, any extra TAA or history, temporary buffers and levels in flight. | Report a curve if the target is missed. Adjust switch points, then optimise the measured bottleneck. Keep host geometry where it wins. |

The 108 and 43 px probes correspond to Procgena's high-quality switches at
10% and 4% of screen height (`DistanceChain::DEFAULT` in `procgena_core`).
Use them for comparison. An isolated linden
took 1.36 ms as geometry and 1.42 ms with sampled hits in Stage 4. The
pine took 37.27 and 1.96 ms respectively. These are [whole-view medians](stage4.md#what-it-costs)
against full detail at lab resolution. They give no universal switch distance.

## 2. What belongs in a voxel?

**Bake in specimen space.** Trace each level independently against the source.
Keep the ray directions, lengths, accepted hits and misses in a reproducible
offline cache. Fit extinction from those observations. Averaging child
opacity loses the relationship between holes on successive layers. Keep
crossed cards and other correlated surfaces together during the bake.

**Let the material accept the hit.** Match UVs, sidedness, sampler, texture
footprint and alpha cutoff to the near draw. Continue past rejected texels.
Only accepted hits contribute colour, depth and shading moments. Procgena
uses 0.5 for authored cards and 0.43 for generated foliage in revision
`a3c5f445` (`procgena_flora_bevy/src/surface.rs`). A global cutoff would
already disagree with one of those inputs. The far renderer needs no card
textures once the field is baked.

**Select the fit per foliage group and level.** Start with scalar extinction
for modelled foliage and three measured axis rates for cards. For a unit
local ray `d`, use `length(k_xyz * d)`. Prefer the simpler fit when it ties
on calibration views. Reserve other angles for validation. Keep geometric
orientation separate from shading normals. A normal map must never close a hole.

| Sampled camera | Scalar error | Three-axis error |
| --- | ---: | ---: |
| Linden, 10 cm | 4.23 pp | 4.27 pp |
| Pine, 5 cm | 3.47 pp | 3.91 pp |
| Single maple card | 24.77 pp | 5.69 pp |
| Crossed maple pair | 29.13 pp | 3.60 pp |
| Fir branch | 13.88 pp | 4.92 pp |

These are equal-weight means of `mae_pp` in [the view records](stage4/views.csv)
for `sampled`. Compare `main` and `directional` over front, below and oblique
for trees. Compare `mip0` and `directional` over those views plus grazing and
reverse for cards. The numbers measure absolute patch sky error in percentage
points. Test rotated sheets, mixed crowns, actual material cutoffs and filtered
mip transitions next. A three-axis fit still gave 9.49 pp on a grazing card.
Try an oriented fit or a more local choice only if those tests need it.

## 3. How should the camera see a stand?

**Sample one opaque hit per ray and instance.** Traverse the clipped grid
front to back. Spend a random optical depth `−ln(1 − u)` using extinction
times the actual length inside each cell. Recover the hit *within* the cell.
On a miss leave all attachments untouched. On a hit let the true projected
depth compete with other foliage and ordinary geometry.

Start with instanced draws bounded by each crown's screen rectangle. Transform
the ray to specimen space, account for scale in segment lengths, then compare
hits in a common camera depth space. Include a camera inside the bounds in
the tests. Batch by asset and level. Measure overlap before building tile
lists or a shared visibility buffer.

**Give each instance its own random draw.** If `T_i(t)` is the probability
of seeing through instance `i` as far as depth `t`, the probability of no
hit before `t` is `∏ T_i(t)` for independent draws. Keeping the nearest hit
therefore reproduces the summed extinction model even when crowns interleave.
Two independent 50% layers must leave **25% sky**. Reusing the same threshold
leaves 50%. This model cannot reconstruct correlations the bake discarded.

Key visibility by stable instance ID, pixel and sample phase. Use separate
sequences for the normal, shadow and transition. Test a stratified temporal
sequence against the lab hash. Provide current and previous instance transforms
and bend parameters. Reset history on cuts and reject disocclusions. Without
TAA, keep the host LOD available until a stable spatial pattern or a continuous
path passes the still and motion tests.

**Keep the continuous camera in the lab.** It preserved gaps better
(3.34 / 2.58 pp for linden / pine) and flickered less. Sampled hits gave
lower moving brightness error (0.00164 / 0.00165 versus 0.00247 / 0.00381).
The composite inherited background velocity with about 4 px p95 error.
Reconsider it if noise remains visible after sample tuning or clean single
frames become essential. Charge it for correct interleaving of overlapping
intervals and its own motion and history. Blending whole trees in centre-depth
order fails when their crowns intersect.

## 4. How should it interact with Bevy?

| Decision | First implementation | Reason to revisit |
| --- | --- | --- |
| Deferred pass | Follow the lab after the prepass and before the lighting ID copy. Write reverse depth, G-buffer, pass ID, normal and velocity together. Refresh sampled depth before consumers. Isolate Bevy attachment and schedule details in one module. | Measure depth copies and wasted traversal. Consider closer meshlet integration only if shared culling has a demonstrated benefit. |
| Near and far | Pick a level per view by projected voxel size, measured error and cost. Start with hysteresis. Offer complementary dither only when both draws can relinquish depth before writing it. Let the host own the switch if it already manages LOD. | If a switch pops, test a short fade in both directions. Retaining near depth during the fade added 1.13 / 2.10 pp frame coverage. Live meshlet handoff still needs a GPU with `TEXTURE_INT64_ATOMIC`. |
| Lighting | Store linear albedo and SGGX shading moments. Draw one visible normal at the hit and start with native deferred PBR. Compare against the near material as the sun moves behind the crown. | One normal cut controlled unshadowed error by about 72% on both trees. The control used a two-sided response with explicit transmission. Add a dedicated foliage lighting pass only if native backlighting falls short. |
| Shadows | Cast sampled first hits into Bevy's shadow map with stable light-space sampling. Choose level by shadow texel footprint per cascade. Retain off-camera casters. | Stage 4 light gap errors were 2.37 / 2.10 pp. Test continuous self-shadow separately if backlit errors persist. It reduced those radiance errors by about 15% / 13% at an extra 0.26 / 0.55 ms in the lab. Keep other casters visible and avoid applying the same attenuation twice. |

## 5. What should we store and ship?

- **Start with the measured sparse buffer.** Each 4³ block has a 64-bit
  presence mask in two words and a 32-bit base offset. A population count
  locates the packed cell. Start at 20 bytes per scalar cell or 24 for
  directional rates, including colour and the half-precision SGGX factor.
  Keep the rate accessible without fetching shading data on every step.
  Presence skips empty space. The fitted rate still controls visibility.
- **Keep the disk format independent of GPU packing.** Record a version,
  source and bake settings hash, local bounds, units, grid transforms,
  fit type and independently addressable levels. Compare quantisation using
  gap and lighting regressions. Trial a filtered 8³ texture atlas with borders
  only if filtering quality or measured bandwidth warrants its cost.
- **Stream whole levels per unique asset first.** Pin a coarse level for active
  specimens, coalesce requests from cameras and lights, cap uploads per frame
  and switch only after upload completes. Fall back to a resident level or
  the host draw. Test sudden camera cuts and delayed loads. Consider brick
  paging if whole levels cause measurable stalls or waste the memory budget.
- **Keep the plugin standalone.** Separate the CPU and WESL GPU bakers and asset
  reader from the Bevy renderer. Expose a shared asset handle, stable instance
  identity, deformation inputs and an optional host LOD policy. Reuse Nibe's
  SGGX and mask-rank math through pinned shader generation with parity tests.
  A downstream build should require no sibling checkout. Allow Procgena to
  supply a baked handle for a specimen whose source mesh lives on the GPU.
  Both bakers must emit the same asset and agree on analytic and masked
  inputs. Test the GPU path on real hardware.

| Unique scalar asset | Three coarser levels | All four levels | Share in finest |
| --- | ---: | ---: | ---: |
| Linden, 40 / 20 / 10 / 5 cm | 952,500 B | 3,570,952 B | 73% |
| Pine, 20 / 10 / 5 / 2.5 cm | 515,028 B | 2,131,104 B | 76% |

Sums of `payload_bytes` for `coarsest`, `coarse`, `main` and optionally `fine`
in [the sampled TAA timings](stage4/timings.csv). These exclude instance
records, scratch buffers and allocator overhead. Measure unique specimens
and repeated instances separately. There is little reason to preload the
finest level for trees still using their near mesh.

**Retire fixed visibility masks.** A frozen random mask still cost 7.22 /
9.55 pp of sky error at matched bytes. A 50% cell cutoff erased the 10 cm
pine. Keep both as regression controls. A material alpha cutoff remains
essential at individual card intersections.

## 6. What evidence would settle the choice?

1. **Prove shared instancing first.** Compare independent draws with a CPU
   integral over all instances' interleaved intervals. Test the 25% sky case,
   then 2, 4 and 9 overlapping crowns with distinct rotations, scales, bends
   and camera motion. Shuffle draw order with fixed seeds. Check foreground,
   embedded and rear poles, winning material, shadow depth and velocity.
   Compare distributions over many seeds against the field, and coverage
   against supersampled geometry. This separates sampling bugs from bake bias.
2. **Repeat the two camera paths at target scale.** Use the same fields,
   lighting, camera trajectory, cards and wind. Include disocclusions, cuts,
   a zoom reversal, low sun, cascade boundaries and delayed loads. Keep
   per-pixel patches for the existing lab. Scale the patch grid to the
   projected crown in new captures. Track worst views and inspect difference
   images so that good averages cannot hide vanished foliage.
3. **Measure the crossover in a release build.** Alternate warmed runs
   with and without foliage, keep independent histories and pair frames
   by trajectory position. Report the
   median and p95 of paired GPU differences, full frame times, CPU submission,
   upload spikes and peak memory. Use at least 300 measured pairs per timed
   case. Compare with the host's actual lower mesh and impostor as well as
   the full-detail reference. Time repeated assets and a high-diversity scene.

The following proposed checks apply to the existing replay. Review them alongside the captures.

| Measurement | Proposed check |
| --- | --- |
| Tree gaps | Per species, mean absolute patch sky error ≤ 5 pp and absolute mean bias ≤ 2.5 pp. Light gap error ≤ 3 pp. |
| Card gaps | Each fixture ≤ 6 pp mean and ≤ 10 pp in its worst view. Zero depth or colour from rejected texels. Test filtered mips before claiming card support. |
| Motion | Mean moving patch luminance error ≤ 0.002. Track flicker separately. Aim to settle within 32 frames by the [lab definition](stage4.md#motion-and-transition). Inspect trails and popping at playback speed. |
| Scene interaction | No front-pole leaks, stale depth on a miss, doubled fade coverage or draw-order dependence for distinct hit depths. |

These checks guard against regressions on known fixtures. Establish the
same measures on unseen crowns, rotated cards and target-size scenes before
approval. Choose the simplest camera and shadow pair that meets the agreed
quality and cost limits. If both miss, reopen the decision and record
which failed case the next experiment must fix.

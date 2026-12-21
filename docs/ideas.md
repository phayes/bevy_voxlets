# Voxlets | What should a distant leaf become?

*Research notes · 20 December 2026 · No format or renderer chosen*

A tree should keep its silhouette, its windows of sky and the way its crown lights up as the camera pulls back. We want to do this with voxels at a cost that scales with the visible detail. The most useful quantity to preserve is **the distribution of the first thing a ray sees**. It might be a sunlit needle, a darker leaf behind it, a branch or the sky. A single average colour and a total opacity lose some of those distinctions.

**First experiment.** Bake once, retain the ray observations, and compare three ways to display them. Integrate a continuous field as a reference, sample an opaque first hit from that same field, and render a fixed mask of occupied voxels. Check each against the source geometry. If the first two agree with each other but miss the real gaps, improve the visibility model before spending time on denoising.

[Explore two voxels in one pixel](coverage.html) · [Nanite](#what-nanite-voxels-do) · [Visibility](#one-field-two-ways-to-render-it) · [Research directions](#which-information-is-worth-keeping) · [Experiments](#what-to-measure-first) · [Source code](#source-code-to-read)

## What Nanite Voxels do

In 2021 the Nanite team cited Loubet and Neyret’s hybrid mesh-volume work and explicitly asked how to render partial coverage. The slides list stochastic rendering and marching among possibilities. The later foliage guide and engineering replies reveal which parts Epic put into production and where it still saw problems. [Karis, Stubbe and Wihlidal, slide 61](https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf#page=61)

| Stage | Public evidence | Implication for Voxlets |
| --- | --- | --- |
| Choose a representation | The builder compares simplification error as it reduces clusters. A voxel cluster holds at most 128 bricks of 4 × 4 × 4 cells. [Epic’s foliage guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage) | Try a screen-space error bound. A single switch distance for an entire tree may turn fine needles and broad leaves into voxels at very different apparent sizes. |
| Estimate occupancy | Epic exposes a ray count per voxel. In a UE 5.7.4 support discussion, Alex Peterson describes measuring the fraction of rays that hit and thresholding it **once during the build** to select binary occupancy. [Builder settings](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/MeshNaniteSettings?application_version=5.7) · [Peterson, reply 3](https://forums.unrealengine.com/t/nanite-voxelization-holes-in-the-mesh/2723578) | Compare a persistent bit mask with a continuous probability. Deciding visibility again every frame is a separate design choice. |
| Rasterize | Voxel clusters have their own bin and shader. Coarse depth ordering lets front clusters occlude later work. The intended footprint is around a pixel or smaller. [Epic’s foliage guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage) · [Ola Olsson on shadow-map LOD, reply 3](https://forums.unrealengine.com/t/ue-5-7-2-vsm-performance-with-nanite-voxelize-and-r-shadow-nanitelodbias/2706943) | Test projected bricks against ray traversal. Oversized voxels can be both conspicuous and slow. Measure their footprint separately in camera and light views. |
| Shade | Epic describes drawing a normal from a distribution per pixel for the G-buffer. Peterson identifies SGGX and explains that several consumers need an ordinary normal. He distinguishes the analytic path in the Witcher demo from integration into UE 5.8. [Shading process](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage) · [Peterson, reply 4](https://forums.unrealengine.com/t/nanite-foliage-and-twosidedsign/2835970) | A stable opaque hit can still have a stochastic normal. Test visibility noise and normal noise separately. |

**The failure case is informative.** A continuous patch of bark can have a low hit rate in a cell when sampled from arbitrary directions. Converting that rate to a bit can puncture the trunk. Epic’s experimental 6-separable option protects paths along grid axes but can thicken foliage. Peterson also describes a single-root constraint that made it hard to keep a trunk separate within one asset. Voxlets can give foliage and solid wood separate ownership from the start. [UE 5.7.4 discussion, replies 3 and 5](https://forums.unrealengine.com/t/nanite-voxelization-holes-in-the-mesh/2723578)

**Limits of the evidence.** These accounts cover specific versions and paths. They leave open the exact threshold policy, error metric, treatment of every opacity option, sampling sequence and packed layout. They do not establish that every level is ray traced against the original triangles. A 64-bit mask fits a 4³ brick, but that observation alone tells us nothing about Epic’s on-disk format. The local references implement individual techniques. None is a verified open-source equivalent of Nanite Voxels.

## One field, two ways to render it

There are three independent decisions.

1. **What does a voxel know?** A bit, extinction per metre, directional coverage or a function of the ray’s entry and exit points.
2. **What does a pixel get?** The weighted contribution of every visible layer, or one opaque winner with a depth.
3. **How does the winner scatter light?** A representative normal, a sampled visible normal or an integrated reflectance model.

Ray marching, grid traversal and rasterization are ways to find candidates. They do not decide those three questions.

### The shared calculation

Take a ray through cells in front-to-back order. Clip it at the closest solid surface. Let `s_i` be the length inside cell `i` and `k_i` its nonnegative extinction in inverse units of length, possibly dependent on direction. Assume a constant value within each segment.

```text
tau_i = k_i * s_i                      optical depth, dimensionless
T_0   = 1
T_i   = T_(i-1) * exp(-tau_i)          chance of reaching the far side
w_i   = T_(i-1) - T_i                  chance of the first hit in i
C     = sum(w_i * L_i) + T_last * B    expected linear radiance
```

Here `L_i` is radiance conditional on a hit and `B` is whatever lies behind the foliage. This is a first-event model. Computing `L_i` can be as simple as an unlit test colour or as involved as direct light, transmission and self-shadowing. The equation alone does not solve multiple scattering. [PBRT on transmittance](https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance)

**Continuous integration** accumulates those weights. A front layer covering half the pixel and a completely opaque rear layer both contribute. Their mean depth can lie in empty space. A colour pass can combine both, but putting the mean normal, mean albedo and mean depth through ordinary deferred lighting generally gives a different answer. Light falloff, shadow tests and the BRDF are nonlinear.

**Stochastic first hit** draws a single uniform number per ray and spends a random optical-depth budget. In a piecewise-constant field the hit distance inside the winning segment follows directly. [PBRT on exponential free paths](https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering)

```text
budget = -log(1 - u)                    0 < u < 1
for each clipped segment, nearest first
    if k > 0 and budget < k * length
        return hit(entry + budget / k, material)
    budget -= k * length
return miss                            keep the existing scene
```

The probability of landing in cell `i` is exactly `w_i`. Shade the winner once, at full sample weight. Multiplying by its opacity again darkens the result. Splitting a constant segment into smaller steps leaves the distribution unchanged. A filtered field needs a numerical integral or another valid free-path sampler.

Under identical conditional shading and background, both methods have the same expected **linear** colour for this model. They can share the same systematic error against the tree. A temporal filter with history rejection, clamping or changing lighting can introduce additional bias. [Enderton et al., stochastic transparency, §3](https://enderton.org/eric/pub/stochtransp-tvcg.pdf#page=3)

### Where the cost goes

| Method | Useful property | Likely failure or cost |
| --- | --- | --- |
| Continuous integration | Smooth coverage without per-hit sampling noise. Good for transmittance queries and reference images. | Needs a compositing pass or an approximation to several layers. Lighting every occupied step can dominate. Overlapping tree intervals must be integrated in depth order or as a combined field. |
| Sampled opaque first hit | One depth, motion vector and material per winning sample. Independent sampled distances per overlapping tree can compete in the depth buffer. | Sky and foliage trade places between samples. Near silhouettes this disrupts depth history, SSAO and temporal reconstruction. Thin crowns often require a full traversal because the ray misses. |
| Fixed binary occupancy | Repeatable geometry for camera and shadow rays. Compact masks can skip many empty cells. | The bake freezes false gaps or extra coverage. Repeating an identical ray cannot improve them. As the grid changes with LOD they can pop. |
| Visibility conditioned on the ray | A small internal mask or a function of entry and exit can keep a corridor open across neighboring cells. Can feed either resolve. | More data or arithmetic. A directional average alone still cannot locate a hole inside the projected cell. |

If two trees overlap, take care with random numbers. Reusing the same threshold for each tree couples their gaps. Use independent per-instance samples, or walk merged intervals with a single cumulative budget. For coincident media, the total rate is the sum of rates and the event owner is drawn in proportion to its rate.

### A test that distinguishes noise from lost information

Suppose two layers each cover half a pixel. Their overlap is `o`. Exact sky coverage is `1 − 0.5 − 0.5 + o`. Independent transmittances always predict `0.5 × 0.5 = 0.25`.

| Arrangement | Near leaf | Visible far leaf | Sky | Model error in sky |
| --- | ---: | ---: | ---: | ---: |
| Aligned | 50% | 0% | 50% | −25 percentage points |
| Independent overlap | 50% | 25% | 25% | 0 |
| Complementary | 50% | 50% | 0% | +25 percentage points |

**Numerical check.** For two unit segments with `k = ln(2)`, a CPU test with 262,144 rays gave 50.01% near hits, 24.98% far hits and 25.01% misses. Repeating each ray with both segments split in half preserved its hit distance within 1e−11 or gave the same miss. To reproduce, draw `u` with Python’s `random.Random(241).random()` once per ray and run the budget calculation above. This checks the estimator only.

The missing term is the covariance of the two hit indicators over the **same** subpixel ray. Both leaves can have identical normals in all three cases. Even perfect directional normal statistics cannot recover the overlap.

For independent first-hit samples with sky probability `p`, the standard deviation of the estimated sky fraction is `sqrt(p * (1-p) / N)`. At 25% sky, 16 samples give 10.8 percentage points of noise and 256 give 2.7. The 25-point model error can survive unlimited sampling. [Try the interactive example](coverage.html) with the overlap control, then increase the sample count. It uses independent draws without TAA.

## Which information is worth keeping?

### 1. A measured probability with a defined footprint

A ray-hit fraction is a dimensionless probability for a particular ray experiment. Extinction is a rate. The two become interchangeable only after specifying length, direction and sampling support.

- **Reference bake.** Use rays through the unsimplified foliage at each tested scale. Keep hit flags, clipped lengths, directions, entry and exit points, first-hit depths, material IDs, linear colour and geometric normals for a small set of representative cells. A paired set of whole-crown rays should retain the identity of the ray across cells. Reserve separate viewpoints for evaluation.
- **Two sampling kernels.** Compare parallel rays uniformly distributed on the projected footprint of a cell, clipped to its boundaries, with the overlapping neighborhoods of Loubet and Neyret. For the latter, they jitter origins, choose directions over the sphere and use rays one voxel edge long. They estimate a density that reproduces occlusion on average. Their implementation used 200 rays and 16 bytes per nonempty voxel, useful reference points for a cost sweep. [Hybrid mesh-volume LoDs, §§5–6](https://hal.science/hal-01468817/document#page=8)
- **Fit the model actually rendered.** For fixed length `h` and isotropic extinction, `k = -log(1-p) / h`. A 50% hit probability at one edge length implies 75% at two lengths. If chord lengths vary, fit `mean(exp(-k * s_j)) = 1 - p` over the measured chords. A bounded monotone solve suffices for positive lengths. Fit each directional bin separately or include an angular factor in the solve. Test empty and saturated cells explicitly. A finite sample with every ray hitting does not prove infinite extinction.
- **Preserve the gaps when coarsening.** Measure the parent against the original or trace through the children with shared rays. Averaging eight opacities confuses depth with lateral area. If half the rays have optical depth zero and half have depth two, the true average transmission is `(1 + exp(-2))/2 ≈ 0.568`. Exponentiating the mean depth gives `exp(-1) ≈ 0.368`. Keep the inexpensive average as a control. Measure grid translation sensitivity by shifting the bake origin half a voxel. [Heitz and Neyret on subpixel filtering](https://diglib.eg.org/server/api/core/bitstreams/85ed6867-869b-420c-9682-9e251495b913/content)

### 2. Direction, position and correlation

Escalate representation cost where an identifiable error justifies it.

| Failure in held-out views | Research precedent | Low-cost experiment for Voxlets |
| --- | --- | --- |
| A horizontal leaf layer looks equally opaque from above and edge-on | Microflakes have direction-dependent projected area. [Heitz et al., §4](https://research.nvidia.com/publication/2015-08_sggx-microflake-distribution) | Compare a scalar with a fitted SGGX angular factor and with three measured axial rates. Always test diagonal views. |
| A coherent sheet leaks or a dense clump swells | Real foliage can have exponential-like attenuation while a coherent surface in a finite beam behaves quite differently. [Vicini et al., Fig. 1](https://dvicini.github.io/non-exponential-representation/) | Plot measured transmission as a function of distance. Try a second correlation parameter only if an exponential cannot fit the curve. Their heterogeneous update carries the previous transmission forward. Resetting the model independently in every cell loses that behavior. |
| Different rays through the same cell see different gaps | Brito et al. project a 3³ opacity subgrid and use a separate directional appearance model. Their full representation costs about 143 bytes per voxel. [Paper, Fig. 5 and implementation](https://cjsb.github.io/hpg2023/voxel-filtered-appearance.html) | Try a 2³ occupancy mask for selected high-error cells. Preserve ray position through the mask. Compare with subdividing the grid at equal bytes. This is our proposed approximation. |
| Matching per-direction means still closes long corridors | Weier et al. learn visibility between two boundary points and optimize binary decisions. Zhou et al. distinguish local shape from aggregate visibility through the rest of the scene. [Weier et al., §4.4](https://graphics.cg.uni-saarland.de/papers/weier-2023-neural-lod.pdf#page=8) · [Zhou et al., TOG 2025](https://mangosister.github.io/scene_agn_site/) | Use measured entry/exit visibility as an accuracy ceiling for a fixed dataset. See how much a few bits of local structure recover. Global visibility may break when branches sway, trees overlap or geometry enters the previously empty space. |
| Density is correct but the crown brightens as it recedes | Coarse cells can lose microscopic self-shadowing. [Loubet and Neyret, 2018](https://diglib.eg.org/server/api/core/bitstreams/57f7d140-a036-45ee-80b0-f7a209856cd1/content) | Compare lit images after matching coverage. Store a separate attenuation correction only if needed. Baking one sun direction into albedo would compromise relighting. |

The subgrid idea also suggests a useful bake-time objective for fixed masks. Minimize the error in **whole projected patches** over training views, allowing one cell to compensate for its neighbors. Compare against a global threshold and a fixed, independently hashed threshold per cell. Evaluate on unseen views, grid shifts and LOD boundaries. Epic’s public description leaves its own threshold algorithm unspecified.

### 3. Directional shading without coupling it to coverage

For a unit direction `v` and a symmetric positive-definite SGGX matrix `S`, projected area is `A(v) = sqrt(vᵀ S v)`. For a directional density experiment choose a normalization for `S` and fit the separate scalar `rho` in `k(v) = rho * A(v)`. Otherwise rescaling `S` and compensating in `rho` gives the same attenuation. Never multiply an already directional extinction by projected area a second time.

- **Fit from geometry.** Use the eigenvectors of the area-weighted second moment of normals for candidate axes. Estimate projected area along each axis and square those values for the eigenvalues of `S`. The second moment itself is generally a different matrix. Regularize almost planar or line-like cases. Keep shading normals distinct from geometric orientation. A set of first-hit normals is already visibility weighted, so using it as an unconditioned distribution and applying visibility weights again can skew lighting.
- **Shade an opaque sample.** For facing microflakes draw from the visible-normal distribution proportional to `max(0, v·n) D(n)`, with the view pointing toward the eye. Normalizing a mean vector can erase a cone of needle normals. A sampled normal can use Bevy’s ordinary lighting, but that BRDF and its treatment of backlighting remain approximations. SGGX is symmetric, so it cannot tell the green upper surface from a pale underside. Test a two-colour leaf before adding a front/back statistic. [SGGX, §§4.3 and 5.1](https://research.nvidia.com/sites/default/files/pubs/2015-08_The-SGGX-microflake/sggx.pdf#page=5) · [Epic’s two-sided shading discussion](https://forums.unrealengine.com/t/nanite-foliage-and-twosidedsign/2835970)
- **Challenge one lobe.** Crossed sprays of needles can look too isotropic after filtering. Fabre et al. retain multiple SGGX distributions through a hierarchy. They evaluate microgeometry and fibers. Test two lobes on crossed sprays only after measuring single-lobe error. [Fabre et al., 2026 preprint](https://www.mslab.es/projects/fast-voxelization/)
- **Keep alternatives measurable.** Compare a fixed normal, one sampled visible normal, and a high-sample lighting reference at identical visibility. If a single sample creates objectionable specular noise, evaluate an integrated diffuse term or a custom lighting pass. Changing visibility first would confound the result.

### 4. Storage follows the chosen queries

**A mask can be the entire occupancy payload.** A 4³ brick fits in two 32-bit words. A test of bit `i` answers occupancy. Counting set bits before it gives the index into a packed array of attributes. This needs no interpolation halo. A bit can instead mean “may contain foliage”, with a rate fetched only for a set bit. That variant separates empty-space skipping from optical opacity. [Laine and Karras on sparse voxel traversal](https://research.nvidia.com/publication/2010-02_efficient-sparse-voxel-octrees)

**A filtered field pays for borders.** One texel on every side changes the cost of an allocated brick as follows. These are ratios for a full padded brick, excluding the directory, packing alignment, duplicate levels and partially filled interiors.

| Interior | Padded | Texels stored | Overhead | Bytes at 4 bytes/texel |
| --- | --- | ---: | ---: | ---: |
| 4³ | 6³ | 216 | 237.5% | 864 |
| 8³ | 10³ | 1,000 | 95.3% | 4,000 |
| 16³ | 18³ | 5,832 | 42.4% | 23,328 |

Larger bricks can waste more space in sparse crowns. Count actual allocated bytes per tree. Test a dense coarse level, a directory of masked bricks, and a padded atlas before adding a tree. For hardware filtering, populate faces, edges and corners in virtual coordinates from the same level. Define missing neighbors as empty or obtain their data from a resident parent consistently. Samples on the empty side of an occupied brick need a lookup policy too. An early return on an empty directory entry can cut off half a filter kernel.

**One texture fetch is a hypothesis.** RGB and one rate fit in RGBA8. Six more coefficients need additional data. The compact six-byte SGGX encoding stores square roots and normalized correlations. Decode before blending the matrices. Convex combinations of positive-definite matrices remain positive definite in exact arithmetic. Filtering encoded values gives a different result. For example, averaging encoded axial values 0.2 and 1 gives 0.6 and decodes to 0.36. Averaging the corresponding matrix entries 0.04 and 1 gives 0.52. Quantization can also break definiteness. Test decoding, repair and angular error on nearly flat inputs. [Heitz et al., §4.4 and Fig. 10](https://research.nvidia.com/sites/default/files/pubs/2015-08_The-SGGX-microflake/sggx.pdf#page=6)

Try fetching only the extinction field during traversal, then fetch appearance at a hit. For filtered attributes, weight by contributing mass and normalize after interpolation so empty neighbors do not turn the crown black. For streaming, retain a coarse fallback and request detail by projected error. Count misses, upload bytes and visible transitions on a camera cut before adopting feedback-driven residency. [Crassin et al., GigaVoxels](https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf)

## Bevy and Nibe

These are design implications from reading Bevy `5c485c424` (0.20.0-dev) and the local Nibe checkout. Verify against the version we eventually target. The [headless Bevy 0.20.1 probe](gpu.md) now tests packed visibility. The deferred and meshlet interactions below still need a scene test.

### One opaque result per pixel

For a first deferred prototype, use an ordinary opaque mesh for nearby foliage and leave the meshlet path optional. Bevy meshlets require opaque materials, MSAA off and specific GPU features. Discarding a leaf card after depth resolve leaves the underlying geometry missing. [Meshlet asset restrictions](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/asset.rs#L22-L38) · [Plugin requirements](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/mod.rs#L94-L129)

1. **Schedule after the completed prepass and before the lighting ID copy.** In this checkout, the meshlet G-buffer producer runs in `Core3dSystems::Prepass`. The public `copy_deferred_lighting_id` follows that set. A prototype can try those two ordering constraints without naming private meshlet internals. Check other depth consumers separately. [Meshlet schedule](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/mod.rs#L198-L213) · [Core 3D schedule](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_core_pipeline/src/core_3d/mod.rs#L145-L165)
2. **Preserve existing surfaces.** Clip against scene depth, depth-test the actual voxel hit using Bevy’s reversed depth convention, and leave misses untouched. Write the deferred material, lighting pass ID and any requested normal and motion attachments coherently. Carry the sampled position through current and previous transforms. A hit on the bounding box is insufficient. [Deferred output layout](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/deferred/functions.wesl#L135-L156)
3. **Refresh the depth snapshot.** The stock deferred prepass already copied the view depth. The desktop deferred shader reconstructs position from that snapshot. A later depth write needs a matching update before readers run. Test an opaque pole in front of the crown, through its middle, and behind it. Measure the copy’s cost. [Depth copy](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_core_pipeline/src/deferred/node.rs#L247-L255) · [Lighting read](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/deferred/deferred_lighting.wesl#L50-L59)
4. **Keep the continuous path honest.** Start with a separate linear-colour composite over opaque lighting, before tone mapping. Include foreground depth clipping, overlapping crowns and a transparent object crossing the crown in the test. The last case exposes the limits of a single composite. This path is also the noise-free reference for a fixed discrete field and prescribed per-segment radiance.

### Stability and shadows

- **Choose one representation in a transition.** Use one complementary selection for near and far versions of the same geometry. Give visibility and normal sampling separate random dimensions. For two identical opaque representations, independently accepting each with probability ½ creates a ¼ chance of a hole. A complementary choice has no such hole. The near path must participate *before* it wins depth. Until that works for meshlets, compare hard switches with hysteresis against a controlled mesh path.
- **Compare three sample sequences.** Try an object-anchored hash, temporally varying blue noise, and a fixed occupancy bake. A hash trades temporal flicker for spatial patterning. Temporal convergence can collapse on swaying tips or at disocclusions. Test moving sequences with history disabled first. [Wyman and McGuire, Hashed Alpha Testing](https://casual-effects.com/research/Wyman2017Hashed/Wyman2017Hashed.pdf) · [Wolfe et al., Spatiotemporal Blue Noise Masks](https://research.nvidia.com/publication/2022-07_spatiotemporal-blue-noise-masks)
- **Use the light’s footprint.** Compare a stable binary caster against integrated directional transmission along a light ray. Ordinary shadow maps return a depth comparison. Partial transmission needs additional data, filtering across samples or a separate light-space pass. Do not assume a G-buffer write casts a shadow. Keep leaf material transmission separate from a ray missing all leaves. [Lacewell et al., prefiltered occlusion](https://disneyanimation.com/publications/raytracing-prefiltered-occlusion-for-aggregate-geometry/)

### Reusable shader work

Nibe already has [BVH ray queries](https://github.com/phayes/nibe/blob/db9e421b91f4a8314790e6c69a71a9ad797f63a9/src/shaders/spatial/bvh.wesl.j2#L189-L240), ray–triangle and ray–box intersection, sampling sequences, packing and dithering. Its [brick grid](https://github.com/phayes/nibe/blob/db9e421b91f4a8314790e6c69a71a9ad797f63a9/src/shaders/collections/device/brick_grid.wesl.j2) has a dense directory and 4³ scalar bricks. Its compute sampler performs eight loads with software trilinear interpolation and needs writable atomic storage. It is useful for comparisons. A read-only atlas requires different bindings and filtering.

Nibe now includes [`nibe_gpu::light::sggx`](https://github.com/phayes/nibe/blob/901a10d0cecfc4be4a2b07cea605b338b6030c5c/src/shaders/light/sggx.wesl.j2). The visible-normal sampler takes a view direction pointing back towards the ray origin. At zero width use the surface and fibre matrices for projected area only. Keep extinction and lighting tests separate when trying directional coverage.

Consider contributing generic ray–grid traversal with clipped segment lengths and read-only brick addressing if the prototype needs them. Keep bake policies, scene transforms, LOD selection, residency and Bevy bindings in Voxlets.

### When to change voxel levels

Use projected size to nominate a level, then reject candidates with excessive appearance error. For a small, front-facing cell edge of world length `h` at positive view distance `z`, its width is approximately `h * focal_length_in_pixels / z`. Project the brick bounds for a conservative estimate near the eye. Sweep subpixel through magnified footprints to find the failure point. At bake time, keep per-level errors for uncovered area, depth and relighting against the original. A coarse cell with aligned gaps may fail sooner than an equally sized cell full of uncorrelated needles.

Include a margin between entering and leaving a level. For a transition between two *voxel* levels, compare selecting one level per sample with blending their transmittances at a matched footprint. Linearly blending extinction and then exponentiating produces a different curve. Test slow camera oscillations around the boundary, delayed high-resolution uploads and independently chosen shadow LODs.

## What to measure first

**Build a visibility test before a streaming system.** Use a small uncompressed grid that fits in memory. Hold traversal and the camera rays fixed across the first comparison. Attribute the difference between the model and geometry to representation error, and the difference between the sampled and integrated model to sampling error.

| Test | Control | Measurements and next decision |
| --- | --- | --- |
| 1. Ray correctness | Empty grid, constant slab, two half-occluded layers, then a slanted leaf. Include rays on grid boundaries and grazing angles. | Check step subdivision, first-hit depth distribution, sky fraction and analytic variance. Resolve these before using a tree. |
| 2. Representation | Supersample actual broad leaves and a conifer spray against a flat bright background. Use separate wood. Repeat from held-out azimuths and elevations. | Compare integrated extinction, sampled extinction and fixed masks. Report signed and absolute gap error per patch, silhouette error, and first-hit depth quantiles conditional on hitting. Match both resolution and allocated bytes in separate trials. |
| 3. Lost structure | Inspect the worst patches from test 2, including crossed needles and aligned leaves. | If bias changes with direction, test angular rates. If the direction is fixed but aligned gaps fail, test a subgrid or finer cells. If only single frames fail, change sampling. |
| 4. Lighting and motion | Orbit the camera, sweep the sun through backlight and rotate a branch. Film slow zooms across each switch. Record reference frames using the same animation. | Compare linear radiance, shadow transmission, frame-to-frame error after reprojection, ghost length and the maximum brightness jump at a switch. Report still and moving frames separately. |
| 5. Cost at scale | One tree, dense overlapping crowns, open silhouettes and a fast camera cut. Keep viewport, hardware and lighting constant. | Measure median and p95 GPU time by pass, visited bricks and cells, memory including padding, upload bursts, bake time and residency misses. Include stale-depth fixes and shadow work in the total. |

**Decision rule.** At the target frame time and memory, favor the simplest voxel representation that meets the coverage, relighting and motion targets on unseen views. Compare quality versus cost curves until the targets are set. Use integrated transmittance for shadows if it earns its cost even when the camera uses opaque samples. The key unknown is how often foliage needs position-dependent visibility at the chosen footprint.

## Source code to read

The local `prior_art/README.md` records revisions, licenses and paper links. The ignored checkouts are reading copies. Larger ones contain selected directories. The links below work independently of those local files.

| Checkout | Starting point | What to inspect |
| --- | --- | --- |
| `voxel-filtered-appearance` | [SubgridOfOpacities](https://github.com/cjsb/voxel-filtered-appearance/blob/6e07170aa801f8643d42598e408331a5310bb00f/include/representations.h#L804-L1045) | Opacity aggregation and queries. The same header defines the virtual mesh used for colour and normals. |
| `mitsuba3` | [microflake.h](https://github.com/mitsuba-renderer/mitsuba3/blob/c174d23dd15e6761da0c4575788c1b90041301d0/include/mitsuba/render/microflake.h#L49-L165) | SGGX visible normals and projected area. Check frame conventions and degenerate cases. |
| `voxel-raymarching` | [raymarch.wgsl](https://github.com/jamescatania1/voxel-raymarching/blob/72dceb04e9f101d2d006bec205150f74c5a908f6/app/src/shaders/raymarch.wgsl#L201-L268) | WGSL traversal using two u32 words and packed children. See also mask_packed_offset in the same file. |
| `VoxelRT` | [Tree64/Map.slang](https://github.com/dubiousconst282/VoxelRT/blob/e605812840a9f6abbadf84a436f8602e2972ee43/src/VoxelRT/Shaders/Backends/Tree64/Map.slang#L10-L26) | 64-way nodes. Compare with its XBrickMap backend for a shallower alternative. |
| `gvdb-voxels` | [cuda_gvdb_raycast.cuh](https://github.com/NVIDIA/gvdb-voxels/blob/8fa911ffbfd22c088cd5f003742b209bec83fb0c/source/gvdb_library/kernels/cuda_gvdb_raycast.cuh#L465-L549) | Deep volume accumulation and traversal. The adjacent cuda_gvdb_operators.cuh implements apron updates. |
| `non-exp-transmittance-torch` | [tr_cuda_forward_kernel](https://github.com/dvicini/non-exp-transmittance-torch/blob/1dad4b4c11fadaf8860e0e77c2d076980b253000/op/non-exp-transmittance-kernels.cu#L15-L81) | Carries transmission across cells with different correlation parameters. |
| `neural_lod` | [fill_ray_queries_visibility](https://github.com/WeiPhil/neural_lod/blob/2035107a1b221386f1ab18a51acaef111a3122ac/rptr/cuda/neural-lod/neural_lod_learning_kernels.cuh#L364-L510) | Projected ray sampling, entry and exit points, and per-level visibility training inputs. |
| `three.js` | [alpha hash shader](https://github.com/mrdoob/three.js/blob/050286de156c9fefaa89d3cc578ec6f81af8d22c/src/renderers/shaders/ShaderChunk/alphahash_pars_fragment.glsl.js#L22-L65) | Footprint-aware threshold generation and distribution correction. Reuse the sampling idea only. |

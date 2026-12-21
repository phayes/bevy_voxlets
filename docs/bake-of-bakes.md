# Bake of bakes · Hierarchical LOD for distant scenes

**Status.** The [3D study](aggregation.md) remains a comparison.
The chosen [far LOD](proxy-meshes.md) bakes a textured mesh directly from
individual Voxlets. It skips the intermediate 3D field.

Can a group of existing Voxlets be rebaked into one
ordinary Voxlet cheaply enough to replace the group at a distance? Start
with one aggregation level and test large jumps of 64 or 256 instances.
The group sizes and switch points below are hypotheses.

A [scene-wide index](scene-traversal-ideas.md) helps a ray find the instances
it needs to visit. A bake of bakes reduces the number of instances in that
query. The two techniques can work together. A forest is a useful stress
test, and the same approach could apply to a distant industrial site full
of pipes, gratings and railings.

## How big a jump?

Keep three choices independent.

- **Group size** determines how many instance bounds, transforms and
  traversal setups a parent can replace.
- **Voxel size** determines how much spatial detail the parent can retain.
  A larger sparse grid can cover more instances at the same voxel size.
- **Switch policy** decides when a view can use the parent at acceptable
  error and when doing so would save enough work.

For intuition, suppose equally sized models fill a square on a plane, seen
face on. A parent with 128 voxels across the square gives the following
sampling budget when one parent voxel projects to one pixel.

| Layout | Instances replaced | Voxels across each model | Projected model width |
| --- | ---: | ---: | ---: |
| 2×2 | 4 | 64 | 64 px |
| 4×4 | 16 | 32 | 32 px |
| 8×8 | 64 | 16 | 16 px |
| 16×16 | 256 | 8 | 8 px |
| 32×32 | 1,024 | 4 | 4 px |

At 16×16, increasing the parent to 512 voxels across restores 32 voxels
per model. This costs memory but lets us test a large jump before individual
models become tiny. Real groups can have irregular spacing and depth.

A 2×2 hierarchy needs four successive merges to reach 256 instances. A
single 16×16 merge skips three intermediate bakes and their transitions.
The tradeoff is a larger bound that may cover empty space or force the
whole group to wait for its nearest member to recede. Test how far one
parent's own internal LODs can take us before adding another generation.
Keep an intermediate bake only if it wins over a useful range of views.

## When should a view use the aggregate?

**Projected size** estimates how visible a loss of detail might be.
Record each child's maximum projected extent in pixels, especially the
largest in a mixed group. Also project the parent's voxel size at the
nearest relevant depth. A single prominent child can make a coarse parent
unacceptable even when the median child is small.

**Screen-space density** estimates how much repeated work might disappear.
For a group, count child bounds intersected per sample after opaque depth
clipping. Divide the total intersections by the number of samples that
intersect at least one child. Record the distribution too. A mean of one
means no overlap, even if the scene contains thousands of instances.
Track the fraction of the parent's projected area with no child coverage
to catch sparse groups with expensive empty spans.

| View | Question to test |
| --- | --- |
| Small models, little overlap | Can lower per-instance overhead alone pay for the parent? |
| Small models, heavy overlap | How large a jump can we take while preserving gaps? |
| Large models, little overlap | Does retaining individual culling and detail win? |
| Large models, heavy overlap | Could a finer parent pay off earlier than a size threshold predicts? |

Compare **size alone**, **density alone** and **both together** under the
same image-error limit. For the combined policy, first reject parents
that exceed the error limit, then estimate savings from overlap, instance
count and empty space. Apply hysteresis near the crossover. Evaluate the
camera and each shadow cascade independently.

Use exact intersection counts for offline analysis. If density is predictive,
try estimating it from projected bounds in coarse screen tiles. Include that
cost in the result. Requiring a full child traversal to decide whether to
skip it would defeat the purpose.

## How to bake a group

1. Place the child bakes in a common parent coordinate system. Trace
   calibration rays through each proposed parent cell, clipping each child
   to the same segment and accounting for transformed path lengths.
2. For independent child fields, multiply their transmittances **along
   each ray**, then fit parent extinction from the ray observations. Two
   half-covered masks can block 50% of the view if aligned or 100% if
   complementary. Combining their average opacities would lose that
   distinction. Reusing bakes preserves only the spatial detail they retain.
3. Use first-hit contributions to fit albedo and SGGX moments in the parent
   frame. Check directional coverage, including grazing views of baked
   cards. Compare against the individual fields and, where available,
   the original geometry to separate new error from existing bake error.
4. Emit a normal sparse Voxlet. If a second generation proves worthwhile,
   compare baking it from intermediate parents with baking directly from
   the original child fields. Measure how much error compounds.

Start offline with static groups or instances whose relative transforms
stay fixed. Moving the entire group preserves its bake. Keep independently
moving instances separate or invalidate affected parents when relative
transforms change. Retain the children until the parent is resident. During
a fade, use one shared choice per group and sample so the parent and its
children never contribute extinction twice.

## First experiment

1. Use the 64-instance stand to compare 64 individuals, 16 groups of four,
   four groups of 16 and one group of 64. Add a 256-instance case for
   the larger jump. Repeat with heterogeneous industrial assets.
2. Match world-space voxel size first to isolate aggregation from ordinary
   coarsening. Then sweep parent resolution. Compare with the fastest
   acceptable individual LODs and with shared traversal if available.
3. At fixed projected size, rearrange the same models from side by side
   to layered in depth. At similar overlap, sweep model widths from 64
   down to 2 px. Include camera motion, partial views and opaque occluders.
4. Plot the fastest acceptable representation by projected size and
   density. Check coverage, silhouettes, first-hit depth, lighting,
   shadows and transition stability alongside median and p95 GPU time.
   Count selection work, lost asset sharing, peak resident bytes during
   fades, bake time and storage. Repeat on software and hardware ray
   traversal paths when available.

**Decision to revisit.** Does one large jump cover most of the useful
range? Add density to the runtime policy only if it predicts wins on
held-out scenes after paying for the estimate. Keep individual instances
where no aggregate meets the [quality and cost goals](stage5.md).

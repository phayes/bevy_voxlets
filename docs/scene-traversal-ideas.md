# Scene-wide traversal and LOD for Voxlets

*Proposals for evaluation · Stage 5*

**Optimize traversal across arbitrary Voxlets instances in a scene.** The
opportunity depends on how often a sample encounters multiple instances
and how much traversal a nearer hit can eliminate after opaque depth
clipping. Forests make a useful stress test because crowns overlap and
rays often pass through gaps. The same query applies to a street full of
railings, scaffolding and cables, or a mix of unrelated assets.

Keep the renderer independent of scene semantics. Use bounds, transforms,
projected error, residency and motion to make decisions. Any eligible
instance can participate without a species, vegetation tag or special
grouping component. A ray through a gap keeps going. Once it samples a hit,
it can skip every instance entirely behind that hit.

There are two ways to combine models. A shared spatial index lets the scene
participate in one nearest-hit query while each instance retains its own
bake reference, transform, history and identity. A shared voxel field also
merges material and extinction data. Start with the index. Evaluate physical
merging separately for distant, stable groups where individual motion and
identity can be discarded.

See the [existing experiments](performance-experiments.md), [Stage 5
targets](stage5.md) and [other ideas](further-ideas.md). These proposals leave
the production defaults open.

## First measure the opportunity

Compare against **depth-clipped ordinary traversal** so opaque geometry
savings are counted only once. Hold the camera path, moving geometry, mesh
fades and shadow cascades fixed within each comparison.

- Use the forest replay as the first benchmark. Include a dense stand with
  overlapping crowns, the open 64-tree control and the view across the valley.
- Check generality with a different scene, such as layered industrial
  grating, pipes and railings. Arrange the same assets side by side and
  behind one another at similar total projected area. This tests whether
  the benefit tracks depth overlap and exposes the cost on sparse views.

1. In an untimed pass, save the winning voxlet distance per pixel or light
   texel. Retain the original prepass depth for misses. Freeze the camera,
   transforms, LODs, temporal phase and seeds for the replay of that frame.
2. Replay with each instance ray capped at the known winner, allowing for
   depth precision at ties. Count rejected instances and remaining traversal
   steps. This gives an optimistic bound on work saved. It assumes perfect
   foreknowledge and excludes all index costs.
3. Count unique pixels touched, candidate instances per pixel, actual box
   entries and overlap after opaque clipping. Report each view separately
   and count off-camera casters in the shadow experiment.
4. If little work disappears, stop here. If much disappears, try the tile
   lists below. Measure list construction, ordering, scratch memory and
   traversal together. A second depth snapshot in the diagnostic pass is
   unnecessary in the final algorithm.

## Scene traversal without dedicated ray hardware

Bin projected instance bounds into 8×8 or 16×16 screen tiles. Compact the
active tiles so empty tiles need no traversal. Within each tile, order
instances by a conservative lower bound on ray entry distance. Use a common
world-space ray parameter for every comparison. If a cheap bound cannot
guarantee the ordering, test every remaining candidate against the current
best distance individually.

For each covered pixel, start with opaque depth as the maximum distance.
Apply the existing mesh and level ownership tests, intersect the candidate
box exactly and trace its original local field only up to the current best
hit. Keep the nearest accepted hit and shade the winner once. Handle list
overflow by splitting the work or falling back to ordinary drawing.

For example, a ray enters three instance bounds at 12, 15 and 25 m. A hit
in the first instance at 16 m leaves the second in contention and rules out
the third. Passing through a gap in the first would leave both in contention.

The earlier tile experiment rejected work against foreground depth and
then drew the surviving instance rectangles independently. Here, a hit in
one instance shortens the remaining searches **within the same sample**.
Never reuse a stochastic hit as a solid occluder for the next frame.

## Choose local LOD before tracing

The shared table already moves selection out of the per-step calculation.
The shader still reads the choice, adapts its stride and computes mixed-grid
addresses on every step. In the open-stand diagnostic, 11,175,623 camera
steps corresponded to 4,126,733 region visits and 46,848 table decisions.
That is only about 2.7 steps per visited region, including empty jumps.
The figures describe adaptive variants. Ordinary traversal makes zero local
LOD decisions.

Try precomputing a few **cuts** of each asset hierarchy. A cut is a set of
disjoint regions covering the field, with one resolution per region. Start
with the aligned candidates from the existing companion bake. For each
8³ fine region, emit one 4³ coarse brick or up to eight occupied 4³ fine
bricks. Omit empty space, clip padding to the original bounds and retain
the parent until the replacement is resident. Arbitrary independently baked
whole levels do not necessarily share region boundaries.

- **Offline** — choose four to eight projected-size bands as a starting
  experiment. Use source-ray error at the demanding end of each band.
  Deduplicate identical cuts and point all cuts at shared payloads.
- **Per view** — choose one cut per instance using a conservative projected
  footprint, including scale, shear and depth variation. Use hysteresis.
  Each cascade can choose its own cut. A size band approximates continuous
  local error selection, so recheck gaps and transitions.
- **Per ray** — skip empty regions, enter each occupied region once and run a
  uniform inner traversal to its exit. Compare 8³ and 16³ regions. Larger
  regions may amortize setup while wasting steps in sparse parts of an asset.

Two software implementations are worth comparing. A hierarchical DDA walks
regions front to back and descends only into occupied ones. Alternatively,
rasterize conservative bounds for groups of bricks and trace short segments
inside them. Sweep group size between the existing instance rectangle and
individual voxel splats. Count proxy triangles, fragment overdraw and
duplicate intersection work. [Hierarchical DDA in fVDB](https://research.nvidia.com/labs/prl/williams2024fVDB/fVDB.pdf#page=5)
and [Octree Rasterization](https://pubmed.ncbi.nlm.nih.gov/22778151/) are
relevant precedents.

## Scene traversal with hardware ray acceleration

First try one procedural box per instance using the existing local tracer.
This isolates the value of hardware instance traversal. Then compare a
hierarchy of occupied region boxes per asset and cut.

- Build a bottom-level acceleration structure (BLAS) per shared asset and
  cut. Reference it from a scene-wide top-level structure (TLAS) containing
  transformed instances. Instances using the same asset and cut can share
  a BLAS. Update transforms and cut references as needed. Measure builds,
  updates, memory and synchronization, including any separate cascade
  structures.
- Start one query per relevant sample with opaque depth as the limit. A box
  candidate is only a possible intersection. Verify its exact interval,
  apply fade ownership and sample the voxel field. Report the actual event
  depth if accepted. Retain the closest event and its instance and cell
  identity for material, SGGX normal and motion vectors.
- Hardware traversal can return candidates out of order. Use a stable
  independent draw per disjoint region for the region-box variant. A repeated
  candidate must reproduce its original draw. Avoid accepting the first
  reported box as the nearest hit.

Vulkan supports [shared bottom-level instances](https://docs.vulkan.org/spec/latest/chapters/accelstructures.html)
and specifies the [candidate ordering and intersection rules](https://docs.vulkan.org/spec/latest/chapters/raytraversal.html).
[ExaBricks](https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf#page=4)
is a precedent for hardware searches over volume regions. The project's
[wgpu 30.0.2 ray-query feature](https://docs.rs/wgpu/30.0.2/wgpu/struct.Features.html#associatedconstant.EXPERIMENTAL_RAY_QUERY)
is experimental and lists native Vulkan. Validate the actual backend and device.
The M1 Max software measurements cannot rank hardware traversal strategies.

## When a literal merged field might win

Try a sparse world-space chunk for a distant, mostly static group of
instances, such as a pipe rack or a stand of trees. Compare its cost to
the instanced index at the same screen coverage. Keep independently moving
instances separate, even when they share a chunk with static geometry.
Rebuild only dirty chunks and give every spatial interval a single owner,
including contributions crossing chunk boundaries.

For independent fields at the same point, add directional extinction rates
in common world-distance units. For a unit world ray direction, multiply
each local rate by the length of the inverse-transformed direction, using
its normalized local direction to evaluate the rate. Two independent 50%
layers should transmit 25% of the incident light. This follows from [multiplicative
transmittance](https://pbr-book.org/4ed/Volume_Scattering/Transmittance).

Spatial coarsening needs its own calibration against rays through the combined
source geometry, including alpha-tested cards. Simple averaging can close
holes. Test extinction-weighted colour and normal moments against retaining
separate contributors where materials or orientations differ. Measure loss
of instance sharing, motion attribution, rebake latency and seams.

## How to decide

1. Measure the ideal nearest-hit bound, then test shared screen-tile lists
   with the existing per-instance tracer if overlap justifies them.
2. Compare precomputed cuts, hierarchical DDA and brick proxies independently
   of scene indexing. Keep the original cluster shader as the quality control.
3. On an RT-capable target, compare instance boxes and region boxes against
   the fastest software path on that machine. Include acceleration structure
   updates during motion and LOD changes.
4. Test physical merging separately where per-instance motion and identity
   can be retired. Compare static groups in both benchmark scenes.

Use matched AC-powered runs in both orders. Report median and p95 incremental
and full-frame GPU times, peak bytes including scratch, and camera and shadow
work separately. Check overlap, mirrored or sheared instances, foreground
depth, grazing cards, disocclusion, streaming and zoom reversals. Reordering
instance tests can preserve the original random samples. Splitting the
optical budget into independent region draws preserves the expected first-hit
distribution but changes individual samples. Compare distributions, temporal
stability and depth order in that case.

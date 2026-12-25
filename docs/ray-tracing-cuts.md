# One ray-tracing BLAS per shared LOD cut

**Status: a research note from 20 December 2026, kept as it was written.** The first
question has since been answered on an RTX 3050 Laptop: a box per occupied block skipped a
lot of empty space, but direct draws were still fastest in every scene. See
[the results](scene-traversal.md#dedicated-ray-tracing-hardware). Indexing cuts that mix
voxel sizes hasn't been tried.

**Future experiment for a GPU with dedicated ray-tracing hardware.** Can
hardware skip enough empty space *inside* a Voxlet to pay for a more
detailed spatial index? Measure that first. Then test whether indexing a
mixed-resolution cut improves the result. Keep the production choice open.

Imagine looking through a gap in a nearby tree at a second tree behind it.
A box around the whole first tree sends the ray into the local voxel
tracer. Boxes around occupied bricks let the hardware search for relevant
bricks, potentially skipping the gap entirely. A sampled hit in the second
tree can then shorten the search for anything behind it. A ray through
stacked gratings poses the same problem.

## What to share

A **cut** selects disjoint bricks at one or more resolutions. Each occupied
part of the selected representation has one owner. A **bottom-level
acceleration structure (BLAS)** indexes those bricks in asset space. A
**top-level acceleration structure (TLAS)** indexes placed instances in
world space. Each instance supplies its transform, identity and a reference
to the BLAS for its selected cut. [Vulkan acceleration structures](https://docs.vulkan.org/spec/latest/chapters/accelstructures.html)

```text
View TLAS                         Shared asset-space indices

Linden A · transform A ──┐
                         ├──────► Linden near BLAS ──┐
Linden B · transform B ──┘                           ├──► One linden mip chain
Linden C · transform C ─────────► Linden far BLAS ───┘

Grating D · transform D ────────► Grating near BLAS ───► One grating mip chain
```

A and B can move independently. When B recedes, switch its reference to
the far BLAS and update or rebuild the TLAS as required by the backend.
Both linden BLASes can stay intact. The benefit depends on how often
instances share cuts and how long those cuts stay resident.

1. **At asset upload**, start with one fixed mip. Emit an axis-aligned box
   per occupied 4³ brick, clipped to the valid asset bounds. Map each
   primitive index to a mip and brick address in the shared voxel buffers.
   Build the BLAS on the device. All traversal methods use the same bake.
2. **For adaptive LOD**, use aligned mips with a common origin and a 2×
   edge ratio. An 8³ region of fine cells can use up to eight occupied
   fine bricks or one 4³ brick from the next mip. Deduplicate identical
   cuts across projected-size bands. Build only the distinct indices in
   use and count their memory separately from the voxel data.
3. **Per view**, select a resident cut using projected error and hysteresis.
   Keep the previous valid cut until the replacement index and all its
   mips are ready. Retire buffers after in-flight queries finish. Measure
   separate shadow selections, including off-camera casters.
4. **Later**, try recursive cuts spanning more than two mips. Check coarse
   choices against the original geometry and finest reference. Adjacent
   error scores alone can hide accumulated loss. This extension is optional.

## What happens to one ray

Start with the current view's opaque depth limit when available. Keep depth
clipping independent of the traversal choice. Trace one scene query for
the sample. A candidate box only identifies a segment worth testing.

- Apply mesh and LOD fade ownership. Intersect the candidate's exact local
  bounds and clip to the closest accepted distance. Preserve the world ray
  parameter under scale, shear and reflection. Use local segment lengths
  for extinction, then report the sampled distance in world ray units.
- Walk the occupied cells of that segment. A miss leaves the ray open.
  Report only an accepted stochastic event. For example, a hit at 16 m
  can eliminate a box starting at 25 m. A box starting at 15 m still
  needs consideration even if the query returns it later.
- Retain the nearest event's instance, mip, cell and distance for depth,
  SGGX shading and motion. Never use a sampled hit as next-frame opaque
  depth.

[Ray queries can return candidates out of order](https://docs.vulkan.org/spec/latest/chapters/raytraversal.html).
A single optical-depth budget consumed in callback order would depend on
that order. Start with independent draws keyed by sample, temporal phase,
stable instance ID, mip and cell coordinates. Repeated candidates must
reproduce the same draw. Use half-open intervals at shared faces. Compare
against a software walk with the **same keys** before trying a cheaper
independent draw per disjoint brick. When the sampling scheme changes,
compare hit probabilities, depth distributions and temporal stability.

## Starting evidence

The [forest probe](forest.md#ray-query-check-and-reproduction) on M1 Max
used a [procedural box per occupied brick](https://github.com/phayes/lodlets/blob/05f78fc/examples/forest/regions.rs)
and [independent per-cell draws](https://github.com/phayes/lodlets/blob/05f78fc/examples/forest/regions.wgsl). All
62,624 orthographic rays agreed with the CPU reference within 0.001 cell
for hit distance, with matching hits and misses. The linden had 9,296
occupied bricks and the pine had 1,350. These counts describe the fine
fields tested. Each run used one identity instance and a scalar field.

The probe has since been removed, so check out commit `05f78fc` first. Then
reproduce it on the target device after preparing the
[forest fixtures](forest.md#walk-the-ridge).

```sh
cargo run --release --locked --example forest -- --check-queries
```

This establishes a correctness baseline. Dedicated hardware performance,
mixed cuts, moving instances and full shading remain to be tested.

## Experiment order

| Comparison | Hold fixed | Question |
| --- | --- | --- |
| Depth-clipped direct traversal and scene tile lists vs one box per instance | Same uniform mip, depth, fades and sampling | Does hardware searching across instances pay off? |
| One box per instance vs one box per occupied 4³ brick | Same uniform mip and per-cell draws | Does skipping internal gaps offset extra candidates? |
| 4³ bricks vs occupied 8³ and 16³ regions | Same field, cells and rays | When does grouping reduce callback cost enough to justify more local walking? |
| Software walk vs BLAS for the same two-level cut | Identical selected bricks and error tolerance | What does hardware contribute at matched quality? |
| Fixed mip vs two-level cut, then optional recursive cuts | Same source and image-error budget | Does adaptive resolution justify more indices and LOD changes? |

Use the [mixed forest replay](forest.md), a sparse control and the same
non-vegetation assets arranged side by side and in depth. Include grazing
rays, mirrored and sheared instances, masked cards, overlapping bounds
and foreground terrain. Repeat with camera reversals across LOD thresholds,
moving instances and mip eviction. Check for holes, double attenuation,
wrong nearest hits, motion errors and shadow discontinuities.

## What would justify keeping it?

- Record GPU, driver, backend and enabled features. Confirm dedicated
  acceleration on the tested path. Run on AC power, warm up, replay the
  same poses in both method orders and report median and p95 full-frame
  and incremental GPU time. Separate camera and shadow results.
- Include TLAS updates, synchronization and cut switches. Report cold BLAS
  builds, streaming spikes, peak scratch and resident index bytes alongside
  steady-state costs. Sweep repeated instances and many distinct assets.
- In separate diagnostic runs count candidate boxes, empty intervals,
  cells visited and accepted hits per ray. Track unique resident BLASes
  and instances per cut. Use these counters to explain timing changes.

Keep the finer index only where it repeatably beats the one-box method
and the fastest software path at matched quality, including update costs.
If callbacks dominate, test larger regions. If cut churn dominates, test
fewer shared bands. Record the crossover by workload and device before
changing automatic selection. See the [scene traversal proposals](scene-traversal-ideas.md)
for the broader comparison.

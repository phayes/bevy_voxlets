# Painting proxy meshes with voxel splats

**Research proposal.** Can we paint a distant mesh from a small set of
orthographic views of the original Voxlets, cheaply enough to bake a new
tile while the scene is running?

The idea is to let adjacent triangles see the same image of the source
material. A change of triangle orientation should not create a transparent
stripe across an otherwise dense object. The final draw uses ordinary
triangles, a compact material atlas and the viewing direction. It needs
neither the source volumes nor the temporary projections.

**First experiment.** Keep the existing surface net fixed. Project one
view, paint it back onto the mesh and check coverage from that same view.
Use direct Voxlet integration to establish the target. Then produce the
same projection with additive splats. This separates two questions.

1. Can the mesh and texture reproduce an accurate source image?
2. Can splatting produce that image more cheaply than tracing?

If tracing wins the second comparison, it can still supply images to a
successful painting method. The proposed baker has not been timed.

[Projection](#make-one-projection) ·
[Material](#colour-normals-and-depth) ·
[Surface ownership](#paint-the-actual-triangles) ·
[GPU implementations](#two-gpu-implementations-to-compare) ·
[Memory](#work-and-memory-estimates) ·
[Experiments](#experiment-sequence)

## Where it fits

```text
Resident instances + coarsest Voxlet fields
    |                                |
    |  occupied cells                |  existing support pass
    v                                v
Orthographic source samples       Surface net + chart addresses
    |                                |
    |  coverage, material, depth     |  triangle, UV, entry and exit
    +---------------+----------------+
                    v
         Match source to surface
                    |
         Fit and validate material
                    |
                    v
          Indexed mesh + atlas
```

Start in [the GPU proxy experiment](proxy-meshes.md). Its existing grid
preview can remain visible while the net and material are prepared. The
[3D aggregate](aggregation.md) is a comparison. The direct path requires
no stored parent field. The same painting stage could later accept a
different proxy generator or a mesh regrouped into meshlets.

The bake takes a caller-defined tile frame and bounds. It assumes no
ground plane, preferred up direction, asset class or camera path. A
grating, a rock arch and a stand of trees should all exercise the same
code. After the inputs are resident, keep projection, fitting, validation
counters and draw publication on the GPU. CPU readback is for diagnostics.

## Why change the current bake?

[The existing chart kernel](../crates/lodlets_wgpu/shaders/proxy_bake.wesl)
assigns one square of texels to each exposed support face. Its rays follow
the face's grid axis until the first gap in the occupied run. The net
moves the corners away from the grid. Two adjacent triangles that now
look nearly coplanar can still be painted from perpendicular directions.

In the initial 41-tree inspection, the mesh covered the pale bands when
drawn solid. About 17.7% of the allocated chart texels had zero stored
coverage. Zero is valid in many places. The problem was the *location*
of the low-coverage samples. Doubling optical depth left the pattern
visible and moved total coverage at 7° from 6.6% below the reference to
13.9% above it.

A separate trial sampled three axes at the actual triangle positions.
The following are enlarged views of that grove. Error is the sum of
absolute pixel coverage differences divided by total reference coverage.
The reference uses individual Voxlets at the same coarsest mip.

| Camera elevation | Original face axis | Three axes at the triangle |
| --- | ---: | ---: |
| 7° | 31.3% | 16.2% |
| 63° | 48.9% | 48.1% |
| 90° | 43.1% | 17.0% |

These are earlier chart experiments. They establish a difficult oblique
view for the proposed projection baker. They do not establish quality at
the handoff distance, in motion or on a full region.

## Make one projection

### Choose the sampling grid

Choose a unit direction and two perpendicular image axes in tile space.
Project all eight corners of the tile onto the image axes. Cover the
resulting rectangle, including the filtering apron. Anchor the sample
grid to a stable frame so neighbouring tiles can use the same sample
positions. Crop ownership to the tile interior when publishing.

A 128 m span at 256 samples gives 0.5 m per sample. An oblique projection
can be wider. For matched-quality comparisons hold the physical spacing
fixed, record the actual dimensions and include padding in memory counts.
For fixed-budget comparisons hold the dimensions fixed and report the
resulting spacing.

Use the last entry in each placement's resident level list, matching
`coarse` in the existing baker. Include contributors crossing the tile
boundary, even when their origins are outside it. Keep one logical
placement per object during a fade. A missing source invalidates this
generation. Do not request finer mips to repair a bad paint result.

### Splat an occupied cell

A splat here is a projected voxel footprint. Its bounding rectangle
identifies candidate samples. The actual intersection with the transformed
cell determines how much material each sample sees.

1. Decode an occupied cell from the source brick. For repeated assets,
   reuse the specimen's occupied-cell or occupied-brick description.
2. Project its transformed centre and the three transformed half-edge
   vectors. On each image axis, the sum of the absolute projected
   half-edge lengths gives a conservative half-width. Include the extent
   of the subpixel sampling pattern.
3. At each candidate sample, transform the orthographic line into specimen
   space and intersect it with the cell box. Clip against the tile's
   ownership interval and any relevant layer boundaries. Reject misses.
4. Accumulate extinction times the surviving segment length. Empty cells
   contribute nothing. Projected rectangles can still generate work over
   empty space.

Use one consistent unit convention under nonuniform scale and shear.
For a unit tile-space direction `d` and the linear part `B` of the
tile-to-specimen transform, the existing field walker uses

```text
speed       = length(B * d)
local_dir   = (B * d) / speed
local_span  = (tile_exit - tile_entry) * speed
tau         = rate(cell, local_dir) * local_span
```

If the box intersection already returns distances along a normalized
specimen-space ray, the length is already local. Apply the scale once.
Use the same scalar or directional rate, packed decoding, parallel-ray
rules and half-open cell boundaries as the [field walker](../crates/lodlets_wesl/shaders/voxlets.wesl).
A line on a shared face must not charge both cells.

### Resolve opacity before spatial filtering

For a fixed subpixel line and a fixed owned interval, optical depths
add, including contributions from overlapping instances.

```text
T          = sum(tau_i)
transmit   = exp(-T)
coverage   = 1 - transmit
```

This allows additive blending or a compute reduction with no depth sort
for total opacity. It removes the need for random hit decisions in this
part of the bake. Floating-point addition can still vary slightly with
processing order.

**Two different tests catch two different errors.**

- Two 50% sheets on the same line block 75% of the light. Summing their
  alpha values would incorrectly give 100%.
- If half the subpixel lines hit an opaque wire and half see empty
  space, the pixel should block about 50%. Averaging optical depth before
  applying the exponential can make the wire almost opaque across the
  entire pixel.

Retain independent subpixel accumulators until the exponential has been
applied. Average the resulting coverage and premultiplied material.
A small cell that misses every sample can still disappear. Compare
stratified sample positions and a higher-resolution reference before
using footprint-area approximations.

## Colour, normals and depth

Start with a cheap, order-independent approximation for each interval.
Accumulate linear albedo and a symmetric normal moment alongside optical
depth. Transform the SGGX factor to the tile frame with the inverse
transpose, form its second moment and normalize its trace as in `probe`.
Average moments before compressing the principal axis and spread.

```text
C = sum(tau_i * albedo_i) / T
M = sum(tau_i * moment_i) / T
```

When `T` is zero, record known zero coverage and no material evidence.
Otherwise, spatially filter `coverage`, `coverage * C` and `coverage * M`.
Divide the material sums by the accumulated coverage where it is positive.
Keep lighting and sky colour out of the bake so the result can be relit.

An opaque red sheet in front of a blue sheet exposes the weakness of
this approximation. The eye should see red. A mixture weighted only by
optical depth can return purple in both directions.

| Material estimator | What it retains | Main cost or limitation |
| --- | --- | --- |
| Optical-depth weights | A common colour and normal distribution | Hidden material can leak through |
| A few depth slices | Coarse occlusion and front-to-back order | More scratch and interval splitting |
| Ordered integration | A reference for visible material and first-hit depth | Segment ordering and overlap handling |

For slices, split a cell's optical depth at slice boundaries. For each
slice in front-to-back order use `weight = incoming_transmission * (1 - exp(-T_slice))`,
then attenuate the transmission before the next slice. Reverse the slice
order for the opposite camera. For a precise reference, split at the
entry and exit of each contributor and combine the active extinction
rates inside each resulting segment.

Total optical depth alone cannot recover the first hit. Keep separate
depth information where needed. The first nonempty location, the expected
visible depth and a conditional hit quantile answer different questions.
A depth-resolved pass can estimate an early hit quantile by finding where
the cumulative optical depth reaches `-log(1 - q * (1 - exp(-T)))`.
If tested for vertex placement, keep that geometry experiment separate
from the fixed-mesh painting comparison.

## Paint the actual triangles

The most important constraint is **which part of a projected line belongs
to each surface**. A single flattened image of a whole tile is sufficient
only when there is one relevant interval along the line.

### Give each depth interval one owner

Rasterize the actual mesh with the same orthographic transform, depth
range and sample positions as the source. Record chart ID, UV or
barycentrics, depth and facing at each crossing. Correct winding for
reflected frames. Keep the mesh pass independent of the material being
fitted, including its current transparency.

For a first proof, use an isolated object and accept lines with one
unambiguous entry and exit. Count lines that fail this test. A nearest
depth buffer alone cannot tell whether more surfaces lie behind it.

```text
camera  ->  [ front sheet ]    gap    [ rear sheet ]  ->  sky
                   50%                      50%
```

Both sheets together should block 75%. Painting that 75% onto each
entry produces 93.75% once both surfaces are rendered. It can also
transfer the rear sheet's colour to the front.

For real tiles, try a small bounded list of sorted mesh crossings per
sample. Pair consistent entries and exits, and assign the source segments
to disjoint intervals. Paint each interval onto its entry surface for
that viewing direction. The [display shader](../crates/lodlets_wgpu/shaders/proxy_draw.wesl)
already uses front-facing entries to avoid charging exits a second time.

- **One interval.** A whole-line accumulation is usable if all relevant
  material belongs to that interval.
- **Several intervals.** Compute crossings before accumulating, or keep
  enough source depth information to split contributions later. An
  already flattened opacity image cannot be split reliably.
- **An inset shell.** Test a bounded depth apron to retain wisps just
  outside the shell. Split adjoining aprons at a shared boundary so no
  segment contributes twice. Track unassigned source mass separately.
- **No projected mesh at a covered source sample.** Mark a silhouette
  miss. Paint cannot create a fragment where there is no triangle.
- **Ambiguous crossings or list overflow.** Flag the sample, retry with
  more capacity or use the existing direct chart fit for the affected
  region. Keep the last complete mesh if validation fails. Report the
  fallback fraction.

Keep storage for depth layers sparse if only a few pixels need it. A
fast path could classify projection tiles as single interval, multiple
intervals or unresolved before choosing their accumulation strategy.
This classification is itself work to measure.

### Gather into the atlas

Start with one GPU invocation per destination texel. Reconstruct its
position from the final triangle and chart UV, including the actual
quad diagonal. Project it into each source view, then test the matching
owner and depth interval at each filter tap before combining samples.
Use a footprint that reflects projected texel area. Reject taps across a
depth discontinuity or unrelated chart. Share evidence across continuous
triangle edges where possible.

A valid observation of empty space should lower the fitted coverage.
A missing, occluded or ambiguous observation carries no weight. Track
these cases separately. Keep a confidence or accumulated-weight field
during fitting, and fill missing colour from compatible neighbours
without turning transparent regions opaque.

For comparison, let projection samples scatter to their owning UVs.
That path naturally gives more samples to faces with large projected
area, but may require reductions for competing writes and a fill pass
for unsampled texels. Gather is the simpler initial implementation.

### Fit a compact directional response

Keep the number of bake views independent of the stored channel count.
Use one shared albedo and normal distribution initially. Weight valid
observations by projected area, visibility and sampling confidence.
Avoid applying a projected-area factor twice if the sampling density
already accounts for it.

| Coverage model | Evaluation for unit view direction d in tile space | Purpose |
| --- | --- | --- |
| Scalar | A single fitted blocked fraction | Cheapest control |
| Three axes | `ax*dx² + ay*dy² + az*dz²` | Three bounded channels and a cheap blend |
| Symmetric quadratic | `clamp(dot(d, Q*d), 0, 1)` | Six coefficients, including oblique cross terms |

For three axes, minimize the weighted squared difference between
predicted and observed coverage over valid views. Bound each coefficient
to [0, 1]. Regularize toward the scalar fit when there are too few
independent observations. Validate after quantization. Keep the runtime
stochastic coverage test and sample ownership unchanged.

**An important limit of the three-channel model** is that all four body
diagonals have the same squared components. They all predict
`(ax + ay + az) / 3`. Extra projections can improve that average, but
cannot distinguish those diagonals. Compare the residuals by direction.
If they disagree systematically, test cross terms before simply adding
more cameras. A symmetric model also cannot encode different responses
for opposite directions at the same texel.

One candidate display texel uses RGB8, three coverage bytes and the
existing two-byte normal encoding, for eight bytes total. That consumes
the current 16-bit depth field. Keep depth separately through any
simplification or quality pass that reads it. Compare against the
original layout at equal total residency, including temporary data.

## Projection directions and progressive updates

Count **lines of sight** separately from **signed camera views**. For
the existing scalar and squared-direction extinction models, reversing
a line leaves its integrated optical depth unchanged over identical
bounds. Depth order and entry ownership reverse. Visible colour can change.
One projection can provide both opacity directions only when its sample
locations and owned intervals match under reversal.

| Cumulative set | New unoriented directions | Total projection axes | Signed views |
| --- | --- | ---: | ---: |
| Principal axes | X, Y, Z | 3 | 6 |
| Add body diagonals | Four sign pairs of (1, 1, 1) | 7 | 14 |
| Add face diagonals | Six sign pairs from permutations of (1, 1, 0) | 13 | 26 |

Normalize every direction. Use matched image bases on reversal, including
any required pixel reflection. Seven line projections do not guarantee
that fourteen full material or visibility passes cost the same as seven.

A possible extension to the existing [job stages](../crates/lodlets_wgpu/src/far.rs)
is to keep the grid preview or previous generation available while
building the following data.

1. Freeze the placement range, transforms, coarsest field handles and
   tile frame for the generation. Build support, vertices, charts and
   unsimplified indices on the GPU.
2. For each direction, classify mesh intervals, generate source samples,
   resolve them and accumulate material observations. Reuse the same
   projection scratch once that direction has been consumed.
3. After the three axes, resolve a complete atlas into an inactive
   destination. Publish only after coverage, ownership and overflow
   checks pass. Retain the previous draw until the replacement is ready.
4. Add diagonal views in later submissions when useful. Refit and swap
   complete generations. Never paint into an atlas being displayed.
5. Discard projections and fitting scratch after the last refinement.
   Cancel stale jobs when source geometry or transforms change. A moving
   camera alone should not require repainting a static tile.

Stream per-texel sums or small normal equations when the fit is linear.
Keeping every projection is useful for repeated optimization but raises
peak residency. Account for that choice explicitly.

## Two GPU implementations to compare

### Hardware rasterization of occupied cells

Compact occupied records once per specimen where practical. Use indirect
draws over placements and occupied records. Generate a procedural quad
per cell, evaluate the exact segment at each covered sample and add its
optical depth to a floating-point render target. Resolve coverage after
all contributors have arrived.

Start with a single accumulation channel. Add colour and moment targets
only after the opacity check. Check device support for additive blending,
precision and simultaneous attachments for the chosen formats. Compare
against a float32 compute reference on deep stacks. Do not let a depth
test discard contributions behind the first translucent cell.

This is the shortest path to a working control. Tiny quads, conservative
rectangles, overdraw and attachment bandwidth may dominate.

### Compute with projected brick lists

Bin occupied bricks into small 2D projection tiles. Start with 8×8 or
16×16 samples per workgroup. Count, prefix-sum and fill contiguous
candidate lists. Omit empty tiles and dispatch active groups indirectly.
Each group stages a batch of candidate descriptors in shared memory.
Each lane owns a sample and accumulates its own optical depth.

```text
for each active projection tile in parallel
    for each batch of bricks intersecting the tile
        cooperatively load descriptors and occupancy masks
        for each candidate cell covering this sample
            intersect the cell and clip to owned depth intervals
            add extinction times local path length
    resolve each sample and store its observations
```

Keep inactive lanes participating in workgroup barriers. Bound list
growth, record overflows and rerun affected tiles with a correct fallback.
Compare brick lists against direct cell lists and a ray per projection
sample using the existing field walker. A large brick footprint with
only a few occupied cells may favour the latter two.

Compute could save primitive setup and repeated attachment writes.
List building, divergence and redundant cell tests could erase those
savings. Projected cells much smaller than a sample are a particularly
important stress case.

### What the old splat result means

The [earlier runtime experiment](performance-experiments.md#occupied-cell-splats)
tested individual occupied-cell quads, exact intersections, stochastic
free paths, depth, shading and shadows. In the open 108 px stand on an
Apple M1 Max, the first sweep measured 9.734 ms median incremental GPU
time for splats and 2.833 ms for traversal. The camera rasterized
2,895,270 candidate fragments for 2,225,147 cell intersections.

Those are runtime measurements. The proposed baker can use fixed views,
reuse the fit across frames and accumulate opacity without sorting. It
also has to project the same source in several directions. The earlier
result makes primitive count and overdraw important measurements. It
does not establish a winner for baking.

## Work and memory estimates

These are arithmetic examples for sizing experiments. They exclude
driver padding, allocation granularity and any performance assumptions.

At 0.6 screen pixels per metre a 128 m tile viewed square-on spans
76.8 pixels. A 256×256 projection oversamples this example by about
3.3× per dimension. The earlier 52 m grove spans about 31 pixels at
the same scale. Keep enlarged inspections and actual display sizes
separate.

| Fixed 256×256 projection grids | Sample lines | Float32 optical depth | Ten float32 values per sample |
| --- | ---: | ---: | ---: |
| One | 65,536 | 0.25 MiB | 2.5 MiB |
| Three retained | 196,608 | 0.75 MiB | 7.5 MiB |
| Seven retained | 458,752 | 1.75 MiB | 17.5 MiB |
| Thirteen retained | 851,968 | 3.25 MiB | 32.5 MiB |

Ten values cover optical depth, three colour sums and six independent
moment components. Four simultaneous subpixel samples multiply these
figures by four. Streaming one projection at a time limits this portion
of scratch to a single view. Additional
storage includes crossings, sample ownership, depth slices, brick lists,
fit coefficients, validation buffers and old and new output generations.
Multiply concurrent scratch by the number of simultaneous jobs.

At eight bytes per texel, a square chart per quad has the following
payload. The two stands use the original unsimplified net counts.

| Chart | Bytes per quad | 15,130 quads | 36,802 quads | 65,535 reserved quads |
| --- | ---: | ---: | ---: | ---: |
| 1×1 | 8 | 0.12 MiB | 0.28 MiB | 0.50 MiB |
| 2×2 | 32 | 0.46 MiB | 1.12 MiB | 2.00 MiB |
| 4×4 | 128 | 1.85 MiB | 4.49 MiB | 8.00 MiB |

The current tool reserves by budget. Fewer occupied charts alone do not
shrink that allocation. Include any depth sidecar, chart padding, mip
levels, filtering gutters and unused capacity when reporting residency.
Filtered samples must never bleed into unrelated charts packed beside
one another.

A direct 4×4 chart using three directions would launch 48 nominal chart
probes per face. A 2×2 chart would launch 12. Projection painting changes
that accounting. The source image cost depends on projected footprints,
sample density and overlap. A smaller chart cuts fitting work and atlas
bytes, but leaves a fixed-resolution source projection unchanged. A
projection sample can examine many cells, so comparing its count against
the number of chart rays alone cannot predict a speedup.

## Experiment sequence

### 1. Prove a single view

Freeze the mesh, transforms, coarsest inputs, light and sampling pattern.
Begin with a uniform box, two separated sheets and a thin grating. Render
the source into the chosen orthographic sample grid with the existing
Voxlet integrator. Transfer the result to charts and render the mesh from
the same direction. Check the source projection, the assigned targets
and the final raster separately. Record unresolved samples rather than
excluding them from the final image score.

Repeat with additive cell splats at identical sample positions. Compare
the two source images before changing the mesh or fitter. Add a reflected
instance, a sheared instance, overlapping volumes and neighbouring tiles
with a shared boundary. Verify both raw and packed source fields.

### 2. Measure angular generalization

Use the 41-tree grove, 151-tree stand and a non-vegetation control with
both side-by-side and overlapping objects. Include a two-colour layered
object and an overhang. A future card-derived Voxlet should use its
already baked extinction, without applying its original alpha a second
time.

- Compare individual Voxlets, the original chart bake, the prior three-axis
  chart fit and projection painting. Include the 3D aggregate when
  evaluating replacement of the whole distant LOD.
- Start with 2×2 charts. Compare 1×1 and 4×4 independently of projection
  resolution. Hold the triangle and chart topology fixed.
- Try 3, 7 and 13 projection axes. Keep 7°, 63° and overhead as diagnostic
  poses. Reserve independent azimuths and elevations between bake
  directions for validation. An axis-aligned overhead image is a training
  view if vertical projections were used.
- Compare scalar coverage, three bounded channels and a richer fit only
  where angular residuals warrant it. Change depth layering separately.
- Evaluate at intended display size, under slow pans and during the
  mesh handoff. Repeat with another light and an opaque object crossing
  the shell. Inspect seams, visible holes and depth ordering.

### 3. Diagnose remaining errors

For reference coverage `R` and proxy coverage `P`, report both
`sum(P - R) / sum(R)` and `sum(abs(P - R)) / sum(R)` per view.
Report absolute excess on empty references. Opposite errors can cancel
in the signed score. A fuller-looking crown can still be wrong.

| Symptom | Measurement | Next experiment |
| --- | --- | --- |
| Lost outer detail | Reference coverage outside the solid silhouette | Change support or vertex placement |
| Pale bands inside the mesh | Error near chart boundaries and changes of bake axis | Check ownership, projection sampling and filtering |
| Correct area, wrong gaps | Spatial error, gap leakage and silhouette overlap | Increase spatial samples or separate depth intervals |
| Wrong colour after orbiting | Premultiplied colour and visible-depth error | Compare depth slices with ordered integration |
| Good camera fit, bad relighting | Normal moments and rendered error under new lights | Revisit the fitted normal distribution |
| Flicker during motion | Reprojected coverage change and worst frame at handoff | Check stable sample positions, filtering and ownership |

Compare first-hit depth where both paths cover a sample and separately
count uncovered samples. For translucent layers also compare depth
distributions or cumulative blockage at several depth planes. Report
unmatched mass, invalid crossings, rejected samples and fallback tiles
alongside every image score.

If residuals remain, try a bounded repaint pass. Render the fitted mesh
into the original projection views, attribute signed residuals to the
responsible visible texels and update their fit conservatively. Keep the
original material if held-out error rises. Avoid using a blanket opacity
boost to compensate for missing geometry.

### 4. Time candidates only after GPU clearance

Use the existing single-region replay once cleared, on external power.
Match projected quality and residency conditions. Record the adapter,
source counts, grid dimensions, placement overlap and GPU contention.

Measure preparation and binning, mesh crossings, source projection,
material resolve, atlas fitting, validation and publication separately.
Report median and p95 time to the first usable result and to the final
fit, frame impact while baking, steady draw cost, overdraw, refresh
frequency and peak simultaneous allocations. Include failed attempts,
synchronization, list rebuilds and temporary coexistence with old tiles.

A useful lower bound on the number of visible frames needed to repay
a bake is `extra bake cost / saved draw cost per frame` when the saving
is positive and both costs use the same units. Check that estimate
against actual tile lifetimes and measured frame impact under concurrent
work. The ratio alone cannot predict queue overlap or frame stalls.

## How to decide

- **Keep projection painting** if it reduces the interior and oblique
  errors at the desired handoff scale without unacceptable silhouette,
  depth, relighting or temporal regressions. Choose the cheapest source
  producer that reproduces the required projection quality.
- **Keep the simpler direct charts** if comparable quality is attainable
  without the projection scratch and extra work.
- **Change geometry first** if unrepresented silhouettes or tangled depth
  intervals dominate. Preserve the original geometry as a control when
  testing optical-depth-weighted vertex placement.
- **Defer meshlet conclusions** until the unsimplified mesh passes. A
  later clustering pass can consume the published streams, but must
  preserve chart addresses, shared boundaries and interval ownership.

The central question is whether a small collection of shared projections
can replace repeated sampling of the source at every face while preserving
the appearance of the individual Voxlets. A useful outcome could be the
painting method, the splat producer, both, or neither.

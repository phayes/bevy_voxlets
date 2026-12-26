# Projection painting on a fixed surface net

> **A record of an experiment.** Far meshes are still painted this way, but the capture program was
> removed with the [original renderer](old-path.md), which had written its trees. To run its
> commands, check out commit `05f78fc`.

**Status** — Projection painting is the selected far LOD. These early
image checks isolate the material fit on a fixed mesh. See the later
[Wooded Ridge comparisons](wooded-ridge.md#faster-projection-baking) for
batched tracing, preview scheduling, GPU times and memory use. The normal
plugin defaults and Voxlet asset format remain unchanged.

[Proposal](projection-painting.md) · [Proxy study](proxy-meshes.md) ·
[GPU passes](../crates/lodlets_wgpu/shaders/paint.wesl) ·
[Host scheduling](../crates/lodlets_wgpu/src/far/paint.rs) ·
[Captures](https://github.com/phayes/lodlets/blob/05f78fc/tools/proxies/src/bin/painting.rs)

The [Wooded Ridge study](wooded-ridge.md) takes the 1×1 projection-only
candidate into Bevy, then varies support spacing and material resolution
independently across 4,219 trees.

## Decision for the next test

Carry forward **seven views with a quadratic coverage fit**. Try a single texel
per face first for the far field. At 0.5 m projection spacing that fit cuts mean
coverage error from 20.71% to 16.56% across the tree scenes. It skips direct
chart baking and uses half the display atlas bytes of the 2×2 direct control.
Keep the 2×2 direct control, the hybrid and the denser projection as comparisons.
All three source producers remain candidates until timing.

The main reservation is **overhead quality**. The one-texel fit raises overhead
error from 13.80% to 20.22%. The hybrid keeps it at 14.54% by using the direct
charts as a prior. Under magnification, the one-texel version also shows facets
and loses some stem contrast. Keep it at a distant handoff for now.

## Five experiments

1. Use the same inward net for all materials. Start with a single overhead
   projection from directly traced Voxlets. The average overhead errors were
   18.74% for this view alone and 13.95% with a direct prior. The latter
   preserves unobserved directions. An accurate source image alone does
   not guarantee an accurate reconstruction.
2. Fit the original three coefficients with three axial views, then add the
   four unoriented body diagonals. The latter all have identical squared
   components, so the fit can change their average but cannot tell them apart.
3. Compare projected instance bins and bidirectional field traversal, raster
   splats of occupied cells, and compute lists of occupied 4³ bricks. Audit
   every owned interval against an independent unbinned field walk.
4. Add three signed cross terms to distinguish the diagonals. Clamp the
   quadratic coverage evaluated in the viewing direction before the existing
   stochastic coverage test. This improves oblique views without another
   projection or changing the geometry.
5. Vary chart size independently of projection spacing. One texel per face
   loses 0.28 percentage points against four with the same 0.5 m projection
   grid and quadratic fit. Finer projections at ⅓ m help both chart sizes.

### Image measurements

Two deterministic fixtures contain 41 and 151 placements of the same linden
and pine assets. Each covers a 52 × 32 × 24 m tile with 80 × 48 × 36 support
cells. A third fixture uses a solid box, a thin sheet and a slotted grating.
These are controlled proxy tests. A full regional replay remains to be checked.

The reference draws individual coarsest fields at the same transforms. Each
row below averages the two tree scenes equally, then seven camera elevations
of 7°, 23°, 35°, 48°, 51°, 63° and 90° with varying azimuth. Captures use
0.6 px/m, 4× MSAA and 12 stochastic phases. The 35° camera is near a bake
diagonal. The oblique column averages only 23°, 48° and 51°. One extra
23° view uses a second light. Inspection renders use six phases and closer
framing. No elapsed times enter the results.

| Method | Bias | Coverage error | Oblique | Overhead | Depth MAE | Pan error | Bytes/face |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct 2×2 | −4.57% | 20.71% | 22.97% | 13.80% | 1.30 m | 22.94% | 32 |
| Three views, three coefficients, 2×2 with prior | −4.70% | 20.46% | 22.51% | 13.95% | 1.30 m | 22.65% | 32 |
| Seven views, three coefficients, 2×2 with prior | −0.22% | 18.16% | 19.11% | 15.59% | 1.31 m | 21.46% | 32 |
| Seven views, three coefficients, 2×2 alone | +0.54% | 18.09% | 18.13% | 19.88% | 1.37 m | 21.30% | 32 |
| Seven views, quadratic, 2×2 with prior | −0.93% | 15.85% | 16.16% | 14.54% | 1.32 m | 18.20% | 64 |
| Seven views, quadratic, 2×2 alone | −0.17% | 16.28% | 15.63% | 19.72% | 1.39 m | 18.14% | 64 |
| Seven views, quadratic, 1×1 alone | −0.14% | 16.56% | 15.78% | 20.22% | 1.39 m | 18.86% | 16 |
| ⅓ m spacing, quadratic, 2×2 alone | −1.70% | 15.47% | 14.97% | 18.60% | 1.34 m | 16.36% | 64 |
| ⅓ m spacing, quadratic, 1×1 alone | −1.78% | 15.94% | 15.35% | 19.28% | 1.36 m | 17.13% | 16 |

Coverage error is the sum of absolute coverage differences divided by reference
coverage. Bias keeps the sign. Depth compares conditional mean hit depths,
weighted by common coverage. Pan error measures the difference between proxy
and reference coverage changes over four successive 0.25 px shifts at 35°,
divided by summed reference coverage. It includes stochastic sampling noise.
These percentages describe image quality. Frame time and throughput remain unmeasured.

The direct, hybrid 2×2 and projection-only 1×1 fits give 25.91%, 20.09% and
21.15% error in the open grove and 15.52%, 11.61% and 11.96% in the dense
stand. Under the second light their mean premultiplied linear RGB errors are
1.58%, 1.27% and 1.40% of full-scale reference-covered colour. The score
removes the known background after 8-bit display conversion and is approximate.
At closer inspection distances the same three fits score 24.61%, 22.90% and
27.47% coverage error in the grove. The apparent advantage depends on distance.

The control has 10.67% coverage error and −10.67% bias for the direct and
seven-view variants. The projection audit finds 8.32% mean unassigned
coverage over the seven source axes. No texture can create fragments outside
the mesh. The source and camera grids differ, so the figures describe two
separate measurements.

### Source and ownership checks

| Fixture at 0.5 m | Nonempty lines | Rejected lines | Kept intervals | Unseen 2×2 texels after 3 / 7 views | Unassigned coverage |
|---|---:|---:|---:|---:|---:|
| Grove | 16,902 | 12 | 27,709 | 444 / 16 of 60,520 | 3.53% |
| Dense | 27,623 | 43 | 73,121 | 885 / 28 of 147,208 | 1.99% |
| Control | 9,548 | 0 | 9,941 | 364 / 0 of 15,240 | 8.32% |

Unassigned coverage compares the full bounded source line against the union
of owned spans, averaged by projection. A line with invalid winding, a bad
depth pair or more than 32 crossings supplies no evidence. A valid empty
observation has weight and zero alpha. With no prior and no evidence, a
texel is transparent. No layer, cell, bin or numerical overflow occurred in
these fixtures. The ⅓ m grid left no unseen texels in either tree scene,
although 140 and 398 nonempty lines were rejected respectively.

At 0.5 m, the largest absolute per-interval opacity differences from the
unbinned reference were 0.0000001 for projected rays, 0.0000511 for raster
splats and 0.0000721 for brick lists. At ⅓ m, the two alternative producers
peaked at 0.0001377 and 0.0001542. Colour is a separate approximation.
Tracing estimates competing first hits from both ends. The unordered paths
weight albedo and transformed SGGX moments by optical depth. Hidden colour can
leak through. At 0.5 m their one-texel fits both reached 16.56% coverage
error with 1.72% linear RGB error against 1.69% for tracing.

## GPU data flow

- The support pass reads the last resident mip, keeps three blocked fractions
  per cell and estimates the early conditional hit quantile at 20%. A shared
  vertex can shift up to 0.35 cells, bounded by local thickness. Thin runs,
  tile borders and any triangle at risk of folding retain protection.
- Rasterize the actual triangles in a world-anchored tile frame. Pair up to
  16 intervals per line. Extend each into a small apron, clip at tile bounds
  and split overlaps at the midpoint. Recycle this storage after each view.
- Trace against projected instance lists, rasterize compacted occupied cells
  with fixed-point sums, or intersect cells from 8×8 projected brick lists.
  All use the same line positions, half-open boundaries and transformed path
  lengths. Cell overflow retries the whole projection with direct rays.
  Brick-list overflow retries only affected bins.
- Gather four taps at each actual chart position. Require a matching owner
  or an adjacent face with compatible depth and a shared lattice vertex.
  Fit weighted coverage with bounded steps and regularization. The axial
  model uses RG32Uint. The quadratic uses RGBA32Uint with three signed bytes
  in the third word. The remaining padding is included in the byte counts.
- An immutable texture can be published after each projection. The quadratic
  fit requires seven views. The mesh streams, chart IDs and indirect commands
  survive unchanged. Drawing uses no source field or projection buffers.
  A later meshlet pass must preserve those chart addresses and boundaries.

With a 65,535-face budget, the 1×1 quadratic atlas allocates 1 MiB, the 2×2
direct atlas 2 MiB and the 2×2 quadratic atlas 4 MiB. The dense fixture
uses 36,802 faces. At 0.5 m the 1×1 projection scratch allocations are
18.42 MiB for rays, 42.55 MiB for splats and 21.79 MiB for bricks. With 2×2
charts they are 33.42, 57.55 and 36.79 MiB. These are allocated buffers and
attachment sizes for one painting job. They exclude source fields, geometry,
display atlases, uniform bindings, driver padding, diagnostic copies and
earlier support scratch. There are 69,299 projection samples at 0.5 m and
153,963 at ⅓ m, including padding. Only one projection stack is live at once.

## Reproduce

Run from the repository root. The control
works without external assets. The tree cases read the two local files
listed in the capture binary under `bakes/ridge`. The full test suite also
uses the local `bakes/forest` fixtures. The analysis requires NumPy.

```sh
cd tools/proxies
cargo test --locked --lib
cargo test --locked --lib -- --ignored --test-threads=1
cargo run --locked --bin painting -- control check
for scene in grove dense control
do
    cargo run --locked --bin painting -- "$scene"
    cargo run --locked --bin painting -- "$scene" solo
done
python3 quality.py
for scene in grove dense
do
    cargo run --locked --bin painting -- "$scene" solo fine
done
python3 quality.py fine grove dense
```

The default run uses one fixed mesh per chart size. `z` and `zonly` use the
overhead view. `three`, `seven` and `full` include a direct prior. Their
counterparts `trio`, `pure` and `quad` ignore it. `full` and `quad` use six
coefficients. `cells` and `bricks` compare the three-coefficient outputs
without a prior. The suffix 1 or 2 denotes chart side. The `solo` run skips
the entire direct chart kernel and generates `ray`, `splat` and `brick`
quadratic outputs. All 88 traced solo captures at standard spacing matched
the corresponding no-prior colour and coverage/depth files byte for byte.
`fine` changes projection spacing only. The diagnostic `audit` option skips
image captures. These commands collect no performance samples.

## Follow-up

The [Ridge viewer](wooded-ridge.md) compares direct rays, projected
brick lists, cell splats and queued tracing. It pairs the projection-only
fit with an independently sized support lattice. The ⅓ m variant above
buys a modest quality improvement with more than twice as many projection
samples. Its value in scenes with higher projected density remains open.

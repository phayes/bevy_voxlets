# Early alpha review

Start with one public workflow. A Bevy application should be able to bake an
opaque mesh or a cutout, share it across instances and zoom through the
transition without losing depth or directional shadows. The [handoff demo](../examples/handoff.rs)
is the smallest reproduction. Treat the [far mesh](proxy-meshes.md) as a
separate preview until an application can use it without the Ridge viewer.

## Before inviting testers

Track release evidence and the versioned Git tag in [#16](https://github.com/phayes/bevy_voxlets/issues/16).

1. **Set the release boundary.** The workspace is [dual-licensed](../README.md#license)
   under MIT or Apache 2.0. Choose a Git tag for the first alpha. The crates
   currently have `publish = false`. The asset format is version 1. Say
   explicitly when a future change needs a rebake.
   Check attribution before distributing any example assets. The small
   demo generates its own.
2. **[Verify installation](https://github.com/phayes/bevy_voxlets/issues/14).**
   Run [CI](../.github/workflows/ci.yml) on a clean checkout. Build the
   [consumer example](implementation.md#add-to-a-bevy-app) outside this
   workspace. Run the [native checks](implementation.md#validation-commands)
   on the intended backend. Metal on M1 Max is the current reference.
   [Qualify Vulkan and DX12](https://github.com/phayes/bevy_voxlets/issues/15)
   independently before claiming support for either backend. The
   [results so far](implementation.md#graphics-backends) list what still
   needs checking.
3. **[Test live asset and handoff changes](https://github.com/phayes/bevy_voxlets/issues/13).**
   Target Bevy 0.20.1 with one deferred camera, MSAA off, directional
   cascades and matte opaque or masked materials. We recommend TAA.
   Exercise asset removal, hot reload,
   delayed uploads and replacement of an active near subtree. A missing CPU
   asset or an oversized encoded fallback mip keeps the near mesh visible.
   For a standalone voxel with no near sibling, watch
   `VoxletStats::missing_instances` and supply a smaller coarsest level.
4. **Publish the limits with the build.** Keep the [moving image results](visual-quality.md)
   and [frame costs](implementation.md#release-gpu-replay) visible. Check
   light leaks, excess coverage, edge-on cards and shadow noise at the
   intended handoff. The 108 px scene has not met the original 2 ms
   incremental p95 goal. Report full peak residency including uploads,
   masks, lists and cached shadows separately from the 128 MiB field budget.

## Verification record

- [Linux CI run 50933550366](https://github.com/phayes/bevy_voxlets/actions/runs/50933550366)
  passed both jobs on [991d450](https://github.com/phayes/bevy_voxlets/commit/991d4501ccb9cf0f45ad4a5c38d57ec17a574d6c).
  The isolated app compiled with plugin defaults and with `gpu-bake`.
  The same app compiled on macOS using the public Git revision. Repeat
  `python3 tools/ci/consumer.py --rev TAG` with the release tag when available.
- The [lifecycle checks](implementation.md#asset-replacement-and-streaming-checks)
  passed on the M1 Max. A failed file reload retained the prior field.
  In the Metal check, both an opaque rock and a masked card regained mesh
  coverage during an asset gap. Two instances then shared one upload per
  refinement across three eviction cycles. Changing bounds, occupancy and
  mip count under one handle invalidated both the field and cached cascade.

## Public API migration

[Issue 8](https://github.com/phayes/bevy_voxlets/issues/8) changes Rust
names. Update imports, queries, material assets and extension registrations.
There are no compatibility aliases. Bake `.voxlets` files
again if they were made before the format was reset to version 1.

| Old | New | Use |
| --- | --- | --- |
| `NearFoliage` | `VoxletHandoff` | Attach to the voxel entity and point to its near sibling. |
| `FoliageMode` | `VoxletHandoffMode` | `Auto`, `Mesh` or `Voxels`. |
| `FoliageMaterial` | `VoxletFadeMaterial` | Extend an opaque or masked Bevy `StandardMaterial`. |
| `FoliageFade` | `VoxletFade` | Material extension installed by `VoxletsPlugin`. |

`VoxletHandoff::for_camera` still uses a one-pixel finest cell and 10%
hysteresis. `new` measures projected diameter. `with_fade` uses the same
units as the midpoint. Every near mesh must use the extension and reserve
`MeshTag` for it, or the subtree switches as a unit without a fade.

## General-purpose audit

| Area | What the implementation assumes |
| --- | --- |
| Authoring | [Both bakers](../crates/voxlets_bake/src/lib.rs) accept indexed triangles, materials and affine placements. [Tags](../crates/voxlets_bake/src/options.rs) are caller-defined. The default includes all geometry with scalar extinction. Directional rates and alpha testing also apply to screens, fences and other thin surfaces. |
| Inputs | The [Bevy adapters](../src/bake.rs) accept CPU-readable triangle lists and explicit RGBA8 mips. The [fixture CLI](../tools/bake/src/main.rs) still knows RAMI wood, foliage colours and Procgena card filenames. Use the library for arbitrary models. |
| Placement and animation | [Extraction](../src/prepare.rs) uses current and previous affine transforms. Wind, branch grouping, terrain and species rules stay in examples. A baked field cannot follow vertex deformation within one instance. |
| Traversal | Bounds, overlap, projected cell size, occupancy and optional error scores drive selection. [Auto](scene-traversal.md) chooses direct draws or shared lists independently per view. Traversal changes reuse the same bakes. |
| Shading | Albedo and SGGX normals come from accepted samples. The [deferred shader](../crates/voxlets_shaders/src/render.wesl) uses fixed 0.82 perceptual roughness and [fixed material words](../src/prepare.rs) including zero emission. Track non-matte materials in [#7](https://github.com/phayes/bevy_voxlets/issues/7). |
| Shadows | The near shader honours the source alpha cutoff. The camera and light each evaluate complementary ownership. Light phase is fixed and shadow LOD is independent. The draw loop covers directional cascades. Shared point and spot maps need [#6](https://github.com/phayes/bevy_voxlets/issues/6). |

The [headless check](../examples/check/materials.rs) compares an opaque
rock and a cutout sprig with ordinary Bevy materials. The sprig uses
a 0.75 cutoff and background alpha above 0.5 to catch accidental use of
the extension's pipeline cutoff. Four intermediate frames, including a
reversal, must match the selected endpoint at every camera and shadow
pixel. Swapping the extension out during a fade and restoring it at the
mesh endpoint must restore full coverage. This checks ownership. Image
fidelity against the underlying geometry is a separate [quality test](visual-quality.md).

## Retired experiments

The [last revision with the original controls](https://github.com/phayes/bevy_voxlets/tree/3674bb2)
preserves the code and replay scripts. Remove the `VoxletExperiment` resource
from apps. Use `VoxletSettings` for the retained policies.

| Retired runtime control | Reason | Current comparison |
| --- | --- | --- |
| `Splat` | [Exact occupied-cell quads](performance-experiments.md#occupied-cell-splats) took over 3× the median GPU time at 108 px. | `PerInstance` with empty-space skipping. |
| `Tiles` | [Per-object compaction](performance-experiments.md#current-frame-occlusion) cost 2.11 ms behind barriers versus 1.84 ms for clipping alone. | Keep opaque clipping. `TileLists` shares the closest hit across objects in overlapping views. |
| `Clusters`, `CachedClusters`, `ClusterTable` | [Mixed forest](forest.md) medians remained above ordinary traversal even after amortizing decisions. | `Cuts` with a nonzero tolerance uses precomputed adjacent-mip decisions. The choice rule differs from the old controls. |

In the examples, use `--method instance` for the former `depth` and add
`--no-depth-clip` for `trace`. Try `--method cuts --cut-tolerance 0.05`
for approximate substitutions. The default tolerance is zero.

## Keep out of the alpha contract

- Keep the analytic reference, CPU baker and GPU comparisons. They check
  coverage, corruption, transforms, lighting and replay consistency.
  Keep the [independent hierarchy](matched-cuts.md) and [aggregate study](aggregation.md)
  behind study features. Whole mips usually won at matched quality.
  Aggregate reference code still checks the direct far bake.
- Keep ray queries explicitly selectable only. They were slower than direct draws
  [on ray tracing hardware](scene-traversal.md#dedicated-ray-tracing-hardware).
  Further experiments are in [#1](https://github.com/phayes/bevy_voxlets/issues/1).
  Keep pass overrides and counters for diagnosis. Revisit the remaining
  settings in [#5](https://github.com/phayes/bevy_voxlets/issues/5) and
  handle dense-view overflow locally in [#11](https://github.com/phayes/bevy_voxlets/issues/11).
- Archive the old continuous, fixed-mask and Stage 4 viewers as historical
  comparisons once their image checks are covered by the current harness.
  The separate [height and thickness experiment](wooded-ridge.md#mesh-only-verification)
  has already been removed.
- **[Far mesh preview](https://github.com/phayes/bevy_voxlets/issues/12).**
  The GPU baker and draw pass live in `tools/proxies` and
  currently need a private Pecania checkout. The `far-mesh` feature provides
  camera ownership only. Before including this path, make its dependencies
  obtainable, separate client group management from the demo and test
  invalidation, cancellation, eviction and fallback during progressive
  baking. Resolve shadow ownership and guard against simultaneous
  near and far fades. Recheck moving views, peak memory and time to first
  usable mesh. Keep queued projection tracing and direct reference rays.
  The slower [cell splat and brick-list producers](wooded-ridge.md#cost-to-generate-70-groups)
  can stay in the comparison harness. Future meshlet work can follow.

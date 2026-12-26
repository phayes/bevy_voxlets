# One LODlets system, four APIs

## Bottom line

**Build one LOD system with four APIs, one renderer and one baked model
format, `.lodlets`.** WESL and Rust work independently. The wgpu crate uses
both, and the Bevy plugin integrates that renderer.

**Retire the standalone meshlet and voxlet renderers and the `.voxlets`
file format.** Keep meshlets, voxlets and far meshes as representations
within LODlets. A model can still use only triangles, only voxels or a mix.
Shader authors can import individual functions and build their own pipeline.

**Start with a custom renderer that draws one tree.** The application owns
the buffers, compute dispatch, vertex and fragment shaders, depth and lighting.
It imports our LOD and sampling functions. Moving the camera through the switch
must leave every sample assigned to exactly one representation. That example
will tell us which functions and data layouts we actually need to publish.

| I want to… | I reach for… | LODlets provides |
| --- | --- | --- |
| Write my own selection and rendering shaders | WESL package `lodlets`, distributed by `lodlets_wesl` | LOD decisions, sample ownership, geometry and voxel access, surface and motion helpers |
| Write a tool or plan a scene without a device | Rust crate `lodlets` | Model data, `.lodlets` I/O, bake plans, CPU voxel baking, spatial queries and LOD policy |
| Integrate with my wgpu renderer | `lodlets_wgpu` | GPU baking, uploads, streaming and a frame I can record in stages |
| Draw models in a Bevy app | `bevy_lodlets` | Plugin, assets, components, materials, cameras and render scheduling |

```text
   lodlets_wesl                     lodlets
   Shader functions                 Rust data and decisions
          │                            │
          └──────────────┬─────────────┘
                         ▼
                    lodlets_wgpu
                    GPU execution
                         │
                         ▼
                    bevy_lodlets
                    Bevy integration
```

**Make a clean API break.** Replace the five current LODlets library crates
with these four under `crates/` in a virtual Cargo workspace. Retire
`lodlets_core`, `meshlets` and `voxlets` as packages. Update our callers
alongside each change. Omit compatibility wrappers, legacy readers and
conversion tools. Keep the existing rendering algorithms as the baseline.

## What one system means

Use one model, one set of object and view IDs, one rule for sample ownership
and one frame lifecycle. The [existing part policies](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/config.rs#L13)
already describe the three common cases.

| Part policy | Example | Work the model needs |
| --- | --- | --- |
| `[meshlets]` | A tree trunk | Build and draw triangles. Skip voxel baking for this part. |
| `[voxlets]` | A tree always seen from afar | Bake and stream voxel levels. Omit meshlet tables. |
| `[meshlets, voxlets]` | Leaves | Bake both and share samples through the transition. |

A whole model can use any one of these policies. A shared voxel set can also
replace several parts in the distance. A far mesh can cover a group of objects.
All of these use the same model API and renderer.

Keep separate internal modules where the algorithms differ. Publish individual
operations that an application can use, such as tracing a voxel field or
inspecting a meshlet error bound. Drop the requirement for separate setup,
settings, scheduling, dependency trees and end-to-end guides for each
representation. The API boundaries follow what the caller wants to control.

## Implementation

All six steps are implemented. Start with the [four guides](../README.md#choose-an-api).
The [validation commands](implementation.md#validation-commands) exercise the
workspace and build each guide as a separate application.

| Integration | Where to see it working |
| --- | --- |
| Custom selection, bindings and shaders | [Tree pipeline](../crates/lodlets_wesl/examples/custom_pipeline) and [shader import tests](../crates/lodlets_wesl/tests/toolkit.rs) |
| Reading, validating and saving mixed assets in Rust | [File tests](../crates/lodlets/tests/model_file.rs) and [CPU guide](rust.md#read-and-write-lodlets-files) |
| CPU planning and decisions at three distances | [Model planner](../crates/lodlets/examples/plan.rs) |
| One renderer for all three part policies | [Staged recording](renderer.md#insert-work-between-stages), [single-representation scenes](../crates/lodlets_wgpu/tests/single) and [streaming tests](../crates/lodlets_wgpu/tests/streaming.rs) |
| Bevy assets, cameras, custom materials and shadows | [Model viewer](../crates/bevy_lodlets/examples/model) and [image comparisons](../crates/bevy_lodlets/examples/check) |

### Rendering checks on Metal

The [forest example](../crates/lodlets_wgpu/examples/lodlets_renderer) rendered
the same 1,600 trees with 30 far meshes on an Apple M1 Max. The PNG matched
the one from `cd8c0ec` byte for byte.

For a separate timing comparison, temporary copies of both revisions drew
the trees at 1280 × 720 with far grouping off. Each run warmed up for 20 frames,
then measured 64 frames per view, waiting for the GPU after each frame. The
table gives the two median frame times from running the revisions in both
orders with the workspace development profiles.

| View | Before (ms) | After (ms) | Mean bytes uploaded per frame, both versions |
| --- | --- | --- | --- |
| Fixed | 13.98, 13.92 | 13.95, 13.94 | 91,444 |
| Moving | 12.70, 12.72 | 12.65, 12.74 | 89,492 |

Both versions used 3,278,936 bytes for voxels. Draw lists used 256 fewer
bytes after the change in both views. On a separate 64-tree scene, reducing
the far mesh budget evicted three of four groups. Restoring it rebuilt all
three with the same peak far mesh memory of 99,601,012 bytes and identical
final images. Every run reported zero missed draws. These measurements apply
to this device and workload.

Both single-representation tests use the same library build. A clean
`cargo build --locked --offline -p lodlets_wgpu --lib -j 4` took 195 seconds
with cached sources and other checks running. The [streaming tests](../crates/lodlets_wgpu/tests/streaming.rs)
report the following costs with `--ignored --nocapture --test-threads=1 plain_`.

| Model | Draw list bytes | Loaded voxel bytes | Final frame upload bytes |
| --- | --- | --- | --- |
| Meshlets only | 1,638,912 | 0 | 4,416 |
| Voxels only | 768 | 3,278,936 | 2,292 |

Setup includes shader compilation and pipeline warmup. It excludes opening
the adapter and baking the fixture. Running the two cases in separate
processes in both orders gave 113–364 ms for meshlets and 279–4,001 ms for
voxels. The variation makes these times unsuitable for ranking the policies.

## What the review found

The [earlier reorganization](lodlets-plan.md) made it possible to use meshlets
and voxlets independently of Bevy. The next split runs across those crates.
These findings refer to `7c2d141`.

| Finding | Why it matters |
| --- | --- |
| **Three renderers implement the same lifecycle.** The [meshlet renderer](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/src/renderer.rs#L138) gives voxels zero samples. The [voxlet renderer](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/renderer.rs#L133) gives them all samples. Both have their own settings, objects, frame preparation, recording and feedback. | The two wrappers total 539 lines. The larger saving is maintaining one contract for object identity, camera history, sample ownership and feedback. |
| **A voxel-only model already fits in `.lodlets`.** [`ModelFile::from_voxels`](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/gpu/file.rs#L245) builds a single part with no triangle placements. A [round-trip test](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/tests/combined/mod.rs#L706) exercises it. | The second format can go away without redesigning the model layout or losing voxel-only assets. |
| **Custom shading already works.** The [wgpu example](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/examples/lodlets_renderer) supplies its own entry points for all three representations. [The guide](renderer.md#write-the-shaders) explains how. | The missing example is an application that also owns selection, bindings and draw scheduling. Changing the G-buffer alone doesn't prove that. |
| **The choice of representation is hard to reuse.** [Rust](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/handoff.rs) settles clear cases. [`share.wesl`](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/shaders/share.wesl) resolves transitions by reading [voxel pass globals](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/shaders/levels.wesl). | The central hybrid calculation is a private function. A shader author must adopt the pass's tables or reproduce the formula. |
| **The shader distribution brings along the asset pipeline.** Each library has a build script. [The combined one](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/build.rs) packages WESL and builds import, handoff and far-mesh programs even with default features off. | An independent shader client pulled in glTF, image decoding and Rayon. Conversely, a Rust tool doing model planning builds shaders. |
| **The GPU flag also hides useful CPU work.** Examples include [meshlet planning](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/src/plan.rs), [scene history](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/scene.rs) and [tile traversal](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/walk.rs). | The no-default build already avoids wgpu. The next step is to expose the useful decisions without requiring GPU objects as inputs. |
| **The combined renderer controls the frame.** [`prepare`](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/frame.rs#L338) spans roughly 800 lines. [`record`](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/frame.rs#L1149) sequences selection, depth copies, draws, visibility retests and reports. | `Canvas` lets an app supply attachments. An app that needs to insert work between these stages has to reach below the combined renderer. |
| **Bevy conventions reach into general shaders.** [Meshlet selection](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/shaders/pick.wesl#L383) writes [Bevy's mesh row](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/shaders/drawing.wesl#L197). [View uniforms](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets_core/shaders/view.wesl) assume Bevy's field order. | The dependency tree can be free of Bevy while a Bevy update still requires changes to the general renderer. |

I checked the shader boundary from a temporary Cargo project outside the
workspace. With `lodlets` default features off and the WESL compiler, I compiled
four new shaders to WGSL. A normals pass pulled in 12 resource bindings for
meshlets, 6 for voxels and 10 for far meshes. A shader using only
[`volume_pixel`](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets_core/shaders/handoff.wesl) pulled in zero.
These counts depend on the functions called. They show why a renderer that
already has its own view and object buffers needs a second way in.

Across the four non-Bevy libraries, 187 tests passed with all features enabled
and 120 were ignored. I also ran the library tests with defaults disabled,
the import tests and the CPU bake contract tests. This review didn't run
native rendering or measure frame times.

## One baked format

Use `.lodlets` for every baked model. Rebuild existing `.voxlets` assets
from source. The two formats have different headers and section tables,
so changing the extension alone won't work.

The Rust toolkit owns `ModelFile` and all `.lodlets` I/O. Use Pecania with
default features off for meshlet records and validation. The shader toolkit
enables Pecania's `shaders` feature and the wgpu toolkit enables `workgroup-gpu`.
Test saving a one-part CPU bake and round-tripping a mixed model without
compiling WESL or wgpu.

| Area | Change |
| --- | --- |
| File I/O | Remove the [`.voxlets` signature and section kinds](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/stored.rs#L11), [standalone reader and writer](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/stored.rs#L217), `Voxels::write` and `Voxels::decode`. Route all baked file I/O through [`lodlets::ModelFile`](../crates/lodlets/src/file.rs). |
| Voxel data | Keep grids, levels and encodings. Retain [level descriptions and validation](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/stored.rs#L169), [section checksums and compression](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/container.rs) and [range reads](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/ranges.rs) for `.lodlets`. Load the coarsest usable levels up front and stream finer levels on demand. |
| Tools | Use [`lodlets bake`](../tools/model_bake/src/main.rs) for ordinary models. Keep [the RAMI and Procgena fixture baker](../tools/bake/src/main.rs) as a development tool that writes one-part `.lodlets` files. Update [benchmark jobs](../tools/quality/baker.py), [bake comparisons](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/examples/compare_bakes.rs) and [`grove`](https://github.com/phayes/lodlets/blob/7c2d141/examples/grove/main.rs#L284) to use those models. |
| Bevy | Register only `.lodlets` in the [asset loader](https://github.com/phayes/lodlets/blob/7c2d141/src/meshlets/assets.rs#L56). Remove extension-based branching. Retain range loading for seekable sources and whole-file loading for other readers. Keep direct construction from in-memory models. |

Port the [voxel file tests](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/tests/contract.rs#L538) and
[streaming tests](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/tests/streaming.rs) to the model format
before retiring the old reader. Keep encoding tests on in-memory data. Check
full and compact levels, empty coarse levels, truncated and corrupt sections,
and deferred reads. Verify a voxel-only model draws with zero meshlets in
[the combined renderer](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/tests/streaming.rs#L443). Update
the [Bevy guide](implementation.md#voxels-without-triangles), [streaming
guide](streaming.md) and [release checklist](early-alpha.md#checklist).
Keep historical measurements labelled with the format they used.

## 1. WESL — let applications own their pipeline

Ship one WESL source tree and a small Cargo package that registers it, Pecania,
Nibe and workgroup. Keep the WESL sources and dependency information usable
directly. The package needs no Rust model library, device or render plugin.
Use the same functions in our own passes and in the examples. Move the
renderer-specific compute entry points and their WGSL compilation to
`lodlets_wgpu`. Let `bevy_lodlets` import the same WESL package directly
for its own entry points.

**Functions for applications with their own data.** Accept values explicitly.
Separate projection, LOD thresholds, coverage, seed and tag construction,
meshlet visibility, voxel level choice and far-mesh eligibility from the
buffers that supply them. Reuse Pecania's selection routines. For code that
needs storage, start with the [voxel ray walk](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/shaders/voxels.wesl#L134).
Give the caller a way to bind their own packed field and trace a ray without
also binding our camera, instance list or depth texture. Return a hit or a
miss. The caller decides when to discard and what to write.

For example, these proposed calls let a renderer store one decision per part
in its own format.

```wgsl
import lodlets::handoff::{voxel_share, sample_tag, volume_pixel};

// Called from the application's compute pass, once per part.
fn choose_tag(finest_pixels: f32, switch_pixels: f32, part_seed: u32) -> u32 {
    return sample_tag(voxel_share(finest_pixels, switch_pixels), part_seed);
}

// Both fragment shaders use the same stored tag and frame phase.
fn voxel_owns_sample(pixel: vec2f, tag: u32, phase: u32) -> bool {
    return volume_pixel(pixel, tag, phase);
}
```

The meshlet shader skips that sample when the result is true. The voxel
shader skips it when false. A voxel ray can still miss a leaf. Test ownership
before alpha, ray misses and depth rejection so those gaps can't hide a
double assignment. Use the finest **authored** level to decide the switch.
Track the level requested and the level available for drawing separately.

For a single part with both representations, the current transition width
is [0.42 in Rust](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/handoff.rs#L10) and
[0.42 in WESL](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/shaders/share.wesl#L11). With the switch set
to one pixel, a projected finest voxel of 1.21 pixels gives the triangles
every sample, 1.0 gives them about half and 0.79 gives them none. Test both
sides of those boundaries, then evict the finest level and repeat. The
assignment must stay put even though the drawn voxels get coarser.

**Helpers for applications accepting our buffer layouts.** Put `corner`,
`surface`, `given_away`, `camera_hit`, `shadow_hit` and `far_surface` under
`lodlets::draw::{meshlets, voxlets, far}`. Keep their convenient handling of
misses and fades. Document required groups, offsets, overrides, reverse depth,
motion, shadow phase and which helpers discard. Return data the caller can
light or store itself. Provide accessors for per-object values so users can
stop indexing [internal rendering tables](renderer.md#tell-objects-apart).
Keep scratch buffers, sorting and work queues out of the public contract.

## 2. Rust — make the decisions usable without a GPU

Give `lodlets` a useful default build with no WESL build script, wgpu or
Bevy. Keep import formats and parallel CPU baking optional. Use one
`ModelPlan` and `ModelLayout` for all part policies. Let applications
inspect and generate the same model data used by the file loader.

| Responsibility | What moves here |
| --- | --- |
| `model` | Source geometry, materials, placement data, tag resolution, `ModelPlan`, `ModelLayout` and fingerprints. Keep glTF, tangent generation and YAML behind the relevant import features. |
| `scene` | Stable IDs, views, bounds, changed objects and previous transforms. Reserve `Scene` for the live scene and call the authored model `SourceModel`. |
| `bake` | Validated bake inputs, voxel grids, levels, encoding and CPU baking. Let callers inspect the resulting data in memory. |
| `file` | Read, validate, stream and write [`.lodlets` files](rust.md#read-and-write-lodlets-files), including compressed meshlet lists, textures and voxel levels. |
| `selection` | Placement grouping, error budgets, fading, [meshlet limits](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/src/limits.rs) and the [choice of voxel levels under a budget](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/streamer.rs#L674). The Pecania adapter supplies plain errors and bounds. |
| `handoff` | Decide which representations are eligible for each part and view. Return all mesh, all voxel or a transition for the shader to resolve. Include shared sets, movement limits and far-group eligibility. |

Keep the parts of today's `lodlets_core` that describe views, IDs, shared
geometry and sample rules here. Its buffer and readback utilities go to wgpu.
Give the planner a view and plain part metadata, including bounds, finest
spacing and available levels. Today it asks [`ModelVoxels`](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/draw.rs)
for information that doesn't require a buffer. Keep uploads and GPU feedback
in wgpu. Avoid turning all the private fields of [`Prepared`](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/bake/accel.rs#L359)
into public API. Provide a borrowed view of validated bake inputs and put GPU
methods on the GPU baker.

**Test the toolkit with a command-line example.** Generate a model in memory,
print its plan, bake a voxel part on the CPU and report which parts can switch
over a series of camera distances. Run it on a machine without a GPU.

## 3. wgpu — one renderer that applications can schedule

Expose one `Renderer`, one set of view settings and one prepared frame in
`lodlets_wgpu`. Let applications record the whole frame or pause between
documented stages to draw their own objects. Both routes use the same
resources, ordering rules and feedback. Keep the individual pass constructors,
temporary lists and per-representation upload state private.

Move sample ownership into the frame. Today the [meshlet planner reads shares
from the voxel frame](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/frame.rs#L904). Instead,
give meshlets, voxels and far meshes access to the same frame decision.
Resolve transitions once before the first pass that consumes them. Skip
empty work. Leave pipeline creation and reuse to the renderer.

| When | Responsibility |
| --- | --- |
| Asset preparation | Bake, load or upload a model. Separate the uploader from [the full baker](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/src/draw/load.rs#L120) so loading saved meshlets needn't initialize voxel baking. Upload a `lodlets::ModelFile` and unpack its meshlet lists on the GPU. |
| Once per frame | Collect feedback, advance streaming and far jobs, apply scene edits and hold one consistent set of resources for all cameras. |
| Per camera and its shadows | Prepare views, use the Rust planner, resolve remaining shares, choose voxel levels and record requests for missing levels. |
| During drawing | Select and draw meshlet batches, refresh depth, draw voxel passes, retest hidden meshlets, compose stored shadows and record feedback. Let the caller supply shaders, attachments, encoder and submission. |

Keep batch lifetimes internal. [Meshlet rounds
reuse lists](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/src/draw.rs#L1070), so intermediate rounds must
finish visibility retests before the next one overwrites them. Keep voxel
storage alive [through submission and completion](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/draw.rs#L1596).
Make depth refresh points explicit. Use named shader entry points and
capability variants in place of positional string arrays and
[editing WGSL text](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/draw.rs#L830).

**Test both ways of drawing.** Compare `record` with staged recording.
Then insert an application-owned opaque draw between meshlets and the voxel
depth snapshot. Check that it occludes the right voxels. Compare depth, motion
and shadows, including with list budgets small enough to force multiple rounds.

## 4. Bevy — make the normal path small

The common case should take `LodletsPlugin`, a supported camera and a
`LodModel` component with an asset handle. Provide a camera setup helper for the required
deferred prepasses and diagnose incompatible settings. Today [the draw
system](https://github.com/phayes/lodlets/blob/7c2d141/src/meshlets.rs#L884) can silently skip an unsuitable camera.

Split [`src/meshlets.rs`](https://github.com/phayes/lodlets/blob/7c2d141/src/meshlets.rs) into plugin setup, assets,
extraction, materials, view preparation, drawing and diagnostics. Keep entity
mapping, Bevy task pools, hot reload, material specialization, hooks and
G-buffer packing here. Replace [broad re-exports](https://github.com/phayes/lodlets/blob/7c2d141/src/lib.rs#L39) with a
small plugin API. Tools that need a baker can depend on it directly.

Move the existing optional 176-byte Bevy material row into the plugin.
Have the plugin supply its WESL writer and layout to a specialized selection pipeline.
Keep the write in the selection pass to avoid a second traversal. Check the
view prefix against Bevy in the plugin so compatible buffers can still be
shared. The general path should have no Bevy row, flags or binding assumptions.

**Build the documented app outside the workspace.** Run `model` and
`check` with standard and custom materials, movement, replacement assets,
multiple cameras and cached shadows. A user following the plugin guide never
needs to construct a wgpu pipeline.

## Order of work

Capture baseline images and timings before changing the renderer. Extract
and test functions in place before moving files. Retire the second file
format in a separate change so the existing renderer can verify the results.

| Step | Deliverable and exit condition |
| --- | --- |
| **1. Draw a tree in a custom pipeline** | Start with a tiny pre-baked fixture from the [generated tree](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/examples/lodlets_renderer/tree.rs). Use wgpu only as the test driver, with no LODlets host renderer or Bevy. Give it different bindings and a custom output. Extract the WESL handoff math first. Verify complementary masks across the switch. |
| **2. Retire `.voxlets`** | Move writers, readers, tests and active guides to [one baked format](#one-baked-format). Move tests that need `ModelFile` into the current `lodlets` crate to avoid a reverse dependency. Verify that the CLI, wgpu and Bevy agree on a voxel-only `.lodlets` model. Remove the legacy format and loader registration. |
| **3. Retire the two standalone renderers** | Port the [meshlet](https://github.com/phayes/lodlets/blob/7c2d141/crates/meshlets/tests/example.rs) and [voxel](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/tests/example.rs) image checks to single-representation scenes in the existing combined renderer. Confirm that empty passes do no drawing, then remove both standalone renderers and their examples. |
| **4. Package the shaders** | Build `lodlets_wesl`. Port the production shaders and custom tree example to the same functions. Compile individual imports and the combined example, verify shader layouts and remove the per-domain package builders. |
| **5. Separate Rust from GPU execution** | Move GPU code into `lodlets_wgpu` and keep the model, file I/O and policy in `lodlets`. Fold in the remaining crates by responsibility. Run the CPU example without a device and compare LOD decisions on fixed camera paths. Then expose the frame stages and compare whole-frame and staged recording for all three part policies. |
| **6. Finish Bevy and the workspace** | Move the plugin under `crates/bevy_lodlets`. Port its examples and checks. Remove obsolete packages and feature flags. Make the README a chooser for four independently tested guides. Keep the CPU reference and historical labs as separate tools. |

### Checks that should survive the rewrite

- **Shader behavior.** Test threshold ties, seeds, camera and shadow phases,
  shared voxels, unloaded levels and the far transition. Compare Rust record
  sizes and offsets with compiled shader layouts. Check overrides and bind
  groups for each supported variant.
- **Dispatch size.** [`Pipelines::sharing`](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/draw.rs#L918)
  documents one object per workgroup. [The host](https://github.com/phayes/lodlets/blob/7c2d141/crates/voxlets/src/draw.rs#L1550)
  dispatches one group per 64 objects and [the shader](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/shaders/share.wesl#L29)
  handles one per invocation. Keep this dispatch internal to the wgpu frame.
  Test 1, 63, 64 and 65 objects for missed or repeated decisions.
- **Dependency boundaries.** Extend [the library checks](../tools/ci/libraries.py)
  to inspect normal and build dependencies for each client separately.
  Keep the shader client free of model importers, the Rust client free of
  shader compilation and wgpu, and the wgpu client free of Bevy.
- **Examples.** Build all four guides in [the downstream check](../tools/ci/consumer.py).
  Include optional snippets such as the [Bevy baking example](implementation.md#bake-from-application-data),
  which previously omitted the required placement colour field.
- **Rendering and cost.** Reuse the
  [image comparisons](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/tests/example.rs), [streaming tests](https://github.com/phayes/lodlets/blob/7c2d141/crates/lodlets/tests/streaming.rs)
  and [Bevy checks](https://github.com/phayes/lodlets/blob/7c2d141/examples/check). Compare frame time, GPU memory,
  uploads and list overflows on the same device and scenes. Include a crowded
  view, a moving camera and a far group rebuilding under memory pressure.

The main trade-off is that an application using one representation may
build support for the others. Measure build cost, startup and GPU allocations
for a meshlet-only model and a voxel-only model. Address measured overhead
inside the shared renderer, for example by creating expensive pipelines on
first use. Preserve the option to warm them during loading.

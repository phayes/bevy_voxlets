# LODlets: reorganization plan

**Historical plan.** The [four-API reorganization](api-plan.md) supersedes
this design. Use the [current guides](../README.md#choose-an-api) for the
shared renderer and the `.lodlets` format.

Based on `docs/lodlets-plan.md` (2026-12-23), checked against the code at `v0.0.1` (`3badc23`) and reviewed by Codex. The design is unchanged. [What changed from the draft](#what-changed-from-the-draft) lists the additions.

## Context

Voxlets now draws one model as meshlets, voxlets and far meshes, but only inside Bevy and only with its own matte shader. Every surface gets the same roughness, and apps can't use their own materials or their own renderer. It also has two voxel renderers: the original `Voxlet` path, which can stream from disk, and the GPU-driven one behind `VoxletModel`, which can't. This plan fixes all three and gives the project its new name.

## Bottom line

**Voxlets becomes LODlets: a toolkit for building your own renderer, plus a Bevy plugin where ordinary materials just work.** LODlets decides what to draw and which representation owns each pixel. Your shader decides how it looks.

```text
pecania  (mesh algorithms, stays a separate project)
    ↑
meshlets       voxlets        neither knows about the other
    ↑             ↑
    └── lodlets ──┘           handoff, far meshes, models, config
           ↑
      bevy_lodlets            components, assets, Bevy materials
```

A small `lodlets_core` sits under `meshlets` and `voxlets`, for what both must do identically.

**Key changes**

1. **The libraries are a toolkit.** They offer shader functions to import and GPU passes that produce draw commands. Small plain wgpu renderers show how to put them together.
2. **In Bevy, meshlets use Bevy materials:** `StandardMaterial`, `ExtendedMaterial` or an app's own. Roughness, metalness, glow and occlusion then need no shader code of ours.
3. **Two hooks for custom effects:** `displace` moves vertices, for wind. A colour hook lets voxels follow a material that changes colour.
4. **Most of the renderer leaves the Bevy crate.**
5. **One voxel renderer instead of two.** Streaming and compact voxel storage move to the GPU-driven one. Then the original `Voxlet` path and `VoxletHandoff` are deleted.

**Order:** **material experiment** → Bevy materials → rename → split → toolkit → hooks → streaming → retire the old path → **your yes** → merge.

**Everything rests on the experiment.** It must show that meshlets can be drawn with Bevy materials at an acceptable speed.

**I work through all steps without waiting for you, and stop only if:**

- **The experiment fails:** images don't match, or whole frames take over 10% more GPU time on the Mac.
- **The new path is clearly worse** than the old one in step 8. Then nothing is deleted.
- A step would need a workaround, a weaker test, or a change to Pecania, Nibe or a fork.
- Everything is done. Merging, pushing, renaming the GitHub repository and touching issues still need your yes.

**Trade-offs**

- A toolkit has a larger public API. Shader functions and buffer layouts become promises to users.
- Bevy's full material shader may be slower than today's simple one.
- A custom material shader needs one line of ours, or it can't be used on parts that fade into voxels. **We can't check that the line is there.** The app declares it, and a wrong declaration shows up as doubled pixels during the fade.
- Voxels keep a fixed roughness and no metal for now. Shiny parts that turn into voxels change appearance at the switch. Parts tagged `meshlets`, the default, are not affected.
- Models need baking again, and the public API changes in most steps. There is no compatibility layer.
- Installation stays Git only. crates.io doesn't accept Git dependencies, and this needs the wgpu and Bevy forks, Nibe and Pecania.
- **Procgena stops building when this merges.** It uses `voxlets_core` and our shader sources straight from `/opt/bevy_voxlets`.

**Decided by Patrick**

- The name, and the split into `meshlets`, `voxlets`, `lodlets` and `bevy_lodlets`, with `lodlets_core` as a fifth crate.
- The libraries are a toolkit with examples. `bevy_lodlets` hooks into Bevy's own material system.
- Meshlets preserve surface properties, and voxels stay as they are for now.
- The old `Voxlet` path is retired once streaming is ported.
- Any wgpu renderer is supported. Other graphics APIs are out of scope.
- Combined model files become `.lodlets`. Plain voxel fields stay `.voxlets`.
- Custom material shaders call our fade function themselves. No fade hook in the Bevy fork.
- Everything merges to `master` once, at the end.
- The GitHub repository is renamed. The folder stays `/opt/bevy_voxlets`.
- Procgena is left broken and fixed later.

## What changed from the draft

| Finding in the code | Change |
| --- | --- |
| `combined-lod` is merged, pushed and tagged | Step 0 is now only setup |
| **The draft says Bevy's meshlet renderer "already works this way". That's only half true.** It swaps the vertex stage, but its materials need separate meshlet shaders and must be opaque | It proves nothing for our case, so the experiment stays essential. Our route is different and looks feasible: see [step 1](#1-experiment-draw-meshlets-with-bevy-materials) |
| Bevy materials can only read our fade from a table with one row per drawn object, but a fade can differ for each placement | The culling pass writes a row for every visible placement. Its cost is part of the experiment |
| Solid objects get no pixel shader in Bevy's shadow pass, so they could never fade there | Fading parts get their own shadow pipelines |
| Our models hold raw GPU textures. Bevy's materials expect its own images | The bridge between them is tested in step 1 |
| Our vertices have one UV set and no colours | Materials that need more are refused by name, not drawn wrongly |
| Shaders and files are more entangled than the draft assumed, such as the far mesh shader importing the meshlet entry points | Shader separation moves from step 5 to the start of step 4 |
| The draft gives all of `share.wesl` to `lodlets`, but it also picks voxel levels, which `voxlets` needs on its own | Split it: the handoff goes to `lodlets`, level picking to `voxlets` |
| The GPU picks only among loaded voxel sizes, so it can't ask for a finer one | Step 7 separates what a view wants from what is loaded |
| The GPU-driven path lacks the old path's compact voxel layouts, which need less memory | They are ported in step 7 |
| The draft never mentions `.voxstream`, the old path's streamed format | Proposal: `.voxlets` becomes streamable and `.voxstream` goes away |
| Model files would have changed in three different steps | One new layout, designed in step 2 with streaming in mind |

## The toolkit

| Layer | What it offers |
| --- | --- |
| **Shader modules** | Fetch a meshlet vertex, test whether a pixel was given to voxels, trace a voxel ray and get a surface back |
| **GPU passes** | Culling, detail selection, handoff and shadow choices. They output visible lists and indirect draw commands |
| **Examples** | One small, complete renderer each for `meshlets`, `voxlets` and `lodlets`, meant to be copied |

An app's meshlet shader could look like this. Names are only illustrative:

```wgsl
@fragment
fn leaf(in: Corner) -> MyGBuffer {
    if lodlets::given_away(in) { discard; }   // voxels own this pixel
    return my_leaf_shading(in);
}
```

- **The app owns the frame.** It gives a library its device, queue, views and objects, and an encoder to record into. It writes the final entry points and chooses the target formats.
- **Shaders ship as WESL packages,** the way Pecania's do with `shader_packages()`. An app links them with the `wesl` compiler.
- **A voxel hit returns a surface:** colour, normal, roughness, metalness, reflectance, occlusion, glow and depth. Properties that voxels don't store are constants for now, so storing them later won't change the API.
- **Document a small set of functions and layouts as public.** Everything else stays internal and may change.

## Bevy materials

- Every glTF material becomes a `StandardMaterial`. An app can replace one by its name, such as `Foliage` with its own `WindyLeaves`.
- `bevy_lodlets` builds each material's normal deferred and shadow pipelines, then swaps in its own vertex stage and geometry.
- **The fade:** `StandardMaterial`, and extensions that keep its shaders, get it automatically. A material with its own shaders calls `lodlets::fade(in)` in its camera and shadow shaders, and the app registers it as able to fade. An unregistered one is refused by name on parts that turn into voxels. Parts that only use meshlets also fade, when they get tiny in the distance. With an unregistered material they disappear at once instead.
- **Deferred only,** as today. A material that asks for forward rendering, blending or light transmission is refused by name. So is one with its own shader for forward rendering but none for deferred, which Bevy would draw in magenta.
- Custom vertex shaders can't work unchanged. The `displace` hook covers what they are usually for.
- Voxels and far meshes keep their own shaders, which write Bevy's G-buffer.

## The crates

All in one repository.

| Crate | Owns | Comes from |
| --- | --- | --- |
| `lodlets_core` | View data, fade pattern, the rule for which representation owns a sample, surface description, a few hidden buffer and readback helpers | Parts of `plan.rs`, `voxels.rs`, `draw.rs`, `fade.wesl`, `scene.wesl`, `surface.wesl` |
| `meshlets` | GPU memory for meshlets, size limits and tables, culling, skipping hidden meshlets, fading out, vertex fetching | `hidden.rs`, most of `draw.rs` and `plan.rs`, the mesh half of `model.rs`, `MeshletLimits` and its tables from `voxlets_model`, `meshlets.wesl`, `pick.wesl`, `pyramid.wesl` |
| `voxlets` | Voxel fields, `.voxlets` files, voxel baker, level picking, ray tracing through voxels, streaming | `voxlets_core`, `voxlets_bake`, most of `meshlets/voxels.rs`, half of `share.wesl`, the baking and packing shaders |
| `lodlets` | Handoff, whole frames and models, stored shadows, quality settings, far meshes, glTF import, bake config, model files, `lodlets bake` | `voxlets_far`, `voxlets_model`, `tools/model_bake`, `far.rs`, `atlas.rs`, `quality.rs`, `shadow.rs`, the other half of `share.wesl`, `far.wesl` |
| `bevy_lodlets` | Plugin, components, asset loading, extraction, render passes, materials and their table of rows, Bevy's G-buffer format | The rest of `src/` |

- **Pecania keeps the algorithms:** building, simplifying and compressing meshlets. `meshlets` only gets them on screen.
- **Far meshes belong to `lodlets`** because they turn voxels into meshlets and need both.
- **`voxlets_shaders` goes away** once the old path does. Until then it keeps only the old path's shaders.
- **`lodlets_core` must stay small.** It exists because two copies of the fade or ownership rule could drift apart, which would leave gaps or draw samples twice.

## Steps

Work happens in a new worktree, `/opt/bevy_voxlets-lodlets`, on branch `lodlets`. Your main checkout and `master` stay usable throughout. I merge `master` in before each step, so the logo and RTX 3050 results arrive without conflicts at the end.

Every step ends with the usual checks, two reviews and a local commit. Steps 3, 4, 5, 7 and 8 must not change a finished picture, meaning one where everything has loaded. Steps 1, 2 and 6 may, only where stated.

### 0. Set up

- Create the worktree. Commit this plan as `docs/lodlets-plan.md`.
- Save reference images and timings from `v0.0.1`: both trees, the rock, the leaf card, the forest and Ridge, near to far, with shadows.
- **List everything only the old path can do** and mark each item *keep*, *replace* or *remove*, with the examples and tests it affects. Known items: several tracing methods, `blend_levels`, error control per object, shared voxel fields for other GPU passes, custom file sources, upload limits, streaming statistics and handoffs run by the app. You get this list with step 1's report, because it shapes step 7. Nothing waits for your reply, but you can change any mark until step 7 starts. It also answers most of [issue 5](https://github.com/phayes/bevy_voxlets/issues/5).

### 1. Experiment: draw meshlets with Bevy materials

- Draw the trunk, rock and leaf card with an ordinary `StandardMaterial`, then with an `ExtendedMaterial` whose own shader changes the colour. Keep it small and separate, without changing the public API.
- **Method:**
  - **Pipeline.** Keep the material assets alive ourselves, since no Bevy mesh uses them. Build each pipeline with Bevy's public `PrepassPipelineSpecializer` and a stand-in vertex layout. Then replace the vertex stage and drop the vertex buffers. Keep everything else that the material's own settings changed, and refuse changes that don't fit.
  - **Bindings.** Our geometry goes in group 1, which Bevy leaves empty in these passes. Our own table of Bevy `Mesh` rows goes in group 2. Group 3 is the material's own. First count the bindings each stage needs and compare them with what the Mac and the RTX 3050 allow. The new table can replace some of today's.
  - **Rows.** The culling pass writes one 176-byte `Mesh` row per visible placement: both transforms, flags, material slot and fade. The vertex stage passes on that row's number, not the meshlet's.
  - **Passes.** Bevy expects its G-buffer targets in a different order from ours, and its own view bindings. Open a matching pass for materials.
  - **Fading** uses the same frame number and pattern as the voxels. `src/near.wesl` shows how to add it, but follows different rules for the frame number and normals, so it can't be reused as it is. Fading shadow casters always get a pixel shader.
  - **Mirrored parts.** Our vertex code already fixes mirrored triangles, and Bevy's materials do too. Only one of them may.
  - **Textures.** Hand a texture made on the GPU to a `StandardMaterial` without copying it back.
- Cover the camera, cutouts, normal maps, mirrored and two-sided parts, the fade to voxels, motion vectors, shadows, two materials of one type with different settings, and bindless textures on and off. No scene may contain an ordinary Bevy mesh with the same material, or it would hide a missing step.
- **Check:** it matches the same mesh drawn by Bevy with its own transforms. Mirrored one-sided parts are the exception: Bevy may show their wrong side, so they are compared with today's corrected reference. Every sample of a fade has one owner, tested before depth can hide a double. A deliberately wrong fade shader must fail that test.
- **Time it** against today's shader on both trees, on the Mac and the RTX 3050, with selection, camera, new shadows and stored shadows apart. Only if materials turn out to be the slow part, also try drawing depth first.
- **It passes** if every check above holds and whole frames take at most 10% more GPU time on the Mac, for both trees at every tested distance. Then I report the numbers and go straight to step 2. The RTX 3050 laptop is offline now, so its timings may come later. If they miss the same limit, I stop then.
- **If it fails, I stop.** When it works but is slower, one option is to keep today's shader for plain matte materials. When it doesn't work, the options are our own surface shader for Bevy, or changes to the Bevy fork.
- Either way, list what it relies on inside Bevy and whether the fork needs changes. One likely candidate: Bevy can't turn on the strict Metal maths that keeps our edges and visibility tests exact.

### 2. Bevy materials and real surfaces

- **Settle the crate boundaries first,** so that the real path is written where it will stay.
- Import roughness, metalness, glow, occlusion and reflectance from glTF, both plain values and texture maps where glTF has them. Today the importer (`crates/voxlets_model/src/import.rs`) ignores them with a warning. Each map needs its colour space, channel, sampler and small versions, and changes the fingerprint.
- Accept the same maps in `GpuSource`, so that models baked on the GPU can use them.
- Keep UVs and tangents when an app's replacement material might need them. A material that needs something the model lacks is refused by name.
- **Design the new model file once:** these materials, plus a directory of separately readable voxel levels, each with its own checksum. Loading still reads the whole file until step 7.
- Turn what worked in step 1 into the real path. Create a `StandardMaterial` for each glTF material, and let apps replace them by name.
- Show a model only when its pipelines are compiled, and count it as loading until then. A pipeline that fails is reported by material name.
- **Replacing or editing a material takes effect everywhere:** in culling, which skips the back of one-sided parts, and in stored shadows, which depend on cutouts. Test both against freshly drawn shadows.
- Voxels, far meshes and `.voxlets` files don't change. They keep roughness 0.82 and no metal.
- **Warn during the bake** when a part that uses voxels is metallic, glowing or far from roughness 0.82, and suggest the `meshlets` tag.
- Explain in the guide that a glTF material without a metalness value counts as fully metal. Until now that had no effect.
- **Check:** match Bevy for matte, glossy, metal, glowing and textured examples, including a model whose only texture is a roughness map. Voxel images stay identical. Send you a waxy leaf (roughness about 0.4) across the switch, and carry on. If it looks wrong, it goes on the list of follow-ups.

### 3. Rename

- Rename crates, component names, commands, docs and links in code, including the separate tool workspaces and `tools/ci/consumer.py`. Move files as little as possible. The repository itself is renamed at the end, in step 9.
- `.voxmodel` files become `.lodlets`. `.voxlets` keeps its name.
- **Check:** no old name is left, except where it means the voxel library, the old path or past results.

### 4. Split out the libraries

- **Separate shader functions from entry points first.** The far mesh shader and the bakers then import functions instead of whole passes. Bevy's entry points, formats and view layout go to one place.
- **Then remove Bevy from the renderer, in place.** Replace entities and view IDs with plain IDs, Bevy's tasks with threads or a caller's executor, texture formats with settings, and `bevy::math` with `glam`. `crates/` is already free of Bevy's renderer. Only `bevy_mikktspace`, a small standalone crate, is used there and stays.
- **Then untangle the files that use each other:** `voxels.rs`, `draw.rs`, `model.rs`, `atlas.rs` and `far.rs`. Give `meshlets` and `voxlets` their own input types and split `share.wesl`.
- Last, move the code, one crate at a time: `lodlets_core`, `meshlets`, `voxlets`, `lodlets`. Moves get their own commits, with no other changes.
- The old `Voxlet` path stays in `bevy_lodlets` untouched, apart from imports. It doesn't move into the new crates.
- Add a check that Pecania and this repository pin the same Nibe, as they do now, because their shaders get linked together.
- **Check:** the dependency tree of every library contains no Bevy renderer or ECS crate. `meshlets` and `voxlets` each build alone in a small app outside this workspace.

### 5. Turn the libraries into a toolkit

- Choose and document the public functions and layouts.
- Let apps build pipelines from their own shaders plus our modules, and draw with our visible lists and draw commands.
- **Write the three plain wgpu examples**, each with a simple G-buffer of its own. Run them off-screen with the other GPU checks, so that assumptions about Bevy can't creep back in. GitHub has no GPU, so CI only compiles them.
- Write a guide, "Build your own renderer", around the `lodlets` example.
- **Check:** the examples match reference images on Metal, Vulkan and Direct3D 12. One of them uses a custom leaf shader. Shader speed in Bevy is unchanged.

### 6. Hooks for custom effects

- **`displace`** moves a vertex. It runs in the camera and shadow passes, and once more with last frame's time and strength for motion vectors. Its rules:
  - The app states the furthest that a vertex can move. Culling, list sizes and the hidden meshlet test use that, or visible leaves would disappear.
  - Moving parts skip the test for meshlets that face away, because bending can turn them towards the camera.
  - The result may depend only on position, time and values for the whole object. Otherwise cracks open between meshlets.
  - The movement fades to nothing before the switch, because voxels don't move.
  - Shadows of moving objects can't be stored, so they are drawn again in every frame.
- **A colour hook for voxels and far meshes**, for effects such as autumn leaves or snow. Without it, those keep their baked colours.
- **Check:** a tree in wind, close up and across the switch, against the same tree drawn without any culling: no cracks, nothing culled too early, correct motion and shadows. Report what wind costs, mainly in shadows. Without a hook, images and speed stay the same.

### 7. Streaming on the GPU-driven path

The old path picks voxel levels on the CPU, so it knows what to load. Here the GPU picks them, so:

- **The GPU always knows every level of a model, loaded or not.** For each part it works out the level it wants, then draws the nearest coarser one that is loaded. It reports both. The CPU reads that a frame or so later, without waiting, combines all cameras and shadows, and loads or drops levels within a budget.
- **The switch from triangles to voxels depends on the finest level in the file,** not the finest one loaded. Otherwise it would move whenever something loads. This changes today's behaviour when memory is short: parts now switch at the usual distance with coarser voxels, instead of staying triangles for longer.
- **Each frame uses one fixed list of loaded levels** for all its cameras and shadows. A level joins the next list only when it's fully uploaded and checked. A dropped level leaves the list first, and its memory is reused only when the GPU has finished every frame that could still use it.
- **Stored shadows are redrawn** when the levels they were drawn with change.
- **The coarsest usable level always stays loaded,** even over budget. Today a part with only voxels can disappear when memory is short. Two existing checks expect today's memory rules, so they are replaced by checks of the new ones: the switch stays put, something usable is always drawn, and loading the rest gives the full picture. Include a part whose coarsest level is empty.
- Fields that a far mesh is being made from stay loaded until they have been copied.
- **Reuse the old path's loader** instead of writing a new one: job limits, budgets, cancelling and damage checks from `src/prepare/loading.rs`, `src/prepare/residency.rs`, `src/stream.rs` and `voxlets_core::stream`. Move them into `voxlets` without Bevy's types. `bevy_lodlets` connects them to Bevy's asset system.
- `.lodlets` files now load piece by piece, using the directory from step 2. `.voxlets` gets the same layout, replacing `.voxstream`. Models made on the GPU stay fully loaded.
- **Port the compact voxel layouts** by reusing the decoder settings in `src/render.rs`. Far meshes must read them too.
- Port whatever step 0's list marked *keep* or *replace*.
- Add single `.voxlets` objects without a model, with a simple component in Bevy.
- Move Ridge to this path as a `lodlets` example.
- Streaming meshlets would also help, because they make up much of a model file. It comes later and doesn't hold up step 8.
- **Check:** the new path passes the same streaming tests as the old one (`examples/check/streaming.rs`), except for features that step 0's list removes: slow, failed and out-of-order loads, eviction, replaced files and fast camera turns. Add two cameras at different distances and a GPU that falls behind. No holes in any frame. Images match those with everything loaded once loading is done.

### 8. Retire the old path

- Compare images, GPU and CPU time and memory between both paths, for single trees, crowds and Ridge, on the Mac and the RTX 3050.
- Send you the results, with step 0's list filled in. If the new path is clearly worse anywhere, stop.
- Otherwise, in a commit of its own that is easy to undo, delete the old renderer, `VoxletHandoff`, `VoxletFadeMaterial`, `voxlets_shaders`, and the probes and studies that only they use. Keep the recorded results, and the few helpers that the new path shares with it.

### 9. Finish

- README, guides and roadmap, then the Codex comment rewrite and the final report with images and timings.
- **Each of these needs your yes:** merge to `master` and push, rename the GitHub repository to `phayes/lodlets`, and close or update issues 5, 7, 10, 12 and 22. The GitHub rename keeps old links working.
- After the merge, Procgena no longer builds. `v0.0.1` remains available as a version it can pin.

### Later, only if needed

- Roughness and metalness for voxels and far meshes ([issue 7](https://github.com/phayes/bevy_voxlets/issues/7)). Start with one average per part. Store them per voxel only if a visible difference remains.
- Streamed meshlets, and a crates.io release once the forks are no longer needed.

## Verification

- **Every step:** format, clippy, workspace tests, doctests, docs with `--all-features`, shader validation, and GPU checks with a time limit. Independent suites run in parallel. GPU failures are repeated alone before I look for a cause.
- **Images,** all off-screen: compared with step 0's saved images. Steps 2 and 6 may change pictures. I send you those changes, save new references when both reviews find them correct, and keep the old ones. The main tools are `examples/check` (ownership, motion, shadows, streaming) and `examples/model`.
- **Every image check also confirms how much was drawn** by the path under test, including nothing where that's intended, and that no list overflowed.
- **Two reviews of every step:** I review the full diff myself, and a fresh Fable agent reviews it without seeing my findings. I check each finding, fix the real ones and list the rejected ones in the commit.
- **Codex only for the hard parts,** because its credits are low. I expect to use it for step 1's pipeline and step 7's memory reuse, and to settle a serious disagreement. The final comment rewrite also uses Codex. If credits run out, I do that part with Fable and say so.
- **Timings:** on the Mac only, in a quiet window agreed with the "Nibe worker" session. **The server isn't used** (Patrick, 2026-12-23). Everything this plan asks for on the RTX 3050, Vulkan or Direct3D 12 is recorded as owed and doesn't hold up a step.
- **At the end:** bake both trees, the card and the rock with `lodlets bake`, and view them in Bevy and in the plain wgpu example. Grow and bake the test tree on the GPU. Stream Ridge with a small memory budget.

## Main risks

| Risk | Response |
| --- | --- |
| Bevy materials don't accept geometry from our meshlets | Step 1 finds out before anything else changes |
| Full materials are too slow for dense leaves | Time it in step 1. Keep the simple shader for matte materials if it matters |
| Bevy changes its material internals often | Keep that code in one module, and list what it relies on in step 1 |
| **One long branch drifts away from `master`** | Merge `master` in before each step. Other sessions should avoid large changes here meanwhile |
| **Memory is reused while the GPU still reads it** | Fixed lists per frame in step 7, tested with a GPU that falls behind |
| The toolkit promises too much and can't change later | Publish a small set of functions, and only those that the examples use |
| "General purpose" quietly means "Bevy" | The plain wgpu examples run with every GPU check |
| `lodlets_core` grows into a dumping ground | Only what both renderers must do identically, plus a few hidden helpers |
| Detail streams in late when the camera turns | Always draw the next coarser level, and compare with the old path in step 8 |
| Moving files hides an accidental change | Remove Bevy types first and move files in separate commits, with identical images after each |

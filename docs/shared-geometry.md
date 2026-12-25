# Suggestion: share baked geometry between models

**Status: a suggestion, not a decision.** It comes from work on Procgena's trees. It was last checked against the code at `69b6d49` on 2026-12-24. Nothing here has been built or measured. [Issue 24](https://github.com/phayes/lodlets/issues/24) lists the comparison to make first.

## In short

Make baked geometry an asset of its own. A model then only says which geometry goes where, and adds its own voxels. Copies of the same mesh in different models could share one bake, one place in GPU memory and, with a shared pool, one draw.

Voxels already stream from files, but meshlets still load with their model (step 7 of the [LODlets plan](lodlets-plan.md)). The public types, the placement layout and the way files refer to geometry are best settled before meshlets stream too, because that would touch the same code.

## The problem

Procgena is replacing leaf cards with *sprigs*: small twigs with modelled leaves. An oak recipe has 24 sprigs, each placed many times over the crown. The sprigs don't depend on the tree's seed, so every oak of a recipe uses the same 24. Only the trunk, branches and placements differ.

Within one model, LODlets already handles this well. It builds meshlets once for each mesh, however many placements use it. **Nothing is shared between models**, so for ten different oaks:

- **The same sprigs are baked ten times.** No meshlets are kept from one `ModelBaker::bake` call to the next.
- **The same data is stored ten times,** including the tables used to select meshlets (`MeshletTables`), which are made and uploaded for each model.
- **Copies can't be drawn together.** Batches are split by model and mesh, so ten oaks need at least ten times as many as one.

There is also a gap within a single model: a placement holds only a transform. Procgena gives each sprig a leaf tint, a twig shade and a wind joint, and LODlets has nowhere to put them. Without tint, every copy of a sprig has the same colour.

The same problem affects any set of models built from common pieces, such as buildings, fences or rock piles.

## Suggested design

### Geometry, models and textures

- **Geometry** is an object baked once into meshlets. A sprig is one, and so is a trunk that only one tree uses. With no special "shared" kind, there is only one path to import, save, load and draw.
- **A model** is a list of placements, the materials to use, its parts and its own voxels.
- **Textures** are shared in the same way.

### Share whole objects, not surfaces

One object can have several surfaces, such as a twig and its leaves. Their shared vertices are locked so that simplifying them doesn't open gaps. The locks change the result, so the surfaces should be baked and shared together.

Today, the locks cover only surfaces that use meshlets in the current model. The same object could therefore bake differently in two models. Shared geometry should always lock across all its surfaces.

### Where each setting belongs

| Belongs to | Settings |
| --- | --- |
| Geometry | Triangles, material slots, kept UVs and tangents, meshlet sizes, simplification weights, `grow` |
| Part of a model | The material in each slot, `keep_area`, fading, and the switch to voxels |
| Placement | Transform, tag and a small block of extra values |

`keep_area` can stay with the model because it only changes the selection tables, not the meshlets. `grow` belongs to the geometry, because it enlarges leaves while the meshlets are built.

### Extra values for each placement

Give each placement a small block of fixed size that materials and the `displace` hook can read. Tint must also reach the voxel bake, or colours would change at the switch to voxels.

### One GPU pool

Keep the meshlet data and placements of all models in shared buffers, divided into fixed-size pages. Each geometry stays within one page. Batches can then be split by page and material instead of by model, so sprigs from many trees can be drawn together.

The far meshes' `Atlas` already does a simpler version of this. Unloading should follow the same rule as voxel streaming, where each frame uses one fixed list of what is loaded, so that memory isn't reused while the GPU still needs it.

### Identity

- **In a running app:** a handle. Geometry stays loaded while something holds it.
- **Imported files:** a hash of the content and bake settings. Exact duplicates are then found automatically.
- **Generated geometry:** an optional key from the caller, such as the recipe and its version. A known key means that the geometry needn't be generated again.

A wrong or outdated key would silently show the wrong mesh. Keys should therefore be used only for saving and caching, with a debug check that compares the actual content.

## Alternatives

| Idea | Why not on its own |
| --- | --- |
| Find duplicates automatically by hashing | Everything must be generated first. It finds only exact copies, and can't find sprigs inside a tree that was flattened into one mesh. It works well as an addition for imported files |
| Let the caller mark duplicates with a key | A wrong key shows the wrong mesh. It is useful for caching |
| Add shared meshes beside each model's own | Import, files, loading and drawing would each need two paths |
| Put many trees in one model | Works today, but the trees can't be loaded, culled or switched to far meshes separately |
| Build a tree's voxels from its sprigs' voxels | Overlapping leaves make it approximate. It needs research of its own |

Each tree would still bake its own voxels, because every crown is different. Keeping the sprigs' ray tracing data between those bakes doesn't look worthwhile: sprigs are small, and on Metal wgpu can't use ray tracing meshes from an earlier submission.

## Suggested order

1. **Measure** ten oaks that share sprigs against ten separate copies.
2. **Settle** the public types, the placement layout and how files refer to geometry.
3. **Make geometry an asset,** with values for each placement and shared textures.
4. **Build the pool** after the old `Voxlet` renderer is removed (step 8 of the plan), so that it's written only once.
5. **Later:** page sizes, unloading rules, streamed meshlets, and `.lodlets` files that hold only shared geometry.

## Risks and open questions

- **The pool's gain is unproven.** Drawing is still split by material, so it helps only where trees share materials. Measure batches per view, bake time and memory for ten oaks, before and after.
- **Binding limits.** Meshlet vertex shaders already read eight storage buffers, which is wgpu's default limit. The placement values need to fit into an existing buffer.
- **How large should the block of values be,** and should its layout be fixed or chosen by the app?
- **Can one file refer to geometry in another,** or should every `.lodlets` file stay complete on its own?

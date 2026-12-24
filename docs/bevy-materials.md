# Drawing meshlets with Bevy materials

Results of [step 1 of the LODlets plan](lodlets-plan.md#1-experiment-draw-meshlets-with-bevy-materials), 2026-12-23. **It works, and it costs nothing we can measure.** Tested on an Apple M1 Max with Metal. The RTX 3050, Vulkan and Direct3D 12 still need testing.

## Speed

Median GPU time of whole frames at 1920 × 1080, in milliseconds. Each number comes from 8 rounds that switch between our matte shader and Bevy's `StandardMaterial` in one process, with other sessions idle. The limit was 10% more time.

| Distance in tree sizes | 0.5 | 1.5 | 3 | 6 | 12 | 24 |
| --- | --- | --- | --- | --- | --- | --- |
| **Pine**, stored shadows: matte | 3.35 | 19.74 | 2.73 | 2.65 | 2.50 | 2.39 |
| Bevy material | 3.28 | **17.09** | 2.72 | 2.67 | 2.52 | 2.39 |
| **Pine**, new shadows: matte | 36.29 | 44.17 | 3.43 | 3.32 | 2.74 | 2.41 |
| Bevy material | 36.26 | **41.55** | 3.43 | 3.34 | 2.74 | 2.47 |
| **Linden**, stored shadows: matte | 3.43 | 4.11 | 2.88 | 2.59 | 2.48 | 2.38 |
| Bevy material | 3.46 | 4.12 | 2.89 | 2.61 | 2.49 | 2.38 |
| **Linden**, new shadows: matte | 6.60 | 6.24 | 3.80 | 2.86 | 2.77 | 2.39 |
| Bevy material | 6.60 | 6.23 | 3.74 | 2.85 | 2.78 | 2.38 |

- The largest increase between paired runs was 1.5%, within the noise. At its most expensive distance, with 139,443 meshlets on screen, the pine is 13% faster with Bevy's material. We haven't looked into why.
- The linden with new shadows at 1.5 was measured again with 48 rounds, because the first 8 were noisy.
- Choosing meshlets takes the same time, even though it now writes a table row for every visible placement.
- CPU time per frame is the same to within 0.15 ms.

These timings were taken before the last fixes below. Those change when a model may appear and which buffers are bound, not what the shaders do.

## Images

- A custom material matches the same meshes drawn by Bevy exactly, in 15 views: coverage, depth, motion, colour, normals and shadows.
- `StandardMaterial` passes the same comparisons as the matte shader, with the same tolerances.
- Both trees, the bush and a crowd of 256 lindens keep the brightness they had in `v0.0.1`, to within 0.04 of 255. Repeated captures of `v0.0.1` itself differ by as much as 0.03.
- Every pixel of a fade has one owner, except as listed under "Left for step 2". Leaving the fade out of a material's camera or shadow shader makes the check fail.

## Problems found and fixed

- **A model could flash up in the matte shader for one frame, then vanish for two.** It now waits for its materials.
- **Models vanished while Bevy compiled a changed shader.** They now keep the last working pipeline.
- **A vertex shader read nine storage buffers.** Some GPUs allow eight, so materials now get a smaller set.
- A material without a deferred shader would have been drawn in magenta. It is now refused.

## What it relies on in Bevy

An update could break these without any error, so compare images after each one:

- The 176-byte `Mesh` row: field order, flags, the material's slot and `tag`.
- The locations in `VertexOutput` in `prepass/io.wesl`.
- `globals.frame_count` being the frame number that voxels use.
- `fading.wesl` being a copy of Bevy's `pbr.wesl` and `pbr_prepass.wesl`.
- The pipeline key bits that Bevy sets for its own meshes and shadows.
- Materials being prepared even though no Bevy mesh uses them.

Changes to group order, G-buffer formats or the public types we use cause errors instead.

**A change to the Bevy fork is worth considering.** Its pipeline cache can't turn on strict Metal maths. Our selection pass and matte shader use it to keep edges exact. No difference has shown up without it. It would be one more option for each pipeline.

## Left for step 2

Both reviews agreed on most of these.

- **Changing a material must reach everything:** stored shadows keep an old cutout, culling still uses the baked one-sided setting, and new replacements are only read once.
- **A new pipeline must not hide a model.** Adding a camera of another kind, or changing a material from solid to cutout, hides it until the new pipeline is ready. The checks compile immediately, so they can't see this yet.
- **Refuse more materials by name:** those with vertex shaders of their own, or that need a second UV set or vertex colours. Respect materials that turn off shadows or the prepass.
- Point and spot lights get the settings of a directional light. Bevy's own shaders don't care, but a custom one could.
- Make drawing with `StandardMaterial` part of the default checks, and confirm how many draws used a material.
- Test ownership before depth can hide a double.
- Don't make materials for textures that only voxels use.

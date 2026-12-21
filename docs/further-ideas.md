# Further ideas

*Untested possibilities · Started 20 December 2026*

Short notes on approaches worth testing later. Nothing here has been run. See the [research notes](ideas.md) for background, the [roadmap](roadmap.md) for reviewed results and the [Stage 5 decisions](stage5.md) for the accepted direction.

## Pixel-scaled hashed first hits

Stochastic first hits give a real surface, but a fresh random draw each frame speckles and leans on temporal history. Freezing the draw in the voxels turns it back into frozen occupancy, which filled gaps. A middle option is to take the per-ray draw from a hash of the hit's world or object position, quantised to the pixel footprint at that distance, in the manner of [hashed alpha testing](https://casual-effects.com/research/Wyman2017Hashed/Wyman2017Hashed.pdf). Blend between the two nearest power-of-two scales so the pattern doesn't pop as the distance changes. The pattern stays put as the camera or branch moves, so there's no crawling, and it coarsens with distance instead of aliasing. The remaining grain is fixed in place and still needs some spatial or temporal filtering. Include the instance ID in the hash: Stage 5 requires independent draws per instance, and two overlapping crowns sharing a position hash would leave 50% sky instead of 25%. This could be the stable pattern Stage 5 wants for running without TAA. A [clean-room Nanite Voxels plan for Godot](https://github.com/Legoless/GodotNext/issues/165) proposes much the same: 8-bit coverage per voxel against a frame-stable hash. It was unbuilt as of November 2026.

Stage 2 already tested an object-anchored key (`anchored` in `tools/reference/src/voxel/stochastic.rs`). It quantises at a fixed 1/4096 of a cell and froze noise as well as appearance: 30.60 and 35.67 pp filtered error against 7.90 and 8.62 pp for fresh draws. So the questions here are whether scaling to the pixel footprint and adding a little jitter keep that stability without locking in the error. Compare against fresh draws with history on the Stage 4 zoom, reversal and bend replays, measuring gap error, flicker and settle time.

## Choose the extinction fit per cell

Stage 4 found that axis-dependent extinction fixed flat cards but made the linden and pine oblique views worse. These ideas would choose the fit automatically during the bake, without per-asset configuration.

1. **Split by flatness, not by cards versus meshes.** Linden leaves are meshes but are locally flat too. The property that matters is how sheet-like the accepted geometry in a cell is.
2. **Let held-out rays choose.** For each cell, fit both scalar and directional extinction from the bake's ray observations. Keep a subset of ray directions back and select the fit that predicts their hit rates better. Fall back to scalar when the two fits are within sampling noise.
3. **Cheap flatness signal.** The shading fit already stores second moments of the normals. A strongly anisotropic distribution indicates a sheet. Use it as a fast classifier or to skip the held-out test in clearly isotropic cells. Correct for projected-area bias, as the moments come from visible hits.
4. **Follow the tilt, not just the axes.** The current directional fit evaluates `length(k * d)` with three axis rates, so a sheet at 45° fits poorly. That may explain the worse oblique views. Try SGGX projected area, `k(d) = density * sqrt(dot(d, S * d))`, which can represent any orientation and reuses the stored matrix. The roadmap already lists this as a follow-up for angle-dependent coverage.
5. **Override only as a fallback.** The bake knows which materials are alpha-tested cards, so a per-material override is easy. Keep it as an escape hatch, not the main mechanism.

Measure each step against the Stage 4 card fixtures and both trees from front, below and oblique views. Record the fraction of cells choosing each fit and the cost of any per-cell flag in the packed layout.

## Ordinary meshes near, voxels far, no meshlets

Make the whole pipeline two levels: full-detail alpha-tested meshes up close and voxels beyond, with no meshlet path. Keep voxels out of the near range. Crisp leaf edges at a metre or two would need tiny cells, and memory grows with the cube of the resolution.

Start with one system for the whole tree. Wood and foliage switch together and both become voxels at range, where a trunk is only a few pixels wide and a mesh would alias. Keep wood as its own material in the bake, so a trunk can't hide missing foliage in the comparisons. Watch for two failures before adding a special case. A trunk may look blobby just past the handoff. Partly covered edge cells of solid bark may read as see-through, the failure the [Nanite notes](ideas.md#what-nanite-voxels-do) describe. If either holds up, compare a simplified trunk mesh at range against finer cells for wood. Stage 4 excluded wood, so this is untested.

This sidesteps the [meshlet handoff problem](stage4.md#meshlet-handoff). An ordinary mesh can dither itself out in the material during the fade, so the voxels behind it show through. It also runs on the M1 Max, which lacks `TEXTURE_INT64_ATOMIC`, and it keeps alpha-masked cards working. Both representations draw during the fade, so keep that window short.

Watch the cost of the near band. A single full-detail pine took 37 ms against about 2 ms for voxels in Stage 4. Measure how many trees fall inside the mesh range in a realistic forest, and how close the handoff can come before the voxels look soft.

## Switch on screen size, not distance

Trigger the mesh-to-voxel handoff when a voxel's projected size falls below about one pixel, not at a fixed distance in metres. A fixed distance breaks under a zoomed or scoped camera, a different output resolution or a different field of view. Screen size accounts for all of these. It also lets needles and broad leaves switch at their own apparent sizes, as the [research notes](ideas.md#what-nanite-voxels-do) suggest.

Add hysteresis so a tree near the threshold doesn't flip back and forth. Stage 4 already preferred hysteresis to complementary dither for first hits on pine. Sweep the threshold against the Stage 4 zoom and reversal replays, recording softness at the switch, the largest brightness jump and the number of trees drawn as meshes.

## Baker options: global defaults plus per-tag overrides

Wood or no wood is an upstream choice: the baker bakes whatever mesh it is given. Stage 5's "keep wood in the host renderer" becomes a default, not a rule.

- **Nothing about wood, leaves or any material kind is built in.** Tags are names chosen by the project, such as `wood`, `leaf` or `fence`. The configuration maps each tag to settings.
- **Options are global defaults plus a map from tag to overrides.** Each value is a partial set of options that replaces only the fields it names.
- **Behaviour is parameters, not categories.** There is no built-in solid or porous. The main dial is gap keeping: how see-through a partly filled cell stays. At 0 it rounds up to opaque, so trunk edges don't leak. At 1 it keeps every measured gap, as foliage needs. Fit choice (auto, scalar or directional) is another parameter.
- **Channels are the only storage concept.** Each tag picks a channel. Each channel is fitted from its own tags' hits with its own parameters. The default is two channels, but nothing in the code names them.
- **Detect a starting configuration, allow overrides.** An alpha-tested material suggests high gap keeping; a closed, watertight mesh suggests low gap keeping.
- **Presets are default configurations.** Foliage only, whole tree and solid object.
- **Keep one grid per asset at first.** Leave voxel size out of the per-tag overrides; tags change how each cell is fitted, not the grid.
- **Mixed cells: an experiment, not a commitment.** One fit per cell stays the baseline. Several channels per cell is worth trying only to see whether the look justifies the cost. For example, a branch running through leafy crown.
  - *One extinction per channel in each cell.* A ray spends its optical-depth budget against the sum of the channels. On a hit, the channel is picked in proportion to its rate, and the attributes come from that channel. The branch stays dense and the leaves keep their gaps. This costs a rate per extra channel and possibly separate colour and shading in mixed cells.
  - *Priority.* Each cell keeps a single fit from the winning channel, chosen by a per-channel priority and threshold. It is cheaper, but expect thick, blobby branches poking out of the crown and lost gaps beside them.
  - Measure the bytes and traversal time of each, then gap error and branch silhouette near the trunk.
- **Runtime cost of extra channels.** Gap keeping and fit choice are bake-time settings that shape the fitted rates, so the shader never sees tags or dials. Per step the ray reads one extra rate in mixed blocks, sums them and picks a channel on a hit. It takes the same number of steps. Expect this to be close to free, apart from the extra fetches in mixed blocks.
- **Memory layout for extra channels.** Don't make cells variable-size. Stage 5's layout gives each 4³ block a presence mask and an offset into a packed pool. Add a second offset per block into a separate pool for the second channel, with a sentinel meaning none. The shader touches the second pool only when that offset is set. Every block header grows by 4 bytes; only mixed blocks pay for second-channel cells. Each of those cells may need its own colour and shading as well as its rate, up to roughly doubling those blocks. Mixed blocks should be rare, so measure the actual share on both trees before judging the overhead.
- **Let the experiment decide whether it becomes a setting.** If extra channels turn out cheap enough, or look clearly better, always enable them. Only if it is a real trade-off, add a system-wide option chosen when the plugin starts. With the option off, assets are baked without the extra pointer, saving its 4 bytes per block. The shader variant then skips the check entirely.

```yaml
defaults: { edge: 0.05, rays_per_cell: 64, fit: auto, gap_keeping: 1.0, channel: 0 }
tags:
  leaf:  {}                                  # defaults
  card:  { fit: directional }
  fence: { fit: directional }
  wood:  { channel: 1, fit: scalar, gap_keeping: 0.0 }
```

Option names are illustrative.

## From prior art

- **Deform a cage for wind, trace the baked grid unchanged.** AMD wraps animated foliage in a coarse tetrahedral cage, animates only the cage, and maps rays back into the rest pose ([HPG 2026](https://www.jonpeddie.com/news/amd-nvidia-rework-foliage-rendering/)). Voxlets already traverses in specimen space, so a ray could be mapped through the cage into the baked grid. This beats rigid per-bone voxel chunks, which crack at joints, and fits Stage 5's deformation inputs. Drive distant cages from a merged skeleton tuned to the average sway, as NVIDIA does for far plants, and stop animating below a screen size, as Epic does.
- **Choose the level per brick cluster by measured error.** Nobody sets a switch distance in [Nanite Voxels](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-foliage). The mesh is split into clusters, each with its own chain of simpler versions. At build time, every cluster at every level keeps whichever version, simplified triangles or voxels, has less error against the original. At runtime, each cluster switches independently by screen-space error. For Voxlets alone, apply the same idea within the voxels. Store a bake error per cluster of bricks at each level, and let each cluster pick its level by that error and its projected size. A crown's dense core can then go coarse while its silhouette stays fine, instead of the whole tree switching at once.
- **Follow-up for a combined meshlet and voxel system.** When Voxlets joins Bevy meshlets, go after Epic's full version: per-cluster selection between simplified triangles and voxels by measured error. Trunk and bark clusters would stay triangles far out, while leafy clusters turn to voxels early, with no per-asset switch distance. This depends on the open meshlet handoff (a meshlet giving up depth before material shading), `TEXTURE_INT64_ATOMIC`, and Bevy meshlets' Vulkan and Metal restriction. It also needs the meshlet builder to expose its per-cluster error so the voxel bake can compete with it.
- **GPU-driven culling and streaming.** [Aokana](https://arxiv.org/pdf/2505.02017) culls chunks, tests 8 × 8 tiles against the previous frame's depth, then retests wrongly culled tiles. It streams by error, letting coarse parents stand in until children load. Use it as a template once Stage 5's whole-level streaming needs replacing. Don't copy its downsampling rule: keeping a voxel when 2 of 8 children are filled and averaging colour closes foliage gaps.
- **Watch: splatting instead of tracing.** Nanite Voxels rasterizes pixel-sized voxels front to back into the visibility buffer. If Voxlets ends up with voxels near one pixel, compare splatting with traversal for cost. Keep in mind that splatting loses the in-cell hit depth.

## Procgena: specimens and grass

- **Trees, stones, dead wood, mushrooms.** These follow Procgena's chain of game mesh, lower mesh, octahedral impostor, then tile impostor. Voxlets could replace the specimen impostor step by baking the known mesh offline, as it does today. It could also feed the tile impostors later. This looks fairly straightforward.
- **Grass voxels replace the painted far colour, which looks poor.** Past the grass radius, Procgena paints the grass colour onto the terrain. It is nearly free but looks flat and substandard. The voxel layer replaces it with height, silhouette and gaps, most visibly for tall cover such as prairie, bracken, reeds and pampas, seen side-on or on hills. It is a visual upgrade and adds some cost; it does not make grass faster.
- **Keep that cost tiny.** The layer is only one or two voxels deep, so each ray takes a few steps and can stop early once it is opaque. Beyond some distance, trace at half resolution, since the result is soft anyway. Set a budget and measure against the painted colour.
- **Grass speed is a separate job.** Procgena's grass cost is pixel shading in the first 50 m; cutting everything beyond 60 m saved only 9%. Making grass faster means work on the near blades, not on the far layer.
- **Chain for grass.** Full blades, then simplified blades, then voxels, handing off with the existing per-blade dither.
- **One tile per plant mix, reused everywhere.** Bake a small tile, a couple of metres square, per mix of plants and stamp it wherever that mix grows, like 3D texture tiling. Bake on the GPU once a GPU baker exists, when the mix first comes into voxel range. Cache it and regenerate it from the hash when needed; no disk storage. A few variants per mix, randomly rotated and flipped, reduce repetition.
- **Local detail on top at runtime.** Thin the tile by the field's density masks, lower it where grass is mown or trampled, and bend it to sit on the terrain. Edits then need no rebake.
- **Noise to hide the tiling.** Smooth, low-frequency world-space noise a few metres across nudges density, height, colour and the tile sampling offset. Lock it to world position so it doesn't shimmer. Avoid fine noise, which sparkles at distance.
- **Directional extinction matters here.** Blades are mostly upright, so the field is solid side-on and open from above, like the card result.
- **Cheaper fallback.** A per-mix profile of density by height and direction, multiplied by the masks, instead of a full tile.
- **Ferns and bushes** are generated the same way and currently fade out at the grass radius. They can share the tile.

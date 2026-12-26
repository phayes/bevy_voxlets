# Are far meshes still worth it?

Distant voxels have become much cheaper, so this compares them with far meshes again. A far mesh combines
all trees on a square of ground into one mesh.

**With today's settings, far meshes save 0 to 13%.** The trunks are the reason: they have no voxels, so
they can't join a far mesh and are still drawn one by one. **Once whole trees can be replaced, distant
frames take a third of the time without any far mesh, and an eighth with them.**

These are rough numbers from an M1 Max on 25 December 2026: one run of 25 frames each, without checking
that the machine was quiet. They only support conclusions about large differences. All are GPU times per
frame in milliseconds at 1920 × 1080, without shadows, with one voxel pass and a still camera.

## Looking down on a forest

Each far mesh has cells about as wide as it would get at that distance, and spans 64 cells.

| Trees | Distance | Cells | Today | Today, far meshes | Trunks as voxels | The same, far meshes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,600 | 235 | 0.25 | 5.6 | 6.7 | 6.4 | 5.0 |
| 7,000 | 490 | 0.5 | 7.3 | 7.6 | 7.3 | 7.3 |
| 25,000 | 930 | 1 | 15.0 | 15.0 | 9.8 | 7.1 |
| 100,000 | 1,850 | 2 | 44.6 | 38.7 | **15.6** | **5.2** |

"Trunks as voxels" also adds three coarser sizes of voxels. Today's coarsest are 0.32 units wide, but at
1,850 units about 2.2 would be enough. The coarser sizes alone save 4 of the 44.6 ms.

## From inside and from the edge

| 100,000 trees | Today | Coarser sizes | Trunks as voxels too |
| --- | ---: | ---: | ---: |
| Inside | 35.4 | 34.0 | 56.1 |
| From the edge | 49.5 | 44.4 | 44.4 |

- **Close up, trunks are much faster as triangles.** Each one adds a second box of voxels to the tree, and
  rays have to go through both.
- **Switching trunks later didn't help in this test.** Trees in the middle of the switch are handled one by
  one. That cost up to 37 ms of CPU time per frame. But the trunks also kept more triangles than usual,
  because parts with voxels had to keep 80% of their surface at the time.
- **Far meshes with cells of 1 don't help from the edge:** 43.8 ms instead of 44.4. Most trees in view are
  too close for them.

## Limits of far meshes today

- **A mesh can be about 125 cells wide.** Larger ones need more than the 512 MiB of temporary memory for
  baking. So groups of 128 units need cells of at least 1 unit, which look right from about 900 units on.
- **Baking takes 0.25 to 0.55 seconds for each mesh** while the scene is drawn.
- **Listing all members in every frame takes 8 ms of CPU time** for 100,000 trees.

## One set of voxels for the whole tree

This led to [shared voxels](models.md#draw-whole-trees-as-voxels): in the distance, one set replaces both
the trunk and the leaves. The finest are 0.16 units wide here, so trees change at about 208 units.

| 100,000 trees | Without shared voxels | Shared voxels |
| --- | ---: | ---: |
| Looking down, no shadows | 40–44 | **8.7** |
| From the edge, no shadows | 45–50 | **28–36** |
| Inside, no shadows | 35–37 | 34–36 |
| Looking down, four shadow maps | 129 | **61** |
| From the edge, four shadow maps | 89 | **72** |

These are as rough as the numbers above, from one or two runs each. The shadow maps were redrawn in every
frame. Preparing a frame from the edge took about 3 ms of CPU time.

**Next, measure far meshes again,** only for more than about 900 units, with cells and groups that double
in size with distance.

## Run it again

```sh
cargo run --release -p lodlets_wgpu --example still_objects -- --counts 100000 --view above \
  --lights 0 --passes 1 --motion still --shared 0.16 --coarser 3
```

Add `--far 2 --group 128 --far-switch 2.5` for the far meshes. Leave out `--shared` and `--coarser` for
trees whose trunks stay triangles. "Trunks as voxels" was measured with an option that shared voxels
have replaced.

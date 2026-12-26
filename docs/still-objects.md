# Many objects that never move

Measurements for [issue 25](https://github.com/phayes/lodlets/issues/25), which plans how to draw
100,000 or more still objects without listing them in every frame.

## Now: tiles in several sizes

**112,000 scattered trees of 12 models cost the library 4 to 8 ms of CPU time per frame, down from 27
to 178 ms.** The GPU takes the same time or slightly less, and the image stays the same.

With a single size of tile, sparse landscapes gained little. Most tiles of 32 units had fewer than
four objects of the same model, so the CPU visited each object. Tiles now come in eight sizes, from
32 to 4096 units, and the smaller ones lie within the larger ones. Each camera and shadow map uses:

- larger tiles further away, with a radius of up to half the distance. For a shadow map of the sun,
  the limit is a quarter of the map's width instead.
- at most 4096 objects in a tile, or 64 if it's partly out of view.
- only the smallest tiles for objects that belong to a far mesh.

The trees stand at random places on hills. Four shadow maps reach 12, 40, 130 and 420 units, or 145 to
2,030 units from above, where all trees are in view.

| Trees | Width | Camera | CPU before | CPU now | GPU before | GPU now | One by one, before | Now |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 112,000 | 2,900 | Above, still | 133.2 | **5.9** | 60.2 | 54.2 | 102,077 | 693 |
| | | Above, moving | 177.6 | **8.1** | 205.9 | 200.5 | 102,077 | 692 |
| | | Middle, still | 26.7 | **4.4** | 31.1 | 30.1 | 28,011 | 1,272 |
| | | Middle, moving | 31.9 | **7.1** | 126.2 | 124.9 | 28,004 | 1,270 |
| 400,000 | 5,500 | Middle, still | 74.6 | **6.5** | 52.2 | 48.7 | 75,327 | 1,330 |
| | | Middle, moving | 86.6 | **9.7** | 152.0 | 145.1 | 75,322 | 1,337 |

The dense scene with one model, which already worked well, didn't get slower:

| Trees | Camera | CPU before | CPU now | GPU before | GPU now |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100,000 | Middle, still | 2.0 | 1.8 | 35.8 | 35.1 |
| | Middle, moving | 3.4 | 3.1 | 104.8 | 104.5 |
| | Edge, still | 1.8 | 1.1 | 47.8 | 48.2 |
| | Edge, moving | 2.4 | 1.7 | 92.8 | 92.8 |

All times are in milliseconds, measured on an M1 Max with Metal on 25 December 2026. "Before" is commit
`9ba0d3c`. Each time is the median of four runs that took turns with the other version, after one pair
that doesn't count. The 400,000 trees had two runs. GPU time is how long the app waited for the GPU.

- **The lists on the GPU grow by up to 4%,** to 499 MB from above and 292 MB with 400,000 trees.
- **RTX 3050 timings are still to do.**

## Coarse shadow maps

**Frames that draw all shadow maps again take the GPU 10 to 13% less time, and the CPU 11 to 28% less.**
In a shadow map too coarse to show the difference, still trees now cast their shadows as voxels even
next to the camera. Before, trees that the camera saw as triangles were triangles in every map.

| Trees | Shadow maps | GPU before | GPU now | CPU before | CPU now |
| --- | --- | ---: | ---: | ---: | ---: |
| 180,000, scattered | One, reaching 1,500 units | 129.9 | **113.1** | 6.9 | 5.0 |
| 112,000, scattered | Four, reaching 145 to 2,030 units | 123.0 | **110.7** | 6.7 | 5.9 |
| 100,000, dense | Four, reaching 12 to 420 units | 103.7 | **93.6** | 2.9 | 2.3 |

These are times per frame in milliseconds for a moving camera in the middle, with every map drawn again
in each frame. Each map has 2048 × 2048 pixels. With stored shadows, few or no frames draw them, so the GPU gains little on average:

| Trees, with stored shadows | GPU before | GPU now | CPU before | CPU now | Maps kept before | Now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 180,000, scattered | 40.2 | 38.1 | 6.0 | 4.2 | 98% | 100% |
| 100,000, dense | 38.7 | 36.2 | 2.2 | 2.1 | 95.5% | 97.5% |

GPU times are averages and CPU times are medians. "Before" is commit `0676c6f` with the example's new
options, on the same M1 Max. Each number is the median of three runs of 50 frames that took turns with
the other version, after one pair that doesn't count. All use one voxel pass.

- **A map counts as coarse** if it may use voxels at least six times wider than the finest ones of the
  parts that switch. In sharper maps, triangles are faster, so those still follow the camera.
  [Shared voxels](models.md#draw-whole-trees-as-voxels) only have to be small enough for the map if
  they replace parts that have voxels of their own.
- **The shadows are closer to the right size.** Compared with a sharp map, voxels cover 2% too little of
  a coarse map, and triangles cover 12% too much.
- **Trunks still cost time here,** because they have no voxels. Shared voxels would replace them. Trees
  that sway cost time too, because voxels don't move.
- **Lamps don't gain anything.** This only works for parallel light, such as the sun's.
- **Loading voxels redraws fewer stored maps.** A map stays as it is if its own voxels are fine enough.
- **RTX 3050 timings are still to do.**

To repeat this, run the example with `--store off`. For the first row, add `--counts 180000 --models 12
--width 2900 --reaches 1500`. The test `coarse_shadow_maps_draw_only_voxels` checks the shadows.

## Shadow maps that follow the camera

**A walking camera now costs the GPU 47 to 74% less time on average, and most frames take as long as
with a still camera.** Shadow maps of the sun usually move with the camera, and used to be drawn again
in every frame. Now 95 to 100% of them are reused.

| Trees | Camera | Maps kept | Average before | Now | Slow frames before | Now | CPU before | CPU now |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000, dense | Middle | 95% | 103.6 | **39.4** | 105.6 | 59.3 | 3.2 | 1.9 |
| 100,000, dense | Edge | 99.6% | 91.6 | **48.3** | 93.9 | 50.6 | 1.7 | 1.3 |
| 112,000, scattered | Middle | 98% | 123.8 | **32.6** | 125.6 | 53.5 | 7.4 | 4.8 |
| 112,000, scattered | Above | 100% | 199.1 | **54.6** | 200.8 | 54.9 | 9.2 | 6.2 |

All times are in milliseconds, for a walk at about 3 units per second with one voxel pass. Averages and
slow frames are GPU times. 95% of frames are faster than the slow one. The CPU time is the median.
"Before" is commit `b880d39` on the same M1 Max. Each number is the median of three runs of 60 frames
that took turns with the other version, after one pair that doesn't count. A still camera takes the
same time as before.

- **A map that keeps moving is stored with a margin** of 1/16 of its width on each side. It is drawn
  again when the camera gets close to the edge, or when changing trees could look different.
- **Redraws are spread out.** If several maps are only slightly out of date, one is drawn per frame.
- **Each map needs 27% more memory while it moves.** The limit for all of them is now 128 MiB. Maps that
  don't fit are drawn as before.
- **The map must move by whole pixels,** as Bevy's do. Turning the light or zooming draws it again.
- **Fast cameras gain less,** because they reach the edge sooner.

The test `shadow_maps_that_follow_the_camera_are_reused` compares them with fresh ones, and the
`joined` part of Bevy's checks does so for three cascades.

## Stored shadows while the camera moves

This was the step before, for shadow maps that stay in place.

**A camera that walks redraws them in 0 to 5% of frames instead of all.** That cuts the GPU time by 58
to 73%. It helps lamps, and a sun whose map covers the whole landscape.

| Trees | Camera | Maps kept | GPU before | GPU now | CPU before | CPU now |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100,000, dense | Middle | 95% | 111.1 | **46.7** | 3.5 | 2.3 |
| 112,000, scattered | Middle | 98% | 125.8 | **33.7** | 8.7 | 5.6 |
| 112,000, scattered | Above | 100% | 199.2 | **54.2** | 9.9 | 6.7 |

These are average times per frame in milliseconds, for a walk at about 3 units per second. Each is the
median of four runs of 40 frames that took turns with the other version, after one pair that doesn't
count. "Before" is commit `636ac5e` on the same M1 Max. A still camera takes the same time as before.

Whether a tree casts its shadow as triangles or voxels depends on its distance from the camera. That
used to make every map with a switching or fading tree out of date as soon as the camera moved. Now:

- **Stored maps go by the camera position at which they were drawn.** They are drawn again once
  changing trees could look about 5% larger or smaller. The nearest one decides how far that is.
- **A frame that does redraw costs as much as before,** so some frames take longer than others.
- **Kept maps are slightly out of date.** Among trees, at most 1,065 pixels of the shadow map differed
  from a fresh one. If all trees switched at once, 710,791 would.
- **A fast camera gains less.** Close to the nearest switching trees, 0.3 units per frame at a distance
  of 14 use up the 5% in about three frames.
- **Turning in place redraws nothing,** unless a switching object is stretched unevenly.

To repeat this, add `--shadows stay` to the example. The tests `stored_shadows_stay_close_to_fresh_ones`
and `stored_shadows_follow_a_camera_that_jumps` compare the shadows.

## Before that: tiles of one size

**100,000 still trees cost the library 3.3 to 3.6 ms of CPU time per frame while the camera stands
still, and 4.3 to 6.7 ms while it moves.** Before any change it was 224 to 292 ms. In Bevy, the whole
frame takes 8.1 ms instead of 279 ms.

**The GPU pays a little for this.** Its whole frame takes up to 25% longer with crowds than without,
see below.

LODlets sorted objects into tiles of 32 × 32 × 32 units. If all objects of a tile are certain to be
drawn in the same way, the CPU handles the tile as one "crowd", and the GPU lists its objects.
Otherwise the CPU visits each of them. With 7,000 to 250,000 trees, it visits 588 to 631 from the
middle and 76 to 114 from the edge.

These use the same scenes and computer as step 0 below, at commit `0557826`. Each time is the median
of four runs, after one that doesn't count, and each run gives the median of 15 frames. All times are
in milliseconds. `crowds` is the setting in `FrameSettings`: when it's off, the CPU visits every
object in view.

### CPU time of the library

| Trees | Crowds | Middle, still | Middle, moving | Edge, still | Edge, moving |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7,000 | On | 2.2 | 5.2 | 1.0 | 2.0 |
| | Off | 10.5 | 21.9 | 13.3 | 21.9 |
| 25,000 | On | 2.8 | 6.0 | 1.6 | 2.6 |
| | Off | 30.3 | 58.1 | 41.3 | 59.9 |
| 100,000 | On | 3.6 | 6.7 | 3.3 | 4.3 |
| | Off | 72.1 | 120.4 | 136.5 | 134.4 |
| 250,000 | On | 3.8 | 7.1 | 6.0 | 7.0 |
| | Off | 117.9 | 120.2 | 231.2 | 244.0 |

These totals include `prepare`, `record` and the submission. Most runs were within 15% of each other.
Three cases varied more: 27% for 7,000 trees and 61% for 250,000 with crowds, both from the middle with
a still camera, and up to 24% for the moving camera at the edge without crowds.

### Steps of `prepare`

With 100,000 trees:

| Step | Crowds: middle, still | Middle, moving | Edge, still | Edge, moving | No crowds: middle, still | Middle, moving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Poses | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| Tiles in view | 0.49 | 0.46 | 0.55 | 0.58 | 2.84 | 2.81 |
| Shares | 0.05 | 0.05 | 0.02 | 0.02 | 3.69 | 3.61 |
| Voxels wanted soon | 0.06 | 0.05 | 0.01 | 0.01 | 3.74 | 3.75 |
| Movement | 0.00 | 0.00 | 0.00 | 0.00 | 0.09 | 0.09 |
| Far meshes (there are none) | 0.01 | 0.01 | 0.01 | 0.01 | 0.85 | 0.84 |
| **Voxel lists** | **0.74** | **0.75** | **0.59** | **0.59** | 15.95 | 15.98 |
| Fades | 0.35 | 0.33 | 0.35 | 0.35 | 11.50 | 11.48 |
| Comparing stored shadows | 0.55 | 0.53 | 0.26 | 0.24 | 13.23 | 12.36 |
| Planning meshlets | 0.19 | 1.17 | 0.33 | 0.55 | 6.92 | 23.89 |
| Uploading meshlets | 0.22 | 1.74 | 0.27 | 0.58 | 10.85 | 41.85 |
| All of `prepare` | 2.85 | 5.34 | 2.58 | 3.13 | 71.28 | 118.98 |

**Voxels now cost the CPU at most about 1 ms.** Their lists, shares and "wanted soon" together take 0.6
to 0.9 ms with 100,000 trees, and 1.1 ms with 250,000 from the edge. Moving this work to the GPU can't
save more than that. What is left while the camera moves is mostly planning and uploading meshlets.

### Uploads

| Trees | Middle, still | Middle, moving | Edge, still | Edge, moving |
| ---: | ---: | ---: | ---: | ---: |
| 7,000 | 0.18 MB | 0.98 MB | 0.06 MB | 0.17 MB |
| 25,000 | 0.23 MB | 1.10 MB | 0.12 MB | 0.28 MB |
| 100,000 | 0.31 MB | 1.23 MB | 0.31 MB | 0.50 MB |
| 250,000 | 0.40 MB | 1.29 MB | 0.66 MB | 0.86 MB |

### GPU time

The whole frame, with the step that chooses voxels in brackets:

| Trees | Crowds | Middle, still | Middle, moving | Edge, still | Edge, moving |
| ---: | --- | ---: | ---: | ---: | ---: |
| 7,000 | On | 18.0 (0.6) | 70.4 (0.6) | 12.7 (0.6) | 53.8 (0.6) |
| | Off | 16.4 (0.5) | 66.1 (0.5) | 11.1 (0.5) | 48.9 (0.5) |
| 25,000 | On | 23.2 (1.3) | 83.5 (1.3) | 20.0 (1.4) | 63.3 (1.4) |
| | Off | 18.8 (1.0) | 78.4 (0.9) | 16.0 (1.0) | 55.5 (1.0) |
| 100,000 | On | 31.2 (2.8) | 103.6 (2.7) | 37.8 (3.6) | 85.3 (3.5) |
| | Off | 26.0 (2.0) | 97.0 (2.0) | 55.6 (4.6) | 80.0 (2.8) |
| 250,000 | On | 40.9 (3.9) | 112.5 (3.4) | 66.3 (7.0) | 121.5 (6.9) |
| | Off | 49.0 (4.3) | 106.6 (2.7) | 72.0 (7.1) | 121.0 (5.2) |

- **Crowds make the GPU slower in most cases**, by 6 to 14% for 7,000 trees and 6 to 25% for 25,000. Choosing
  voxels explains only 0.1 to 0.9 ms of that. Drawing the camera's voxels and the meshlets takes longer
  too, although the images and the numbers of meshlets are the same. The reason isn't known yet.
- **Don't compare the still cameras with 100,000 trees or more.** Without crowds, the GPU waits for
  the CPU for most of the frame and may run at a lower clock. Those runs varied by up to 21%.
- **The lists need 280 MB** with 100,000 trees and up to 352 MB with 250,000. Crowds barely change
  that.

### Bevy

| Entities | Main world | Extraction | Rendering | Whole frame | Without models |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7,000 | 0.9 | 0.2 | 3.3 | 4.5 | 2.5 |
| 25,000 | 1.5 | 0.3 | 3.4 | 5.2 | 2.7 |
| 100,000 | 3.7 | 0.5 | 3.9 | 8.1 | 3.1 |
| 250,000 | 7.7 | 0.9 | 4.6 | 13.2 | 3.7 |

The plugin keeps the objects in the render world and looks only at entities that changed. The largest
part left is Bevy's own work in the main world.

### What still depends on the scene

- **Trunks never turn into voxels in this model.** The CPU still plans triangles for a crowd whose
  leaves are voxels, until its trunks fade out.
- **Objects that differ in scale settings don't form crowds,** as `docs/renderer.md` explains. The CPU
  handles them one by one.
- **Apps still list all members of far meshes in every frame.** That happens before `prepare`, isn't
  part of these times and hasn't been measured.
- **The GPU redraws stored shadows once after a single tree moves,** if they were in use before. It
  takes three frames if the tree is in a crowd.

## Step 0: before any change

**100,000 still trees cost 224 to 268 ms of CPU time per frame while the camera stands still, and
about 290 ms while it moves.** The cost grows with the number of objects, at roughly 2 to 3 µs each,
whether or not they are in view. In Bevy, the plugin takes another 72 ms to copy them to the render
world.

Measured on 25 December 2026 at `a45e442` plus the timers, on a Ryzen 9 5900HX and an RTX 3050 Laptop
with Vulkan and driver 621.47, on Windows 11. The scene is a square of copies of the example tree,
4.5 units apart, with four shadow maps of 2048 × 2048 that reach 12, 40, 130 and 420 units. The camera
either stands in the middle or looks across from the edge. There are no far meshes.

All times are in milliseconds. Each is the middle one of three runs, and each run gives the median of
15 frames. The CPU totals of the other two runs were within 3% of the middle one, or 5% with 250,000
trees.

When the camera moves, all four shadow maps follow it exactly, so none can be stored. That is the
worst case. An app that moves its shadow maps in steps would redraw fewer.

### CPU time of the library

| Trees | Middle, still | Middle, moving | Edge, still | Edge, moving |
| ---: | ---: | ---: | ---: | ---: |
| 7,000 | 17.4 | 29.7 | 20.9 | 29.5 |
| 25,000 | 58.2 | 88.9 | 69.5 | 91.0 |
| 100,000 | 223.9 | 289.5 | 267.6 | 291.6 |
| 250,000 | 445.0 | 554.5 | 463.3 | 533.9 |

This includes the app's own list of objects, `prepare`, `record` and the submission. With a camera in
the middle and 100,000 trees, the steps are:

| Step | Still | Moving |
| --- | ---: | ---: |
| The app lists its objects | 2.6 | 2.6 |
| Poses, shares, movement, far meshes and voxels wanted soon | 16.1 | 16.2 |
| Voxel rows and lists | 90.7 | 90.5 |
| Fades | 16.5 | 16.4 |
| Comparing stored shadows | 46.2 | 45.4 |
| Planning meshlets | 12.9 | 48.4 |
| Uploading meshlets | 35.1 | 64.8 |
| The rest of `prepare` | 2.7 | 3.6 |
| Recording and submitting | 1.0 | 1.5 |

### Uploads

| Trees | Middle, still | Middle, moving | Edge, still | Edge, moving |
| ---: | ---: | ---: | ---: | ---: |
| 7,000 | 3.4 MB | 7.8 MB | 4.6 MB | 8.1 MB |
| 25,000 | 11.8 MB | 22.5 MB | 16.2 MB | 23.4 MB |
| 100,000 | 45.6 MB | 64.2 MB | 63.5 MB | 73.1 MB |
| 250,000 | 112.1 MB | 130.8 MB | 157.4 MB | 167.3 MB |

### Bevy

These frames use the sample bush and rock, and Bevy's default cascades. The model and the shadow maps
differ from those above, so don't subtract one table from the other. Rendering includes `prepare`.

| Entities | Main world | Extraction | Rendering | Whole frame |
| ---: | ---: | ---: | ---: | ---: |
| 7,000 | 1.0 | 3.9 | 18.3 | 23.3 |
| 25,000 | 1.7 | 16.3 | 59.8 | 77.8 |
| 100,000 | 3.8 | 72.2 | 201.6 | 278.7 |
| 250,000 | 8.1 | 223.0 | 485.5 | 718.3 |

The same entities without models take 2.5 to 3.7 ms per frame, of which extraction is 0.2 ms. So
almost all of the extraction time is the plugin's own.

### GPU time of choosing voxels

| Trees | Middle, still | Middle, moving | Edge, still | Edge, moving |
| ---: | ---: | ---: | ---: | ---: |
| 7,000 | 0.5 | 0.5 | 0.5 | 0.5 |
| 25,000 | 1.0 | 1.0 | 1.6 | 1.2 |
| 100,000 | 6.0 | 2.4 | 5.9 | 3.4 |
| 250,000 | 7.0 | 3.4 | 8.1 | 6.1 |

**Don't trust the still cameras with 100,000 trees or more.** They do no more work than the moving
ones, but take up to 2.5 times as long. The GPU is idle for most of these frames, so it may be running
at a lower clock. Measure this again once the CPU is faster.

### What the camera sees

| Trees | Camera | Out of view | Leaves are voxels | Switching | All triangles |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100,000 | Middle | 81,609 | 18,343 | 25 | 23 |
| 100,000 | Edge | 32,615 | 67,385 | 0 | 0 |
| 250,000 | Middle | 204,610 | 45,338 | 25 | 27 |
| 250,000 | Edge | 82,692 | 167,308 | 0 | 0 |

These come from a temporary counter in `prepare`, which is no longer there. It tested the bounds of
each tree's voxels against the camera and looked at the tree's shares.

**Only about 50 trees are triangles or near the switch, however large the landscape is.** A tile whose
members all do the same could be handled at once. Trunks never turn into voxels in this model, so a
tile of voxels still has triangles to draw until they fade out.

### Far meshes

The `lodlets_renderer` example makes 30 far meshes for 1,600 trees. They take 34.6 MB, so about
1.15 MB each. At that size, tiles of 32 × 32 units would need about 2,000 far meshes for 100,000
trees: 2.3 GB, where the plugin's default limit is 512 MB. So most tiles can't rely on having one.

The time to bake each far mesh is still unknown. All 30 were ready 22 seconds after the example
started, but that includes baking the tree and compiling shaders.

## Run it again

```sh
cargo run --release -p lodlets_wgpu --example still_objects -- --frames 15
cargo run --release -p lodlets_wgpu --example still_objects -- --frames 15 --view overlook
cargo run --release -p lodlets_wgpu --example still_objects -- --frames 15 --crowds off
cargo run --release -p lodlets_wgpu --example still_objects -- --frames 15 --counts 112000 \
  --models 12 --width 2900 --view above
cargo run --release --example still -- --frames 15
```

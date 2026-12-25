# Many objects that never move

Measurements for [issue 25](https://github.com/phayes/lodlets/issues/25), which plans how to draw
100,000 or more still objects without listing them in every frame.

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
cargo run --release -p lodlets --example still_objects -- --frames 15
cargo run --release -p lodlets --example still_objects -- --frames 15 --view overlook
cargo run --release --example still -- --frames 15
```

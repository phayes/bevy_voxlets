# Dense crowds

Where the GPU's time goes when thousands of trees overlap, and what could save some of it. For
[issue 24](https://github.com/phayes/lodlets/issues/24).

Unless noted, times are the GPU time in ms that a crowd adds to a 1920×1080 frame, measured on
25 December 2026. The first three sections are about a laptop RTX 3050 with Vulkan.
[How many passes](#how-many-passes) is about an M1 Max with Metal. The trees are lindens, baked on
each machine.

## Where the time goes

One run of 24 frames for each scene:

| Crowd | Total | Choose voxels | Camera voxels | Shadow voxels |
| --- | ---: | ---: | ---: | ---: |
| 4,096 crowns, about 10 deep | 43.6 | 0.1 | 33.0 | 9.7 |
| The same with solid voxels | 28.0 | 0.1 | 21.3 | 5.6 |
| 4,096 crowns, about 3 deep | 10.7 | 0.1 | 6.8 | 3.2 |

**Nearly all of it is rays through voxels.** If the shader discards every pixel of the camera's boxes
at once, they take about 4 ms.

## The prototype: drawing nearer trees first

The prototype is on the branch `issue-24-slices-prototype`. It makes three changes:

1. **Boxes are drawn at their nearest depth,** and the shader promises that no voxel is nearer
   (`@early_depth_test(less_equal)`). Then the GPU can skip pixels behind something else.
2. **Trees are sorted from near to far.**
3. **The camera's voxels are drawn in slices,** also from near to far. The depth is copied after each
   slice, so that rays into the next one stop at the trees in front.

| Crowd | Before | 1 and 2 | With 4 slices | With 8 slices |
| --- | ---: | ---: | ---: | ---: |
| 4,096 crowns, about 10 deep | 44.3 | 36.1 | **30.2** | 29.5 |
| The same with solid voxels | 28.2 | 23.0 | **20.0** | 20.0 |
| 64 trees | 1.4 | 1.5 | 1.7 | 2.0 |

These are medians of four runs of 10 frames, with the versions taking turns. In the crowd that is 3
deep, 4 slices took 9.9 ms instead of 10.8 in a single run.

- **The prototype also turns tiles off,** because tiles list their trees on the GPU, in no fixed
  order. In the crowd 3 deep, that alone saved about 5%.
- **The first change alone saves about 6%.** The GPU still runs the shader for 17.4 million pixels when
  the finished depth is already there, so it seems to skip only whole blocks of pixels. Leaves rarely
  hide a whole block.
- **A test of the depth at the start of the shader** saved nothing more.

## The finished version

- **Tiles stay on.** The CPU picks depths that split a view into eight slices with about as many
  voxels each. A shader then puts each box of voxels into its slice.
- **The camera shares its slices among up to four passes,** unless you choose
  [another number](#how-many-passes). The order within a pass still helps the GPU skip pixels.
- **Shadow maps use slices too,** in one pass, because their rays don't stop at other surfaces.
- **Slices are used only where boxes of voxels cover the image about four times over.** Other scenes
  are drawn in one pass, as before.
- **Images stay the same.** The test `trees_look_the_same_in_slices` finds at most one pixel that
  differs. It also covers devices with and without early depth tests.

**Its final timings on the RTX 3050 are still missing.** Another program was using the GPU at the
time.

## How many passes

Set the most passes with `LodDrawSettings::voxel_passes` in Bevy, or `FrameSettings::voxel_passes` in
your own renderer. The default is 4. With 1, voxels are still drawn from near to far. With 0, they
are drawn in no particular order.

On the M1 Max, **more passes save time in dense crowds and cost time in open landscapes**:

| Scene | Before | 0 | 1 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 crowns, about 11 deep | 50.7 | 42.6 | 34.2 | 31.5 | **29.7** |
| The same with solid voxels | 26.7 | 23.0 | 19.2 | 17.7 | **17.0** |
| 4,096 crowns, about 5 deep | | 20.0 | 19.9 | **18.5** | |
| 4,096 crowns, about 3 deep (not sliced) | 13.3 | 13.0 | | 13.0 | |
| 64 trees (not sliced) | 1.5 | 1.6 | | 1.5 | |
| 100,000 trees, seen from inside | 35.1 | **34.9** | **34.9** | 43.8 | 44.1 |
| 100,000 trees, seen from the edge | 47.4 | **47.4** | **47.4** | 51.2 | 55.1 |
| Ridge, overlook | 51.8 | 40.6 | **40.5** | 40.9 | 42.8 |
| Ridge, pines | 51.7 | **48.0** | 48.8 | 48.5 | 48.9 |

"Before" is commit `bef491b`, without slices or early depth tests. The last four rows are whole frames
with a camera that stands still or shadows that settled. All are medians of three to six runs, with
the versions taking turns.

- **One pass is the safe choice on Apple's GPUs.** It keeps about three quarters of the gain in the
  deepest crowd. Its only loss is about 2% in Ridge's pines.
- **Splitting the pass is what costs time there,** not copying the depth. Without any copies, three
  more passes still added about 10 ms to the landscape seen from inside. Apple's GPUs draw in small
  tiles on the chip, which they have to write out and read back between passes.
- **How deep a crowd is doesn't tell how many passes are best.** By the estimate that turns slices
  on, the landscape is 5 layers deep from inside and 9 from the edge. More passes help crowns that
  are 5 deep, but not the landscape.
- **The estimate is too high for Ridge,** at 34 to 50 layers. It counts the whole size of a tree even
  if only some of its parts are voxels.
- **The CPU hardly notices.** With 100,000 trees, "prepare: voxels" takes 0.35 ms instead of 0.28. If
  the CPU handles each tree on its own, it takes 9.1 ms instead of 7.7.

The RTX 3050 hasn't been timed in the landscapes yet. In the prototype, several passes saved more
there than on the M1 Max.

## Divided trees

`split` divides a tree into parts, so that near parts can stay triangles while the rest turn into
voxels. Two things keep that cheap from afar:

- **All voxels share draw calls,** whichever model, part or voxel size they belong to.
- **A divided tree also has one merged set of voxels.** It replaces the pieces once all of them have
  turned into voxels. [`merge`](models.md#2-write-the-settings) turns this off.

These are times on the M1 Max for the example's 5 m trees, seen from inside the landscape with a
camera that stands still. "Before" is commit `f085b4d`, without either change:

| Trees | GPU before | GPU now | CPU before | CPU now |
| --- | ---: | ---: | ---: | ---: |
| 100,000, not divided | 44.5 | 44.3 | 2.29 | 2.30 |
| 100,000, in 3 parts (`split: 256`) | 56.5 | 44.7 | 2.33 | 2.37 |
| 20,000, not divided | | 23.9 | | 1.60 |
| 20,000, in 64 parts (`split: 8`) | 177.3 | 41.0 | 4.86 | 3.81 |

- **The 64 parts take 24 draw calls** instead of 2,536.
- **Trees that aren't divided take as long as before,** within about 1%. That also goes for the dense
  crowds above and for Ridge.
- **Part of the gap between 23.9 and 41.0 ms comes from slices.** Without division, the estimate for
  this scene is just below the limit of 4 layers, and with it just above. With one pass, the divided
  trees take 33.7 ms.
- **Dividing trees this small saves few triangles,** 1.54 million instead of 1.59. It should save more
  with larger trees.

All are medians of three or four runs, with the versions taking turns. The time with one pass is from
two runs.

## Cheaper rays

The goal is 10 ms for the deepest crowd on the RTX 3050. More passes alone won't get there.

- **Solid voxels save the most so far.** They take 17.7 ms instead of 31.5 on the M1 Max. They look a
  little different.
- **Reading each block's header only once made rays slower.** The shader reads it again for every
  voxel, even in the same block. Keeping it in a variable cost 4 to 5% on the M1 Max.
- **Coarser voxels in the farther slices** could help, because most of them are hidden. This hasn't
  been tried, and it would change the image.

## Measure it

`grove` prints the time of each step, if the GPU can measure them:

```sh
cargo run --release --locked --example grove -- linden.lodlets \
  --count 4096 --pixels 88 --spacing 0.22 --pairs 24 --passes 4
```

`still_objects` times the landscapes:

```sh
cargo run --release -p lodlets_wgpu --example still_objects -- \
  --counts 100000 --view inside --passes 1
```

Keep the CPU's work alike in the versions you compare. When the GPU has to wait for the CPU, it runs
at a lower clock, and a step can seem to take almost twice as long.

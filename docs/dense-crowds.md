# Dense crowds on the RTX 3050

Where the GPU's time goes when thousands of trees overlap, and what could save some of it. For
[issue 24](https://github.com/phayes/lodlets/issues/24).

All times are the GPU time in ms that a crowd adds to a 1920×1080 frame, measured on 25 December 2026
on a laptop RTX 3050 with Vulkan. The trees are lindens, baked on that machine.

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
- **The camera draws two slices per pass,** so there are four passes. The order within a pass still
  helps the GPU skip pixels.
- **Shadow maps use slices too,** in one pass, because their rays don't stop at other surfaces.
- **Slices are used only where boxes of voxels cover the image about four times over.** Other scenes
  are drawn in one pass, as before.
- **Images stay the same.** The test `trees_look_the_same_in_slices` finds at most one pixel that
  differs. It also covers devices with and without early depth tests.

**Its final timings are still missing.** Another program was using the GPU at the time.

Still to do:

- Apple's GPUs may pay more for each extra pass. That needs a test on the M1 Max. Set
  `FrameSettings::slices` to `false` to compare.
- This alone probably doesn't reach 10 ms. The rays that remain need to get cheaper too.

## Measure it

`grove` prints the time of each step:

```sh
cargo run --release --locked --example grove -- linden.voxlets \
  --count 4096 --pixels 88 --spacing 0.22 --pairs 24
```

Keep the CPU's work alike in the versions you compare. When the GPU has to wait for the CPU, it runs
at a lower clock, and a step can seem to take almost twice as long.

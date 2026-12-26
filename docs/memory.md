# Voxel memory

Voxels load from files as cameras need them, within a limit that you can set. See
[limit the memory for voxels](models.md#limit-the-memory-for-voxels). There are two ways to make
them need less memory:

- [Solid voxels](models.md#2-write-the-settings), which are the default. Don't set `solid: false` for
  a tag that doesn't need it. Solid voxels are also faster to draw.
- The compact format, with `compact: true` for a tag.

## The compact format

A voxel normally takes 20 bytes, or 24 with a directional fit. The compact format saves space where
the voxels of a part allow it:

| What | Normally | Compact | When |
| --- | ---: | ---: | --- |
| Colour | 4 bytes | None | The whole part has one colour |
| Shading | 12 bytes | 6 bytes | No value is too large or too small for a byte |
| Density | 4 bytes | 2 bytes | One density for all directions, and it fits in half precision |

Three directional densities take 6 bytes either way. Each voxel is then rounded up to whole 4-byte
words, and each block of 4 × 4 × 4 needs another 12 bytes in both formats.

The leaves of a linden went from 3.5 MB to 1.7 MB, and seven test models from 6.2 MB to 3.5 MB.
Densities changed by at most 0.05%, and shading values by at most 0.004. In the original renderer,
drawing took 3 to 9% longer.

## Results from the original renderer

**The rest of this page is a record.** It describes the [original renderer](old-path.md), which has
been removed, along with its tile lists, `Lossless`, `HalfRate`, `Normals8` and sparse directory. To
run the commands, check out commit `05f78fc`.

## One allocation per field

When a camera or light requests tile lists or ray queries, the renderer
places the resident mips at aligned offsets in a common storage buffer.
Ordinary draws and cuts bind individual ranges. Indexed views bind the
whole buffer. In a 64-linden list replay with three active levels this
replaced two copies of 951,000 bytes with **951,040 bytes** including
alignment. The pre-change and current PNGs matched exactly. Median camera
time was 2.137 and 2.139 ms respectively in this check.

The allocator reuses holes, tries the largest new mips first, and copies
survivors on the GPU when it must move them. It allows growth for more
than 64 levels and holds back 5% of the refinement budget for indexed views
with more than 64 pinned assets. Mandatory fallback levels take priority.
If the binding or the budget cannot fit the shared allocation, draws use
ordinary buffers. An unsupported query view also falls back to ordinary
draws. Check `index_fallback_views`. A shared buffer can stay live if
traversal changes and existing ranges still fit.

Read `VoxletStats` in the render world. `resident_bytes` is the logical
total including cut tables. `field_bytes` counts actual field buffer sizes,
including alignment and reserve. `shared_bytes` is a subset. `packed_bytes`
counts duplicates, now zero. Add `cut_table_bytes`, `index_bytes` and
`instance_bytes` separately to the physical field total. `moved_bytes`
counts GPU copies and `uploaded_bytes` counts CPU transfers.
`peak_field_bytes` conservatively adds the previous frame's field buffers to
all new allocations. It is a one-frame overlap estimate. Queue staging,
driver allocation rounding, additional frames in flight, acceleration
structures, scratch and Bevy render targets are outside that estimate.

## Record study

All four levels of the foliage-only linden and all levels of seven test
assets. The latter include both crowns, two whole trees and three masked
card assets. Bytes exclude cut tables and binding alignment.

| GPU format | Linden | All seven |
| --- | ---: | ---: |
| Original | 3,547,000 | 6,248,424 |
| Lossless constant colour | 2,943,648 | 5,560,756 |
| Constant plus half rate | 2,641,940 | 5,052,192 |
| Constant plus eight-bit SGGX | 2,340,232 | 4,509,588 |
| Original plus sparse directory | 3,164,216 | 5,431,096 |
| Compact | 1,736,816 | 3,492,444 |
| Compact plus sparse directory | 1,353,968 | 2,674,764 |

The asset profile scans all mips once. Exact constant albedo can remove
one word per cell. Compact packs six Cholesky coefficients and scalar
extinction into two words. The three positive diagonal entries scale by
254, with a minimum code of one. Signed entries scale by 127. The shader
reconstructs the factor directly. A variable colour adds one word.
Directional fields keep their three FP16 rates and use one additional
word. Unsafe factors or scalar rates retain the original precision for
that part of the asset. The half-only experiment stores pairs of scalar
rates separately. Each encoded mip has a 16-byte header.

The optional directory groups 4³ bricks under a 64-bit occupancy mask
and a word offset, retaining the original headers only for nonempty bricks.
Each level keeps the flat directory if smaller or tied. The measured
61.8% reduction on the linden includes 60 bytes more than the original
one-colour estimate because each of its four levels has its own header.

The address audit compared every empty and occupied cell of every layout.
Maximum relative scalar extinction error was 0.0446% or less. Maximum
absolute transmittance change was 0.0162 percentage points over seven
lengths from 0.0001 to 512 cells. Maximum factor error was 0.003937.
The native GPU check exercises depth, G-buffer, light views, overlapping
instances, substitutions, directory decoding and residency changes.

## Rendering on Apple M1 Max

Release Metal, AC power, 1920 × 1080, moving camera, sun and instance poses.
Two opposite orders, 32 settling frames per case, 96 samples per order
for linden and mixed, 64 for pine and cards. Steady frames have zero uploads
and moves. Camera columns are median / p95 GPU milliseconds. The full
view includes other Bevy work and overlapping passes. Do not sum the
timestamps. Mixed includes opaque barriers.

| Stand | Original bytes → compact | Original camera | Compact camera | Compact + sparse camera | Full median original → compact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linden | 951,000 → 421,920 | 1.981 / 2.327 | 2.157 / 2.346 | 2.855 / 3.344 | 3.389 → 3.563 |
| Mixed | 1,717,428 → 837,976 | 1.351 / 1.688 | 1.409 / 1.725 | 1.884 / 2.273 | 3.034 → 3.107 |
| Pine | 502,508 → 248,744 | 6.651 / 7.632 | 7.058 / 7.797 | 9.577 / 10.534 | 8.657 → 8.681 |
| Cards | 126,564 → 92,684 | 1.456 / 1.703 | 1.503 / 1.675 | 2.026 / 2.275 | 2.855 → 2.911 |

Three paired temporal captures per case matched the repeated original
exactly for lossless colour and for sparse indexing. Combined matched flat
compact. The same checks passed with Auto, Cuts, TileLists and RayQuery
applied to camera and lights. This Metal device exposes queries without
dedicated traversal hardware. The policy checks used 24 frames per order.

Mean absolute compact RGB differences were 0.190, 0.017, 0.125 and 0.431
sRGB codes out of 255, over the foreground union in table order. Individual
channels changed by up to 83 codes when a sample changed its hit. Mean
absolute changes in the difference between adjacent captures were 0.178,
0.011, 0.129 and 0.280 codes. These short sequences cannot rule out long
trails or rare highlights.

In the fixed mesh comparisons the compact sky MAE was 2.981 pp for
linden, 1.654 for pine, 3.413 for filtered fir and 4.682 for the grazing
card. Each was within 0.0012 pp of the paired original-format replay.
Compact light MAE was 5.22, 3.19, 8.25 and 11.98 pp. All four values matched the paired original at the reported precision.
All exceeded the 3 pp light target.

## Ridge under pressure

754 placements, 321 cached bakes, 112 frames, 8 MiB per frame upload
allowance, 128 → 32 → 64 → 128 MiB field budget. The test jumps between
the trail, overlook and pine stand, forces the voxel handoff, then uses
camera tile lists for 40 frames. It polls the GPU after every frame.

| Layout | Final fields MiB | Highest fields / overlap MiB | CPU uploads MiB | GPU moves MiB | Coarser requests summed / final |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 127.99 | 128 / 135.95 | 357.60 | 154.90 | 31,638 / 62 |
| Compact | 118.94 | 128 / 135.97 | 276.50 | 213.59 | 20,371 / 0 |
| Compact + sparse | 82.97 | 96.27 / 128 | 198.21 | 209.83 | 15,404 / 0 |

No missing instances or failed indexed views. Counts include multiple
views and repeated requests. Compact admitted more levels, which sometimes
increased movement. An earlier exact-size slab moved 803.79 MiB with 21
fallback frames on original. Reusing space and allowing reserve traded
1,212 extra coarser requests for fewer moves and reliable indexed draws.
The 128 MiB **peak** target is still open. Even the smallest variant has
no headroom for the other allocations at its estimated peak.

## CPU and disk

The current loader reads the whole file. A file-backed capacity audit on
linden measured 3,570,228 input bytes, 3,570,416 decoded bytes including
vector capacity and descriptors, and 72 bytes for the profile. That is
7,140,716 bytes if all coexist, before reference counting, allocator,
reader and decoder temporaries. The Bevy reader can reserve different
capacity. The retained CPU field stays at full precision. Largest one-mip
CPU encoding scratch in Ridge was 5.35 MiB compact and 3.06 MiB combined.
Do not add the same unified memory pages twice.

The lab Zstandard container has independent level-3 frames per mip,
including adjacent error scores. The linden original payload went from
3,570,040 to 1,364,328 bytes. Flat compact went from 1,759,856 to 914,140
bytes and combined from 1,377,008 to 907,571 bytes. Median warm reverse
reads across all mips took 3.34 / 2.16 / 1.89 ms over 21 trials. Largest
input plus output buffers were 3,478,758 / 1,924,664 / 1,577,768 bytes,
excluding Zstd workspace. All decoded bytes matched and truncated frames
were rejected. Keep this a prototype until a loader can range-read a
self-contained asset with grids, identity, bounded decode and versioning.
[Streaming mips](streaming.md) describes the experimental loader that does.

## Reproduce

Prepare the forest, production, quality and Ridge caches from the example
guide. The image report uses NumPy and Pillow. Python 3.14 enables the
optional disk comparison.

```sh
sh tools/quality/memory.sh bakes/memory
cargo run --release --locked --features gpu-bake --example old_ridge -- --encoding compact
```

`audit.csv` contains per-mip plans. `frames/cpu.csv` reports retained
capacity. `results.csv` includes camera, cascade and full-view median and
p95 values. `pressure-*.csv` records per-frame streaming and overlap.

# Streaming mips from disk

**This is a record of the [original renderer](old-path.md),** which has been removed together with
`.voxstream` files. To run its commands, check out commit `05f78fc`. Models now load their voxels
piece by piece from `.lodlets` and `.voxlets` files without any setup. See
[limit the memory for voxels](models.md#limit-the-memory-for-voxels).

The `.voxstream` version, chunk policy and defaults may still change. For now,
package files with the hybrid policy and whole mips ([timings](#timings)).

A streamed asset reads its directory and coarsest mip, then draws, casts
shadows and can feed a far mesh. Finer mips are range-read on demand,
decoded by CPU workers into upload buffers and copied to their final GPU
range. No decoded copy of a finer mip stays on the CPU.

```rust
let tree: Handle<VoxletAsset> = assets.load("trees/linden.voxstream");
app.insert_resource(VoxletStreaming {
    staging_bytes: 8 << 20,
    ..Default::default()
});
```

Reading compressed chunks requires the `zstd` feature, which is off by
default. Without it, a file with a compressed fallback fails to load. A file
with a raw fallback loads, but its compressed finer mips stay unavailable and
log a warning. Files packaged with the raw policy work without the feature.

The file fixes the record layout, so `VoxletSettings::encoding` and
`sparse_directory` do not affect it. Implement `RangeSource` to read from an
archive or a network cache.

## File

`voxlets::stream` documents the layout. After a 48-byte header come the
mip and chunk entries, the coarsest field, then each finer field followed by
its cut data. The header gives the length of the directory plus fallback, so
opening takes one 48-byte read and one range read. Field offsets are relative
to their mip. Moving a field in GPU memory never rewrites a record.

Each chunk has a CRC-32 of its stored bytes, checked before decompression.
It detects accidental damage and gives no protection against tampering. The
worker also follows every directory offset the shader will use, before the
mip can be drawn.

## Refinement

1. Admission reserves the mip's GPU range under `resident_bytes`.
2. A job reads one or more chunks, small neighbouring mips together, and
   decodes them into a mapped upload buffer.
3. The render thread copies finished pieces under `upload_bytes_per_frame`.
4. The mip becomes drawable in the frame that copies its last piece.

Until then the previous mip stays visible if it is still resident, otherwise
the finest complete coarser one. An upload buffer is reused only after wgpu
reports that its copy has finished. Eviction, asset replacement and a changed
request cancel the work, and late results are discarded. A cancelled job stops
waiting for its read at once, so a stalled source cannot hold up other mips.
Damaged data is not requested again until the asset is replaced. Failed reads
are retried with increasing delays.

wgpu exposes mapped upload memory as write-only. A decompressor has to
read its own history, so each worker decodes through a 64 KiB buffer with a
history window of at most 4 MiB. That adds one small copy and avoids
reading memory that may be uncached.

Insert `VoxletFields` in the render world to use the resident mips in another
GPU pass. `gather` copies pinned fallbacks into a private buffer without
passing through the CPU. Its metadata points into that buffer, so it stays
valid when the renderer moves or evicts its own copy. A far mesh bake can also
use the same field bounds as for a `.voxlets` asset, because
`VoxletAsset::coarsest_cells` lists the occupied cells of the fallback.

## Limits

| Setting | Kind | Covers |
| --- | --- | --- |
| `staging_bytes` | hard | every upload buffer, including decoded fields awaiting their copy |
| `compressed_bytes` | hard | stored bytes in unfinished reads and decodes |
| `jobs` | hard | concurrent workers, each with at most one Zstandard context |
| `batch_bytes` | soft | preferred size of one job. A larger chunk gets its own |
| `upload_bytes_per_frame` | soft | copies in one frame. One job can exceed it, and so can a job held back for 8 frames. Zero stops all copies |
| `resident_bytes` | soft | GPU fields. Pinned fallbacks can exceed it |

A mip with a chunk above a hard limit is never read. It keeps its fallback,
logs one warning per limit setting and counts in `over_budget_levels`. Smaller
requests continue, and raising the limit picks it up in the next frame. Prefer
chunks for large mips over higher limits. Lowering a limit lets running jobs
finish first.

`VoxletStreamStats` reports transfers, faults, worker time and memory. Its
`peak_workspace_bytes` covers Zstandard contexts, their output buffers and cut
data until it is published. Insert the default value to restart the counters.
`read_us`, `decode_us` and `max_level_us` are operational telemetry and are
always collected. They include waiting and overlapping workers, so they do
not serve as benchmark results.

The stored head and the decoded fallback are each limited to 64 MiB before
allocation. `Archive::open` takes its own limit for every buffer it allocates.
Files may hold up to 65,536 chunks. The writer checks this before compressing.

## Not supported

- `VoxletAsset::data()` panics for a streamed asset. Use `grid`, `mips`,
  `directory` or `decoded`. `CutPlan` returns an error.
- One indexed view cannot mix original records with a packed layout. It uses
  ordinary draws and is counted in `index_fallback_views`.
- `FileRanges` needs Unix or Windows. Nothing here has been built for Wasm,
  and the `zstd` feature compiles a C library. Like the rest of the plugin,
  streaming targets desktop devices.
- An asset source must provide seekable readers, or the asset fails to load. In
  processed mode all reads use the processed file.
- The Ridge far mesh tool bakes from streamed trees in headless captures only.
  It refuses `--streamed` with `--sweep`, `--timings`, `--bake-only` and
  `--stream-report`.

## Sizes

All seven local fixtures, level 3, in bytes. Every field in all 48 variants
matched the ordinary encoder exactly. The `.voxlets` files total 6,297,216 bytes.

| GPU layout | Policy | Whole mips | 64 KiB | 128 KiB | 256 KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Raw | 6,301,952 | 6,304,040 | 6,302,912 | 6,302,360 |
| Original | Raw fallback | 2,923,182 | 3,028,439 | 3,002,440 | 2,939,074 |
| Original | Hybrid | 2,928,933 | 3,034,190 | 3,008,191 | 2,944,825 |
| Original | All Zstd | 2,873,288 | 2,978,545 | 2,952,546 | 2,889,180 |
| Compact | Raw | 3,545,972 | 3,547,076 | 3,546,476 | 3,546,212 |
| Compact | Raw fallback | 1,919,205 | 1,932,798 | 1,926,327 | 1,937,696 |
| Compact | Hybrid | 1,925,906 | 1,941,233 | 1,934,134 | 1,944,397 |
| Compact | All Zstd | 1,901,084 | 1,914,677 | 1,908,206 | 1,919,575 |
| Compact sparse | Raw | 2,728,292 | 2,729,108 | 2,728,652 | 2,728,436 |
| Compact sparse | Raw fallback | 1,901,909 | 1,918,916 | 1,910,277 | 1,917,373 |
| Compact sparse | Hybrid | 1,923,292 | 1,933,397 | 1,931,115 | 1,938,756 |
| Compact sparse | All Zstd | 1,889,659 | 1,906,666 | 1,898,027 | 1,905,123 |

- **Raw fallback** compresses finer chunks exactly like All Zstd. The
  difference between the two is the cost of an uncompressed fallback, which is
  18,121 bytes with Compact and whole mips.
- **Hybrid** also leaves finer chunks raw under 4 KiB, or when they save less
  than 1/16. That bypass costs another 6,701 bytes.

Reading every directory and fallback takes 84,340 bytes with Compact and a raw
fallback, or 66,219 bytes when the fallbacks are compressed too. Compression
removes most of the disk advantage of the sparse directory. Its GPU fields
stay smaller, at 2,674,764 against 3,492,444 bytes.

Rendering cost depends on the GPU layout. The storage policy does not change
it. See [Field memory](memory.md) for that comparison.

## Timings

Measured on 2026-12-22 on a Windows 11 laptop with an NVIDIA RTX 3050 Laptop GPU
(Vulkan, driver 566.07) and a Ryzen 9 5900HX. Each load time is the median of 30
warm loads in three rounds, with the versions interleaved. Medians of 10 loads
repeated within about 5%. Cold loads are tracked in
[issue 21](https://github.com/phayes/bevy_voxlets/issues/21).

One Compact asset with the default limits, in milliseconds. "First" ends when
the asset is first drawn and "full" when its finest mip is drawn.

| File | Forest linden: first | Full | Bytes read | Whole pine: first | Full | Bytes read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `.voxlets` | 32.1 | 32.1 | 3,570,228 | 14.6 | 14.6 | 962,180 |
| Raw | 14.0 | 24.4 | 1,351,480 | 12.7 | 20.2 | 590,268 |
| Raw fallback | 13.6 | 25.2 | 604,757 | 12.7 | 20.1 | 247,273 |
| Hybrid | 13.6 | 24.8 | 604,757 | 12.8 | 20.1 | 247,273 |
| Hybrid, 128 KiB | 13.2 | 33.2 | 599,396 | 12.9 | 20.6 | 251,416 |
| All Zstd | 13.7 | 25.1 | 604,308 | 13.1 | 20.6 | 237,656 |

- **Streaming helps large files most.** The linden appeared in less than half
  the time. The smaller pine appeared slightly sooner but took 5.5 ms longer to
  reach full detail. After loading, the linden kept 15,568 bytes on the CPU
  instead of 3,570,632.
- **Compression is almost free here.** The four whole-mip policies finished
  within 1 ms of each other. Raw spent less time decoding but read about twice
  as many bytes.
- **Smaller chunks did not help.** Chunks of 128 KiB delayed full detail by
  8.4 ms on the linden.

The Ridge budget replay ran three times with each of Raw, Hybrid and All Zstd.
Median frame times were 37.4 to 38.7 ms and did not separate the policies.
Hybrid read 4,323,390 bytes for finer mips and Raw read 11,717,332.

Ordinary `.voxlets` assets draw as fast as before streaming was added. Over six
alternating pairs of runs with 256 trees, median GPU frame time averaged 8.02 ms
before and 8.02 ms after. A comparison of whole runs with 4,096 small trees was
too noisy to detect CPU changes below roughly 5%.

## Verified

A separate reader decompressed all 336 files, seven fixtures in 48 variants,
with libzstd. All 2,880 chunk checksums were valid. Finer payloads matched
exactly in all 84 pairs of raw fallback and All Zstd files.

The native check passed on Metal (Apple M1 Max) and Vulkan (NVIDIA RTX 3050
Laptop, Windows 11), including unaligned upload batches, refusal of over-budget
mips and recovery after raising the limit. So did `streaming --check` and the
Ridge budget replay. All three also passed on Direct3D 12 on the same laptop,
using the DXC shader compiler.

The Ridge far capture below passed on Metal. It gathered two packed tree
fallbacks of 30,164 bytes in total for 4,219 placements, then published 70 nets
with 372,808 triangles. The bake read no finer bytes. With original records and
the same number of earlier frames, the image matched a capture without
streaming exactly.

## Check

None of these commands reports a time. A hung run still ends after a timeout.

```sh
# Sizes and byte equality of every variant, on the CPU.
cargo run --locked --features zstd --example stream
# Package one variant of each fixture. File names include the variant.
cargo run --locked --features zstd --example stream -- \
  --out bakes/stream/files --layout compact --policy hybrid

# The rest needs a GPU. Stalled, damaged, cancelled and replaced reads,
# unaligned batches and hard limits.
cargo run --locked --features zstd,bake --example check
# Camera pixels, far mesh input and full detail against the .voxlets file.
cargo run --locked --features zstd --example streaming -- \
  bakes/stream/files/forest-linden-compact-hybrid-whole.voxstream \
  --encoding compact --check --trials 3 --reference bakes/forest/linden.voxlets
# Ridge camera cuts and budget changes. Needs the Ridge assets under --root.
cargo run --locked --features zstd,gpu-bake --example old_ridge -- \
  --streamed --encoding compact --stream-report bakes/stream/ridge.csv
# Far meshes baked from resident fallbacks, with finer reads paused.
cargo run --locked --manifest-path tools/proxies/ridge/Cargo.toml \
  --features zstd -- --far --trees proxy --streamed --encoding compact \
  --pitch 2 --chart-side 2 --policy hybrid --chunk-kib 128 \
  --capture bakes/stream/far.png
```

`--policy raw|raw-fallback|hybrid|zstd` and `--chunk-kib` select the same
variants in `stream`, `old_ridge`, `wooded_ridge` and the far mesh tool.
`streaming --check` needs `--reference` or at least two trials.

## Measure

Benchmark timers run only on request, with `stream --repeat 21`,
`streaming --label warm|cold`, `old_ridge --stream-report … --stream-timing` or
`--time-far` in the far mesh tool. Use release builds.

- `first_draw_ms` ends with the first finished frame in which the camera drew
  the asset. Only `streaming --check` inspects pixels.
- `far_input_ms` ends when the gathered fallback is ready on the GPU, before
  any mesh is baked. `--time-far` reports the far input and the first finished
  mesh, both from the end of scene setup. With `--streamed` that includes the
  app's first frames, which took about 13 seconds on the Windows laptop. Without
  it they run after the timer, so don't compare the two.
- The Ridge tools write their files in the same run, so opening them always
  hits a warm file cache. `--stream-timing` prints that time separately.
  `--time-far` starts later and does not measure it.
- `trial_peak_*` columns restart with each trial. `run_peak_*` columns in the
  Ridge report cover the run so far.

# Runtime memory compression ideas for Voxlets

**Status: a research note from 20 December 2026, kept as it was written.** All four
experiments, and the single shared allocation, have since been built and measured.
See [voxel memory](memory.md) for the results. One [compact format](memory.md#the-compact-format)
combines the savings that were kept. The sparse directory, the shared allocation and the separate
formats were removed with the [original renderer](old-path.md). Sizes and descriptions of the
"current" renderer below are from before that work.

**Optimize resident GPU memory and peak memory during streaming.** Track
retained CPU data and loading peaks separately. Keep records compact all
the way to the shader. An encoding that expands to the original layout on
upload saves no GPU residency.

Start by testing whether indexed traversal can share the original GPU
allocation. Then try constant albedo across all traversal methods. Both
are lossless. Quantizing SGGX offers the largest potential reduction
within a voxel record, with more risk to lighting quality.

## Account for the copies first

These are logical buffer sizes for one foliage-only [RAMI linden](test-assets.md)
in the experimental shared-mip prototype, assuming all four levels are
resident. They exclude allocation rounding, driver memory and scene data.
Instances sharing the asset reuse these fields.

| GPU path | Field bytes | What is resident |
| --- | ---: | --- |
| Ordinary traversal | 3,547,000 | One copy of the four levels |
| Two-level cuts | 3,570,040 | The same levels plus 23,040 bytes of selection data |
| Tile lists or ray queries | 7,094,000 | Ordinary fields plus a packed copy shared by indexed views |

The indexed paths currently copy resident fields into one buffer for
addressing across assets. Test **one shared allocation with offsets per
resident mip**. Allow ordinary draws to bind a range and indexed draws
to address the same data by offset. Check binding alignment, fragmentation,
device limits and how much old storage remains live during replacement.
Keep a direct path for scenes that exceed the binding limit.

Removing the copy could save 3,547,000 bytes here before allocator
overhead. The ordinary path already stores just one copy. For either
path, count each physical allocation once even when several views,
instances or cuts reference it.

## Where the ordinary GPU field bytes go

The 5 cm grid is 4.34% occupied. Across the 5, 10, 20 and 40 cm levels,
150,854 of 2,826,240 cells are occupied (5.34%). This breakdown uses
scalar extinction.

| Component | Bytes | Share |
| --- | ---: | ---: |
| SGGX, six FP16 Cholesky coefficients | 1,810,248 | 51.0% |
| Albedo, RGB8 plus one unused byte | 603,416 | 17.0% |
| Scalar extinction, one FP32 | 603,416 | 17.0% |
| 32,690 empty brick headers | 392,280 | 11.1% |
| 11,470 nonempty brick headers | 137,640 | 3.9% |
| **Total** | **3,547,000** | **100%** |

Each occupied cell costs **20 bytes** before indexing. The directional
variant costs 24 bytes because it packs three FP16 rates into two words.
Each 4³ brick has a 64-bit occupancy mask and a 32-bit base record offset.
A lookup counts the set bits before the requested cell to locate its record.

Entirely empty bricks account for 11.1% of field memory. Counting the zero
bits inside partially filled bricks adds about 73 KB, bringing the share
attributable to empty space to 13.1%. Those bits are already included in
the nonempty headers. A sparse brick directory would retain them.

## Four field compression experiments

### 1. Store constant albedo once

Test equality of the packed colour words across all occupied cells and
mips. When they match, store one colour in the asset and omit that word
from each record. Keep per-cell colour for varying assets. This takes
the scalar record from 20 to 16 bytes and saves 603,412 bytes on the
fully resident linden before any layout flags or alignment.

Both foliage-only trees had one colour each. The 10 cm whole linden had
73 distinct colours and the masked branch had 198. Use these as controls
for the varying-colour path. Require identical decoded colours, coverage
and rendered output. Consider a palette later if repeated colours justify
the lookup.

### 2. Pack scalar extinction into FP16

This could save 301,708 bytes before alignment. A padded 20-byte stride
would erase the saving. Check the representable range at the smallest
supported cell size. Compare transmittance `exp(-k × distance)` on short
grazing segments and long paths through many cells. Check for lost low
rates, overflow, changes in sky fraction and first-hit depth. Keep the
three-axis fit as a separate control.

### 3. Quantize the SGGX factor

Try six 8-bit coefficients in place of six FP16 values. This could save
905,124 bytes before alignment. Test positive diagonal encodings and
signed off-diagonal encodings. Preserve strictly positive diagonals and
reconstruct the matrix from its factor. Check thin, nearly planar leaves,
needles and oblique cards under a moving light. Compare sampled normal
distributions, brightness, highlights and flicker.

Pack the six bytes alongside the two-byte extinction value to make two
32-bit words. Test each quantization independently before combining them.
The combined scalar record would be **8 bytes with constant colour** or
**12 bytes with per-cell colour**.

### 4. Skip headers for empty bricks

Group 4×4×4 bricks under one 12-byte mask and base offset. Keep a second
12-byte header only for each nonempty brick. Round up group dimensions
per mip and keep padding bits clear.

The linden would need 786 group headers and 11,470 brick headers. That
would take 147,072 bytes versus 529,920 today, saving **382,848 bytes**.
Test whether skipping empty groups pays for the extra lookup and bit
count. Compare sparse crowns with tightly filled assets. Check every
cell address and partial edge group against the existing directory.

## Expected residency and validation

Combining the four field changes gives the following estimates for a
single GPU copy, including one four-byte colour per asset. The estimates
exclude new flags, allocation alignment and temporary storage. The
quantized encodings still need quality and performance measurements.

| Resident levels | Current bytes | Estimated compact bytes |
| --- | ---: | ---: |
| 40 cm fallback only | 35,392 | 14,600 |
| 5 cm plus 40 cm fallback | 2,631,392 | 988,296 |
| All four levels | 3,547,000 | 1,353,908 |

The all-level estimate is **61.8% less field memory**. Measure the whole
scene as well. Many placements of one asset stress instance and index
storage. Many distinct assets stress field residency and eviction.

- **GPU** — Record resident fields, packed copies, indices, instance
  data, acceleration structures and scratch allocations. Track the peak
  while old and new buffers coexist during movement, eviction and reload.
  Compare actual allocations against the [Stage 5 budget](stage5.md).
- **CPU** — The current loader reads the entire asset and decodes all mips.
  Measure retained allocations and the peak while input, decoded records
  and staging buffers coexist. On unified memory, avoid double-counting
  allocations shared by the CPU and GPU.
- **Rendering** — Compare fixed camera paths, seeds, mesh fades and shadow
  cascades against the original encoding and the [geometry reference](visual-quality.md).
  Record median and p95 GPU time including shader decoding. Check AC power
  before timing. Keep the encoding independent of traversal so switching
  methods never requires a new bake.

## Zstd for disk storage

Use Zstd for baked assets on disk. Keep a small directory of offsets and
sizes and test independent frames per mip so the loader can read a
requested level directly. Decode into the compact runtime representation
with bounded staging memory. Verify byte-exact round trips and measure
load latency and peak RAM. Compressed file size carries no weight in the
GPU layout decision.

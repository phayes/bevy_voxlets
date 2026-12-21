# Stage 0 visibility reference

Use the CPU tool to measure visible sky, which surface won each ray and how
far away it was. The reference uses double-precision ray tests and a regular
grid of subpixel centres. It needs no GPU, Bevy runtime or Nibe checkout.

## Run the calibration

Run from the repository root with a current stable Rust toolchain.

```sh
cargo test --locked --workspace
cargo run --release --locked -p voxlets_reference -- analytic
cargo run --release --locked -p voxlets_reference -- branch
```

The default test suite needs no external data. It skips one test that uses
the [local tree assets](test-assets.md). To include that test and capture
the tree views, build the two GLBs first and run

```sh
cargo test --release --locked --workspace -- --include-ignored
sh tools/reference/captures.sh
```

Each command writes measurements under `bakes/reference/` or runs tests in
memory. Repeating a capture replaces the corresponding files. Use `--out`
for a separate run, or pass the tree script an output directory.

## What the six cases test

The camera sees one square metre, from +Z towards −Z. All leaves are
two-sided. For the paired cases the front leaf covers the left half at
1 m depth. At 2 m depth the rear leaf covers the left, middle or right
half. The same subpixel ray tests both. Any rear hit hidden by a front
leaf contributes zero. The middle arrangement has the overlap fraction
of two independent masks without needing any random draws.

| Case | Exact front or interaction | Visible rear | Exact sky | Measured sky |
| --- | ---: | ---: | ---: | ---: |
| Empty | 0% | 0% | 100% | 100% |
| Uniform slab | 50% | 0% | 50% | 50% |
| Slanted leaf | 43.8% | 0% | 56.2% | 56.20137% |
| Aligned | 50% | 0% | 50% | 50% |
| Independent overlap | 50% | 25% | 25% | 25% |
| Complementary | 50% | 50% | 0% | 0% |

**Slab.** The ray is clipped to a unit box. Its analytic transmission is
`exp(−ln(2) × distance_in_metres)`. This is an expectation with no discrete
surface depth. Tests also cover oblique incidence, splitting the box into
seven consecutive intervals, a ray starting inside and
clipping the exit against a nearer surface. The result can serve as an
independent check for the later voxel integrator.

**Slanted leaf.** Two triangles form a parallelogram. Its projected width
is 0.60 m over a vertical span of 0.73 m. Each horizontal slice moves
linearly in X. A separate calculation integrates those slices over each
pixel, so a misplaced silhouette will show up even if total coverage agrees.
The exact mean hit depth is 1.375 m.

Each panel has 64 × 64 pixels. The sampler uses 1,024 × 1,024 rays over the view
for the axis-aligned controls and a 4,096 × 4,096 grid for the slanted
leaf. For that leaf the signed sky error at 256, 1,024 and 4,096 samples
per axis was −0.02477, −0.02887 and +0.00137 percentage points (pp).
The worst pixel on the finest grid was off by 0.125 pp. Regular grids can
line up with an edge, so increasing the sample count need not improve
every result.

**Motion.** The `branch` command renders a synthetic flat stem and six blades
in 5° steps from 0° to 120°. Their combined frontal area is 0.196 m². Sky
fraction is `1 − 0.196 × |cos(angle)|`. The largest absolute frame error was
0.074 pp, with 100% sky at 90°. This isolates motion and back-face visibility
without assuming a wind rig for the RAMI trees.

## Tree checks

The renderer builds a bounding volume hierarchy over each mesh and another
over instances. It keeps the pine's 50,160 shoot triangles once for all
2,499 foliage placements. Rays transformed to mesh space keep their original
parameter so hit depths remain comparable in world metres. Node transforms
retain the precision of the GLB JSON. Rounding them to single precision
before composition changed the first pine sky count by 41 samples out of
six million.

The local test compares two 3,000 × 2,000 visibility masks with independently
rasterized triangles. Both masks matched at every sample. The test stores
the counts and digests of binary sky masks, so it needs only the GLBs.
A different tessellation can change the answers.

Each crown patch covers 1.5 × 1 m as seen from +Z, with wood excluded.
The linden is centred at (0.34, 15.1, 0) m and the pine at (0.17, 13.9, 0) m.
The same 300 × 200 output pixels are used at each sample count.

| Sky fraction or change | Linden | Pine |
| --- | ---: | ---: |
| Sky at 100 rays per pixel | 31.10462% | 46.86248% |
| Sky at 400 rays per pixel | 31.10125% | 46.86475% |
| Sky at 1,600 rays per pixel | 31.10224% | 46.86701% |
| Mean absolute pixel change, 100 → 400 | 0.108 pp | 0.974 pp |
| Mean absolute pixel change, 400 → 1,600 | 0.035 pp | 0.340 pp |
| Largest pixel change, 400 → 1,600 | 2.625 pp | 5.563 pp |

**Interpretation.** Fine needle gaps remain harder to sample than the linden.
A nearly unchanged average can hide errors of opposite signs. These changes
measure sensitivity to sampling. They give no upper bound on error. For small
differences, increase the reference sampling on the affected patches and
test a shifted grid before drawing conclusions.

The script also records a whole tree with wood, a 36-frame orbit, a 33-frame
orthographic zoom and two views from the light. These light views measure
the projected shadow footprint. They contain no material lighting or receiver
shading. This command reproduces the lower-density pine patch.

```sh
cargo run --release --locked -p voxlets_reference -- tree assets/local/rami/PISY5.glb \
  --centre 0.17,13.9,0 --span 1 --width 300 --height 200 --samples 10 \
  --out bakes/reference/PISY5/patch-10
```

`--samples` is per axis. `--span` is the view height in metres. The camera
is 50 m from its centre with a 100 m far limit. Use `tree --help` for
motion and view options. The loader expects the named, opaque, double-sided
RAMI primitives. [Stage 4 cards](stage4.md#the-card-result-changes-the-bake)
use a separate loader. `Scene::with_coverage` tests UV coverage before
shortening the search interval, so both camera and bake rays can find
a leaf behind a rejected intersection.

## Read a capture

- `report.json` contains camera vectors, grid, ray counts, mean fractions,
  CPU platform, repository revision and dirty flag, binary digest and, for
  trees, the asset digest and wood setting. Sampling is deterministic.
- `preview.png` uses blue for sky, green for foliage or slab interactions,
  orange for the rear leaf and brown for wood. Use these colours for inspection.
- `sky.png` is a linear, 16-bit grayscale sky fraction. White is open sky.
- `pixels.f32le` stores five little-endian floats per pixel in row-major
  order, top left first. The fields are sky, foliage, visible rear, wood and
  mean first-hit distance in metres conditional on a surface hit. A depth of
  −1 means no surface hit. Conditional mean depth is a diagnostic only.
- `comparison.png` in each analytic scene shows exact sky, measured sky and
  signed error. Red means too much sky and blue means too little. The error
  display saturates at ±2 pp. The report uses unquantised measurements.

The [voxel experiments](experiments.md) use these camera records and
visibility fractions to compare integrated extinction, first-hit sampling
and fixed masks. The [roadmap](roadmap.md) tracks the remaining tests.

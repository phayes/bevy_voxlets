# Visual quality in the production viewer

> **A record of the [original renderer](old-path.md),** which has been removed together with this
> viewer. To run its commands, check out commit `05f78fc`.

**Keep the mesh fade in the viewer. Leave blending between voxel levels
off by default.** The fade softened the biggest brightness change during
a zoom reversal by 13% on the linden, 23% on the pine and 51% on a maple
card. Mean brightness error rose slightly on all three. The distant
linden blocks too much sky. Lighting on cards seen edge-on and the noise
of sampled shadows also need work.

These are single-specimen checks on an Apple M1 Max with Bevy 0.20.1
and Metal. They use the production renderer. The [Stage 5 targets](stage5.md)
remain open. A 1080p mixed stand, independent unseen crowns and the host's
actual near LODs still need comparison. This replay measures images only.

## Try the handoff

[Prepare the two trees](test-assets.md#rebuild-the-pair) and
[bake them](implementation.md#bake-the-trees).
In the tree viewer, **1**, **2**
and **3** select geometry, voxels and automatic LOD. Zoom with **W/S**,
toggle the mesh fade with **F**, voxel level blending with **L** and
wind with **Space**. The measurements here use a fixed 240 px diameter
at the midpoint of the fade. The viewer now defaults to a one-pixel
finest voxel. Leave out `--switch 240` to try the new policy.

```sh
cargo run --release --locked --example tree -- --switch 240 --midpoint --wind
```

Wind lives in the examples. An animated Bevy hierarchy moves the wood,
near foliage and volume together. The plugin uses the current and previous
world matrices, including on the first voxel frame after a mesh-only draw.

## What changed in the render path

- Near geometry and voxels choose complementary samples before writing
  depth. They use the same placement seed and frame number. The camera
  advances a low-discrepancy pattern with temporal sampling. The shadow
  pattern stays fixed. A missed ray leaves the background visible.
- The volume now receives distance fog and shadows under the same
  deferred material flags as the near foliage. The viewer resets TAA
  history on a forced mode change and preserves it through an automatic fade.
- A separate dither can choose between adjacent voxel levels when both
  are resident. If either is missing, the available level owns the
  entire voxel share. The Metal regression also checks this during eviction.

## How close are the gaps?

Each row compares the voxel endpoint to the full mesh. Gaps are the
fraction of rays that miss foliage. Values are percentage points (pp).
Negative bias means the voxel tree blocks too much sky. The Stage 5
tree checks are at most 5 pp mean absolute sky error, 2.5 pp absolute
bias and 3 pp mean absolute light gap error. L0 is the finest level.
The final column compares the actual midpoint to the mean of the two
endpoints. It measures the additional error introduced by the handoff.

| Tree | Diameter | Camera level | Sky bias | Sky error | Light error | Midpoint error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linden | 240 px | L0 | −2.32 | 2.98 | 5.22 | 0.39 |
| Linden | 108 px | L1 | −2.70 | 3.41 | 2.34 | 0.83 |
| Linden | 43 px | L2 | −3.77 | 5.57 | 3.91 | 2.46 |
| Scots pine | 240 px | L0 | −1.55 | 1.65 | 3.91 | 0.52 |
| Scots pine | 108 px | L0 | −1.57 | 2.11 | 5.75 | 1.03 |
| Scots pine | 43 px | L2 | +0.28 | 3.89 | 1.56 | 3.56 |

Both trees met the camera checks at 240 px. The linden exceeded the bias
limit at 108 px and both camera limits at 43 px. Only the 43 px pine met
all three gap checks in this sweep. At that size, each patch covers just
3 × 3 pixels. One seed and a small number of occupied shadow tiles make
the light measurements especially sensitive to a few hits.

### Does finer sampling fix it?

There are two different controls.

- **Rebake at higher resolution.** At 240 px, adding a 50 mm linden level
  improved sky error from 2.98 to 2.33 pp. Light error moved from 5.22
  to 5.10 pp. With the original bake and the sun low behind the crown,
  sky and light errors were 2.75 and 5.73 pp.
- **Request finer resident levels.** At 43 px, tightening the cell limit
  from 1.5 to 0.5 px moved the linden from L2 to L0. Bias improved from
  −3.77 to −2.49 pp, but sky error stayed high at 5.22 pp and light error
  rose to 7.03 pp. The pine's sky error barely changed, from 3.89 to 3.84 pp.
  At 108 px the pine camera already used L0. Its light error changed from
  5.75 to 4.69 pp as the cascade chose a finer level.

The cell limit affects both camera and light views. A globally finer
setting is a poor way to correct the shadow discrepancies in these cases.

### Masked foliage

The near mesh and the baker sample the same authored texture mip with
bilinear filtering and a 0.5 cutoff. These are 240 px views. The worst
patch is one region of one image. The Stage 5 worst-view check applies
to a whole view.

| Fixture | Sky bias | Sky error | Worst patch | Light error |
| --- | ---: | ---: | ---: | ---: |
| Maple | −0.81 | 1.04 | 2.90 | 4.89 |
| Crossed maple | −1.23 | 1.26 | 4.15 | 3.92 |
| Maple at 76°, low sun | −4.68 | 4.68 | 9.10 | 11.98 |
| Same view, finer bake | −4.09 | 4.09 | 8.50 | 12.36 |
| Fir branch, mip 0 | +0.48 | 3.70 | 15.27 | 10.01 |
| Fir branch, mip 3 | +0.66 | 3.75 | 15.33 | 9.34 |
| Fir branch, mip 6 | +0.61 | 3.41 | 12.52 | 8.25 |

All sampled card views were below 6 pp mean sky error. The fir still
lost local detail. The grazing maple used a 5 mm camera level in the
finer bake, down from 25 mm. Even that left a substantial lighting
difference. Continuous texture mip selection and arbitrary card sets
remain untested.

## Does the transition pop?

The replay starts at 324 px, crosses the hard switch at frame 8, reverses
at 156 px on frame 12 and returns to 240 px at frame 24. It also orbits
6° and moves the common parent. The camera and tree then hold still.
Each run starts from a fresh history. The hard switch includes 10%
hysteresis, so the returning view stays on voxels. A smooth fade returns
to the midpoint. The two paths therefore spend different amounts of
time showing geometry.

| Specimen | Handoff | Moving error | Peak change error | Residual at stop | Residual at rest frame 32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Linden | Hard | 0.00341 | 0.00253 | 0.00703 | 0.00091 |
| Linden | Fade | 0.00370 | 0.00220 | 0.00612 | 0.00068 |
| Scots pine | Hard | 0.00186 | 0.00280 | 0.01080 | 0.00086 |
| Scots pine | Fade | 0.00199 | 0.00216 | 0.01099 | 0.00072 |
| Maple | Hard | 0.00583 | 0.00529 | 0.00512 | 0.00066 |
| Maple | Fade | 0.00607 | 0.00260 | 0.00761 | 0.00051 |

Moving error averages absolute linear luminance differences against
geometry at matching poses over frames 0–24. Peak change error compares
consecutive luminance changes against the changes in the moving reference.
These are patch means over a fixed region, including every patch touched
by the reference along the path. **Only the pine met the 0.002 guide
with both handoffs.** The crop and trajectory differ from the Stage 4 lab.

Residuals compare each path to its own final eight frames. Frame 24 is
the first stationary frame. On patches that had cleared completely,
the largest mean residual after stopping was 0.0000004. That test can
miss trails inside partially occupied patches. The residual here is a
different measure from the [Stage 4 settling test](stage4.md#motion-and-transition).

### Voxel level changes

A separate 48-frame run holds the camera fixed and sweeps the cell limit
across the first level boundary in both directions. This isolates the
level change from zoom and parallax.

| Specimen | Peak brightness change, hard → blend | Peak coverage change, hard → blend |
| --- | ---: | ---: |
| Linden | 0.00161 → 0.00147 | 2.14 → 2.27 pp |
| Scots pine | 0.00204 → 0.00149 | 2.07 → 2.03 pp |
| Maple | 0.00249 → 0.00170 | 2.16 → 2.14 pp |

Blending reduced brightness spikes, especially on the card. The linden's
peak coverage change increased. A second draw may be needed per affected
view, so the viewer exposes this independently with **L**.

## Reproduce the measurements

For a quick run use the linden bake. Remove `--motion` for stills only.
Use `--specimen single` for the maple. The frame count must be a positive
multiple of eight to align the jitter pattern.

```sh
cargo run --release --locked --example tree -- --specimen TICO5 \
  --switch 240 --review bakes/quality/motion-linden --motion --frames 16
```

For all 22 runs, prepare both RAMI GLBs and the three Procgena card
exports. Run the [replay script](https://github.com/phayes/lodlets/blob/05f78fc/tools/quality/replay.sh) from the repo
root. It builds its own WESL bakes, writes the captures under
`bakes/quality/` and collects three CSV files. Pass a different output
directory as the first argument to keep runs separate.

```sh
sh tools/quality/replay.sh
python3 tools/quality/gallery.py
```

Open `bakes/quality/gallery.html` locally to scrub the three synchronized
replays and inspect 19 still views. The [gallery builder](https://github.com/phayes/lodlets/blob/05f78fc/tools/quality/gallery.py)
uses the Python standard library and embeds the original captured frames.
The browser magnifies the centre crop for smaller crowns.

- [Still results](quality/summary.csv) give camera and shadow errors,
  linear luminance, stationary frame-to-frame variation and mixture error.
  Each case folder also has `patches.csv` and one PNG per mode.
- [Motion results](quality/motion.csv) give per-frame errors and residuals.
  The case folders contain the 25 moving frames for each of `reference`,
  `hard` and `fade`. The first and last poses are included.
- [Level changes](quality/levels.csv) give the finest drawn camera level,
  number of blended camera and shadow views, and frame-to-frame changes.

### Measurement details

The [viewer probe](https://github.com/phayes/lodlets/blob/05f78fc/examples/tree/review.rs) uses a 1440 × 900 deferred
camera with TAA, two 1024² cascades, instance seed 73 and no wood or ground.
The default pose is 18° azimuth, 7° elevation with sun at 53° and 39°.
Each still averages raw reverse-depth coverage over 16 frames, or eight
for the pine, after warmup. Both use Bevy's eight jitter positions.
The mesh is rendered again after the voxel pass. A repeat difference of
0.0001 or more in mean coverage or luminance fails the run. This caught a
cold first history that changed brightness without changing depth.

A centred 16 × 16 grid uses 17, 8 or 3 pixel patches at 240, 108 or 43 px.
The moving runs use 22 pixel patches to include the nearest pose. Average
sky errors use patches with a mesh hit. The worst patch is the maximum
over the entire grid. The shadow test uses 8 × 8 texel patches in the
cascade with the most mesh hits. Its mean includes only patches with a
mesh hit. The test checks that both cascades stay
unchanged across stationary samples. A light gap measures the binary
shadow map before filtering. It includes sampling noise as well as
representation error. Luminance comes from the post-process colour target.
The saved still PNG shows a single settled frame, while the CSV reports
averages across the measured interval.

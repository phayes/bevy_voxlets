# Faster far mesh baking with per-asset bounds

> **A record of an experiment.** Far meshes still use these bounds, but the Ridge harness was removed
> with the [original renderer](old-path.md). To run its commands, check out commit `05f78fc`.

Results for [issue 18](https://github.com/phayes/bevy_voxlets/issues/18), measured on 21 December 2026.

**Recommendation:** store the box around each source field's occupied cells, plus two diagonal slabs, and use
them to reject rays before they are queued. This makes the whole bake 7% faster on Wooded Ridge and 3 to 5%
faster on two control scenes, and the meshes stay the same. Build the bounds when a field is first used. Do not
add them to the asset file. Do not build the other structures from the issue for scenes like these.

Queued bakes in the Ridge harness now use the box and two slabs by default. The other ray sources still check the
full grid, because bounds have not been tested with them.

## Results

GPU time for all 70 groups with seven queued views, on a quiet M1 Max. Percentages are the median paired change
against the full grid. Repeating the full grid moved the result by at most 0.6%.

| Bounds per field | Ridge trees | Varied scenery | Industrial parts |
|---|---:|---:|---:|
| Full grid (before) | 135 ms | 111 ms | 104 ms |
| Occupied box | −4 to −5% | −3% | −4% |
| **Box and 2 slabs** | **−7%** | **−3 to −4%** | **−4 to −5%** |
| Box and 6 slabs | −7% | −5% | −3% |
| Box and 10 slabs | −6 to −7% | −5% | −2% |
| 4 stacked boxes | −3 to −4% | −1% | +1 to +2% |
| 8 stacked boxes | −4% | +1% | +4% |
| 16 stacked boxes | −1% | +4% | +9 to +10% |

Smaller boxes reject the most rays but cost more to test than they save.

| Scene | Fields | Rays, full grid | Rays, box and 2 slabs | Rays that meet material |
|---|---:|---:|---:|---:|
| Ridge trees | 2 | 12.21 million | 9.14 million | 5.13 million |
| Varied scenery | 599 | 7.82 million | 6.39 million | 3.84 million |
| Industrial parts | 2 | 4.80 million | 3.60 million | 2.56 million |

The varied scene places the Ridge's own scenery at the tree positions, so each field is reused only a few times.
The industrial scene uses gratings and pipes with free rotation, uneven scale and mirroring.

## Where the time goes

Median Ridge milliseconds per stage.

| Stage | Full grid | Box and 2 slabs |
|---|---:|---:|
| Bin placements for the net | 5.1 | 4.6 |
| Support probes | 11.6 | 10.8 |
| Bin placements for projection | 1.6 | 1.5 |
| Queue rays | 21.3 | 20.0 |
| Trace rays | 35.4 | 29.5 |
| Merge rays | 9.4 | 8.4 |
| Gather views | 11.3 | 11.3 |
| Fit | 2.2 | 2.2 |
| Between the timed stages | 37 | 38 |

Tracing is about a quarter of the bake, which limits what any tracing structure can save.

## Quality

Every case was compared with the full grid on all 70 groups of each scene. Faces, vertex positions, colours and
coverage were identical, and the same number of rays met material. One of 745,616 Ridge texels sometimes flipped
between two neighbouring stored surface directions. The full grid does the same when run twice, so this is
rounding in the existing bake.

Images match too. The Ridge quality sweep was run on queued bakes with and without the box and two slabs. All 36
proxy images were identical: six mesh recipes, each drawn from low, overhead and four oblique views. The control
scenes were compared by mesh only.

A GPU test compares every interval's coverage, first hits and sampled material for rotated, sheared, unevenly
scaled and mirrored placements, both near the origin and 131,072 units away. Bounds only decide which rays to
skip. A ray that is traced still walks the full grid, so it returns exactly what it did before.

## Cost

* **Memory:** 32 bytes per field for the box, 48 with two slabs. Nothing is added to asset files.
* **Build time:** 30 ms for the varied scene's 599 fields on one CPU thread, about 0.05 ms each. The two Ridge
  fields take 0.1 ms together. The varied scene saves about 4 ms of GPU time per full bake, so it repays its build
  after about eight. The build could be folded into the pass that already finds each field's occupied box.
* **Scratch:** the busiest Ridge group queues 157,778 rays instead of 210,934, or 17.7 MB instead of 23.6 MB. The
  queue is allocated by sample count, so this frees no memory unless its size is tuned.

Storing the bounds would tie the file format to a table of directions in the shader, and a stale record would
silently drop material. They are too cheap to be worth that.

## The other experiments

* **Occupied bricks in a hierarchy: not built.** Even a perfect test against 4³ bricks would keep 9.48 of 15.06
  million candidate rays in an offline count. Eight stacked boxes kept fewer, and testing them was already too slow.
The next two were declined on estimates from the code and the timings above. Neither was prototyped.

* **Cumulative optical depth: not built.** It only helps rays along a field's own axes. On Ridge that is the
  overhead view and one of three support probes. The estimated ceiling is 7 to 8 ms and the likely saving 2 to
  3 ms. Placements without yaw, such as buildings, would change this.
* **Cached projections: not built.** All 4,219 trees have different transforms, so horizontal and diagonal views see
  a different local direction for almost every tree. A cheap offline test would settle it: compare each ray's coverage
  along its true direction with coverage along the nearest of 16 directions, and give up if the error exceeds 2%.

One more idea came up along the way.

* **Stopping the second walk along each ray early: tried and removed.** The first version saved about 6 ms of
  tracing and cost about 6 ms in checks. A leaner one made Ridge about 2% slower and gave no clear gain elsewhere.

## On an RTX 3050

**The bounds help about twice as much here: the bake is about 15% faster, against 7% on the M1 Max.** The whole
Ridge takes 136 ms with the box and two slabs, and 156 ms with the full grid.

| Stage, median ms | Full grid | Box and 2 slabs |
|---|---:|---:|
| Bin placements for the net | 4.5 | 4.0 |
| Support probes | 7.4 | 6.9 |
| Bin placements for projection | 0.8 | 0.8 |
| Queue rays | 30.3 | 21.6 |
| Trace rays | 42.0 | 34.6 |
| Merge rays | 17.1 | 14.9 |
| Gather views | 14.6 | 12.5 |
| Fit | 1.6 | 1.4 |
| Between the timed stages | 24 | 21 |

**Ray tracing hardware is unlikely to be worth adding.** It suits the queue stage best, where each ray looks for the
trees it crosses. But that stage takes only 22 ms, and the hardware would first need a scene for each of the 70
groups. In the trace stage it could only skip empty space, because the shader would still walk the voxels. Coverage
adds up every tree along a ray, so a ray cannot stop at its first hit either. The likely saving is at most about
10%. This is an estimate, and no version was built.

These runs used Vulkan on an RTX 3050 Laptop with NVIDIA driver 621.47, on 22 December 2026. They are medians of nine
rounds on the Ridge trees only. **A game and a browser were open**, using about a third of the GPU. Repeating the full
grid changed the result by about 3%, so ignore small differences.

## What to try next

On the M1 Max, about 37 ms falls between the timed stages, and it is close to 0.5 ms for every group whatever its content. Merging
small passes, or baking several groups in one set of dispatches, is the most promising next step. The estimate is
8 to 10 ms for merging passes and 25 to 35 ms for sharing them. Neither has been measured. Expect less on the RTX
3050, where only about 21 ms falls between the stages.

## Not measured

* Time from a cold start to the first usable mesh.
* Shear in a whole scene. Only the GPU test covers it.
* The two control scenes and the other bounds on the RTX 3050.
* GPUs other than the M1 Max and the RTX 3050.

## Reproduce

From the repository root, with the Ridge assets in place:

```sh
cargo build --release --locked --manifest-path tools/proxies/ridge/Cargo.toml
RIDGE=tools/proxies/ridge/target/release/ridge_proxies
$RIDGE --timings check --bounds-study check --bounds-scene trees
$RIDGE --timings time --bounds-study time --bounds-scene trees
python3 tools/proxies/ridge/bounds.py time
```

`check` compares meshes and can share the machine. `time` needs an idle one. The scenes are `trees`, `varied` and
`industrial`. In the same commit, `tools/proxies/sizing` holds the offline ray count.

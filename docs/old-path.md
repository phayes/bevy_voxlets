# The original `Voxlet` renderer

**The original renderer was removed on 24 December 2026.** `LodModel` replaces it. To run the old
one, or a command from a record that uses it, check out commit `05f78fc`, the last published one that
has it.

The list below was written before the removal, at `1cf1ab8`, to decide what to move to the new path,
and keeps its wording. Timings come from an Apple M1 Max unless they name another GPU. After it come
[results](#recorded-results) that have no page of their own.

- **Keep:** move it to the new path.
- **Replace:** the new path does the same job in another way.
- **Remove:** delete it with the old path.

## Main decisions

1. **Dense crowds are the main speed risk.** The old path can collect overlapping voxel boxes in
   screen tiles. That helps on the M1 Max above about eight overlapping layers, but it lost to direct
   drawing in all four scenes on the RTX 3050. It's marked *remove*, on condition that step 8 compares
   the 4,096-crown grove.
   **Result on 24 December 2026: the new path is 36% slower in that grove on the M1 Max,** and 25%
   slower with solid voxels. The old path still goes, and dense crowds stay on the list of things to
   speed up. The table shows the GPU time that a crowd adds to a 1920×1080 frame, in milliseconds.

   | Crowd | Old, direct | Old, automatic | New |
   | --- | ---: | ---: | ---: |
   | 64 trees | 2.4 | 2.5 | 2.8 |
   | 64 trees, `--spacing 0.42` | 2.6 | 2.6 | 2.7 |
   | 4,096 crowns, `--pixels 44 --spacing 0.45` | 12.5 | 12.6 | 13.6 |
   | 4,096 crowns, `--pixels 88 --spacing 0.22` | 51.9 | 38.3 | 52.1 |
   | The same with solid voxels | 26.5 | 21.9 | 27.3 |

   These are medians of four runs of 24 frames each, with the paths taking turns. "Automatic" also
   allows tile lists for shadows. Add `--models` to `grove` to draw with the new path.
2. **Streaming and compact voxels are the two features to move.**
3. **Apps can no longer pair their own Bevy mesh with voxels.** Models baked with both representations
   replace `VoxletHandoff`.
4. **Error scores per voxel region lose their only reader** when `Cuts` goes. They leave the file
   format in step 2.
5. **Procgena may use shader functions that look unused here,** such as `packet`. It stays on `v0.0.1`
   until it's updated.

## Tracing

| Feature | Mark | Reason |
| --- | --- | --- |
| `VoxletTraversal` with `Auto`, `TileLists`, `RayQuery` | Remove | Direct drawing was fastest in every RTX 3050 scene. See the condition above |
| `PerInstance` | Replace | The new path already draws one box per part |
| `Cuts`, `cut_tolerance` | Remove | Dense scenes took 5.79 ms instead of 3.01 ms |
| Split visibility, projected masks | Remove | They depend on the tile lists |
| `opaque_depth_clipping` | Keep | Both paths use it. It cuts the forest's cost by 42 to 46% |

## Detail levels

| Feature | Mark | Reason |
| --- | --- | --- |
| `pixel_error` | Replace | `voxel_scale` and `ViewQuality::voxel_size` |
| A 10% margin before changing level | Replace | The new path uses the same margin |
| `blend_levels` | Remove | Off by default, with mixed results. Reconsider if level changes become visible |
| Level choice on the CPU | Replace | The GPU will report the wanted and the drawn level |
| A `Voxlet` without a model | Replace | A simple component in step 7 |

## Voxel storage

| Feature | Mark | Reason |
| --- | --- | --- |
| `Compact` | Keep | Halves the linden's voxels, for 6 to 9% more camera time |
| `Lossless` | Remove | Saves only 17% |
| `HalfRate`, `Normals8` | Remove | `Compact` combines them. The decoder stays |
| `sparse_directory` | Remove | Saves another 22%, but camera time rises from 2.16 ms to 2.86 ms |

## Streaming

| Feature | Mark | Reason |
| --- | --- | --- |
| Background loading, staging, retries and damage checks | Keep | |
| Eviction within a budget, with the coarsest level pinned | Keep | |
| One shared buffer for all voxels | Remove | Only tile lists and ray queries need it |
| `upload_bytes_per_frame`, `resident_bytes` | Replace | They become model settings |
| `VoxletStreaming` settings | Keep | |
| `RangeSource`, `FileRanges`, `MemoryRanges` | Keep | Apps can load from archives or a network |
| Opening and inspecting an asset | Replace | The same functions on models, without the panicking `data()` |
| `.voxstream` | Replace | `.voxlets` becomes streamable |
| Choice of chunk size and compression | Replace | One mixed policy, with whole levels |
| `VoxletFields` for other GPU passes | Remove | Far meshes keep an internal version |

## Handoff and far meshes

| Feature | Mark | Reason |
| --- | --- | --- |
| `VoxletHandoff`, `VoxletFadeMaterial` | Replace | Parts baked with both representations, and Bevy materials |
| `switch_pixels`, `for_camera` | Replace | `voxel_switch`. It measures to the nearest point, so distances differ slightly |
| `Diameter`, adjustable fade width, hard switches, reading the switch on the CPU | Remove | Only examples use them |
| `HandoffMode` | Keep | Both paths use it |
| Keeping the near mesh while voxels load | Replace | Something usable is always drawn |
| `ProxyHandoff`, `far-mesh`, the Ridge far mesh tool | Replace | `LodFarGroup`, and Ridge as a `lodlets` example |

## Shadows and sampling

| Feature | Mark | Reason |
| --- | --- | --- |
| `ShadowCache` | Keep | Both paths use the setting. The old cache itself goes |
| `shadow_lod_bias` | Replace | `ViewQuality::shadow_triangle_error` and `shadow_voxel_size` |
| `VoxletSampling` | Keep | Both paths use it |
| `temporal_sampling` | Remove | The same as `VoxletSampling::Screen` |
| `packet_ray` | Keep | The far mesh painter's reference shader uses it |
| `packet`, contiguous tile lists | Remove | Only for hosts with forward rendering |

## Measurements

| Feature | Mark | Reason |
| --- | --- | --- |
| `VoxletPassProbe` | Replace | Step 8 needs GPU time per pass |
| `VoxletPassExperiment`, `VoxletWorkProbe`, all counted shaders | Remove | They measure what goes away |
| `cut-study`, `aggregate-study` | Remove | The recorded results stay. Far mesh tests keep the reference code they need |
| Streaming statistics | Keep | |
| Levels wanted and drawn | Replace | Reported by the GPU |
| Statistics about tile lists, masks, cuts and the shared buffer | Remove | |

## What deletion affects

- **Checks that use the old path as their reference** need saved images first: `same_as_voxlets` and
  `resolution` in `examples/check/meshlets/joined.rs`.
- **Checks to move:** streaming, lifecycle and materials.
- **Examples to move:** Ridge, streaming and handoff. The grove stays as a crowd benchmark.
- **Shared code to keep:** `sample_mode`, `Composite`, `far_tag`, `pixel_scale`, and the parts of
  `voxels.wesl`, `voxel_view.wesl` and `render.wesl` that trace and shade model voxels.

## Experiments retired earlier

These were already gone before the original renderer was removed. Their code and scripts are at
[`3674bb2`](https://github.com/phayes/lodlets/tree/3674bb2).

| Setting | Why it was retired |
| --- | --- |
| `Splat` | [Drawing each occupied voxel](performance-experiments.md#occupied-cell-splats) took over three times the median GPU time at 108 px |
| `Tiles` | [Sorting out hidden objects per tile](performance-experiments.md#current-frame-occlusion) cost 2.11 ms behind barriers, against 1.84 ms for depth clipping alone |
| `Clusters`, `CachedClusters`, `ClusterTable` | [Mixed forests](forest.md) stayed slower than ordinary drawing, even when decisions were reused |

## Recorded results

### Light through several layers

The headless `check` drew stacked layers that each let half of the light through, into a 128 × 128
image. Layers that are sampled independently should leave `0.5^n` of the sky visible.

| Layers | Expected sky | Measured sky |
| ---: | ---: | ---: |
| 1 | 50% | 49.90% |
| 2 | 25% | 25.05% |
| 4 | 6.25% | 6.00% |
| 9 | 0.195% | 0.13% |

### Cost of 64 moving trees

`grove --pairs 300` at 1920 × 1080 on Metal, an Apple M1 Max and Bevy 0.20.1, with TAA and two
1024² shadow maps. Sizes are the largest extent of a tree on screen. Values are median / p95 GPU
milliseconds.

| Run | Empty view | With foliage | Difference | Voxel bytes |
| --- | ---: | ---: | ---: | ---: |
| 150 px | 1.411 / 2.793 | 6.980 / 8.268 | **5.533 / 6.849** | 1,453,072 |
| 108 px | 1.384 / 2.561 | 4.352 / 5.840 | **2.941 / 4.535** | 1,453,072 |
| 108 px, `--spacing 0.42` | 1.346 / 2.416 | 4.549 / 6.007 | **3.153 / 4.593** | 1,453,072 |
| 108 px, `--no-shadows` | 1.341 / 2.161 | 3.383 / 4.598 | **2.018 / 3.305** | 1,164,504 |
| 108 px, `--cell-pixels 3` | 1.333 / 2.117 | 3.358 / 4.703 | **2.010 / 3.285** | 350,944 |
| 43 px | 1.395 / 3.919 | 1.688 / 2.959 | **0.286 / 1.600** | 167,520 |
| 16 px | 1.327 / 2.327 | 1.504 / 2.903 | **0.174 / 1.578** | 62,376 |

The goal of 2 ms at p95 was met at 43 and 16 px, but not at 108 px.

### Vulkan and Direct3D 12

Results on an RTX 3050 Laptop with Windows 11, NVIDIA driver 621.47, DXC 1.8.2502, Bevy 0.20.1 and
wgpu 30.0.2, on 22 December 2026. The streaming results on Vulkan used driver 566.07.

| | Metal, M1 Max | Vulkan | Direct3D 12, DXC | Direct3D 12, FXC |
| --- | --- | --- | --- | --- |
| Headless `check` | Pass | Pass | Pass | Pass, without `RayQuery` |
| `RayQuery` traversal | Pass | Pass | Pass | Unavailable |
| `forest --check-queries` | Pass | **Fails** | Pass | Unavailable |
| Method comparison images | Pass | Pass | Pass | Pass, without `RayQuery` |
| `handoff --capture` images | Pass | Pass | Pass | Pass |
| `streaming --check` | Pass | Pass | Pass | Pass |
| Streamed Ridge replay | Pass | Pass | Pass | Not run |
| Ridge far mesh capture | Pass | Pass | Pass | Unsupported |

- **Images matched closely.** Between Metal and the RTX 3050, at most 0.09% of pixels in any frame
  differed by more than 5 of 255. Between Vulkan and Direct3D 12 it was 0.011%, and between DXC and
  FXC 0.010%.
- **On the RTX 3050, ray queries gave exactly the same pixels as direct draws.** So did tile lists,
  except for up to 11 of 2 million pixels in five frames on Vulkan and FXC.
- **The failed check is probably a wgpu bug** that can reject a box hit nearer than one already found
  ([gfx-rs/wgpu#10698](https://github.com/gfx-rs/wgpu/pull/10698)). The wgpu 31 fork used now has the
  fix, but the check wasn't repeated.

# What only the old `Voxlet` path can do

This list covers the features of the original `Voxlet` renderer that `VoxletModel` lacks, checked at
`1cf1ab8`. It decides what [step 7 of the plan](lodlets-plan.md) moves over before step 8 deletes the
old path. Any mark can still change until step 7 starts. Timings are quoted from earlier documents and
come from an Apple M1 Max unless they name another GPU.

- **Keep:** move it to the new path.
- **Replace:** the new path does the same job in another way, or will.
- **Remove:** delete it with the old path.

## Main decisions

1. **Dense crowds are the main speed risk.** The old path can collect overlapping voxel boxes in
   screen tiles. That helps on the M1 Max above about eight overlapping layers, but it lost to direct
   drawing in all four scenes on the RTX 3050. It's marked *remove*, on condition that step 8 compares
   the 4,096-crown grove.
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
| `VoxletHandoffMode` | Keep | Both paths use it |
| Keeping the near mesh while voxels load | Replace | Something usable is always drawn |
| `ProxyHandoff`, `far-mesh`, the Ridge far mesh tool | Replace | `VoxletFarGroup`, and Ridge as a `lodlets` example |

## Shadows and sampling

| Feature | Mark | Reason |
| --- | --- | --- |
| `ShadowCache` | Keep | Both paths use the setting. The old cache itself goes |
| `shadow_lod_bias` | Replace | `ViewQuality::shadow_scale` |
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
- **Shared code to keep:** `sample_mode`, `Composite`, `pixel_scale`, `entity_seed`, the handoff
  maths in `ProxyHandoff`, and the parts of `render.wesl` that trace and shade model voxels.

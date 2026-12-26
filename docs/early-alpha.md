# Before the first release

LODlets is **pre-alpha**. It works on the machine it is developed on, an Apple M1 Max, but its API
and file formats still change without notice. This page lists what works and what to finish before
inviting testers. Progress is tracked in [issue 16](https://github.com/phayes/lodlets/issues/16).

## What works

- **Standalone [shader](shaders.md) and [Rust](rust.md) toolkits** for custom renderers and CPU tools.
- **Desktop apps with Bevy**, using the [pinned forks of Bevy and wgpu](implementation.md#add-to-a-bevy-app),
  or [your own wgpu renderer](renderer.md).
- **Deferred cameras** without MSAA, and as many of them as you like. We recommend temporal
  anti-aliasing (TAA).
- **Shadows from directional lights.**
- **Opaque and masked materials.** Triangles use your own Bevy materials. Voxels and far meshes are
  always matte.

See also the [limits of combined models](models.md#limits).

## Checklist

1. **Speed.** [Dense crowds are too slow](https://github.com/phayes/lodlets/issues/24).
2. **Vulkan and Direct3D 12.** The current renderer still needs its
   [checks](implementation.md#validation-commands) and timings on both. See the
   [older results](implementation.md#graphics-backends).
3. **GPU work that macOS stops.** The baker recovers when this happens while it traces rays.
   [Its other steps, far meshes and drawing](https://github.com/phayes/lodlets/issues/23) don't
   notice it yet.
4. **Installation.** Turn CI back on, and run `python3 tools/ci/consumer.py --rev TAG` with the
   release's tag.
5. **Format.** `.lodlets` files are version 1. From the first release on, say so
   whenever a change means that models must be baked again.
6. **Licences.** The code is [under MIT or Apache 2.0](../README.md#license). Check the terms of any
   example models before sharing them. The `model` example makes its own.

Lights other than directional ones ([issue 6](https://github.com/phayes/lodlets/issues/6)) and
[shiny voxels](https://github.com/phayes/lodlets/issues/7) can follow later.

# Write your own selection and rendering shaders

Use [WESL](https://wesl-lang.dev/) package `lodlets` when your application owns
the geometry, binding layout and render passes. The [custom tree example](../crates/lodlets_wesl/examples/custom_pipeline)
uses three of its own bindings. It picks a share in compute, then draws triangles
and occupied cells into the same depth buffer. Try zoom factors below and above 1.

```sh
cargo run -p lodlets_wesl --example custom_pipeline -- tree.png 1.0
```

## Compile one shader

For an application beside this checkout, add these dependencies.

```toml
[dependencies]
lodlets_wesl = { path = "../lodlets/crates/lodlets_wesl" }
wesl = { version = "=0.6.0", features = ["naga-ext"] }
```

Save this fragment shader as `shaders/choose.wesl`. It visualizes the mask at
the midpoint of a transition. Replace the two pixel sizes with your projected
finest voxel edge and switch threshold.

```wesl
import lodlets::handoff::{sample_tag, volume_pixel, voxel_share};

@fragment
fn mask(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let tag = sample_tag(voxel_share(1., 1.), 42u);
    let voxel = volume_pixel(p.xy, tag, 0u);
    return select(vec4f(1., 0.5, 0., 1.), vec4f(0., 0.5, 1., 1.), voxel);
}
```

Register the packages once. This host compiles the module to WGSL without a device.

```rust
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    let mut resolver = StandardResolver::new("shaders");
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let name = std::env::args().nth(1).unwrap_or_else(|| "choose".into());
    let module = format!("package::{name}").parse().unwrap();
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    println!("{}", compiler.compile_module(&module).unwrap());
}
```

## Own each sample once

1. Compute `voxel_share` once per part and view, using the finest **authored**
   level even when only a coarser level is resident. Combine it with a stable
   part seed using `sample_tag`. Share the result between both passes.
2. At the same pixel and phase, draw voxels where `volume_pixel` is true and
   triangles where it is false. The two masks partition coverage even at ties.
   A ray can still miss geometry.
3. Freeze the phase in shadow maps. Advance it once per camera frame if using
   temporal accumulation. The [example shader](../crates/lodlets_wesl/examples/custom_pipeline/tree.wesl)
   shows both tests and the compute pass.

## Pick an integration point

| Module | Inputs and purpose |
| --- | --- |
| `lodlets::selection` | Projection, level thresholds, far eligibility and Pecania meshlet visibility from explicit inputs |
| `lodlets::scene` and `lodlets::handoff` | Seeds, tags and complementary sample masks |
| `lodlets::voxlets::trace` | A pointer to your packed word array, encoding, grid, offsets, ray, stop distance and seed. [Example binding](../crates/lodlets_wesl/tests/shaders/trace.wesl) |
| `lodlets::draw::{meshlets, voxlets, far}` | [Renderer bindings](renderer.md#write-the-shaders) for surface, motion and shadow helpers |

For other hosts, use the [source tree](../crates/lodlets_wesl/shaders)
and the dependencies registered in [build.rs](../crates/lodlets_wesl/build.rs).
The `layout` modules describe the renderer's internal tables. Prefer value
functions for an independent pipeline. Leave `voxlet_field` and `voxlet_proxy`
off for ordinary ray tracing.

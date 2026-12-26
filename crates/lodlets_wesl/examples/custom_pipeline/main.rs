//! A shader-only client. Run with a PNG path and an optional zoom (1 is the switch).
//! It pre-bakes the tree's twigs as small triangle fans and occupied grid cells.
//! The app owns the geometry, bindings, compute pass, depth and output format.
mod branches;

use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3};
use std::collections::BTreeSet;
use wesl::{Compiler, resolver::StandardResolver};
use wgpu::{self as w, util::DeviceExt};

const SIZE: u32 = 512;
const EDGE: f32 = 0.0625;
const COLOR: w::TextureFormat = w::TextureFormat::Rgba8Unorm;
const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;

fn shader() -> Result<String> {
    let mut resolver = StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/custom_pipeline"
    ));
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    Ok(Compiler::new(Default::default())
        .with_resolver(resolver)
        .compile_module(&"package::tree".parse()?)?
        .to_string())
}

fn tree(zoom: f32, edge: f32) -> Vec<[f32; 4]> {
    let mut data = vec![];
    let mut cells = BTreeSet::new();
    // Orthographic projection. Each voxel projects to its front face.
    let mut triangle = |kind: f32, points: [Vec3; 3]| {
        data.extend(points.map(|p| {
            [
                p.x * zoom * 0.375,
                (p.y - 2.4) * zoom * 0.375,
                0.5 + 0.15 * p.z,
                kind,
            ]
        }));
    };
    let trunk = [Vec3::ZERO, Vec3::Y * 3.8];
    for [a, b] in std::iter::once(trunk).chain(branches::branches()) {
        let radius = if a == Vec3::ZERO { 0.14 } else { 0.04 };
        let side = (b - a).truncate().normalize().perp().extend(0.) * radius;
        triangle(0., [a - side, a + side, b]);
        if a == Vec3::ZERO {
            continue;
        }
        for twig in 1..=9 {
            let center = a.lerp(b, 0.3 + 0.7 * twig as f32 / 9.);
            for k in 0..8 {
                let angle = 0.75 * k as f32 + center.y;
                let tip = Vec2::from_angle(angle).extend(0.) * 0.19;
                let across = tip.truncate().perp().extend(0.) * 0.28;
                triangle(1., [center, center + tip - across, center + tip + across]);
                for j in 0..=4 {
                    cells.insert(
                        ((center + tip * (j as f32 / 4.)) / edge)
                            .floor()
                            .as_ivec3()
                            .to_array(),
                    );
                }
            }
        }
    }
    for xyz in cells {
        let p = Vec3::from_array(xyz.map(|v| v as f32)) * edge;
        let [x, y] = [Vec3::X * edge, Vec3::Y * edge];
        triangle(2., [p, p + x, p + y]);
        triangle(2., [p + y, p + x, p + x + y]);
    }
    data
}

fn render(zoom: f32, probe: bool, seed: u32, phase: u32) -> Result<Vec<u8>> {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: None,
        source: w::ShaderSource::Wgsl(shader()?.into()),
    });
    let choose = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("choose"),
        compilation_options: Default::default(),
        cache: None,
    });
    let plus = w::BlendComponent {
        src_factor: w::BlendFactor::One,
        dst_factor: w::BlendFactor::One,
        operation: w::BlendOperation::Add,
    };
    let pipeline = |entry| {
        device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[Some(w::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &w::vertex_attr_array![0 => Float32x4],
                })],
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(w::ColorTargetState {
                    format: COLOR,
                    write_mask: w::ColorWrites::ALL,
                    blend: probe.then_some(w::BlendState {
                        color: plus,
                        alpha: plus,
                    }),
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(w::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(!probe),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let buffer = |contents, usage| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let settings = [
        (zoom * 96.).to_bits(),
        EDGE.to_bits(),
        6f32.to_bits(),
        seed,
        phase,
        0,
        0,
        0,
    ];
    let camera = buffer(bytemuck::bytes_of(&settings), w::BufferUsages::UNIFORM);
    let tag = buffer(
        &[0; 16],
        w::BufferUsages::STORAGE | w::BufferUsages::UNIFORM,
    );
    let bind = |binding, buf: &w::Buffer| (binding, buf.clone());
    let group = |layout, bindings: &[(u32, w::Buffer)]| {
        let entries = bindings
            .iter()
            .map(|(binding, buf)| w::BindGroupEntry {
                binding: *binding,
                resource: buf.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        })
    };
    let input = group(
        choose.get_bind_group_layout(0),
        &[bind(5, &camera), bind(6, &tag)],
    );
    let passes = ["triangles", "voxels"].map(|entry| {
        let pipeline = pipeline(entry);
        let output = group(pipeline.get_bind_group_layout(0), &[bind(7, &tag)]);
        (pipeline, output)
    });
    let points = if probe {
        // Draw both representations across every sample, with additive blending
        // and no depth rejection. Neither overlap nor holes can be hidden.
        [1., 2.]
            .into_iter()
            .flat_map(|k| [[-1., -1., 0.5, k], [3., -1., 0.5, k], [-1., 3., 0.5, k]])
            .collect()
    } else {
        tree(zoom, EDGE)
    };
    let split = points.partition_point(|p| p[3] < 2.) as u32;
    let vertices = buffer(bytemuck::cast_slice(&points), w::BufferUsages::VERTEX);
    let size = w::Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 1,
    };
    let texture = |format| {
        device.create_texture(&w::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let color = texture(COLOR);
    let depth = texture(DEPTH);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&choose);
        pass.set_bind_group(0, &input, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &color.create_view(&Default::default()),
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth.create_view(&Default::default()),
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(0.),
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_vertex_buffer(0, vertices.slice(..));
        for ((pipeline, group), range) in passes.iter().zip([0..split, split..points.len() as u32])
        {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(range, 0..1);
        }
    }
    let bytes = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: (4 * SIZE * SIZE) as u64,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &bytes,
            layout: w::TexelCopyBufferLayout {
                bytes_per_row: Some(4 * SIZE),
                ..Default::default()
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    bytes.map_async(w::MapMode::Read, .., |r| r.unwrap());
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(bytes.get_mapped_range(..)?.to_vec())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "tree.png".into());
    let zoom: f32 = args.next().as_deref().unwrap_or("1").parse()?;
    ensure!(
        zoom.is_finite() && zoom > 0.,
        "zoom must be finite and positive"
    );
    image::RgbaImage::from_raw(SIZE, SIZE, render(zoom, false, 0x91834567, 3)?)
        .context("invalid readback")?
        .save(path)?;
    Ok(())
}

#[test]
fn shader_uses_only_application_bindings() {
    let module = naga::front::wgsl::parse_str(&shader().unwrap()).unwrap();
    let mut bindings = module
        .global_variables
        .iter()
        .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect::<Vec<_>>();
    bindings.sort();
    assert_eq!(bindings, [(0, 5), (0, 6), (0, 7)]);
}

#[test]
#[ignore = "requires a native GPU"]
fn complementary_masks() {
    for (zoom, min, max) in [
        (1.22_f32, 0., 0.),
        (1.20, 0.0001, 0.006),
        (1.15, 0.04, 0.09),
        (1., 0.49, 0.51),
        (0.85, 0.91, 0.96),
        (0.80, 0.994, 0.9999),
        (0.78, 1., 1.),
    ] {
        let pixels = render(zoom, true, zoom.to_bits(), u32::from(zoom > 1.) * 7).unwrap();
        let mut voxels = 0;
        for p in pixels.as_chunks::<4>().0 {
            assert!(
                (145..=176).contains(&p[1]),
                "hole or double assignment at {zoom}: {p:?}"
            );
            voxels += usize::from(p[2] > 80);
        }
        let fraction = voxels as f32 / (SIZE * SIZE) as f32;
        assert!((min..=max).contains(&fraction), "{zoom} gave {fraction}");
    }
}

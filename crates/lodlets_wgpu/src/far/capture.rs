//! Compare orthographic views of far meshes with the original voxel fields offscreen.
use super::{Mesh, Renderer, View};
use anyhow::{Result, ensure};
use wgpu as w;
const COLOR: w::TextureFormat = w::TextureFormat::Rgba8Unorm;
const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
const N: u32 = 4;

pub struct Frame {
    pub rgb: Vec<u8>,
    pub coverage: Vec<u8>,
    /// Per pixel, the average depth sum relative to the midpoint between the clip planes
    /// and the average fraction covered.
    pub moment: Vec<[f32; 2]>,
}
fn display(x: f32) -> u8 {
    let y = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    };
    (y * 255.).round().clamp(0., 255.) as u8
}
pub struct Reference {
    group: w::BindGroup,
    pipeline: w::RenderPipeline,
    uniform: w::Buffer,
    count: u32,
}
impl Reference {
    pub fn new(
        d: &w::Device,
        ins: &w::Buffer,
        blocks: &w::Buffer,
        count: u32,
        sample_positions: bool,
    ) -> Self {
        let shader = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("individuals"),
            source: w::ShaderSource::Wgsl(
                include_str!(concat!(env!("OUT_DIR"), "/paint_reference.wgsl")).into(),
            ),
        });
        let pipeline = d.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("individuals"),
            layout: None,
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some("card"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some("direct"),
                targets: &[Some(COLOR.into())],
                compilation_options: w::PipelineCompilationOptions {
                    constants: &[("5", f64::from(u8::from(sample_positions)))],
                    ..Default::default()
                },
            }),
            primitive: Default::default(),
            depth_stencil: Some(w::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: w::MultisampleState {
                count: N,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });
        let uniform = d.create_buffer(&w::BufferDescriptor {
            label: None,
            size: 192,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = d.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: ins.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: blocks.as_entire_binding(),
                },
            ],
        });
        Self {
            group,
            pipeline,
            uniform,
            count,
        }
    }
    fn set(&self, q: &w::Queue, v: View) {
        let mut p = [0u32; 48];
        p[..16].copy_from_slice(&v.clip_from_world.to_cols_array().map(f32::to_bits));
        p[16..32].copy_from_slice(
            &v.clip_from_world
                .inverse()
                .to_cols_array()
                .map(f32::to_bits),
        );
        p[32..36].copy_from_slice(&v.viewport.to_array().map(f32::to_bits));
        p[39] = 1f32.to_bits();
        p[40..44].copy_from_slice(&v.toward_sun.extend(v.ambient).to_array().map(f32::to_bits));
        p[44] = v.phase;
        q.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&p));
    }
}
pub struct Capture<'a> {
    pub d: &'a w::Device,
    pub q: &'a w::Queue,
    pub renderer: &'a Renderer,
    pub reference: &'a Reference,
}

impl Capture<'_> {
    /// Average `frames` orthographic views. Pass an empty slice to draw the reference voxels.
    /// Set `span` to the distance between the near and far clip planes in world units.
    /// The dimensions, frame count and span must be positive. The width in pixels must
    /// be a multiple of 64. Invalid values return an error.
    #[allow(non_snake_case)]
    pub fn render(&self, meshes: &[Mesh], mut v: View, frames: usize, span: f32) -> Result<Frame> {
        let Self {
            d,
            q,
            renderer,
            reference,
        } = *self;
        let (W, H) = (v.viewport.z as u32, v.viewport.w as u32);
        ensure!(
            W % 64 == 0 && W > 0 && H > 0 && frames > 0 && span > 0.,
            "invalid capture"
        );
        let extent = w::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        };
        let texture = |format, sample_count, usage| {
            d.create_texture(&w::TextureDescriptor {
                label: None,
                size: extent,
                mip_level_count: 1,
                sample_count,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let out = texture(COLOR, 1, w::TextureUsages::COPY_SRC);
        let res = out.create_view(&Default::default());
        let ms = texture(COLOR, N, w::TextureUsages::empty()).create_view(&Default::default());
        let depth =
            texture(DEPTH, N, w::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let len = u64::from(W * H * 4);
        let raw = d.create_buffer(&w::BufferDescriptor {
            label: None,
            size: len,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let gather = d.create_shader_module(w::ShaderModuleDescriptor {
            label: None,
            source: w::ShaderSource::Wgsl(include_str!("../../shaders/read.wgsl").into()),
        });
        let inspect = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &gather,
            entry_point: Some("inspect"),
            compilation_options: Default::default(),
            cache: None,
        });
        let samples = d.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &inspect.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&depth),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: raw.as_entire_binding(),
                },
            ],
        });
        let buf = d.create_buffer(&w::BufferDescriptor {
            label: None,
            size: 256 + len * 2 * frames as u64,
            mapped_at_creation: false,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
        });
        for phase in 0..frames {
            v.phase = phase as u32;
            if meshes.is_empty() {
                reference.set(q, v);
            } else {
                renderer.set_view(q, v)?;
            }
            let mut e = d.create_command_encoder(&Default::default());
            {
                let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
                    color_attachments: &[Some(w::RenderPassColorAttachment {
                        view: &ms,
                        depth_slice: None,
                        resolve_target: Some(&res),
                        ops: w::Operations {
                            load: w::LoadOp::Clear(w::Color {
                                r: 0.79,
                                g: 0.832,
                                b: 0.843,
                                a: 0.,
                            }),
                            store: w::StoreOp::Discard,
                        },
                    })],
                    depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(w::Operations {
                            load: w::LoadOp::Clear(1.),
                            store: w::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                if meshes.is_empty() {
                    pass.set_pipeline(&reference.pipeline);
                    pass.set_bind_group(0, &reference.group, &[]);
                    pass.draw(0..6, 0..reference.count);
                } else {
                    for mesh in meshes {
                        mesh.draw(&mut pass);
                    }
                }
            }
            if phase == 0
                && let Some(mesh) = meshes.first()
            {
                e.copy_buffer_to_buffer(mesh.commands(), 0, &buf, 0, 64);
            }
            e.copy_texture_to_buffer(
                out.as_image_copy(),
                w::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: w::TexelCopyBufferLayout {
                        offset: 256 + len * phase as u64,
                        bytes_per_row: Some(4 * W),
                        rows_per_image: None,
                    },
                },
                extent,
            );
            {
                let mut check = e.begin_compute_pass(&Default::default());
                check.set_pipeline(&inspect);
                check.set_bind_group(0, &samples, &[]);
                check.dispatch_workgroups(W.div_ceil(8), H.div_ceil(8), 1);
            }
            e.copy_buffer_to_buffer(&raw, 0, &buf, 256 + len * (phase + frames) as u64, len);
            q.submit([e.finish()]);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..)
            .map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
        d.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        let data = buf.slice(..).get_mapped_range()?;
        let c: [u32; 16] = bytemuck::pod_read_unaligned(&data[..64]);
        if !meshes.is_empty() {
            ensure!(
                c[1] == 1 && c[5] > 0 && c[6] == 0,
                "the first mesh was not published: {c:?}"
            )
        }
        let mut rgb = Vec::with_capacity((W * H * 3) as usize);
        for index in 0..(W * H) as usize {
            for j in 0..3 {
                let mut count = 0u32;
                for frame in 0..frames {
                    count += data[256 + len as usize * frame + index * 4 + j] as u32;
                }
                rgb.push(display(count as f32 / (frames as f32 * 255.)));
            }
        }
        let mut coverage = vec![0u8; (W * H) as usize];
        for (index, v) in coverage.iter_mut().enumerate() {
            let count = (0..frames)
                .map(|f| data[256 + len as usize * f + index * 4 + 3] as u32)
                .sum::<u32>();
            *v = ((count + frames as u32 / 2) / frames as u32) as u8;
        }
        let mut moment = vec![[0f32; 2]; (W * H) as usize];
        for f in 0..frames {
            let at = 256 + len as usize * (frames + f);
            for (index, x) in data[at..at + len as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                for i in 0..2 {
                    let v = u16::from_le_bytes([x[i * 2], x[i * 2 + 1]]);
                    let val = half::f16::from_bits(v).to_f32();
                    moment[index][i] += val / frames as f32;
                }
            }
        }
        let disagreement = moment
            .iter()
            .zip(&coverage)
            .filter(|(x, a)| (x[1] - **a as f32 / 255.).abs() > 0.005)
            .count();
        ensure!(
            disagreement == 0,
            "inconsistent colour/depth sample counts: {disagreement}"
        );
        if span != 199.9 {
            for m in &mut moment {
                m[0] *= span / 199.9;
            }
        }
        Ok(Frame {
            rgb,
            coverage,
            moment,
        })
    }
}

//! Shaders and passes that choose and draw meshlets.
use super::{
    model::{Batch, DrawModel},
    plan::{Item, Lengths, Pair, Plan},
    voxels::{self, binding_limit},
};
use crate::render::VIEW;
use anyhow::{Result, ensure};
use bevy::{
    core_pipeline::{
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT},
        prepass::{MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT},
    },
    math::{Mat4, UVec4},
};
use bytemuck::{Pod, Zeroable};
use std::{
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, OnceLock},
};
use voxlets_bake::Readback;
use voxlets_model::Material;
use wgpu::{self as w, BufferUsages as U};

/// Bytes in each row of `counts` and `steps`.
const ROW: u64 = 32;
/// Bytes in each entry of the lists: placements in view, groups and meshlets.
pub(super) const ENTRIES: Lengths = [256, 8, 8];
/// Bytes to bind of Bevy's last view.
pub(super) const PREVIOUS: u64 = 192;

/// What a mesh needs from its pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kind {
    holes: bool,
    two_sided: bool,
    /// Whether some copies can share pixels with voxels.
    fades: bool,
}

impl Kind {
    pub fn new(material: &Material, fades: bool) -> Self {
        Self {
            holes: material.cutoff.is_some(),
            two_sided: material.double_sided,
            fades,
        }
    }
}

/// One stage of choosing meshlets.
pub(super) struct Stage {
    pipeline: w::ComputePipeline,
    frame: w::BindGroupLayout,
    pub mesh: w::BindGroupLayout,
}

pub(super) struct Pipelines {
    pub pick: [Stage; 3],
    plan: Stage,
    shader: w::ShaderModule,
    /// For a camera and for shadows, in the order of [`Kind`]'s fields.
    draw: [[OnceLock<w::RenderPipeline>; 8]; 2],
    frame: w::BindGroupLayout,
    pub mesh: w::BindGroupLayout,
    views: w::BindGroupLayout,
    /// Whether triangles can reach past the near plane of a shadow map.
    unclipped: bool,
    /// Stands in for textures that a material doesn't have.
    pub blank: w::TextureView,
    pub voxels: voxels::Pipelines,
}

pub(super) fn buffer_entry(
    binding: u32,
    visibility: w::ShaderStages,
    ty: w::BufferBindingType,
    offset: Option<u64>,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty,
            has_dynamic_offset: offset.is_some(),
            min_binding_size: offset.and_then(NonZeroU64::new),
        },
        count: None,
    }
}

pub(super) const READ: w::BufferBindingType = w::BufferBindingType::Storage { read_only: true };
pub(super) const WRITE: w::BufferBindingType = w::BufferBindingType::Storage { read_only: false };

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        let layout = |entries: &[w::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some("Voxlets meshlets"),
                entries,
            })
        };
        let shader = |source: &'static str| {
            device.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("Voxlets meshlets"),
                source: w::ShaderSource::Wgsl(source.into()),
            })
        };

        // Each stage gets only the buffers it uses, because devices limit their number.
        let pick = shader(voxlets_shaders::PICK);
        let stage = |entry, frame: &[(u32, w::BufferBindingType)], mesh: &[u32]| {
            const COMPUTE: w::ShaderStages = w::ShaderStages::COMPUTE;
            let uniform = w::BufferBindingType::Uniform;
            let batch = buffer_entry(0, COMPUTE, uniform, Some(size_of::<Batch>() as u64));
            let frame = frame
                .iter()
                .map(|&(k, ty)| buffer_entry(k, COMPUTE, ty, None));
            let frame = layout(&std::iter::once(batch).chain(frame).collect::<Vec<_>>());
            let mesh = mesh.iter().map(|&k| buffer_entry(k, COMPUTE, READ, None));
            let mesh = layout(&mesh.collect::<Vec<_>>());
            let together = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&frame), Some(&mesh)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&together),
                module: &pick,
                entry_point: Some(entry),
                compilation_options: pecania::geometry_pipeline_options(&[]),
                cache: None,
            });
            Stage {
                pipeline,
                frame,
                mesh,
            }
        };
        let stages = [
            stage(
                "places",
                &[(1, WRITE), (2, WRITE), (7, READ), (8, READ), (9, READ)],
                &[2],
            ),
            stage(
                "groups_in_view",
                &[(1, WRITE), (2, WRITE), (3, WRITE)],
                &[3, 4],
            ),
            stage(
                "meshlets_in_view",
                &[(1, WRITE), (2, WRITE), (3, WRITE), (4, WRITE)],
                &[3, 5, 6],
            ),
        ];

        let vertex = |k| buffer_entry(k, w::ShaderStages::VERTEX, READ, None);
        let texture = |binding| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::FRAGMENT,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Float { filterable: true },
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = w::BindGroupLayoutEntry {
            binding: 7,
            visibility: w::ShaderStages::FRAGMENT,
            ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform = |k, size| {
            let both = w::ShaderStages::VERTEX_FRAGMENT;
            buffer_entry(k, both, w::BufferBindingType::Uniform, Some(size))
        };
        let blank = device.create_texture(&w::TextureDescriptor {
            label: Some("Voxlets meshlets"),
            size: w::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8Unorm,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            pick: stages,
            plan: stage("plan", &[(1, WRITE), (5, READ), (6, WRITE)], &[]),
            shader: shader(voxlets_shaders::MESHLETS),
            draw: Default::default(),
            frame: layout(&[
                uniform(0, size_of::<Batch>() as u64),
                vertex(1),
                vertex(2),
                vertex(3),
            ]),
            mesh: layout(&[
                vertex(0),
                vertex(1),
                vertex(2),
                vertex(3),
                vertex(4),
                texture(5),
                texture(6),
                sampler,
            ]),
            views: layout(&[uniform(0, VIEW), uniform(1, PREVIOUS)]),
            unclipped: device.features().contains(w::Features::DEPTH_CLIP_CONTROL),
            blank: blank.create_view(&Default::default()),
            voxels: voxels::Pipelines::new(device),
        }
    }

    /// Compiles everything that a model's meshes need, so that drawing doesn't have to.
    pub fn warm(&self, device: &w::Device, model: &DrawModel) {
        for mesh in &model.meshes {
            for shadow in [false, true] {
                for fades in [false, mesh.kind.fades] {
                    self.draw(device, shadow, Kind { fades, ..mesh.kind });
                }
            }
        }
    }

    /// Returns the pipeline that draws a kind of mesh, compiling it the first time.
    fn draw(&self, device: &w::Device, shadow: bool, kind: Kind) -> &w::RenderPipeline {
        let bits = [kind.two_sided, kind.holes, kind.fades].map(usize::from);
        let slot = bits[0] + 2 * bits[1] + 4 * bits[2];
        self.draw[usize::from(shadow)][slot].get_or_init(|| {
            let camera = [Some(&self.frame), Some(&self.mesh), Some(&self.views)];
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("Voxlets meshlets"),
                bind_group_layouts: if shadow { &camera[..2] } else { &camera },
                immediate_size: 0,
            });
            let formats = [
                DEFERRED_PREPASS_FORMAT,
                DEFERRED_LIGHTING_PASS_ID_FORMAT,
                NORMAL_PREPASS_FORMAT,
                MOTION_VECTOR_PREPASS_FORMAT,
            ];
            let targets = formats.map(|format| Some(w::ColorTargetState::from(format)));
            let clamped = shadow && !self.unclipped;
            let fragment = match (shadow, clamped, kind.holes || kind.fades) {
                (false, _, true) => Some("camera_holes"),
                (false, _, false) => Some("camera"),
                (true, true, _) => Some("shadow_depth"),
                (true, false, true) => Some("shadow_holes"),
                (true, false, false) => None,
            };
            let constants = [("1", f64::from(u8::from(kind.fades)))];
            let vertex = match (shadow, clamped) {
                (false, _) => "camera_corner",
                (true, false) => "shadow_corner",
                (true, true) => "shadow_corner_clamped",
            };
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("Voxlets meshlets"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &self.shader,
                    entry_point: Some(vertex),
                    // The same arithmetic as when choosing, so that the tests stay right.
                    compilation_options: pecania::geometry_pipeline_options(&[]),
                    buffers: &[],
                },
                fragment: fragment.map(|entry| w::FragmentState {
                    module: &self.shader,
                    entry_point: Some(entry),
                    compilation_options: w::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: if shadow { &[] } else { &targets },
                }),
                primitive: w::PrimitiveState {
                    cull_mode: (!kind.two_sided).then_some(w::Face::Back),
                    unclipped_depth: shadow && self.unclipped,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: CORE_3D_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Returns the largest buffer that a shader can use, or an error if `bytes` is more.
pub(super) fn check(device: &w::Device, bytes: u64) -> Result<u64> {
    let most = binding_limit(device);
    ensure!(
        bytes <= most,
        "a list of what to draw needs {bytes} bytes, but this device allows {most}"
    );
    Ok(most)
}

/// A buffer that is replaced by a larger one when it's too small.
#[derive(Default)]
pub(super) struct Growing(Option<w::Buffer>);

impl Growing {
    /// Bytes on the GPU.
    pub fn size(&self) -> u64 {
        self.0.as_ref().map_or(0, w::Buffer::size)
    }

    /// Returns an error if the device can't use a buffer this large.
    pub fn fit(&mut self, device: &w::Device, bytes: u64, usage: U) -> Result<w::Buffer> {
        if let Some(buffer) = self.0.as_ref().filter(|b| b.size() >= bytes) {
            return Ok(buffer.clone());
        }
        // Grow in large steps, but not past what a shader can use.
        let most = check(device, bytes)?;
        let size = bytes.max(256).next_power_of_two();
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets meshlet lists"),
            size: if size > most { bytes } else { size },
            usage: usage | U::STORAGE,
            mapped_at_creation: false,
        });
        Ok(self.0.insert(buffer).clone())
    }
}

/// The lists that choosing fills. Views and rounds take turns using them.
#[derive(Default)]
pub(super) struct Lists([Growing; 3]);

impl Lists {
    /// Bytes on the GPU.
    pub fn bytes(&self) -> u64 {
        self.0.iter().map(Growing::size).sum()
    }
}

/// Where an object is now and where it was in the last frame. Matches `drawing.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Pose {
    pub world: Mat4,
    pub previous: Mat4,
}

/// One camera's buffers, kept from frame to frame.
#[derive(Default)]
pub(super) struct Uploads {
    batches: Growing,
    pairs: Growing,
    items: Growing,
    poses: Growing,
    counts: Growing,
    steps: Growing,
    pub voxels: voxels::Uploads,
    pub shadows: super::shadow::Shadows,
    /// Whether the camera drew models since the last check.
    pub drawn: bool,
}

/// One draw call.
struct Draw {
    model: Arc<DrawModel>,
    mesh: usize,
    view: usize,
    fades: bool,
    /// Rows of `items` to test.
    items: u32,
}

/// Everything to draw for one camera and its shadows.
pub(super) struct Frame {
    draws: Vec<Draw>,
    rounds: Vec<Range<usize>>,
    counts: w::Buffer,
    steps: w::Buffer,
    /// Bindings for the three stages, for `plan` and for drawing.
    pick: [w::BindGroup; 3],
    plan: w::BindGroup,
    draw: w::BindGroup,
    empty: w::BindGroup,
}

impl Frame {
    /// Uploads a plan. Returns `None` if there is nothing to draw, and an error if there is
    /// more than the device can hold. `models` are the ones that the plan's numbers refer
    /// to. `shares` holds the voxels' share of every part. `sharpness` is added to the
    /// texture levels that the camera chooses, and `phase` is its pattern of samples.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        (uploads, lists): (&mut Uploads, &mut Lists),
        plan: &Plan,
        models: &[Arc<DrawModel>],
        poses: &[Pose],
        (shares, sharpness, phase): (&w::Buffer, f32, u32),
    ) -> Result<Option<Self>> {
        if plan.batches.is_empty() {
            return Ok(None);
        }
        let size = size_of::<Batch>() * plan.batches.len();
        check(device, size as u64)?;
        let mut rows = Vec::with_capacity(plan.batches.len());
        for round in &plan.rounds {
            for i in round.clone() {
                let own = &plan.batches[i];
                let [first_placed, first_found, first_visible] = own.first.map(|n| n as u32);
                let [most_placed, most_found, most_visible] = own.most.map(|n| n as u32);
                rows.push(Batch {
                    first_item: own.items.start,
                    first_placed,
                    most_placed,
                    tests: own.tests,
                    first_found,
                    most_found,
                    first_visible,
                    most_visible,
                    row: i as u32,
                    together: round.len() as u32,
                    sharpness,
                    phase,
                    ..models[own.model].meshes[own.mesh].batch
                });
            }
        }
        let count = rows.len() as u64;

        let upload = |buffer: &mut Growing, bytes: &[u8], usage| -> Result<_> {
            let buffer = buffer.fit(device, bytes.len() as u64, usage | U::COPY_DST)?;
            queue.write_buffer(&buffer, 0, bytes);
            Ok(buffer)
        };
        let batches = bytemuck::cast_slice(&rows);
        let batches = upload(&mut uploads.batches, batches, U::UNIFORM)?;
        let pairs: &[Pair] = &plan.pairs;
        let pairs = upload(&mut uploads.pairs, bytemuck::cast_slice(pairs), U::empty())?;
        let items: &[Item] = &plan.items;
        let items = upload(&mut uploads.items, bytemuck::cast_slice(items), U::empty())?;
        let poses = upload(&mut uploads.poses, bytemuck::cast_slice(poses), U::empty())?;
        let usage = U::INDIRECT | U::COPY_DST | U::COPY_SRC;
        let counts = uploads.counts.fit(device, ROW * count, usage)?;
        let steps = uploads.steps.fit(device, ROW * count, U::INDIRECT)?;
        let mut list = |k: usize| {
            let bytes = plan.lengths[k].max(1) * ENTRIES[k];
            lists.0[k].fit(device, bytes, U::empty())
        };
        let (placed, found, visible) = (list(0)?, list(1)?, list(2)?);

        let bind = |layout: &w::BindGroupLayout, buffers: &[(u32, &w::Buffer)]| {
            let batch = w::BindGroupEntry {
                binding: 0,
                resource: range(&batches, size_of::<Batch>() as u64),
            };
            let entries: Vec<_> = std::iter::once(batch)
                .chain(buffers.iter().map(whole))
                .collect();
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets meshlets"),
                layout,
                entries: &entries,
            })
        };
        let own = [(1, &counts), (2, &placed), (3, &found), (4, &visible)];
        let [first, second, third] = &pipelines.pick;
        Ok(Some(Self {
            pick: [
                bind(
                    &first.frame,
                    &[own[0], own[1], (7, &pairs), (8, &items), (9, shares)],
                ),
                bind(&second.frame, &own[..3]),
                bind(&third.frame, &own),
            ],
            plan: bind(&pipelines.plan.frame, &[own[0], (5, &batches), (6, &steps)]),
            draw: bind(
                &pipelines.frame,
                &[(1, &placed), (2, &visible), (3, &poses)],
            ),
            empty: device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &pipelines.plan.mesh,
                entries: &[],
            }),
            draws: plan
                .batches
                .iter()
                .map(|b| Draw {
                    model: models[b.model].clone(),
                    mesh: b.mesh,
                    view: b.view,
                    fades: b.fades,
                    items: b.items.len() as u32,
                })
                .collect(),
            rounds: plan.rounds.clone(),
            counts,
            steps,
        }))
    }

    /// Records everything. `target` starts a render pass for a view. A view gets one in every
    /// round that draws to it. `views` binds the camera's own view.
    pub fn record(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        encoder: &mut w::CommandEncoder,
        views: (&w::BindGroup, [u32; 2]),
        target: impl for<'e> Fn(&'e mut w::CommandEncoder, usize) -> w::RenderPass<'e>,
    ) {
        encoder.clear_buffer(&self.counts, 0, None);
        for round in &self.rounds {
            self.choose(pipelines, encoder, round.clone());
            let mut start = round.start;
            for own in self.draws[round.clone()].chunk_by(|a, b| a.view == b.view) {
                let first = start;
                start += own.len();
                let view = own[0].view;
                let mut pass = target(encoder, view);
                let shadow = view > 0;
                if !shadow {
                    pass.set_bind_group(2, views.0, &views.1);
                }
                for (i, draw) in (first..).zip(own) {
                    let mesh = &draw.model.meshes[draw.mesh];
                    let fades = draw.fades;
                    let kind = Kind { fades, ..mesh.kind };
                    pass.set_pipeline(pipelines.draw(device, shadow, kind));
                    pass.set_bind_group(0, &self.draw, &[offset(i)]);
                    pass.set_bind_group(1, &mesh.draw, &[]);
                    pass.draw_indirect(&self.counts, ROW * i as u64);
                }
            }
        }
    }

    /// Records choosing the meshlets for one round.
    fn choose(&self, pipelines: &Pipelines, encoder: &mut w::CommandEncoder, round: Range<usize>) {
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets choose meshlets"),
            timestamp_writes: None,
        });
        for (k, stage) in pipelines.pick.iter().enumerate() {
            pass.set_pipeline(&stage.pipeline);
            for i in round.clone() {
                let draw = &self.draws[i];
                pass.set_bind_group(0, &self.pick[k], &[offset(i)]);
                pass.set_bind_group(1, &draw.model.meshes[draw.mesh].pick[k], &[]);
                match k {
                    0 => pass.dispatch_workgroups(draw.items, 1, 1),
                    _ => pass.dispatch_workgroups_indirect(
                        &self.steps,
                        ROW * i as u64 + 16 * (k as u64 - 1),
                    ),
                }
            }
            pass.set_pipeline(&pipelines.plan.pipeline);
            pass.set_bind_group(0, &self.plan, &[offset(round.start)]);
            pass.set_bind_group(1, &self.empty, &[]);
            pass.dispatch_workgroups(round.len() as u32, 1, 1);
        }
    }
}

/// Starts a render pass that draws to part of an image.
pub(super) fn begin<'e>(
    encoder: &'e mut w::CommandEncoder,
    pass: &w::RenderPassDescriptor,
    viewport: UVec4,
) -> w::RenderPass<'e> {
    let mut pass = encoder.begin_render_pass(pass);
    let [x, y, width, height] = viewport.to_array().map(|v| v as f32);
    pass.set_viewport(x, y, width, height, 0., 1.);
    pass
}

fn offset(batch: usize) -> u32 {
    (batch * size_of::<Batch>()) as u32
}

/// Binds a whole buffer to a number.
pub(super) fn whole<'a>(&(binding, buffer): &(u32, &'a w::Buffer)) -> w::BindGroupEntry<'a> {
    w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Binds the first `size` bytes of a buffer, for use with a dynamic offset.
pub(super) fn range(buffer: &w::Buffer, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer,
        offset: 0,
        size: NonZeroU64::new(size),
    })
}

/// Binds Bevy's uniforms for the camera's current and last view.
pub(super) fn bind_views(
    device: &w::Device,
    pipelines: &Pipelines,
    view: &w::Buffer,
    previous: &w::Buffer,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("Voxlets meshlets"),
        layout: &pipelines.views,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: range(view, VIEW),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: range(previous, PREVIOUS),
            },
        ],
    })
}

/// What a frame drew, on its way back to the CPU.
pub(super) struct Report {
    read: Readback,
    /// Whether each batch of meshlets is for a shadow.
    meshlets: Vec<bool>,
    /// The row of each draw call for voxels, and whether it is for a shadow.
    voxels: Vec<(usize, bool)>,
}

/// Totals over a frame, for the camera and for shadows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Totals {
    pub meshlets: [u64; 2],
    pub voxels: [u64; 2],
    /// Things that didn't fit in the lists.
    pub missed: u64,
}

impl Report {
    /// Records copying the results back to the CPU. Returns `None` if the device can't make a
    /// buffer that holds them all.
    pub fn record(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        meshlets: Option<&Frame>,
        voxels: &voxels::Frame,
    ) -> Option<Self> {
        let draws = meshlets.map_or(&[][..], |f| &f.draws);
        let first = ROW * draws.len() as u64;
        let (counts, rest) = voxels.counts();
        // A buffer can't be empty.
        let bytes = (first + rest).max(4);
        if bytes > device.limits().max_buffer_size {
            return None;
        }
        let read = Readback::record_with(device, encoder, bytes, |encoder, staging| {
            if let Some(meshlets) = meshlets {
                encoder.copy_buffer_to_buffer(&meshlets.counts, 0, staging, 0, first);
            }
            if rest > 0 {
                encoder.copy_buffer_to_buffer(counts, 0, staging, first, rest);
            }
        });
        Some(Self {
            read,
            meshlets: draws.iter().map(|d| d.view > 0).collect(),
            voxels: voxels.rows(),
        })
    }

    /// Returns `None` until the numbers arrive.
    pub fn take(&mut self) -> anyhow::Result<Option<Totals>> {
        let Some(words) = self.read.take::<u32>()? else {
            return Ok(None);
        };
        let (rows, rest) = words.split_at(ROW as usize / 4 * self.meshlets.len());
        let mut totals = Totals::default();
        for (row, &shadow) in rows.as_chunks::<8>().0.iter().zip(&self.meshlets) {
            let [_, instances, .., missed] = *row;
            totals.meshlets[usize::from(shadow)] += u64::from(instances);
            totals.missed += u64::from(missed);
        }
        for &(row, shadow) in &self.voxels {
            totals.voxels[usize::from(shadow)] += u64::from(rest[4 * row + 1]);
        }
        Ok(Some(totals))
    }
}

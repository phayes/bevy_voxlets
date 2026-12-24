//! Select and draw meshlets for a camera and its shadow maps, then recheck hidden meshlets.
use super::{
    hidden,
    materials::{MESH_FLAGS, Pass},
    model::{Batch, DrawModel, MATERIAL, NEW_DEPTH, PAINTED, SKIP_HIDDEN, TWO_SIDED},
    plan::{Item, Lengths, Pair, Plan},
    voxels::{self, binding_limit},
};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, UVec4};
use std::{
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, OnceLock},
};
use voxlets_bake::Readback;
use wgpu::{self as w, BufferUsages as U};

/// Bytes per batch in `counts`, including both indirect draw commands.
const COUNTS: u64 = 64;
/// Byte offset within a row for drawing meshlets that passed the second visibility check.
const LATE: u64 = 32;
/// Bytes per batch in `steps`. Each dispatch occupies `STEP` bytes.
const STEPS: u64 = 48;
const STEP: u64 = 16;
/// Bytes per entry for visible placements, groups and meshlets, in that order.
pub(super) const ENTRIES: Lengths = [336, 8, 8];
/// Bytes per row in Bevy's table of drawn objects.
const TABLE_ROW: u64 = 176;
/// Bytes to bind of a view's data for this frame and the last. Shaders read `View` and
/// `Previous` in `bevy.wesl` from them.
pub(super) const VIEW: u64 = 512;
pub(super) const PREVIOUS: u64 = 192;

/// Formats of the images that a camera draws to. Shadow maps use the same depth format.
#[derive(Clone, Copy, Debug)]
pub(super) struct Formats {
    /// Normals, motion vectors, surface properties and lighting pass.
    pub colors: [w::TextureFormat; 4],
    pub depth: w::TextureFormat,
}

impl Formats {
    pub fn targets(&self) -> [Option<w::ColorTargetState>; 4] {
        self.colors.map(|format| Some(format.into()))
    }
}

/// Mesh properties that select a drawing pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kind {
    holes: bool,
    two_sided: bool,
    /// Whether placements can fade out or switch to voxels.
    fades: bool,
    /// Far meshes represent a group of models. Never draw them into shadow maps.
    far: bool,
}

impl Kind {
    pub fn new(material: &voxlets_model::Material, fades: bool) -> Self {
        Self {
            holes: material.cutoff.is_some(),
            two_sided: material.double_sided,
            fades,
            far: false,
        }
    }

    pub fn fades(&self) -> bool {
        self.fades
    }

    /// Selects the far mesh pipeline with coverage and fading enabled.
    pub fn far() -> Self {
        Self {
            holes: true,
            two_sided: false,
            fades: true,
            far: true,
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
    pub formats: Formats,
    /// Test placements, groups and meshlets in order, then recheck hidden meshlets.
    pub pick: [Stage; 4],
    plan: Stage,
    shader: w::ShaderModule,
    far: w::ShaderModule,
    /// Camera and shadow pipelines, indexed by two-sided, holes, fades and far bits.
    draw: [[OnceLock<w::RenderPipeline>; 16]; 2],
    frame: w::BindGroupLayout,
    pub mesh: w::BindGroupLayout,
    views: w::BindGroupLayout,
    /// Mesh and frame bindings for drawing with Bevy's materials, and their entries. Keep them
    /// small: with Bevy's own, a vertex shader may read only eight storage buffers.
    pub shape: w::BindGroupLayout,
    table: w::BindGroupLayout,
    pub shape_entries: [w::BindGroupLayoutEntry; 4],
    pub table_entries: [w::BindGroupLayoutEntry; 4],
    /// Whether the device can draw shadow casters beyond the near plane without clipping.
    pub unclipped: bool,
    /// Placeholder for missing colour or normal maps.
    pub blank: w::TextureView,
    pub voxels: voxels::Pipelines,
    pub hidden: hidden::Pipelines,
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
    pub fn new(device: &w::Device, formats: Formats) -> Self {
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

        // Bind only the buffers each stage uses to stay within device limits.
        let pick = shader(voxlets_shaders::PICK);
        const COMPUTE: w::ShaderStages = w::ShaderStages::COMPUTE;
        let stage = |entry, frame: &[(u32, w::BufferBindingType)], pyramid, mesh: &[u32]| {
            let uniform = w::BufferBindingType::Uniform;
            let batch = buffer_entry(0, COMPUTE, uniform, Some(size_of::<Batch>() as u64));
            let frame = frame
                .iter()
                .map(|&(k, ty)| buffer_entry(k, COMPUTE, ty, None));
            let mut frame: Vec<_> = std::iter::once(batch).chain(frame).collect();
            if pyramid {
                frame.push(w::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: COMPUTE,
                    ty: w::BindingType::Texture {
                        sample_type: hidden::SAMPLES,
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
            }
            let frame = layout(&frame);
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
                &[
                    (1, WRITE),
                    (2, WRITE),
                    (7, READ),
                    (8, READ),
                    (9, READ),
                    (12, READ),
                    (13, WRITE),
                ],
                false,
                &[2],
            ),
            stage(
                "groups_in_view",
                &[(1, WRITE), (2, WRITE), (3, WRITE)],
                false,
                &[3, 4],
            ),
            stage(
                "meshlets_in_view",
                &[(1, WRITE), (2, WRITE), (3, WRITE), (4, WRITE), (10, WRITE)],
                true,
                &[3, 5, 6],
            ),
            stage(
                "hidden_in_view",
                &[(1, WRITE), (2, WRITE), (4, WRITE), (10, WRITE)],
                true,
                &[6],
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
        let shape_entries = [1, 2, 3, 4].map(vertex);
        let table_entries = [
            buffer_entry(0, w::ShaderStages::VERTEX_FRAGMENT, READ, None),
            uniform(1, size_of::<Batch>() as u64),
            vertex(2),
            vertex(3),
        ];
        Self {
            formats,
            pick: stages,
            plan: stage("plan", &[(1, WRITE), (5, READ), (6, WRITE)], false, &[]),
            shader: shader(voxlets_shaders::MESHLETS),
            far: shader(voxlets_shaders::FAR),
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
            shape: layout(&shape_entries),
            shape_entries,
            table: layout(&table_entries),
            table_entries,
            views: layout(&[uniform(0, VIEW), uniform(1, PREVIOUS)]),
            unclipped: device.features().contains(w::Features::DEPTH_CLIP_CONTROL),
            blank: blank.create_view(&Default::default()),
            voxels: voxels::Pipelines::new(device, &formats),
            hidden: hidden::Pipelines::new(device),
        }
    }

    /// Compiles the camera pipeline for far meshes before their first draw.
    pub fn warm_far(&self, device: &w::Device) {
        self.draw(device, false, Kind::far());
    }

    /// Compiles each pipeline on first use. Far meshes require `shadow` to be false.
    fn draw(&self, device: &w::Device, shadow: bool, kind: Kind) -> &w::RenderPipeline {
        let bits = [kind.two_sided, kind.holes, kind.fades, kind.far].map(usize::from);
        let slot = bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3];
        self.draw[usize::from(shadow)][slot].get_or_init(|| {
            let camera = [Some(&self.frame), Some(&self.mesh), Some(&self.views)];
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("Voxlets meshlets"),
                bind_group_layouts: if shadow { &camera[..2] } else { &camera },
                immediate_size: 0,
            });
            let targets = self.formats.targets();
            let clamped = shadow && !self.unclipped;
            debug_assert!(!(shadow && kind.far), "far meshes have no shadows");
            let shader = if kind.far { &self.far } else { &self.shader };
            let fragment = match (shadow, clamped, kind.holes || kind.fades) {
                _ if kind.far => Some("far"),
                (false, _, true) => Some("camera_holes"),
                (false, _, false) => Some("camera"),
                (true, true, _) => Some("shadow_depth"),
                (true, false, true) => Some("shadow_holes"),
                (true, false, false) => None,
            };
            let constants = [("1", f64::from(u8::from(kind.fades)))];
            let vertex = match (shadow, clamped) {
                _ if kind.far => "far_corner",
                (false, _) => "camera_corner",
                (true, false) => "shadow_corner",
                (true, true) => "shadow_corner_clamped",
            };
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("Voxlets meshlets"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: shader,
                    entry_point: Some(vertex),
                    // Match selection arithmetic so positions agree with visibility tests.
                    compilation_options: pecania::geometry_pipeline_options(&[]),
                    buffers: &[],
                },
                fragment: fragment.map(|entry| w::FragmentState {
                    module: shader,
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
                    format: self.formats.depth,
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
    /// Allocated bytes, or zero before the first allocation.
    pub fn size(&self) -> u64 {
        self.0.as_ref().map_or(0, w::Buffer::size)
    }

    /// Reuses or replaces the buffer to fit at least `bytes`. Keep `usage` the same
    /// across calls. Returns an error if the requested size exceeds the binding limit.
    pub fn fit(&mut self, device: &w::Device, bytes: u64, usage: U) -> Result<w::Buffer> {
        if let Some(buffer) = self.0.as_ref().filter(|b| b.size() >= bytes) {
            return Ok(buffer.clone());
        }
        // Round up to a power of two only if the whole buffer can still be bound.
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
pub(super) struct Lists {
    own: [Growing; 3],
    /// Candidates for a second visibility check. Batch offsets match the visible list.
    hidden: Growing,
    /// Bevy's table of drawn objects, with one row per visible placement.
    table: Growing,
}

impl Lists {
    /// Total allocated bytes across all lists.
    pub fn bytes(&self) -> u64 {
        let own = self.own.iter().map(Growing::size).sum::<u64>();
        own + self.hidden.size() + self.table.size()
    }
}

/// A mesh's Bevy material, ready to draw.
pub(super) struct Material {
    /// The material's slot in its bind group.
    pub slot: u32,
    pub group: w::BindGroup,
    pub camera: Pass,
    /// `None` if the material casts no shadows.
    pub shadow: Option<Pass>,
}

impl Material {
    /// How to draw one view, where view 0 is the camera. `None` if it isn't drawn there.
    pub fn pass(&self, view: usize) -> Option<&Pass> {
        match view {
            0 => Some(&self.camera),
            _ => self.shadow.as_ref(),
        }
    }
}

/// Bindings that change with the view.
#[derive(Clone, Copy)]
pub(super) struct Views<'a> {
    /// From [`bind_views`], with offsets for the camera's current and last view.
    pub own: &'a w::BindGroup,
    pub offsets: [u32; 2],
    /// Bevy's prepass bindings for the camera and for shadow maps.
    pub bevy: [&'a w::BindGroup; 2],
    /// Offset of every shadow view.
    pub lights: &'a [u32],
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
    pub last: hidden::Last,
    /// Set when this camera has drawn models since the previous check.
    pub drawn: bool,
}

/// One batch of a mesh for one view.
struct Draw {
    model: Arc<DrawModel>,
    mesh: usize,
    view: usize,
    fades: bool,
    /// Number of item rows to test, one workgroup per row.
    items: u32,
    shading: Shading,
}

/// What draws the pixels of a batch.
enum Shading {
    /// The built-in shader for far meshes and debug colours.
    Matte,
    /// Pipeline and bindings of a Bevy material.
    Material(w::RenderPipeline, w::BindGroup),
    /// The material casts no shadows, so there's nothing to draw.
    Nothing,
}

/// Everything to draw for one camera and its shadows.
pub(super) struct Frame {
    draws: Vec<Draw>,
    rounds: Vec<Range<usize>>,
    counts: w::Buffer,
    steps: w::Buffer,
    /// Frame bindings in the same order as [`Pipelines::pick`].
    pick: [w::BindGroup; 4],
    plan: w::BindGroup,
    bindings: w::BindGroup,
    /// The same for drawing with Bevy's materials.
    table: w::BindGroup,
    empty: w::BindGroup,
    /// Whether the camera defers potentially hidden meshlets for a second check.
    skip: bool,
}

impl Frame {
    /// Uploads a plan. Keep `models` and `poses` in the order the plan indexes them.
    /// Supply each part's voxel share in `shares`. The camera adds `sharpness` to the
    /// texture mip level and uses `phase` to vary the sample pattern. Set `paint` to
    /// distinguish meshlets and far meshes by colour.
    ///
    /// `materials` holds one entry per model with a [`Material`] for each of its meshes.
    /// Models with an empty entry use the built-in matte shader.
    ///
    /// Returns `None` for an empty plan or an error if its buffers exceed device limits.
    /// A depth pyramid in [`Uploads::last`] enables a second visibility check.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        (uploads, lists): (&mut Uploads, &mut Lists),
        plan: &Plan,
        (models, materials): (&[Arc<DrawModel>], &[Vec<Material>]),
        poses: &[Pose],
        (shares, sharpness, phase, paint): (&w::Buffer, f32, u32, bool),
    ) -> Result<Option<Self>> {
        if plan.batches.is_empty() {
            return Ok(None);
        }
        let skip = uploads.last.pyramid.is_some();
        let paint = if paint { PAINTED } else { 0 };
        let size = size_of::<Batch>() * plan.batches.len();
        check(device, size as u64)?;
        let mut rows = Vec::with_capacity(plan.batches.len());
        // After the first camera round, later rounds can use this frame's depth.
        let mut hides = SKIP_HIDDEN;
        for round in &plan.rounds {
            for i in round.clone() {
                let own = &plan.batches[i];
                let [first_placed, first_found, first_visible] = own.first.map(|n| n as u32);
                let [most_placed, most_found, most_visible] = own.most.map(|n| n as u32);
                let batch = models[own.model].meshes[own.mesh].batch;
                let skip = skip && own.view == 0;
                let view = &plan.views[&own.view];
                let material = materials[own.model].get(own.mesh);
                let mut flags = batch.flags | if skip { hides } else { 0 } | paint;
                if let Some(material) = material {
                    // The app's material decides whether back faces show.
                    let two_sided = material.pass(own.view).is_some_and(|p| p.two_sided);
                    flags = flags & !TWO_SIDED | if two_sided { TWO_SIDED } else { 0 };
                    flags |= MATERIAL;
                }
                rows.push(Batch {
                    flags,
                    material: material.map_or(0, |m| m.slot),
                    mesh_flags: MESH_FLAGS,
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
                    clip_from_view: view.clip_from_view,
                    image: view.image,
                    near: view.near,
                    shadow: view.shadow.into(),
                    ..batch
                });
            }
            if plan.batches[round.clone()].iter().any(|b| b.view == 0) {
                hides |= NEW_DEPTH;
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
        let counts = uploads.counts.fit(device, COUNTS * count, usage)?;
        let steps = uploads.steps.fit(device, STEPS * count, U::INDIRECT)?;
        let mut list = |k: usize| {
            let bytes = plan.lengths[k].max(1) * ENTRIES[k];
            lists.own[k].fit(device, bytes, U::empty())
        };
        let (placed, found, visible) = (list(0)?, list(1)?, list(2)?);
        let own = plan.batches.iter().filter(|b| skip && b.view == 0);
        let longest = own.map(|b| b.first[2] + b.most[2]).max().unwrap_or(1);
        let bytes = longest.max(1) * ENTRIES[2];
        let hidden = lists.hidden.fit(device, bytes, U::empty())?;
        let own = plan.batches.iter();
        let own = own.filter(|b| !materials[b.model].is_empty());
        let longest = own.map(|b| b.first[0] + b.most[0]).max().unwrap_or(1);
        let table = lists
            .table
            .fit(device, longest.max(1) * TABLE_ROW, U::empty())?;

        let bind_with = |layout: &w::BindGroupLayout, buffers: &[(u32, &w::Buffer)], pyramid| {
            let batch = w::BindGroupEntry {
                binding: 0,
                resource: range(&batches, size_of::<Batch>() as u64),
            };
            let pyramid = Option::map(pyramid, |view| w::BindGroupEntry {
                binding: 11,
                resource: w::BindingResource::TextureView(view),
            });
            let entries: Vec<_> = std::iter::once(batch)
                .chain(buffers.iter().map(whole))
                .chain(pyramid)
                .collect();
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets meshlets"),
                layout,
                entries: &entries,
            })
        };
        let bind = |layout, buffers: &[_]| bind_with(layout, buffers, None);
        let pyramid = uploads.last.pyramid.as_ref();
        let pyramid = Some(pyramid.map_or(&pipelines.blank, |p| &p.all));
        let own = [(1, &counts), (2, &placed), (3, &found), (4, &visible)];
        let hidden = (10, &hidden);
        let [first, second, third, fourth] = &pipelines.pick;
        Ok(Some(Self {
            pick: [
                bind(
                    &first.frame,
                    &[
                        own[0],
                        own[1],
                        (7, &pairs),
                        (8, &items),
                        (9, shares),
                        (12, &poses),
                        (13, &table),
                    ],
                ),
                bind(&second.frame, &own[..3]),
                bind_with(
                    &third.frame,
                    &[own[0], own[1], own[2], own[3], hidden],
                    pyramid,
                ),
                bind_with(&fourth.frame, &[own[0], own[1], own[3], hidden], pyramid),
            ],
            plan: bind(&pipelines.plan.frame, &[own[0], (5, &batches), (6, &steps)]),
            bindings: bind(
                &pipelines.frame,
                &[(1, &placed), (2, &visible), (3, &poses)],
            ),
            table: device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets material meshlets"),
                layout: &pipelines.table,
                entries: &[
                    whole(&(0, &table)),
                    w::BindGroupEntry {
                        binding: 1,
                        resource: range(&batches, size_of::<Batch>() as u64),
                    },
                    whole(&(2, &placed)),
                    whole(&(3, &visible)),
                ],
            }),
            empty: device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &pipelines.plan.mesh,
                entries: &[],
            }),
            draws: plan
                .batches
                .iter()
                .map(|b| {
                    let material = materials[b.model].get(b.mesh);
                    let shading = match material.map(|m| (m, m.pass(b.view))) {
                        None => Shading::Matte,
                        Some((_, None)) => Shading::Nothing,
                        Some((material, Some(pass))) => {
                            let pipeline = &pass.pipelines[usize::from(b.fades)];
                            Shading::Material(pipeline.clone(), material.group.clone())
                        }
                    };
                    // Test no placements for batches that draw nothing.
                    let items = match shading {
                        Shading::Nothing => 0,
                        _ => b.items.len() as u32,
                    };
                    Draw {
                        model: models[b.model].clone(),
                        mesh: b.mesh,
                        view: b.view,
                        fades: b.fades,
                        items,
                        shading,
                    }
                })
                .collect(),
            rounds: plan.rounds.clone(),
            skip: skip && plan.batches.iter().any(|b| b.view == 0),
            counts,
            steps,
        }))
    }

    /// Records camera and shadow draws. If [`Self::skips`] is true, draw the remaining
    /// objects that can hide meshlets, update depth, then call [`Self::record_hidden`].
    ///
    /// Let `target` open a render pass for the
    /// requested view, possibly several times. Use `see` to refresh [`Uploads::last`]
    /// with the depth drawn so far.
    pub fn record(
        &self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        views: Views,
        target: impl for<'e> Fn(&'e mut w::CommandEncoder, usize) -> w::RenderPass<'e>,
        see: impl Fn(&mut w::CommandEncoder),
    ) {
        encoder.clear_buffer(&self.counts, 0, None);
        for (r, round) in self.rounds.iter().enumerate() {
            self.choose(pipelines, encoder, round.clone());
            let mut start = round.start;
            for own in self.draws[round.clone()].chunk_by(|a, b| a.view == b.view) {
                let rows = start..start + own.len();
                start = rows.end;
                let mut pass = target(encoder, own[0].view);
                self.draw(device, pipelines, &mut pass, rows, views, 0);
            }

            // Recheck hidden meshlets before the next round overwrites the lists.
            let camera = self.camera(round);
            if self.skip && r + 1 < self.rounds.len() && !camera.is_empty() {
                see(encoder);
                self.draw_hidden((device, pipelines), encoder, camera, views, &target);
            }
        }
    }

    /// Whether to call [`Self::record_hidden`] after the first draw.
    pub fn skips(&self) -> bool {
        self.skip
    }

    /// Rechecks the final round against this frame's depth and draws newly visible meshlets.
    /// Update [`Uploads::last`] with everything drawn so far before calling this.
    /// Pass the same bindings and target as for [`Self::record`].
    pub fn record_hidden(
        &self,
        shared: (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        views: Views,
        target: impl for<'e> Fn(&'e mut w::CommandEncoder, usize) -> w::RenderPass<'e>,
    ) {
        if let Some(round) = self.rounds.last() {
            self.draw_hidden(shared, encoder, self.camera(round), views, &target);
        }
    }

    /// Returns the camera batches. All shadow batches must precede them in each round.
    fn camera(&self, round: &Range<usize>) -> Range<usize> {
        let shadows = self.draws[round.clone()].iter().filter(|d| d.view > 0);
        round.start + shadows.count()..round.end
    }

    fn draw_hidden(
        &self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        rows: Range<usize>,
        views: Views,
        target: &impl for<'e> Fn(&'e mut w::CommandEncoder, usize) -> w::RenderPass<'e>,
    ) {
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets find hidden meshlets"),
            timestamp_writes: None,
        });
        self.stage(pipelines, &mut pass, 3, rows.clone());
        drop(pass);
        let mut pass = target(encoder, 0);
        self.draw(device, pipelines, &mut pass, rows, views, LATE);
    }

    /// Draws one view's batches. Pass byte offset zero for the first draw or `LATE`
    /// for meshlets that passed the second check.
    fn draw(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        pass: &mut w::RenderPass,
        rows: Range<usize>,
        views: Views,
        call: u64,
    ) {
        for i in rows {
            let draw = &self.draws[i];
            let shadow = draw.view > 0;
            let mesh = &draw.model.meshes[draw.mesh];
            let call = COUNTS * i as u64 + call;

            match &draw.shading {
                Shading::Matte => {}
                Shading::Nothing => continue,
                // Bevy's materials decide the order of the bind groups.
                Shading::Material(pipeline, group) => {
                    pass.set_pipeline(pipeline);
                    match draw.view.checked_sub(1) {
                        Some(light) => {
                            pass.set_bind_group(0, views.bevy[1], &[views.lights[light]]);
                        }
                        None => pass.set_bind_group(0, views.bevy[0], &views.offsets),
                    }
                    pass.set_bind_group(1, &mesh.shape, &[]);
                    pass.set_bind_group(2, &self.table, &[offset(i)]);
                    pass.set_bind_group(3, group, &[]);
                    pass.draw_indirect(&self.counts, call);
                    continue;
                }
            }

            if !shadow {
                pass.set_bind_group(2, views.own, &views.offsets);
            }
            // Far meshes always check pixel coverage, even outside a fade.
            let fades = draw.fades || mesh.kind.far;
            let kind = Kind { fades, ..mesh.kind };
            pass.set_pipeline(pipelines.draw(device, shadow, kind));
            pass.set_bind_group(0, &self.bindings, &[offset(i)]);
            pass.set_bind_group(1, &mesh.draw, &[]);
            pass.draw_indirect(&self.counts, call);
        }
    }

    /// Runs selection stage `k` for the specified batch rows.
    fn stage(
        &self,
        pipelines: &Pipelines,
        pass: &mut w::ComputePass,
        k: usize,
        rows: Range<usize>,
    ) {
        pass.set_pipeline(&pipelines.pick[k].pipeline);
        for i in rows {
            let draw = &self.draws[i];
            pass.set_bind_group(0, &self.pick[k], &[offset(i)]);
            pass.set_bind_group(1, &draw.model.meshes[draw.mesh].pick[k], &[]);
            match k.checked_sub(1) {
                None => pass.dispatch_workgroups(draw.items, 1, 1),
                Some(step) => {
                    let start = STEPS * i as u64 + STEP * step as u64;
                    pass.dispatch_workgroups_indirect(&self.steps, start);
                }
            }
        }
    }

    /// Selects meshlets for one round. Plan the next dispatch after each stage.
    fn choose(&self, pipelines: &Pipelines, encoder: &mut w::CommandEncoder, round: Range<usize>) {
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets choose meshlets"),
            timestamp_writes: None,
        });
        for k in 0..3 {
            self.stage(pipelines, &mut pass, k, round.clone());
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
    /// One flag per meshlet batch, true for shadow maps.
    meshlets: Vec<bool>,
    /// Counter row and shadow flag for each voxel draw.
    voxels: Vec<(usize, bool)>,
}

/// Totals over a frame, for the camera and for shadows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Totals {
    pub meshlets: [u64; 2],
    pub voxels: [u64; 2],
    /// Meshlets still hidden after the second check.
    pub hidden: u64,
    /// Meshlets drawn only after the second check.
    pub late: u64,
    /// Entries dropped because the selection lists were full.
    pub missed: u64,
}

impl Report {
    /// Records a copy of meshlet and voxel counts for CPU readback. Returns `None`
    /// if the combined counts exceed the device's buffer size limit.
    pub fn record(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        meshlets: Option<&Frame>,
        voxels: &voxels::Frame,
    ) -> Option<Self> {
        let draws = meshlets.map_or(&[][..], |f| &f.draws);
        let first = COUNTS * draws.len() as u64;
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

    /// Returns `None` while the copy is pending or an error if readback fails.
    pub fn take(&mut self) -> anyhow::Result<Option<Totals>> {
        let Some(words) = self.read.take::<u32>()? else {
            return Ok(None);
        };
        const WORDS: usize = COUNTS as usize / 4;
        let (rows, rest) = words.split_at(WORDS * self.meshlets.len());
        let mut totals = Totals::default();
        for (row, &shadow) in rows.as_chunks::<WORDS>().0.iter().zip(&self.meshlets) {
            let [instances, missed, late, hidden] = [1, 7, 9, 12].map(|i| u64::from(row[i]));
            totals.meshlets[usize::from(shadow)] += instances + late;
            totals.hidden += hidden - late;
            totals.late += late;
            totals.missed += missed;
        }
        for &(row, shadow) in &self.voxels {
            totals.voxels[usize::from(shadow)] += u64::from(rest[4 * row + 1]);
        }
        Ok(Some(totals))
    }
}

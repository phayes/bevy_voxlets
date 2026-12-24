//! Split each part's samples between meshlets and voxels, then draw the chosen voxel levels.
use super::{
    draw::{Growing, PREVIOUS, READ, WRITE, buffer_entry, check, range, whole},
    model::{DrawModel, SURFACE},
    plan::{ALL, Lens, View},
};
use crate::{VoxletHandoffMode, render::VIEW};
use anyhow::Result;
use bevy::{
    core_pipeline::{
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT},
        prepass::{MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT},
    },
    math::{Mat4, UVec3, Vec2, Vec3, Vec4},
    prelude::Entity,
    render::view::RetainedViewEntity,
};
use bytemuck::{Pod, Zeroable};
use std::{
    collections::{BinaryHeap, HashMap},
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};
use voxlets_core::Grid;
use voxlets_model::{GpuModel, Use};
use wgpu::{self as w, BufferUsages as U};

/// Sentinel for an absent row or far mesh tag.
pub(super) const NONE: u32 = u32::MAX;
/// The GPU must calculate this part's voxel share during the transition.
pub(super) const UNDECIDED: u32 = u32::MAX;
/// Workgroups per dispatch row. Must match `ROW` in `share.wesl`.
const ROW: u32 = 32768;
/// Byte stride between uniform rows, aligned for all supported devices.
const STRIDE: u64 = 256;
/// Bytes per indirect draw command.
const COUNTS: u64 = 16;
/// Transition width as a fraction of the finest voxel's pixel size at the midpoint.
/// Must match `WIDTH` in `share.wesl`.
pub(super) const WIDTH: f32 = 0.42;

/// Grid and occupied bounds for one voxel size. Layout must match `Level` in `share.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct LevelRow {
    lower: Vec3,
    edge: f32,
    dims: UVec3,
    empty: u32,
    low: Vec3,
    pad: u32,
    high: Vec3,
    pad2: u32,
}

/// Level range and switch settings. Layout must match `Part` in `share.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct PartRow {
    first_level: u32,
    levels: u32,
    flags: u32,
    switch_size: f32,
}
/// Bit 1 of [`PartRow::flags`] marks parts eligible for far meshes. Bit 0 stores the fit mode.
const FAR: u32 = 2;

/// One placed model. Layout must match `Object` in `share.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct ObjectRow {
    world: Mat4,
    inverse: Mat4,
    previous: [Vec4; 3],
    seed: u32,
    first_part: u32,
    parts: u32,
    levels: u32,
    first_share: u32,
    old_share: u32,
    voxel_size: f32,
    far: u32,
}

/// Camera or shadow map parameters. Layout must match `Eye` in `share.wesl` with trailing
/// padding to fill one uniform row. [`Frame::new`] sets the choice offsets, `first` and `count`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Eye {
    clip_from_world: Mat4,
    viewport: Vec4,
    origin: Vec4,
    surface: [u32; 2],
    phase: u32,
    anchored: u32,
    bias: f32,
    shadow: u32,
    choices: u32,
    old_choices: u32,
    first: u32,
    count: u32,
    paint: u32,
    voxel_switch: f32,
    pad: [u32; 28],
}
const _: () = assert!(size_of::<Eye>() as u64 == STRIDE);
/// Highlight flag. Must match `PAINTED_VOXELS` in `scene.wesl`.
const PAINTED_VOXELS: u32 = 2;

impl Eye {
    /// Pass `clip_from_world` without temporal jitter and `viewport` as x, y, width and height
    /// in pixels. `sampling` pairs the phase with whether samples stay anchored to each object.
    /// `bias` scales the projected voxel size for level selection. `voxel_switch` scales the
    /// pixel size at which parts switch to voxels and must be positive.
    pub fn new(
        view: &View,
        clip_from_world: Mat4,
        viewport: Vec4,
        sampling: (u32, bool),
        bias: f32,
        voxel_switch: f32,
    ) -> Self {
        let lens = Lens::new(view);
        let origin = view.view_from_world.inverse();
        let origin = origin.transform_point3(lens.eye.as_dvec3()).as_vec3();
        Self {
            clip_from_world,
            viewport,
            origin: origin.extend(if lens.perspective { 1. } else { 0. }),
            surface: SURFACE,
            phase: sampling.0,
            anchored: sampling.1.into(),
            bias,
            shadow: view.shadow.into(),
            voxel_switch,
            ..Zeroable::zeroed()
        }
    }

    pub fn phase(&self) -> u32 {
        self.phase
    }

    /// Multiplier for the projected voxel size at the transition midpoint.
    pub fn voxel_switch(&self) -> f32 {
        self.voxel_switch
    }

    /// Highlight voxels so they stand out from meshlets and far meshes.
    pub fn paint(&mut self) {
        self.paint = PAINTED_VOXELS;
    }

    /// Pixels per world unit at the point of the box nearest the viewer.
    pub fn pixels_per_unit(&self, low: Vec3, high: Vec3) -> f32 {
        let mut apart = 1.;
        if self.origin.w != 0. {
            let eye = self.origin.truncate();
            apart = eye.distance(eye.clamp(low, high));
        }
        let image = Vec2::new(self.viewport.z, self.viewport.w);
        crate::pixel_scale(self.clip_from_world, image, apart)
    }

    /// World-to-clip matrix, viewport and ray origin used to split samples.
    pub fn place(&self) -> (Mat4, Vec4, Vec4) {
        (self.clip_from_world, self.viewport, self.origin)
    }
}

/// One object in one view. Layout must match `Sight` in `share.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Sight {
    object: u32,
    first_item: u32,
    first_list: u32,
    room: u32,
    first_count: u32,
}

/// Grid information and GPU binding for one voxel size.
struct Level {
    row: LevelRow,
    field: w::BindGroup,
}

struct Part {
    /// Available representations after loading. `None` if the part cannot draw at all.
    uses: Option<Use>,
    flags: u32,
    switch: f32,
    levels: Vec<Level>,
    /// `None` if the part opts out of far meshes or its coarsest level is missing or empty.
    coarsest: Option<Coarsest>,
}

/// Coarsest voxel level used to build far meshes.
pub(super) struct Coarsest {
    pub grid: Grid,
    /// Model-space bounds of occupied voxels.
    pub bounds: (Vec3, Vec3),
    pub buffer: w::Buffer,
    /// Number of 32-bit words to read from the buffer.
    pub words: u32,
}

/// A part eligible for a far mesh in the current drawing mode.
pub(super) struct FarPart<'a> {
    pub number: usize,
    pub coarsest: &'a Coarsest,
    pub fit: u32,
    /// Multiply by [`Eye::voxel_switch`] to get the maximum pixels per model unit at which
    /// the part draws entirely as voxels. Infinity means it always draws as voxels.
    pub pixels_per_unit: f32,
}

/// The voxels of a loaded model.
#[derive(Default)]
pub(super) struct ModelVoxels {
    parts: Vec<Part>,
    /// Maximum number of loaded levels across all parts.
    levels: usize,
    /// Centre of the model-space sphere enclosing the occupied voxels of all loaded levels.
    pub center: Vec3,
    pub radius: f32,
    /// Number of voxel-only parts with no usable level and no meshlets to fall back on.
    pub missing: usize,
}

impl ModelVoxels {
    pub fn new(device: &w::Device, pipelines: &Pipelines, model: &GpuModel) -> Self {
        let most = binding_limit(device);
        let mut missing = 0;
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let parts = model.layout.parts.iter().zip(&model.voxels);
        let parts: Vec<_> = parts
            .map(|(part, voxels)| {
                let policy = &part.policy;
                let found = voxels.iter().flat_map(|v| v.levels.iter().enumerate());
                // Skip fine levels until the first buffer fits the device's binding limit.
                let found = found.skip_while(|(_, level)| level.buffer.size() > most);
                let levels: Vec<_> = found
                    .map(|(k, level)| {
                        let grid = level.grid;
                        let bounds = voxels.as_ref().and_then(|v| v.profile.occupied_bounds(k));
                        let own = bounds.unwrap_or((grid.lower, grid.upper()));
                        (low, high) = (low.min(own.0), high.max(own.1));
                        Level {
                            row: LevelRow {
                                lower: grid.lower,
                                edge: grid.edge,
                                dims: grid.dims,
                                empty: bounds.is_none().into(),
                                low: own.0,
                                high: own.1,
                                ..Zeroable::zeroed()
                            },
                            field: device.create_bind_group(&w::BindGroupDescriptor {
                                label: Some("Voxlets model voxels"),
                                layout: &pipelines.field,
                                entries: &[whole(&(0, &level.buffer))],
                            }),
                        }
                    })
                    .collect();
                let uses = match (policy.uses, levels.is_empty()) {
                    (Use::Voxlets, true) => {
                        missing += 1;
                        None
                    }
                    (Use::Both, true) => Some(Use::Meshlets),
                    (uses, _) => Some(uses),
                };
                let last = voxels.as_ref().filter(|_| policy.far && !levels.is_empty());
                let coarsest = last.and_then(|v| {
                    let level = v.levels.last()?;
                    Some(Coarsest {
                        grid: level.grid,
                        bounds: v.profile.occupied_bounds(v.levels.len() - 1)?,
                        buffer: level.buffer.clone(),
                        words: level.words,
                    })
                });
                Part {
                    uses,
                    // Fine voxels may still contain detail when the coarsest level is empty.
                    // Keep drawing those parts individually during the far mesh transition.
                    flags: policy.fit as u32 | if coarsest.is_some() { FAR } else { 0 },
                    switch: policy.switch,
                    levels,
                    coarsest,
                }
            })
            .collect();
        let empty = parts.iter().all(|p| p.levels.is_empty());
        let (low, high) = if empty {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            (low, high)
        };
        Self {
            levels: parts.iter().map(|p| p.levels.len()).max().unwrap_or(0),
            parts,
            center: 0.5 * (low + high),
            radius: 0.5001 * (high - low).length(),
            missing,
        }
    }

    /// True when both meshlets and voxels are available for this part's transition.
    /// Panics if the part index is out of range.
    pub fn fades(&self, part: usize) -> bool {
        self.parts[part].uses == Some(Use::Both)
    }

    /// List parts a far mesh can replace in this mode, with their switch thresholds.
    pub fn far_parts(&self, mode: VoxletHandoffMode) -> impl Iterator<Item = FarPart<'_>> {
        self.parts.iter().enumerate().filter_map(move |(i, part)| {
            let pixels_per_unit = match (part.uses?, mode) {
                (Use::Meshlets, _) | (Use::Both, VoxletHandoffMode::Mesh) => return None,
                (Use::Voxlets, _) | (Use::Both, VoxletHandoffMode::Voxels) => f32::INFINITY,
                (Use::Both, VoxletHandoffMode::Auto) => {
                    (1. - 0.5 * WIDTH) * part.switch / part.levels[0].row.edge
                }
            };
            Some(FarPart {
                number: i,
                coarsest: part.coarsest.as_ref()?,
                fit: part.flags & !FAR,
                pixels_per_unit,
            })
        })
    }
}

/// Maximum bytes a shader can read through one storage buffer binding.
pub(super) fn binding_limit(device: &w::Device) -> u64 {
    let limits = device.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

/// A model placed in the world.
pub(super) struct Object<'a> {
    /// Index into the frame's model list.
    pub model: usize,
    pub voxels: &'a ModelVoxels,
    pub world: Mat4,
    pub previous: Mat4,
    pub seed: u32,
    /// Target upper limit on voxel width in pixels. The finest loaded level may exceed it.
    pub voxel_size: f32,
    pub mode: VoxletHandoffMode,
    pub shadows: bool,
    /// Stable across frames while the entity and model stay the same.
    pub key: Key,
}

/// An entity and the [`DrawModel::id`] of its model.
pub(super) type Key = (Entity, u64);

impl Object<'_> {
    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    /// Pass the inverse of `world`. The size calculation must match `share` in `share.wesl`.
    fn decide<'a>(&'a self, inverse: Mat4, camera: &'a Eye) -> impl Iterator<Item = u32> + 'a {
        let inside = inverse.transform_point3(camera.origin.truncate());
        let clip = camera.clip_from_world * self.world;
        let image = Vec2::new(camera.viewport.z, camera.viewport.w);
        self.voxels.parts.iter().map(move |part| {
            match (part.uses, self.mode) {
                (None | Some(Use::Meshlets), _) => return 0,
                (Some(Use::Voxlets), _) => return ALL,
                (Some(Use::Both), VoxletHandoffMode::Mesh) => return 0,
                (Some(Use::Both), VoxletHandoffMode::Voxels) => return ALL,
                (Some(Use::Both), VoxletHandoffMode::Auto) => {}
            }
            let finest = &part.levels[0].row;
            let mut apart = 1.;
            if camera.origin.w != 0. {
                let nearest = inside.clamp(finest.low, finest.high);
                apart = self.world.transform_vector3(nearest - inside).length();
            }
            let size = finest.edge * crate::pixel_scale(clip, image, apart);
            match 0.5 + (1. - size / (part.switch * camera.voxel_switch)) / WIDTH {
                t if t <= 0. => 0,
                t if t >= 1. => ALL,
                _ => UNDECIDED,
            }
        })
    }
}

/// The voxels' share of every part for a camera, from 0 to [`ALL`], or [`UNDECIDED`].
pub(super) struct Shares {
    values: Vec<u32>,
    /// Starting index of each object's part shares in `values`.
    first: Vec<u32>,
}

impl Shares {
    /// Resolve parts outside the transition and leave the rest for the GPU.
    pub fn new(objects: &[Object], camera: &Eye) -> Self {
        let (mut values, mut first) = (vec![], vec![]);
        for object in objects {
            first.push(values.len() as u32);
            values.extend(object.decide(object.world.inverse(), camera));
        }
        Self { values, first }
    }

    /// Append a single-part far mesh after the ordinary objects. Its `share` is the fraction
    /// of samples it skips, from zero to [`ALL`].
    pub fn add(&mut self, share: u32) {
        self.first.push(self.values.len() as u32);
        self.values.push(share);
    }

    /// Shares in part order. Panics if the object index is out of range.
    pub fn of(&self, object: usize) -> &[u32] {
        let start = self.first[object] as usize;
        let end = self.first.get(object + 1);
        &self.values[start..end.map_or(self.values.len(), |&end| end as usize)]
    }
}

/// Shared voxel memory budget across loaded models.
#[derive(Clone, Default)]
pub(super) struct Memory(Arc<Mutex<u64>>);

/// Dropping this reservation returns its bytes to the budget.
pub(super) struct Reserved {
    memory: Memory,
    bytes: u64,
}

impl Memory {
    pub fn bytes(&self) -> u64 {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reserve levels within `total` bytes, including previous reservations. Limit each
    /// level to `most` bytes. The result gives the reservation and the number of fine
    /// levels to skip for each part.
    pub fn reserve(&self, parts: &[Sizes], total: u64, most: u64) -> Room {
        // Plan the removal order before locking so drawing can continue during planning.
        let order = Order::new(parts, most);
        let mut used = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (skip, bytes) = order.fit(total.saturating_sub(*used));
        *used += bytes;
        let reserved = Reserved {
            memory: self.clone(),
            bytes,
        };
        Room { skip, reserved }
    }

    /// Charge already loaded GPU buffers to the budget without dropping levels.
    pub fn count(&self, model: &GpuModel) -> Reserved {
        let levels = model.voxels.iter().flatten().flat_map(|v| &v.levels);
        let bytes = levels.map(|l| l.buffer.size()).sum();
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) += bytes;
        Reserved {
            memory: self.clone(),
            bytes,
        }
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        let used = &self.memory.0;
        *used.lock().unwrap_or_else(PoisonError::into_inner) -= self.bytes;
    }
}

/// Voxel levels to skip and the memory reserved for the remaining levels.
pub(super) struct Room {
    pub skip: Vec<usize>,
    pub reserved: Reserved,
}

/// Storage requirements for one part's voxel levels.
pub(super) struct Sizes {
    /// Byte counts per level, finest first. Each pair gives the cost as the first loaded
    /// level and the cost including extra data when a finer level precedes it.
    pub levels: Vec<[u64; 2]>,
    /// True if the part has no meshlets to draw when voxels are unavailable.
    pub only: bool,
}

impl Sizes {
    /// Bytes remaining after skipping the first `skip` levels.
    fn total(&self, skip: usize) -> u64 {
        let rest = self.levels[skip..].iter().enumerate();
        rest.map(|(k, size)| size[usize::from(k > 0)]).sum()
    }

    /// Number of fine levels to skip to meet the per-level limit of `most` bytes.
    fn too_large(&self, most: u64) -> usize {
        let after = |size: &[u64; 2]| size[1] > most;
        let skip = self.levels.iter().rposition(after).unwrap_or(0);
        skip + usize::from(self.levels.get(skip).is_some_and(|size| size[0] > most))
    }
}

/// Drop fine levels before removing any part's last level. If a last level must go,
/// prefer parts with meshlets. Within each priority, drop larger levels first.
struct Order {
    /// Initial number of levels skipped per part due to device limits.
    skip: Vec<usize>,
    /// Bytes remaining after applying device limits.
    bytes: u64,
    /// Part index and bytes saved for each successive removal.
    next: Vec<(usize, u64)>,
}

impl Order {
    fn new(parts: &[Sizes], most: u64) -> Self {
        let skip: Vec<_> = parts.iter().map(|part| part.too_large(most)).collect();
        let bytes = parts.iter().zip(&skip).map(|(part, &n)| part.total(n));
        let bytes = bytes.sum();

        // Only the finest remaining level of each part can be removed next.
        let offer = |part: usize, n: usize| {
            let own = &parts[part];
            let size = own.levels.get(n)?[0];
            let spare = own.levels.len() - n > 1;
            Some((spare, !spare && !own.only, size, part, n))
        };
        let first = skip.iter().enumerate();
        let mut offers: BinaryHeap<_> = first.filter_map(|(part, &n)| offer(part, n)).collect();
        let mut next = vec![];
        while let Some((_, _, _, part, n)) = offers.pop() {
            next.push((part, parts[part].total(n) - parts[part].total(n + 1)));
            offers.extend(offer(part, n + 1));
        }
        Self { skip, bytes, next }
    }

    /// Return the per-part skip counts and remaining bytes once the levels fit in `room` bytes.
    fn fit(self, room: u64) -> (Vec<usize>, u64) {
        let (mut skip, mut bytes) = (self.skip, self.bytes);
        for (part, saved) in self.next {
            if bytes <= room {
                break;
            }
            skip[part] += 1;
            bytes -= saved;
        }
        (skip, bytes)
    }
}

/// Pipelines for splitting samples, selecting levels and drawing voxels.
pub(super) struct Pipelines {
    decide: w::ComputePipeline,
    fill: w::ComputePipeline,
    tables: w::BindGroupLayout,
    field: w::BindGroupLayout,
    /// Camera with depth clipping, camera without clipping and shadow maps, in that order.
    draw: [w::RenderPipeline; 3],
    views: [w::BindGroupLayout; 2],
}

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        const LABEL: Option<&str> = Some("Voxlets model voxels");
        let group = |entries: &[w::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: LABEL,
                entries,
            })
        };
        let shader = |source: &'static str| {
            device.create_shader_module(w::ShaderModuleDescriptor {
                label: LABEL,
                source: w::ShaderSource::Wgsl(source.into()),
            })
        };
        let layout = |groups: &[Option<&w::BindGroupLayout>]| {
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: LABEL,
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };

        // Sharing pixels and listing voxels.
        const COMPUTE: w::ShaderStages = w::ShaderStages::COMPUTE;
        let uniform = w::BufferBindingType::Uniform;
        let eye = buffer_entry(0, COMPUTE, uniform, Some(STRIDE));
        let reads = (1..5).map(|k| buffer_entry(k, COMPUTE, READ, None));
        let writes = (5..9).map(|k| buffer_entry(k, COMPUTE, WRITE, None));
        let entries = std::iter::once(eye).chain(reads).chain(writes);
        let tables = group(&entries.collect::<Vec<_>>());
        let share = shader(voxlets_shaders::SHARE);
        let together = layout(&[Some(&tables)]);
        let compute = |entry| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&together),
                module: &share,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        // Drawing voxels.
        const BOTH: w::ShaderStages = w::ShaderStages::VERTEX_FRAGMENT;
        const FRAGMENT: w::ShaderStages = w::ShaderStages::FRAGMENT;
        const VERTEX: w::ShaderStages = w::ShaderStages::VERTEX;
        let common = [
            buffer_entry(0, BOTH, uniform, Some(VIEW)),
            buffer_entry(2, BOTH, READ, None),
            buffer_entry(18, VERTEX, READ, None),
            buffer_entry(19, VERTEX, uniform, Some(16)),
        ];
        let depth = w::BindGroupLayoutEntry {
            binding: 4,
            visibility: FRAGMENT,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Depth,
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let previous = buffer_entry(1, FRAGMENT, uniform, Some(PREVIOUS));
        let views = [
            group(&[&common[..], &[previous, depth]].concat()),
            group(&common),
        ];
        let field = group(&[buffer_entry(0, FRAGMENT, READ, None)]);
        let shader = shader(voxlets_shaders::MODEL);
        let formats = [
            DEFERRED_PREPASS_FORMAT,
            DEFERRED_LIGHTING_PASS_ID_FORMAT,
            NORMAL_PREPASS_FORMAT,
            MOTION_VECTOR_PREPASS_FORMAT,
        ];
        let targets = formats.map(|format| Some(w::ColorTargetState::from(format)));
        let draw = |entry: &str, view: &w::BindGroupLayout, targets: &[_]| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: LABEL,
                layout: Some(&layout(&[Some(view), Some(&field)])),
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some("model_bounds"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets,
                }),
                primitive: Default::default(),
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
        };
        Self {
            decide: compute("decide"),
            fill: compute("fill"),
            draw: [
                draw("clipped", &views[0], &targets),
                draw("camera", &views[0], &targets),
                draw("model_shadow", &views[1], &[]),
            ],
            tables,
            field,
            views,
        }
    }
}

/// One camera's buffers, kept from frame to frame.
#[derive(Default)]
pub(super) struct Uploads {
    eyes: Growing,
    objects: Growing,
    parts: Growing,
    levels: Growing,
    sights: Growing,
    state: Growing,
    items: Growing,
    counts: Growing,
    lists: Growing,
    starts: Growing,
    history: History,
}

impl Uploads {
    /// Allocated bytes for voxel instances and their draw lists.
    pub fn list_bytes(&self) -> u64 {
        self.items.size() + self.lists.size()
    }
}

/// Locate the previous frame's level choices in `state` by view and object.
#[derive(Default)]
struct History {
    /// Alternate halves of `state` so this frame can read the previous choices.
    second_half: bool,
    /// Offset of each object's first part within a view's rows.
    rows: HashMap<Key, u32>,
    /// Number of part rows per view.
    parts: u32,
    views: Vec<RetainedViewEntity>,
}

/// One draw call for a part at a single voxel level in one view.
struct Draw {
    model: usize,
    view: usize,
    part: usize,
    level: usize,
    /// Indirect draw command index in `counts`.
    row: usize,
    /// Uniform row index in `starts`.
    start: usize,
}

/// Candidate objects, draw calls and list capacities for each view.
#[derive(Default)]
struct Lists {
    sights: Vec<Sight>,
    /// Range of candidate objects in `sights` for each view.
    ranges: Vec<Range<usize>>,
    draws: Vec<Draw>,
    /// First list entry for each draw call.
    starts: Vec<u32>,
    items: u64,
    entries: u64,
    counts: usize,
}

impl Lists {
    /// Supply a far mesh tag or [`NONE`] per object. `seen(view, object)` must include
    /// every object whose voxels could be visible in that view.
    ///
    /// Returns an error if a list is too long for the device.
    fn new(
        device: &w::Device,
        views: usize,
        objects: &[Object],
        (shares, far): (&Shares, &[u32]),
        seen: impl Fn(usize, usize) -> bool,
    ) -> Result<Self> {
        // Only view zero (the camera) can omit voxels replaced by a far mesh.
        // Shadow maps still need the individual parts.
        let used = |view: usize, o: usize, p: usize| {
            let part = &objects[o].voxels.parts[p];
            let gone = view == 0 && far[o] >> 16 == 0 && part.flags & FAR != 0;
            shares.of(o)[p] != 0 && !part.levels.is_empty() && !gone
        };
        let any = |view, o: usize| (0..objects[o].voxels.parts.len()).any(|p| used(view, o, p));
        let mut order: Vec<_> = (0..objects.len()).collect();
        order.sort_by_key(|&o| objects[o].model);

        let mut lists = Self::default();
        for view in 0..views {
            let start = lists.sights.len();
            let own = order.iter().copied();
            let own: Vec<_> = own.filter(|&o| any(view, o) && seen(view, o)).collect();
            for own in own.chunk_by(|&a, &b| objects[a].model == objects[b].model) {
                let voxels = objects[own[0]].voxels;
                let (room, count) = (own.len(), voxels.parts.len());
                for &object in own {
                    lists.sights.push(Sight {
                        object: object as u32,
                        first_item: lists.items as u32,
                        first_list: lists.entries as u32,
                        room: room as u32,
                        first_count: lists.counts as u32,
                    });
                    lists.items += count as u64;
                }
                for (p, part) in voxels.parts.iter().enumerate() {
                    if !own.iter().any(|&o| used(view, o, p)) {
                        continue;
                    }
                    for level in 0..part.levels.len() {
                        let list = p * voxels.levels + level;
                        lists.draws.push(Draw {
                            model: objects[own[0]].model,
                            view,
                            part: p,
                            level,
                            row: lists.counts + list,
                            start: lists.starts.len(),
                        });
                        let start = lists.entries + (list * room) as u64;
                        lists.starts.push(start as u32);
                    }
                }
                lists.counts += count * voxels.levels;
                lists.entries += (count * voxels.levels * room) as u64;
            }
            lists.ranges.push(start..lists.sights.len());

            // Check after each view so oversized lists stop growing immediately.
            for bytes in [
                STRIDE * lists.starts.len() as u64,
                size_of::<[u32; 4]>() as u64 * lists.counts as u64,
                256 * lists.items,
                4 * lists.entries,
                size_of_val(lists.sights.as_slice()) as u64,
            ] {
                check(device, bytes)?;
            }
        }
        Ok(lists)
    }
}

/// Voxel selections and draw commands for one camera and its shadow maps.
pub(super) struct Frame {
    models: Vec<Arc<DrawModel>>,
    draws: Vec<Draw>,
    /// Number of reserved command rows in `counts`, including unused entries.
    rows: usize,
    objects: u32,
    /// Number of candidate objects per view.
    sights: Vec<u32>,
    state: w::Buffer,
    /// Byte range of `state` that must be cleared before selecting levels.
    clear: Range<u64>,
    counts: w::Buffer,
    tables: w::BindGroup,
    /// Camera bindings first, shadow bindings second.
    views: [w::BindGroup; 2],
    shares: Shares,
    /// Word offset of this frame's first share in `state`.
    base: u32,
    forgot: bool,
    history: History,
}

/// Bevy view uniforms and the depth texture that stops voxel rays.
pub(super) struct Targets<'a> {
    pub view: &'a w::Buffer,
    pub previous: &'a w::Buffer,
    pub depth: &'a w::TextureView,
}

impl Frame {
    /// Upload data for splitting samples and listing voxels. Pass `views`, `eyes` and
    /// stable `ids` in matching order, camera first. The camera decides the voxel share
    /// for its shadow maps too. Supply a far mesh tag or [`NONE`] for each object.
    /// Extra entries at the end of `shares` are for selecting far meshlets only.
    ///
    /// Returns an error if buffers exceed device limits. Missing camera data or invalid
    /// indices can panic.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        uploads: &mut Uploads,
        (views, eyes, ids): (&[View], &[Eye], &[RetainedViewEntity]),
        (objects, shares, far): (&[Object], Shares, &[u32]),
        models: &[Arc<DrawModel>],
        targets: Targets,
    ) -> Result<Self> {
        // Check the state buffer size before allocating per-view lists.
        let parts = shares.values.len() as u64;
        let bytes = parts.max(1).saturating_mul(8 * (1 + eyes.len() as u64));
        check(device, bytes)?;
        let count = parts as u32;

        // Growing the buffer loses the previous frame's choices. Discard their offsets too.
        let size = uploads.state.size();
        let state = uploads.state.fit(device, bytes, U::COPY_DST)?;
        let forgot = state.size() != size;
        if forgot {
            uploads.history = History::default();
        }
        let old = &uploads.history;
        let half = (state.size() / 8) as u32;
        let place = |second| if second { half } else { 0 };
        let base = place(!old.second_half);
        let old_base = place(old.second_half);
        let values = bytemuck::cast_slice(&shares.values);
        queue.write_buffer(&state, 4 * u64::from(base), values);

        // Skip objects outside the view and exclude non-casters from shadow maps.
        let lenses: Vec<_> = views.iter().map(Lens::new).collect();
        let seen = |v: usize, o: usize| {
            let object = &objects[o];
            let view_from_object = views[v].view_from_world * object.world.as_dmat4();
            let voxels = object.voxels;
            (object.shadows || !views[v].shadow)
                && lenses[v].sees_inside(view_from_object, voxels.center, voxels.radius)
        };
        let lists = Lists::new(device, eyes.len(), objects, (&shares, far), seen)?;

        // Store each model's parts and levels once for all its placements.
        let (mut parts, mut levels, mut first_part) = (vec![], vec![], vec![]);
        for model in models {
            first_part.push(parts.len() as u32);
            for part in &model.voxels.parts {
                parts.push(PartRow {
                    first_level: levels.len() as u32,
                    levels: part.levels.len() as u32,
                    flags: part.flags,
                    switch_size: part.switch,
                });
                levels.extend(part.levels.iter().map(|l| l.row));
            }
        }
        let rows = objects.iter().zip(far).zip(&shares.first);
        let rows = rows.map(|((object, &far), &row)| ObjectRow {
            world: object.world,
            inverse: object.world.inverse(),
            previous: [0, 1, 2].map(|i| object.previous.row(i)),
            seed: object.seed,
            first_part: first_part[object.model],
            parts: object.voxels.parts.len() as u32,
            levels: object.voxels.levels as u32,
            first_share: base + row,
            old_share: old.rows.get(&object.key).map_or(NONE, |r| old_base + r),
            voxel_size: object.voxel_size,
            far,
        });
        let rows: Vec<_> = rows.collect();
        // Reserve row zero for `decide`, followed by one `fill` row per view.
        let mut eye_rows = vec![Eye {
            count: objects.len() as u32,
            ..eyes[0]
        }];
        eye_rows.extend(
            eyes.iter()
                .zip(&lists.ranges)
                .zip(0..)
                .map(|((eye, own), v)| {
                    let place = old.views.iter().position(|id| *id == ids[v as usize]);
                    let old_choices = place.map_or(NONE, |v| old.parts * (1 + v as u32));
                    Eye {
                        choices: count * (1 + v),
                        old_choices,
                        first: own.start as u32,
                        count: own.len() as u32,
                        ..*eye
                    }
                }),
        );
        let starts = lists.starts.iter().map(|&start| {
            let mut row = [0u32; STRIDE as usize / 4];
            row[0] = start;
            row
        });
        let starts: Vec<_> = starts.collect();
        let empty = [6u32, 0, 0, 0];

        let upload = |buffer: &mut Growing, bytes: &[u8], usage| -> Result<_> {
            let buffer = buffer.fit(device, bytes.len() as u64, usage | U::COPY_DST)?;
            queue.write_buffer(&buffer, 0, bytes);
            Ok(buffer)
        };
        fn cast<T: Pod>(rows: &[T]) -> &[u8] {
            bytemuck::cast_slice(rows)
        }
        let none = U::empty();
        let indirect = U::INDIRECT | U::COPY_SRC;
        let eyes = upload(&mut uploads.eyes, cast(&eye_rows), U::UNIFORM)?;
        let starts = upload(&mut uploads.starts, cast(&starts), U::UNIFORM)?;
        let object_rows = upload(&mut uploads.objects, cast(&rows), none)?;
        let parts = upload(&mut uploads.parts, cast(&parts), none)?;
        let levels = upload(&mut uploads.levels, cast(&levels), none)?;
        let sights = upload(&mut uploads.sights, cast(&lists.sights), none)?;
        let counts = vec![empty; lists.counts];
        let counts = upload(&mut uploads.counts, cast(&counts), indirect)?;
        let items = uploads.items.fit(device, 256 * lists.items, none)?;
        let entries = uploads.lists.fit(device, 4 * lists.entries, none)?;

        let bind = |layout, entries: &[w::BindGroupEntry]| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets model voxels"),
                layout,
                entries,
            })
        };
        let part_of = |binding, buffer, size| w::BindGroupEntry {
            binding,
            resource: range(buffer, size),
        };
        let mut tables = vec![part_of(0, &eyes, STRIDE)];
        let buffers = [
            (1, &object_rows),
            (2, &parts),
            (3, &levels),
            (4, &sights),
            (5, &state),
            (6, &items),
            (7, &counts),
            (8, &entries),
        ];
        tables.extend(buffers.iter().map(whole));
        let shadow = vec![
            part_of(0, targets.view, VIEW),
            whole(&(2, &items)),
            whole(&(18, &entries)),
            part_of(19, &starts, 16),
        ];
        let mut camera = shadow.clone();
        camera.push(part_of(1, targets.previous, PREVIOUS));
        camera.push(w::BindGroupEntry {
            binding: 4,
            resource: w::BindingResource::TextureView(targets.depth),
        });

        let choices = u64::from(base) + u64::from(count);
        Ok(Self {
            tables: bind(&pipelines.tables, &tables),
            views: [
                bind(&pipelines.views[0], &camera),
                bind(&pipelines.views[1], &shadow),
            ],
            objects: objects.len() as u32,
            sights: lists.ranges.iter().map(|r| r.len() as u32).collect(),
            draws: lists.draws,
            rows: lists.counts,
            clear: 4 * choices..4 * (choices + u64::from(count) * views.len() as u64),
            history: History {
                second_half: !old.second_half,
                rows: objects
                    .iter()
                    .map(|o| o.key)
                    .zip(shares.first.clone())
                    .collect(),
                parts: count,
                views: ids.to_vec(),
            },
            models: models.to_vec(),
            state,
            counts,
            shares,
            base,
            forgot,
        })
    }

    /// True if the previous level choices were lost. Voxel size can then change even
    /// when the camera and models stand still.
    pub fn forgot(&self) -> bool {
        self.forgot
    }

    /// Return the object's CPU shares and the first share's GPU word offset.
    /// Shares may still be [`UNDECIDED`]. An invalid object index panics.
    pub fn shares(&self, object: usize) -> (&[u32], u32) {
        let first = self.base + self.shares.first[object];
        (self.shares.of(object), first)
    }

    /// GPU buffer containing the shares used to select meshlets.
    pub fn state(&self) -> &w::Buffer {
        &self.state
    }

    /// Keep draws only for selected views. All views retain level choices for the next frame.
    pub fn draw_only(&mut self, views: impl Fn(usize) -> bool) {
        self.draws.retain(|draw| views(draw.view));
    }

    /// Number of retained draw calls for this view.
    pub fn draws(&self, view: usize) -> usize {
        self.draws.iter().filter(|d| d.view == view).count()
    }

    /// Record the sample split and voxel draw lists before selecting meshlets.
    pub fn choose(
        &mut self,
        pipelines: &Pipelines,
        encoder: &mut w::CommandEncoder,
        uploads: &mut Uploads,
    ) {
        if !self.clear.is_empty() {
            let size = self.clear.end - self.clear.start;
            encoder.clear_buffer(&self.state, self.clear.start, Some(size));
        }
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets share pixels"),
            timestamp_writes: None,
        });
        let mut run = |pipeline, row: usize, count: u32| {
            if count > 0 {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.tables, &[(row as u64 * STRIDE) as u32]);
                pass.dispatch_workgroups(count.min(ROW), count.div_ceil(ROW), 1);
            }
        };
        run(&pipelines.decide, 0, self.objects);
        for (view, &count) in self.sights.iter().enumerate() {
            run(&pipelines.fill, 1 + view, count);
        }
        uploads.history = std::mem::take(&mut self.history);
    }

    /// Draw voxels for one view. Pass Bevy's current and previous view uniform offsets
    /// in bytes. Only the camera uses the previous offset and `clip`, which stops rays
    /// at surfaces already in the depth buffer.
    pub fn draw(
        &self,
        pipelines: &Pipelines,
        pass: &mut w::RenderPass,
        view: usize,
        offsets: [u32; 2],
        clip: bool,
    ) {
        let camera = view == 0;
        pass.set_pipeline(match (camera, clip) {
            (true, true) => &pipelines.draw[0],
            (true, false) => &pipelines.draw[1],
            (false, _) => &pipelines.draw[2],
        });
        for draw in self.draws.iter().filter(|d| d.view == view) {
            let start = (draw.start as u64 * STRIDE) as u32;
            if camera {
                pass.set_bind_group(0, &self.views[0], &[offsets[0], offsets[1], start]);
            } else {
                pass.set_bind_group(0, &self.views[1], &[offsets[0], start]);
            }
            let part = &self.models[draw.model].voxels.parts[draw.part];
            pass.set_bind_group(1, &part.levels[draw.level].field, &[]);
            pass.draw_indirect(&self.counts, COUNTS * draw.row as u64);
        }
    }

    /// Indirect draw buffer and byte length of its reserved command rows.
    pub fn counts(&self) -> (&w::Buffer, u64) {
        (&self.counts, COUNTS * self.rows as u64)
    }

    /// Command row and shadow flag for each retained draw call.
    pub fn rows(&self) -> Vec<(usize, bool)> {
        self.draws.iter().map(|d| (d.row, d.view > 0)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_finest_voxels_go_first_when_memory_is_short() {
        let sizes = |levels: &[u64], only| Sizes {
            levels: levels.iter().map(|&n| [n, n]).collect(),
            only,
        };
        let parts = [
            sizes(&[800, 100, 10], false),
            sizes(&[700, 90, 12], true),
            sizes(&[], false),
        ];
        let all = 1712;
        for (room, most, expected) in [
            (all, 1000, [0, 0]),
            (all - 1, 1000, [1, 0]),
            (900, 1000, [1, 1]),
            (212, 1000, [1, 1]),
            (211, 1000, [2, 1]),
            (111, 1000, [2, 2]),
            // Drop the last level from the part with a meshlet fallback first.
            (21, 1000, [3, 2]),
            (11, 1000, [3, 3]),
            (0, 1000, [3, 3]),
            // Per-buffer limits still apply even when the total budget is ample.
            (all, 799, [1, 0]),
            (all, 11, [2, 3]),
        ] {
            let (skip, _) = Order::new(&parts, most).fit(room);
            assert_eq!(skip, [expected[0], expected[1], 0], "{room}, {most}");
        }
    }

    #[test]
    fn a_level_needs_less_memory_without_a_finer_one() {
        let parts = [Sizes {
            levels: vec![[50, 60], [20, 25], [5, 7]],
            only: true,
        }];
        for (room, most, expected) in [
            (82, 100, (0, 82)),
            (81, 100, (1, 27)),
            (27, 100, (1, 27)),
            (26, 100, (2, 5)),
            (5, 100, (2, 5)),
            (4, 100, (3, 0)),
            (100, 50, (0, 82)),
            (100, 49, (1, 27)),
            (100, 24, (1, 27)),
            (100, 20, (1, 27)),
            (100, 19, (2, 5)),
        ] {
            let (skip, bytes) = Order::new(&parts, most).fit(room);
            assert_eq!((skip[0], bytes), expected, "{room}, {most}");
        }
    }

    #[test]
    fn dropping_a_model_frees_its_memory() {
        let memory = Memory::default();
        let parts = [Sizes {
            levels: vec![[60, 60], [30, 30]],
            only: false,
        }];
        let first = memory.reserve(&parts, 100, 1000);
        assert_eq!((first.skip.clone(), memory.bytes()), (vec![0], 90));
        let second = memory.reserve(&parts, 100, 1000);
        assert_eq!((second.skip.clone(), memory.bytes()), (vec![2], 90));
        drop(first);
        assert_eq!(memory.bytes(), 0);
        let third = memory.reserve(&parts, 50, 1000);
        assert_eq!((third.skip.clone(), memory.bytes()), (vec![1], 30));
    }
}

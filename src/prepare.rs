//! Extract shared immutable assets, select levels, then batch each view's instances.
use super::*;
use crate::stream::Backing;
use bevy::{
    camera::MainPassResolutionOverride,
    pbr::ShadowView,
    render::{
        Extract,
        camera::ExtractedCamera,
        renderer::RenderDevice,
        view::{ExtractedView, RetainedViewEntity},
    },
};
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet};
use voxlets_core::encoding::Profile;
use wgpu::{Buffer, BufferUsages, util::DeviceExt};
mod cuts;
mod draws;
mod fields;
mod index;
mod levels;
mod loading;
mod residency;
mod shadow;
mod storage;
use draws::Groups;
pub use fields::{GatheredFields, ResidentField, VoxletFields};
#[cfg(feature = "models")]
pub(crate) use levels::sample_mode;
use levels::{Demand, Proxy, Request, bounds, project_bounds};
pub use loading::VoxletStreamStats;
use residency::Residency;
use storage::Field;
#[cfg(feature = "cut-study")]
pub(crate) mod study;

type Id = AssetId<VoxletAsset>;
type Key = (Id, usize);
type Choice = (RetainedViewEntity, Entity);
struct Placement {
    entity: Entity,
    id: Id,
    model: Mat4,
    inv: Mat4,
    old: Mat4,
    seed: u32,
    fade: u32,
    shadows: bool,
    error: f32,
    blend: bool,
}
#[derive(Resource, Default)]
pub(crate) struct Scene {
    frame: u32,
    settings: VoxletSettings,
    streaming: VoxletStreaming,
    instances: Vec<Placement>,
    unloaded: usize,
    poses: HashMap<(Entity, Id), Mat4>,
    assets: HashMap<Id, VoxletAsset>,
    passes: Option<VoxletPassExperiment>,
}
type Instances<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Voxlet,
        &'static GlobalTransform,
        &'static InheritedVisibility,
        Option<&'static VoxletHandoff>,
    ),
>;
pub(crate) fn extract(
    mut scene: ResMut<Scene>,
    items: Extract<Instances>,
    assets: Extract<Res<Assets<VoxletAsset>>>,
    settings: Extract<Res<VoxletSettings>>,
    streaming: Extract<Res<VoxletStreaming>>,
    passes: Extract<Option<Res<VoxletPassExperiment>>>,
) {
    let last = std::mem::take(&mut scene.poses);
    scene.poses.reserve(last.len());
    scene.instances.clear();
    scene.unloaded = 0;
    scene.assets.clear();
    scene.frame = scene.frame.wrapping_add(1);
    scene.settings = **settings;
    scene.streaming = **streaming;
    scene.passes = passes.as_deref().copied();
    for (entity, vox, gt, vis, near) in &items {
        if !vis.get() {
            continue;
        }
        let Some(asset) = assets.get(&vox.asset) else {
            scene.unloaded += usize::from(near.is_none_or(|pair| !pair.showing_near()));
            continue;
        };
        let model = gt.to_matrix();
        if !model.is_finite() || model.determinant() == 0. {
            continue;
        }
        // Keep last frame's matrix even when the near mesh owned every
        // sample. The first volume hits must inherit the parent velocity.
        let id = vox.asset.id();
        scene.poses.insert((entity, id), model);
        if near.is_some_and(|p| p.share == 0) {
            continue;
        }
        let inv = model.inverse();
        if !inv.is_finite() {
            continue;
        }
        scene.assets.entry(id).or_insert_with(|| asset.clone());
        let old = last.get(&(entity, id)).copied().unwrap_or(model);
        let seed = vox.instance_seed(entity);
        let fade = u32::from(near.map_or(u16::MAX, |p| p.share)) << 16;
        scene.instances.push(Placement {
            entity,
            id,
            model,
            inv,
            old,
            seed,
            fade,
            shadows: vox.cast_shadows,
            error: vox.pixel_error.max(0.01),
            blend: vox.blend_levels,
        });
    }
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuInstance {
    model: [f32; 16],
    inv: [f32; 16],
    // Three affine rows leave room for a precomputed sampling anchor.
    old: [[f32; 4]; 3],
    shift: u32,
    nearest: f32,
    _padding: [u32; 2],
    rect: [f32; 4],
    lower: [f32; 3],
    edge: f32,
    dims: [u32; 3],
    flags: u32,
    seed: u32,
    phase: u32,
    material: [u32; 2],
}
impl Placement {
    fn gpu(
        &self,
        (g, fit): (Grid, Fit),
        proxy: Proxy,
        mix: u32,
        phase: u32,
        shift: u32,
    ) -> GpuInstance {
        GpuInstance {
            model: self.model.to_cols_array(),
            inv: self.inv.to_cols_array(),
            old: std::array::from_fn(|i| self.old.row(i).to_array()),
            shift,
            nearest: proxy.nearest,
            _padding: [0; 2],
            rect: proxy.rect,
            lower: g.lower.to_array(),
            edge: g.edge,
            dims: g.dims.to_array(),
            flags: self.fade | mix | fit as u32,
            seed: self.seed,
            phase,
            // Keep both words in the instance. The Metal check caught
            // corrupt emission with literal middle G-buffer channels.
            // RGB9E5 emission, then reflectance, metallic, occlusion and clearcoat.
            material: [0, 0x00ff004d],
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    Regular,
    Cuts,
    #[cfg(feature = "cut-study")]
    Hierarchy,
}
pub(crate) struct Batch {
    pub index: Option<index::ViewIndex>,
    pub cuts: Option<Buffer>,
    pub decisions: Option<Buffer>,
    pub parent: Option<Field>,
    pub instances: Buffer,
    pub field: Field,
    pub count: u32,
    pub layout: Layout,
    pub decoder: usize,
}
#[derive(Clone)]
struct CutTable {
    tolerance: f32,
    buffer: Buffer,
    // Union over all regions that can change the sampled field.
    active_bands: u32,
}
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Codec(VoxletEncoding, bool);
pub(super) fn binding_limit(limits: &wgpu::Limits) -> usize {
    limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size) as usize
}

impl VoxletAsset {
    // A camera must never hide the near mesh unless its mandatory fallback
    // can be admitted. Soft streaming budgets don't apply to this level.
    pub(super) fn handoff_grid(&self, settings: &VoxletSettings, limit: usize) -> Option<Grid> {
        let codec = Codec::of(settings, self);
        (codec.bytes(self, self.mips() - 1) <= limit).then(|| self.grid(0))
    }
}

impl Codec {
    /// Use the layout stored in a streamed file regardless of the current encoding
    /// settings.
    fn of(settings: &VoxletSettings, asset: &VoxletAsset) -> Self {
        asset.stream().map_or(
            Self(settings.encoding, settings.sparse_directory),
            |stream| {
                let layout = stream.directory.layout();
                Self(layout.encoding, layout.sparse)
            },
        )
    }
    fn bytes(self, asset: &VoxletAsset, k: usize) -> usize {
        match &*asset.0 {
            Backing::Stream(s) => s.directory.levels()[k].field_bytes as usize,
            Backing::Memory { data, .. } if self.decoder() == 0 => data.levels()[k].byte_len(),
            Backing::Memory { data, profile } => self.plan(data, profile, k).byte_len(),
        }
    }

    fn decoder(self) -> usize {
        if self.1 {
            2
        } else {
            usize::from(self.0 != VoxletEncoding::Original)
        }
    }
    fn plan(self, data: &Voxels, profile: &Profile, k: usize) -> voxlets_core::encoding::Plan {
        profile.plan(&data.levels()[k], k, self.0, self.1)
    }
}
struct Resident {
    codec: Codec,
    asset: VoxletAsset,
    buffer: Field,
    decisions: Option<CutTable>,
    used: u32,
    /// A pending load reserves space, but the field cannot be drawn until it
    /// finishes.
    load: Option<loading::Load>,
    /// Regional errors and occupancy needed to choose between adjacent levels.
    cuts: Option<Arc<voxlets_core::stream::Cuts>>,
}
#[derive(Resource, Default)]
pub(crate) struct Cache {
    index: index::Storage,
    pub shadows: shadow::Shadows,
    dense_lists: HashSet<Entity>,
    arena: Option<storage::Arena>,
    pub settings: VoxletSettings,
    pub draws: HashMap<Entity, Vec<Batch>>,
    buffers: HashMap<Key, Resident>,
    choices: HashMap<Choice, usize>,
    cuts: HashMap<(RetainedViewEntity, Entity, usize), usize>,
    /// Last frame's displayed levels for streamed assets.
    shown: HashMap<Choice, usize>,
    loads: loading::Loads,
}
impl Cache {
    fn ready(&self, key: Key) -> bool {
        self.buffers.get(&key).is_some_and(|r| r.load.is_none())
    }
}
/// Render-world counters. Field bytes exclude common Bevy targets and driver allocation overhead.
#[derive(Default, Resource, Debug, Clone, Copy)]
pub struct VoxletStats {
    /// Views actually rendered with a shared index. Zero on fallback.
    pub indexed_views: usize,
    /// Largest sum of clipped proxy areas divided by view area, before streaming.
    pub max_projected_layers: f32,
    /// Light views reusing a completed depth layer this frame.
    pub cached_shadow_views: usize,
    /// Extra depth layer bytes, separate from immutable field residency.
    pub shadow_cache_bytes: usize,
    /// Requested views that had to use regular draws.
    pub index_fallback_views: usize,
    /// Extra indexed field copies. Zero when indexed views share the resident ranges.
    pub packed_bytes: usize,
    /// Physical field buffer bytes, including alignment, excluding decision tables.
    pub field_bytes: usize,
    /// Portion of field_bytes shared between indexed and ordinary views.
    pub shared_bytes: usize,
    /// GPU-to-GPU bytes copied when changing resident ranges.
    pub moved_bytes: usize,
    /// New field allocations in this frame.
    pub new_field_bytes: usize,
    /// Conservative old + new field bytes during replacement (one frame).
    pub peak_field_bytes: usize,
    /// Tile headers, offsets and candidate lists across views, excluding driver memory.
    pub index_bytes: usize,
    /// Additional storage for the split camera pass, separate from index_bytes.
    pub visibility_bytes: usize,
    /// Projected masks included in index_bytes, grouped by view type.
    pub camera_mask_bytes: usize,
    pub shadow_mask_bytes: usize,
    /// Tile list views that could not allocate an explicitly requested pass.
    pub pass_fallback_views: usize,
    /// Number of procedural boxes submitted across views.
    pub query_instances: usize,
    /// CPU time spent preparing scene indices, excluding GPU builds.
    pub index_prepare_us: u64,
    /// Instances per selected cut. The last bucket is the all-fine cut.
    pub cut_bands: [usize; 7],
    /// Local substitutions disabled while the ordinary parent mip is missing.
    pub missing_cut_parents: usize,
    /// Bytes of cut metadata included in resident_bytes.
    pub cut_table_bytes: usize,
    /// Draws staying on the selected mip because a cut table did not fit.
    pub deferred_cut_tables: usize,
    /// Cut draws using ordinary traversal because no region can change.
    pub fine_only_instances: usize,
    pub instances: usize,
    pub assets: usize,
    pub resident_levels: usize,
    pub resident_bytes: usize,
    /// Original mip payloads for the same set of resident levels.
    pub original_bytes: usize,
    /// Largest temporary encoded array while admitting a level.
    pub encode_scratch_bytes: usize,
    /// Bytes by which pinned coarse levels exceed the residency target.
    pub pinned_excess_bytes: usize,
    /// Visible placements without a CPU asset or near fallback. Counted
    /// once per entity before view culling, including pending loads.
    pub unloaded_instances: usize,
    /// View-instance pairs dropped because no grid fits a GPU storage binding.
    pub missing_instances: usize,
    pub uploaded_bytes: usize,
    pub batches: usize,
    pub fallback_instances: usize,
    pub instance_bytes: usize,
    /// Finest level actually drawn across camera views. Zero is finest.
    pub camera_level: Option<usize>,
    /// Finest level actually drawn across shadow views.
    pub shadow_level: Option<usize>,
    /// Number of camera and light view-instance pairs drawing adjacent levels.
    pub blended_views: usize,
}

fn buffer(d: &wgpu::Device, data: &[u8]) -> Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Voxlets"),
        contents: data,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    })
}
type Views<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ExtractedView,
        Has<ShadowView>,
        Has<TemporalJitter>,
        Option<&'static MainPassResolutionOverride>,
    ),
    Or<(With<Camera3d>, With<ShadowView>)>,
>;

/// Scene, views and GPU settings shared throughout [`prepare()`] for one frame.
struct Frame<'a, 'w, 's> {
    scene: &'a Scene,
    views: &'a Views<'w, 's>,
    dev: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    /// Limits on file streaming. A zero upload budget pauses streaming.
    streaming: VoxletStreaming,
    /// Allowed error when using coarser detail in part of a field. Zero disables
    /// these substitutions.
    tolerance: f32,
    /// Maximum bytes a shader can bind in a single buffer range.
    limit: usize,
    #[cfg(feature = "far-mesh")]
    /// How voxels and distant meshes share camera pixels during a transition.
    handoff: Option<&'a crate::ProxyHandoff>,
}
impl Frame<'_, '_, '_> {
    /// Bytes needed to store one level on the GPU in its chosen format.
    fn cost(&self, (id, k): Key) -> usize {
        let asset = &self.scene.assets[&id];
        Codec::of(&self.scene.settings, asset).bytes(asset, k)
    }
    /// Can this frame accept another `n` bytes? The first upload may exceed
    /// any nonzero budget. A zero budget blocks uploads through this check.
    fn can_upload(&self, n: usize, stats: &VoxletStats) -> bool {
        let limit = self.scene.settings.upload_bytes_per_frame;
        limit != 0 && (stats.uploaded_bytes == 0 || stats.uploaded_bytes + n <= limit)
    }
}
#[cfg(feature = "far-mesh")]
impl Frame<'_, '_, '_> {
    /// Look up the fade pattern and voxel share for this placement, if any.
    fn far_mesh_tag(&self, entity: Entity) -> Option<u32> {
        self.handoff.and_then(|h| h.tags.get(&entity)).copied()
    }
    /// Can camera views skip the voxels because the mesh draws every pixel?
    fn far_mesh_covers(&self, entity: Entity) -> bool {
        self.far_mesh_tag(entity).is_some_and(|tag| tag >> 16 == 0)
    }
    /// Use the mesh's fade pattern so the two draws cover complementary pixels.
    fn share_with_far_mesh(&self, entity: Entity, instance: &mut GpuInstance) {
        if let Some(tag) = self.far_mesh_tag(entity) {
            instance.flags = (instance.flags & 65535) | (tag & 0xffff0000);
            instance.seed = crate::ProxyHandoff::seed(instance.seed, tag);
        }
    }
}
#[cfg(not(feature = "far-mesh"))]
/// Without far meshes, voxels keep their full share of camera pixels.
impl Frame<'_, '_, '_> {
    fn far_mesh_covers(&self, _: Entity) -> bool {
        false
    }
    fn share_with_far_mesh(&self, _: Entity, _: &mut GpuInstance) {}
}

pub(crate) fn prepare(
    scene: Res<Scene>,
    frame: Res<bevy::diagnostic::FrameCount>,
    #[cfg(feature = "far-mesh")] handoff: Option<Res<crate::ProxyHandoff>>,
    (mut cache, mut stats, mut stream_stats, fields): (
        ResMut<Cache>,
        ResMut<VoxletStats>,
        ResMut<VoxletStreamStats>,
        Option<ResMut<VoxletFields>>,
    ),
    (device, queue): (Res<RenderDevice>, Res<bevy::render::renderer::RenderQueue>),
    (views, cameras): (Views, Query<&ExtractedCamera>),
    #[cfg(feature = "cut-study")] trial: Option<ResMut<study::CutTrial>>,
) {
    let dev = device.wgpu_device();
    let cache = &mut *cache;
    cache.index.recycle(&mut cache.draws);
    cache.dense_lists.clear();
    cache.settings = scene.settings;
    #[cfg(feature = "cut-study")]
    let phase = if let Some(mut trial) = trial {
        if trial.phase == 0 {
            cache.index = default();
            cache.buffers.clear();
            cache.arena = None;
            cache.choices.clear();
            cache.cuts.clear();
        }
        let phase = trial.phase;
        trial.phase = trial.phase.wrapping_add(1);
        if let Some(fixed) = &trial.fixed {
            cache.shadows = default();
            fixed.draws(phase, &scene, cache, &views, &mut stats, dev);
            return;
        }
        phase
    } else {
        frame.0
    };
    #[cfg(not(feature = "cut-study"))]
    let phase = frame.0;
    let mut streaming = scene.streaming;
    streaming.paused |= scene.settings.upload_bytes_per_frame == 0;
    let frame = Frame {
        scene: &scene,
        views: &views,
        dev,
        queue: &queue,
        streaming,
        tolerance: match scene.settings.cut_tolerance {
            t if t.is_finite() && t > 0. => t,
            _ => 0.,
        },
        limit: binding_limit(&dev.limits()),
        #[cfg(feature = "far-mesh")]
        handoff: handoff.as_deref(),
    };
    cache.loads.resume(*stream_stats);
    let previous = stats.field_bytes;
    *stats = VoxletStats {
        instances: scene.instances.len(),
        unloaded_instances: scene.unloaded,
        assets: scene.assets.len(),
        ..default()
    };

    // Choose detail for each view, then keep or load the fields those views need.
    residency::discard_replaced(&scene, cache);
    let demand = Demand::collect(&frame, phase, cache, &mut stats);
    let mut residency = Residency::admit(&frame, &demand, cache, &mut stats);
    let tables = residency.cut_tables(&frame, &demand, cache, &mut stats);
    residency.evict(&frame, cache);
    residency.load(&frame, tables, cache, &mut stats);
    residency.stream(&frame, cache, &mut stats);
    *stream_stats = cache.loads.snapshot(&cache.buffers);
    if let Some(mut fields) = fields {
        fields.update(&cache.buffers);
    }

    // Group placements by the levels ready to draw. After shadow caching and
    // shared indexing, submit the remaining groups as ordinary draws.
    let mut groups = Groups::collect(&frame, demand.requests, cache, &mut stats);
    cache
        .shadows
        .prepare(&scene, &views, &mut groups.instances, &mut stats, dev);
    index::prepare(
        cache,
        &mut groups.instances,
        &views,
        (scene.passes, &cameras),
        &mut stats,
        dev,
        &queue,
    );
    groups.submit(&frame, cache, &mut stats);
    stats.resident_bytes = residency.bytes();
    stats.field_bytes = stats
        .shared_bytes
        .max(stats.resident_bytes - stats.cut_table_bytes);
    stats.peak_field_bytes = previous + stats.new_field_bytes;
    stats.resident_levels = cache.buffers.len();
    stats.original_bytes = cache
        .buffers
        .iter()
        .map(|((_, k), r)| r.asset.mip(*k).original_bytes)
        .sum();
}

//! Extract shared immutable assets, select levels, then batch each view's instances.
use super::*;
use crate::experiment::Layout;
use bevy::{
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
use wgpu::{Buffer, BufferUsages, util::DeviceExt};
mod index;
mod shadow;
mod storage;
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
    instances: Vec<Placement>,
    poses: HashMap<(Entity, Id), Mat4>,
    assets: HashMap<Id, VoxletAsset>,
    method: VoxletExperiment,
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
        Option<&'static NearFoliage>,
    ),
>;
pub(crate) fn extract(
    mut scene: ResMut<Scene>,
    items: Extract<Instances>,
    assets: Extract<Res<Assets<VoxletAsset>>>,
    settings: Extract<Res<VoxletSettings>>,
    method: Extract<Res<VoxletExperiment>>,
    passes: Extract<Option<Res<VoxletPassExperiment>>>,
) {
    let last = std::mem::take(&mut scene.poses);
    scene.poses.reserve(last.len());
    scene.instances.clear();
    scene.assets.clear();
    scene.frame = scene.frame.wrapping_add(1);
    scene.settings = **settings;
    scene.method = **method;
    scene.passes = passes.as_deref().copied();
    for (entity, vox, gt, vis, near) in &items {
        if !vis.get() {
            continue;
        }
        let Some(asset) = assets.get(&vox.asset) else {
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
    fn gpu(&self, l: &Level, proxy: Proxy, mix: u32, phase: u32, shift: u32) -> GpuInstance {
        let g = l.grid();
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
            flags: self.fade | mix | l.fit() as u32,
            seed: self.seed,
            phase,
            // Keep both words in the instance. The Metal check caught
            // corrupt emission with literal middle G-buffer channels.
            // RGB9E5 emission, then reflectance, metallic, occlusion and clearcoat.
            material: [0, 0x00ff004d],
        }
    }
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
    pub occupied: u32,
    pub tile_capacity: u64,
    pub cluster_count: u32,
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
impl Codec {
    fn decoder(self) -> usize {
        if self.1 {
            2
        } else {
            usize::from(self.0 != VoxletEncoding::Original)
        }
    }
    fn plan(self, a: &VoxletAsset, k: usize) -> voxlets_core::encoding::Plan {
        a.1.plan(&a.data().levels()[k], k, self.0, self.1)
    }
}
struct Resident {
    codec: Codec,
    asset: VoxletAsset,
    layout: Layout,
    buffer: Field,
    decisions: Option<CutTable>,
    used: u32,
}
#[derive(Resource, Default)]
pub(crate) struct Cache {
    index: index::Storage,
    pub shadows: shadow::Shadows,
    dense_lists: HashSet<Entity>,
    arena: Option<storage::Arena>,
    pub method: VoxletExperiment,
    pub settings: VoxletSettings,
    pub draws: HashMap<Entity, Vec<Batch>>,
    buffers: HashMap<Key, Resident>,
    choices: HashMap<Choice, usize>,
    cuts: HashMap<(RetainedViewEntity, Entity, usize), usize>,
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
/// Keep the coarsest grid within the screen-space error bound. Do not
/// repeatedly reverse the switch when a projected edge hovers at the limit.
fn select(
    edges: impl DoubleEndedIterator<Item = f32> + ExactSizeIterator,
    scale: f32,
    error: f32,
    old: Option<usize>,
) -> usize {
    edges
        .enumerate()
        .rev()
        .find_map(|(i, h)| {
            let margin = match old {
                Some(o) if i <= o => 1.1,
                Some(_) => 0.9,
                None => 1.,
            };
            (h * scale <= error * margin).then_some(i)
        })
        .unwrap_or(0)
}
struct Proxy {
    rect: [f32; 4],
    nearest: f32,
}
fn bounds(clip: Mat4, g: Grid, size: Vec2) -> Option<Proxy> {
    project_bounds(clip, g.lower, g.upper(), size)
}
fn project_bounds(clip: Mat4, lo: Vec3, hi: Vec3, size: Vec2) -> Option<Proxy> {
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut behind = true;
    let mut outside = true;
    let mut crosses = false;
    let mut nearest = 0f32;
    for z in [lo.z, hi.z] {
        for y in [lo.y, hi.y] {
            for x in [lo.x, hi.x] {
                let p = clip * Vec4::new(x, y, z, 1.);
                behind &= p.z > p.w;
                outside &= p.z < 0.;
                if p.w <= 0. {
                    crosses = true;
                    continue;
                }
                let ndc = p.truncate() / p.w;
                nearest = nearest.max(ndc.z);
                let xy = ndc.xy();
                min = min.min(xy);
                max = max.max(xy);
            }
        }
    }
    if behind || outside {
        return None;
    }
    if crosses {
        return Some(Proxy {
            rect: [-1., -1., 1., 1.],
            nearest: 1.,
        });
    }
    let pad = Vec2::splat(4.) / size;
    min = (min - pad).max(Vec2::NEG_ONE);
    max = (max + pad).min(Vec2::ONE);
    // Conservative reverse-Z upper bound including arithmetic at a face.
    min.cmplt(max).all().then_some(Proxy {
        rect: [min.x, min.y, max.x, max.y],
        nearest: (nearest + 0.00002).min(1.),
    })
}

// At 2:1 spacing the ±20% transition windows are disjoint.
fn blend(count: usize, edge: impl Fn(usize) -> f32, scale: f32, error: f32) -> (usize, u32) {
    for coarse in (1..count).rev() {
        let ratio = edge(coarse) * scale / error;
        let (lo, hi) = (0.8, 1.2);
        if ratio <= lo {
            return (coarse, 0);
        }
        if ratio < hi {
            let t = (hi - ratio) / (hi - lo);
            let cut = (16384. * t * t * (3. - 2. * t)).round() as u32;
            if cut >= 16384 {
                return (coarse, 0);
            }
            return (coarse - 1, cut);
        }
    }
    (0, 0)
}

fn sample_mode(settings: VoxletSettings, shadow: bool, jitter: bool, frame: u32) -> (u32, bool) {
    if shadow {
        return (0, true);
    }
    match settings.sampling_for(jitter) {
        VoxletSampling::Temporal => (frame, false),
        VoxletSampling::Instance => (0, true),
        _ => (0, false),
    }
}

// Use the shared grid origin even when upper padding changes between mips.
// Signed screen positions wrap just like the shader's pixel hash.
fn pixel_shift(clip: Mat4, grid: Grid, viewport: UVec4) -> u32 {
    let a = clip * grid.lower.extend(1.);
    if a.w <= 1e-5 {
        return 0;
    }
    let uv = a.xy() / a.w * Vec2::new(0.5, -0.5) + 0.5;
    let p = (viewport.xy().as_vec2() + uv * viewport.zw().as_vec2())
        .floor()
        .as_ivec2();
    (p.x as u32).wrapping_add(65537u32.wrapping_mul(p.y as u32))
}

struct Request {
    index: usize,
    view: Entity,
    requested: usize,
    phase: u32,
    shift: u32,
    cut: u32,
    shadow: bool,
    clip: Mat4,
    size: Vec2,
}

// Bound the existing projection metric at the nearest depth of the
// transformed grid. Increase detail immediately, but wait for a 10%
// margin before returning to a coarser cut.
fn cut_band(scale: f32, old: Option<usize>) -> usize {
    let bands = crate::experiment::BANDS;
    bands
        .iter()
        .enumerate()
        .position(|(i, &limit)| {
            let margin = if old.is_some_and(|last| i < last) {
                0.9
            } else {
                1.
            };
            scale <= limit * margin
        })
        .unwrap_or(bands.len())
}
type Views<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ExtractedView,
        Has<ShadowView>,
        Has<TemporalJitter>,
    ),
    Or<(With<Camera3d>, With<ShadowView>)>,
>;

pub(crate) fn prepare(
    scene: Res<Scene>,
    frame: Res<bevy::diagnostic::FrameCount>,
    #[cfg(feature = "far-mesh")] handoff: Option<Res<crate::ProxyHandoff>>,
    mut cache: ResMut<Cache>,
    mut stats: ResMut<VoxletStats>,
    (device, queue): (Res<RenderDevice>, Res<bevy::render::renderer::RenderQueue>),
    (views, cameras): (Views, Query<&ExtractedCamera>),
    #[cfg(feature = "cut-study")] trial: Option<ResMut<study::CutTrial>>,
) {
    let dev = device.wgpu_device();
    let cache = &mut *cache;
    cache.index.recycle(&mut cache.draws);
    cache.dense_lists.clear();
    cache.method = scene.method;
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
    let layout = scene.method.layout(scene.settings);
    let field_layout = match layout {
        Layout::Cuts(_) => Layout::Regular,
        other => other,
    };
    // Research layouts have their own lookup tables and retain v3 words.
    let codec = if scene.method == VoxletExperiment::Off {
        Codec(scene.settings.encoding, scene.settings.sparse_directory)
    } else {
        Codec::default()
    };
    // An asset can be replaced under the same handle by hot reload.
    cache.buffers.retain(|(id, _), b| {
        scene.assets.get(id).is_some_and(|a| {
            Arc::ptr_eq(&b.asset.0, &a.0) && b.layout == field_layout && b.codec == codec
        })
    });
    let old = std::mem::take(&mut cache.choices);
    let old_cuts = std::mem::take(&mut cache.cuts);
    let previous = stats.field_bytes;
    *stats = VoxletStats {
        instances: scene.instances.len(),
        assets: scene.assets.len(),
        ..default()
    };
    let mut requests = Vec::new();
    let mut pins = HashSet::new();
    let mut wanted = HashSet::new();
    let mut parents = HashSet::new();
    let mut cut_fields = HashSet::new();
    for (view_id, view, shadow, jitter) in &views {
        let size = Vec2::new(view.viewport.z as f32, view.viewport.w as f32);
        if size.min_element() <= 0. {
            continue;
        }
        let traversal = scene.settings.for_view(shadow);
        let first = requests.len();
        let mut area = 0.;
        let (phase, anchored) = sample_mode(scene.settings, shadow, jitter, phase);
        let bias = scene.settings.lod_scale(shadow);
        let vp = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        for (index, item) in scene.instances.iter().enumerate() {
            if shadow && !item.shadows {
                continue;
            }
            #[cfg(feature = "far-mesh")]
            if !shadow
                && handoff
                    .as_ref()
                    .and_then(|h| h.tags.get(&item.entity))
                    .is_some_and(|&tag| tag >> 16 == 0)
            {
                continue;
            }
            let clip = vp * item.model;
            let levels = scene.assets[&item.id].data().levels();
            let grid = levels[0].grid();
            let centre = (grid.lower + grid.upper()) * 0.5;
            let scale = pixel_scale(clip, size, (clip * centre.extend(1.)).w) * bias;
            let choice = (view.retained_view_entity, item.entity);
            let (requested, cut) = if item.blend {
                blend(levels.len(), |i| levels[i].grid().edge, scale, item.error)
            } else {
                (
                    select(
                        levels.iter().map(|l| l.grid().edge),
                        scale,
                        item.error,
                        old.get(&choice).copied(),
                    ),
                    0,
                )
            };
            let Some(Proxy {
                rect: [x, y, z, w], ..
            }) = bounds(clip, levels[requested].grid(), size)
            else {
                continue;
            };
            area += (z - x) * (w - y) * 0.25;
            cache.choices.insert(choice, requested);
            pins.insert((item.id, levels.len() - 1));
            wanted.insert((item.id, requested));
            if cut > 0 {
                wanted.insert((item.id, requested + 1));
            }
            if matches!(layout, Layout::Cuts(_))
                && scene.settings.for_view(shadow) == VoxletTraversal::Cuts
            {
                cut_fields.insert((item.id, requested));
                if cut > 0 {
                    cut_fields.insert((item.id, requested + 1));
                }
            }
            // A parent for local substitution must never evict the requested
            // mip or its dither partner. Add these only after direct requests.
            if matches!(layout, Layout::Clusters(t) if t>0.)
                || (matches!(layout,Layout::Cuts(t) if t>0.)
                    && scene.settings.for_view(shadow) == VoxletTraversal::Cuts)
            {
                for k in requested..=requested + usize::from(cut > 0) {
                    if k + 1 < levels.len() {
                        parents.insert((item.id, k + 1));
                    }
                }
            }
            requests.push(Request {
                index,
                view: view_id,
                requested,
                phase,
                shift: if anchored {
                    pixel_shift(clip, grid, view.viewport)
                } else {
                    0
                },
                cut,
                shadow,
                clip,
                size,
            });
        }
        stats.max_projected_layers = stats.max_projected_layers.max(area);
        if scene.method == VoxletExperiment::Off
            && index::dense_lists(traversal, requests.len() - first, area)
        {
            cache.dense_lists.insert(view_id);
        }
    }
    // Coarse fallbacks are mandatory. Admit refinement by increasing cost,
    // evicting unused refinements before oversubscribing the field budget.
    let mut order: Vec<_> = wanted.difference(&pins).copied().collect();
    let cost = |(id, k): Key| {
        let asset = &scene.assets[&id];
        if codec.decoder() != 0 {
            codec.plan(asset, k).byte_len()
        } else {
            asset.bytes(k, field_layout)
        }
    };
    order.sort_by_key(|&key| (cost(key), key));
    let mut extra: Vec<_> = parents
        .difference(&wanted)
        .filter(|k| !pins.contains(k))
        .copied()
        .collect();
    extra.sort_by_key(|&key| (cost(key), key));
    order.extend(extra);
    let limit = dev.limits().max_storage_buffer_binding_size as usize;
    let capacity = scene.settings.resident_bytes;
    // Account for binding alignment independently of actual transfer bytes.
    // A small streaming reserve limits repacking when a nearly full scene
    // cycles through many differently sized levels.
    let indexed = storage::wants_index(cache, dev);
    let align = if indexed {
        dev.limits().min_storage_buffer_offset_alignment as usize
    } else {
        1
    };
    let quota = if indexed && pins.len() > 64 {
        capacity - capacity / 20
    } else {
        capacity
    };
    let mut reserved = pins
        .iter()
        .copied()
        .filter(|&k| cost(k) <= limit)
        .map(cost)
        .sum::<usize>();
    stats.pinned_excess_bytes = reserved.saturating_sub(capacity);
    let mut padded = if indexed {
        pins.iter()
            .copied()
            .map(cost)
            .filter(|&n| n <= limit)
            .map(|n| n.next_multiple_of(align))
            .sum()
    } else {
        reserved
    };
    // Reserve the active coarse grids before any refinement. This also
    // handles a budget reduction while all requests are already resident.
    let mut admitted = Vec::new();
    for key in pins.iter().copied().chain(order) {
        let n = cost(key);
        if n > limit {
            continue;
        }
        let coarse = pins.contains(&key);
        let upload = scene.settings.upload_bytes_per_frame;
        if !coarse
            && (padded + n.next_multiple_of(align) > quota
                || (!cache.buffers.contains_key(&key)
                    && (upload == 0
                        || (stats.uploaded_bytes != 0 && stats.uploaded_bytes + n > upload))))
        {
            continue;
        }
        if !coarse {
            reserved += n;
            padded += n.next_multiple_of(align);
        }
        if !cache.buffers.contains_key(&key) {
            stats.uploaded_bytes += n;
        }
        admitted.push(key);
    }
    let used: HashSet<_> = admitted.iter().copied().collect();
    // Reserve tables only for active children. Pinned and requested
    // ordinary fields have priority, then tables, then cold fields.
    let mut tables = HashMap::new();
    if let Layout::Cuts(tolerance) = layout
        && tolerance > 0.
    {
        for &key in &admitted {
            if !cut_fields.contains(&key) || !used.contains(&(key.0, key.1 + 1)) {
                continue;
            }
            let asset = scene.assets[&key.0].data();
            let Some((parent, errors)) = asset.cluster(key.1) else {
                continue;
            };
            let bytes = std::mem::size_of_val(errors);
            if bytes > limit || padded + bytes > quota {
                continue;
            }
            let old = cache
                .buffers
                .get(&key)
                .and_then(|r| r.decisions.as_ref())
                .filter(|table| table.tolerance == tolerance);
            let table = if let Some(table) = old {
                table.clone()
            } else {
                let limit = scene.settings.upload_bytes_per_frame;
                if limit == 0 || (stats.uploaded_bytes > 0 && stats.uploaded_bytes + bytes > limit)
                {
                    continue;
                }
                let words =
                    experiment::cut_words(&asset.levels()[key.1], parent, errors, tolerance);
                stats.uploaded_bytes += bytes;
                CutTable {
                    tolerance,
                    buffer: buffer(dev, bytemuck::cast_slice(&words)),
                    active_bands: experiment::active_bands(&words),
                }
            };
            reserved += bytes;
            padded += bytes;
            stats.cut_table_bytes += bytes;
            tables.insert(key, table);
        }
    }
    let mut cold: Vec<_> = cache
        .buffers
        .iter()
        .filter(|(k, _)| !used.contains(k))
        .map(|(&key, b)| (scene.frame.wrapping_sub(b.used), key))
        .collect();
    cold.sort_unstable();
    for (age, key) in cold {
        let n = cost(key);
        cache.buffers.get_mut(&key).unwrap().decisions = None;
        if age >= 120 || padded + n.next_multiple_of(align) > quota {
            cache.buffers.remove(&key);
        } else {
            reserved += n;
            padded += n.next_multiple_of(align);
        }
    }
    let mut ranges = storage::arrange(cache, &admitted, cost, &mut stats, dev, &queue);
    for key in admitted {
        let resident = cache.buffers.entry(key).or_insert_with(|| {
            let asset = scene.assets[&key.0].clone();
            let words = if codec.decoder() != 0 {
                codec
                    .plan(&asset, key.1)
                    .encode(&asset.data().levels()[key.1])
            } else {
                asset.gpu_words(key.1, field_layout)
            };
            if let std::borrow::Cow::Owned(ref temp) = words {
                stats.encode_scratch_bytes = stats.encode_scratch_bytes.max(temp.capacity() * 4);
            }
            let data = bytemuck::cast_slice(&words);
            let gpu = if let Some(field) = ranges.remove(&key) {
                queue.write_buffer(&field.buffer, field.offset, data);
                field
            } else {
                stats.new_field_bytes += data.len();
                buffer(dev, data).into()
            };
            Resident {
                codec,
                asset,
                layout: field_layout,
                buffer: gpu,
                decisions: None,
                used: scene.frame,
            }
        });
        resident.used = scene.frame;
        resident.decisions = tables.remove(&key);
    }
    let mut batches = HashMap::<(Entity, Key), Vec<GpuInstance>>::new();
    let mut bands = HashMap::<(Entity, Key), Vec<u32>>::new();
    for r in requests {
        let item = &scene.instances[r.index];
        let levels = scene.assets[&item.id].data().levels();
        let Some(k) =
            (r.requested..levels.len()).find(|k| cache.buffers.contains_key(&(item.id, *k)))
        else {
            stats.missing_instances += 1;
            continue;
        };
        // Never dither a missing partner. A delayed upload or an eviction
        // promotes the available level to full coverage immediately.
        let dual = r.cut != 0 && k == r.requested && cache.buffers.contains_key(&(item.id, k + 1));
        if k != r.requested || (r.cut != 0 && !dual) {
            stats.fallback_instances += 1;
        }
        stats.blended_views += usize::from(dual);
        for coarse in 0..=usize::from(dual) {
            let k = k + coarse;
            let l = &levels[k];
            let mix = if dual {
                (r.cut << 1) | ((coarse as u32) << 15)
            } else {
                0
            };
            let g = l.grid();
            let cuts = matches!(layout, Layout::Cuts(_))
                && scene.settings.for_view(r.shadow) == VoxletTraversal::Cuts;
            let proxy = if cuts || matches!(layout, Layout::Clusters(_)) {
                bounds(r.clip, g, r.size)
            } else {
                scene.assets[&item.id]
                    .1
                    .occupied_bounds(k)
                    .and_then(|(lo, hi)| project_bounds(r.clip, lo, hi, r.size))
            };
            let Some(proxy) = proxy else {
                continue;
            };
            let terminal = k + 1 == levels.len();
            let missing = !terminal
                && matches!(layout,Layout::Cuts(t)|Layout::Clusters(t) if t>0.)
                && !cache.buffers.contains_key(&(item.id, k + 1));
            if missing && (cuts || matches!(layout, Layout::Clusters(_))) {
                stats.missing_cut_parents += 1;
            }
            let fine_only = terminal || matches!(layout, Layout::Cuts(0.));
            let deferred =
                cuts && !fine_only && !missing && cache.buffers[&(item.id, k)].decisions.is_none();
            stats.deferred_cut_tables += usize::from(deferred);
            if cuts && (fine_only || missing || deferred) {
                stats.fine_only_instances += usize::from(fine_only);
                stats.cut_bands[6] += 1;
            } else if cuts {
                let row = r.clip.row(3);
                let nearest = row.w
                    + row.truncate().dot(g.lower)
                    + row.truncate().min(Vec3::ZERO).dot(g.upper() - g.lower);
                let scale = if nearest > 0. {
                    pixel_scale(r.clip, r.size, nearest) * g.edge
                } else {
                    f32::INFINITY
                };
                let history = (
                    views.get(r.view).unwrap().1.retained_view_entity,
                    item.entity,
                    k,
                );
                let band = cut_band(scale, old_cuts.get(&history).copied());
                cache.cuts.insert(history, band);
                stats.cut_bands[band] += 1;
                bands
                    .entry((r.view, (item.id, k)))
                    .or_default()
                    .push(1 << band);
            }
            let level = if r.shadow {
                &mut stats.shadow_level
            } else {
                &mut stats.camera_level
            };
            *level = Some(level.map_or(k, |old| old.min(k)));
            let instance = item.gpu(l, proxy, mix, r.phase, r.shift);
            #[cfg(feature = "far-mesh")]
            let instance = if !r.shadow
                && let Some(&tag) = handoff.as_ref().and_then(|h| h.tags.get(&item.entity))
            {
                GpuInstance {
                    flags: (instance.flags & 65535) | (tag & 0xffff0000),
                    seed: crate::ProxyHandoff::seed(instance.seed, tag),
                    ..instance
                }
            } else {
                instance
            };
            batches
                .entry((r.view, (item.id, k)))
                .or_default()
                .push(instance);
        }
    }
    cache
        .shadows
        .prepare(&scene, &views, &mut batches, &mut stats, dev);
    index::prepare(
        cache,
        &mut batches,
        &views,
        (scene.passes, &cameras),
        &mut stats,
        dev,
        &queue,
    );
    for ((view, key), items) in batches {
        let resident = &cache.buffers[&key];
        let occupied = resident.asset.data().levels()[key.1].occupied() as u32;
        if occupied == 0 && resident.layout == Layout::Splat {
            continue;
        }
        let max = dev.limits().max_storage_buffer_binding_size as usize / size_of::<GpuInstance>();
        for (part, group) in items.chunks(max).enumerate() {
            let cuts = bands.get(&(view, key)).and_then(|masks| {
                let start = part * max;
                let masks = &masks[start..start + group.len()];
                let active = resident.decisions.as_ref().unwrap().active_bands;
                if masks.iter().all(|mask| mask & active == 0) {
                    stats.fine_only_instances += group.len();
                    return None;
                }
                stats.instance_bytes += group.len() * 4;
                Some(buffer(dev, bytemuck::cast_slice(masks)))
            });
            let instances = buffer(dev, bytemuck::cast_slice(group));
            stats.instance_bytes += instances.size() as usize;
            let field = resident.buffer.clone();
            let tile_capacity = if cache.method == VoxletExperiment::Tiles {
                let size = views.get(view).unwrap().1.viewport.zw().as_vec2();
                group
                    .iter()
                    .map(|g| {
                        let [x, y, u, v] = g.rect;
                        // Two boundary tiles per axis cover rounding and origin.
                        let n = ((Vec2::new(u - x, v - y) * size / 16.).ceil().as_uvec2() + 2)
                            .as_u64vec2();
                        n.x * n.y
                    })
                    .sum()
            } else {
                0
            };
            // At zero tolerance all selections are fine. A self-binding
            // satisfies the pipeline layout without requesting an unused mip.
            let parent = match layout {
                Layout::Clusters(t) | Layout::Cuts(t)
                    if resident.asset.data().cluster(key.1).is_some()
                        && (cuts.is_some() || matches!(layout, Layout::Clusters(_))) =>
                {
                    if t == 0. {
                        Some(field.clone())
                    } else {
                        cache
                            .buffers
                            .get(&(key.0, key.1 + 1))
                            .map(|r| r.buffer.clone())
                    }
                }
                _ => None,
            };
            let draw_layout = match layout {
                Layout::Clusters(_) | Layout::Cuts(_) if parent.is_none() => Layout::Regular,
                _ => layout,
            };
            cache.draws.entry(view).or_default().push(Batch {
                index: None,
                decisions: cuts
                    .as_ref()
                    .map(|_| resident.decisions.as_ref().unwrap().buffer.clone()),
                cuts,
                parent,
                instances,
                field,
                count: group.len() as u32,
                layout: draw_layout,
                decoder: codec.decoder(),
                occupied,
                tile_capacity,
                cluster_count: if matches!(draw_layout, Layout::Clusters(_)) {
                    resident.asset.data().cluster(key.1).unwrap().1.len() as u32
                } else {
                    0
                },
            });
            stats.batches += 1;
        }
    }
    stats.resident_bytes = reserved;
    stats.field_bytes = stats.shared_bytes.max(reserved - stats.cut_table_bytes);
    stats.peak_field_bytes = previous + stats.new_field_bytes;
    stats.resident_levels = cache.buffers.len();
    stats.original_bytes = cache
        .buffers
        .iter()
        .map(|((_, k), r)| r.asset.data().levels()[*k].byte_len())
        .sum();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proxy_covers_near_plane_and_shift_wraps_offscreen() {
        let g = Grid {
            lower: Vec3::new(-1.5, -0.5, -0.5),
            edge: 0.25,
            dims: UVec3::splat(4),
        };
        let vp = UVec4::new(2, 3, 100, 200);
        let anchor = pixel_shift(Mat4::IDENTITY, g, vp);
        assert_eq!(anchor, (-23i32 + 153 * 65537) as u32);
        let mut projection = Mat4::IDENTITY;
        projection.z_axis.w = 1.;
        projection.w_axis.w = 0.;
        let proxy = bounds(projection, g, vp.zw().as_vec2()).unwrap();
        assert_eq!(proxy.nearest, 1.);
        assert_eq!(proxy.rect, [-1., -1., 1., 1.]);
        assert_eq!(size_of::<GpuInstance>(), 256);
    }

    #[test]
    fn cuts_refine_at_the_limit_but_require_a_margin_to_coarsen() {
        assert_eq!(cut_band(0.5, None), 1);
        assert_eq!(cut_band(0.501, Some(1)), 2);
        assert_eq!(cut_band(0.49, Some(2)), 2);
        assert_eq!(cut_band(0.44, Some(2)), 1);
        assert_eq!(cut_band(f32::INFINITY, None), 6);
    }
    #[test]
    fn adjacent_levels_have_continuous_coverage() {
        let edges = [0.25, 0.5, 1.];
        let choose = |scale| blend(3, |i| edges[i], scale, 1.);
        assert_eq!(choose(0.8), (2, 0));
        assert_eq!(choose(1.), (1, 8192));
        assert_eq!(choose(1.2), (1, 0));
        assert_eq!(choose(2.), (0, 8192));
        assert_eq!(choose(2.4), (0, 0));
        for edges in [[0.25, 0.5, 1.], [0.1, 0.2, 0.4]] {
            let mut last = 2.;
            for step in 1..=5000 {
                let (level, cut) = blend(3, |i| edges[i], step as f32 / 1000., 1.);
                let weight = level as f32 + cut as f32 / 16384.;
                assert!(weight <= last && last - weight < 0.05);
                last = weight;
            }
        }
    }

    #[test]
    fn hysteresis() {
        let level = |scale, old| select([0.25, 0.5, 1.].into_iter(), scale, 1., old);
        assert_eq!(level(1., None), 2);
        assert_eq!(level(1.05, Some(2)), 2);
        assert_eq!(level(1.12, Some(2)), 1);
        assert_eq!(level(0.95, Some(1)), 1);
        assert_eq!(level(0.89, Some(1)), 2);
        assert_eq!(level(5., Some(2)), 0);
    }
}
